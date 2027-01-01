# Nano Inference

**Specialized C++/CUDA/x86-64 LLM inference engine (fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml)) built for `Qwen4-35B-A3B` (`UD-Q4_K_XL`) + official drafter `DFlash v9 Q4_K` (`dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`, `Hf_Dflash2_V9`) at 200k context on a single 12 GiB NVIDIA RTX 4070 (`sm_89`) and Intel Core `i5-12600K` (64 GiB DDR5-4800, PCIe 4.0 x8, Linux).**

Nano Inference removes multi-vendor backends, unused model families, multimodal pipelines, adapters, autodiff scaffolding, non-DFlash2 drafters, and dead ops so every layer -- from Linux `io_uring` and `AVX2/AVX-VNNI` assembly to `sm_89` PTX Tensor Core kernels, 12 GiB VRAM budgeting, and static CUDA graph capture -- operates as one cohesive pipeline.

| Dimension (at `-c 204800`, 190k active context) | Steady-State Profile |
|---|---|
| Decode throughput (real `--tools`, `8`-token block) | `~206 tok/s` overall (`~141` prose, `~215` tool calls, `~265` math, `~271` code; `~17.8 ms/round`) |
| Prefill throughput (3-stream pipelined, `DEF-074`) | `1,374 tok/s` on 22.9k prompts at `-b 2048 -ub 2048 --moe-cache-mib 6880` (`3.24x` speedup vs `424 tok/s` baseline; `69.4%` GPU compute hidden behind PCIe H2D, `-99.4%` legacy D2D, `+0.00 MiB` buffer bloat) |
| Official drafter A/B (`-c 204800`, greedy 4-workload) | `DFlash v9 Q4_K`: `177.6 tok/s` (`1.69x` vs `no-draft` `105.4`, `+6.8%` vs base `Q4_K_M` `166.3`, `+12.7%` vs base `Q8_0` `157.6`; `11,647 MiB` peak VRAM, saving `116 MiB` vs optional `v9 Q8_0` at `182.1 tok/s` / `11,763 MiB`) |
| 12 GiB VRAM layout (`11,924 MiB` usable) | `~8,083 MiB` effective MoE cache (`7,530 MiB` dedicated + `~553 MiB` borrowed during decode), `362 MiB` KV window, `77 MiB` `F32` GDN state, peak `~11.5-11.8 GiB` |
| Host RAM & startup (`-lm dio -lzm off`) | `~24.2 GiB` `VmRSS`, `~1.2 GiB` `RssAnon` (`VmSwap = 0`), `~11.5 s` startup (`10.73 GiB` `IQ4_NL` PLE shard stays file-backed via `MAP_SHARED`) |
| Supported engine surface | 2 architectures (`qwen4exp`, `dflash2`), 47 forward-only GGML ops (`8` unary, `1` GLU: `SWIGLU`), 2 binaries (`nano-server`, `nano-perplexity`) |
| HTTP API | Single-model OpenAI-compatible server on `127.0.0.1:9931` (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with streaming, tool calling, reasoning budget, and GBNF/JSON-Schema grammars) |
| Numerical contract | Untouched `UD-Q4_K_XL` weights, `Q8_0` KV cache, `F32` GDN recurrent state, all 8 routed experts active (`Mean KLD = 0.000000`, `100.000%` top-1 agreement vs reference) |

---

## Architecture at a Glance

The repository follows a strict acyclic 4-layer dependency DAG (`tools/ -> common/ -> src/ -> include/ + ggml/`):

```mermaid
flowchart LR
    subgraph L1 ["1. Entrypoints (tools/)"]
        T1["tools/server/: HTTP routes, loop, slots, DFlash2 wiring"]
        T2["tools/perplexity/: PPL & KL-divergence gate"]
    end

    subgraph L2 ["2. Control & Protocols (common/)"]
        C1["common/cli/: CLI parsing, logging, defaults"]
        C2["common/chat/: Jinja, Qwen3-Coder/Qwen4 PEG parser, JSON Schema"]
        C3["common/sampling/: samplers & reasoning budget"]
        C4["common/speculative/: DFlash2 driver (p_path=0.4)"]
    end

    subgraph L3 ["3. Engine Orchestration (include/ + src/)"]
        S0["include/: nano.h, nano-ext.h (public boundary)"]
        S1["src/runtime/: context, graph capture, batching, grammar"]
        S2["src/model/: GGUF loader, O_DIRECT + io_uring PLE mmap"]
        S3["src/models/: qwen4exp-{model,ple,qsa,gdn,graph}.cpp, dflash2.cpp"]
        S4["src/memory/: host Q8_0 KV, AVX2 cells, hybrid & recurrent state"]
        S5["src/moe/: GPU/CPU expert cache, borrow, copy, host dispatch"]
    end

    subgraph L4 ["4. Tensor IR & Kernels (ggml/src/)"]
        G1["ggml/src/core/: 47-op forward IR, allocator, quants, gguf"]
        G2["ggml/src/ggml-cuda/: sm_89 PTX attention, matmul, moe, recurrent, speculative"]
        G3["ggml/src/ggml-cpu/: AVX2/AVX-VNNI moe-fast ASM, q8_K quants, tiled"]
    end

    T1 --> C1 & C2 & C3 & C4
    T2 --> C1
    C1 & C4 --> S0 --> S1
    S1 --> S2 & S3 & S4 & S5
    S2 & S3 & S4 --> G1
    S5 --> G2 & G3
    G1 --> G2 & G3
```

Each speculative decode round verifies `2..8` tokens inside **one unbroken `CUDA0` captured graph** while overlapping three hardware engines simultaneously:

1. **Linux `io_uring` storage/page-cache engine** gathers lazy `IQ4_NL` Per-Layer Embeddings (`PLE`) into a pinned `2 x 32 KiB` ping-pong buffer behind Layer 0.
2. **Six `i5-12600K` P-cores** run `AVX2/AVX-VNNI` assembly for `quantize_row_q8_K`, `Q4_K`/`Q5_K`/`Q6_K` expert matmuls, and weighted expert reduction on all MoE cache misses concurrently with GPU cached experts and `ffn_shexp`.
3. **Non-blocking CUDA side streams** asynchronously copy 30% of misses (`--moe-cache-cpu-share 0.7`) into VRAM cache banks and update LRU/CRF metadata behind the main graph.

---

## Integrated Constraints, Trade-offs, and Known Failure Modes

This engine achieves high 200k-context throughput inside 12 GiB VRAM by coupling tightly to the host platform and removing general-purpose fallbacks. Integrators and maintainers need to account for these built-in trade-offs:

- **Hard hardware and model lock-in:** CUDA initialization enforces compute capability `sm_89`. Host hot paths require Linux x86-64 with `AVX2`/`AVX-VNNI`, `F16C`, and `io_uring`. Only `qwen4exp` and `dflash2` models and 47 forward-only GGML ops exist; there is no autodiff/training, multimodal/vision pipeline, LoRA/control vectors, multi-GPU tuning, or alternative speculative drafter.
- **Razor-thin 12 GiB VRAM headroom:** Decode runs within `~150-400 MiB` of the `11,924 MiB` usable ceiling. Raising `-c`, `--moe-cache-mib`, or `-np > 1`, or sharing the GPU with another process, risks OOM or CUDA graph eviction. Borrowed MoE compute banks (`~553 MiB`) must be released whenever prompt ubatches (`n_tokens > 32`) run.
- **Host CPU and DDR5-4800 coupling:** In-graph MoE lookup requires at least 2 CPUs left free and routes miss compute to the 6 P-cores (`-t 6`). Background host load, adding E-cores to `-t`, or saturating DDR5-4800 (`65-67 GB/s`, shared with PCIe DMA) stalls the GPU's per-layer `host_call_wait_ptx` barrier across the entire round.
- **Memory-mode and `io_uring` PLE fragility:** In-graph MoE lookup requires pinned host experts (`-lm dio`, `none`, or `mlock`); passing `--no-host` or using pageable mmap falls back off the in-graph path. Keeping the `10.73 GiB` `IQ4_NL` PLE shard `MAP_SHARED` file-backed (`-lm dio -lzm off`) prevents `~11 GiB` of unreclaimable `RssAnon`, but heavy page-cache pressure or slow NVMe storage can expose read latency past Layer 0, and forcing startup prefault wakes `kswapd`.
- **PCIe 4.0 x8 saturation (`~12.7 GB/s`) and domain shifts:** Sudden topic switches spike MoE misses and saturate background `cache_fill` and `kv_window_copy` transfers. Raising `--moe-cache-cpu-share` too close to `1.0` starves cache adaptation; lowering it stalls decode on PCIe H2D bandwidth.
- **CUDA graph capture and `sm_89` limits:** Variable draft lengths (`2..8` tokens) reuse up to 16 shape-keyed graphs (`12` decode slots). Unexpected tensor shapes or unfused host-synced ops trigger recapture or graph splits. Ada (`sm_89`) does not support Hopper Programmatic Dependent Launch (PDL), so kernel boundaries drain sequentially.
- **Speculative decoding variance (`DFlash2`):** Throughput swings strongly with draft acceptance (`~141 tok/s` prose vs `~271 tok/s` code). High sampling temperatures or an aggressive/disabled `--spec-draft-p-path` waste MoE routing on rejected draft tokens.
- **Low-level PTX / x86-64 ASM and lock-free coherence:** Hot kernels use hand-scheduled `sm_89` PTX and `AVX2/AVX-VNNI` inline assembly (the C++/CUDA reference versions remain commented in-place). Lock-free GPU/CPU handshakes (`host_call`, `ple_sync`) depend on strict `ld.global.cv` + `fence.sc.sys` + `st.global.wt` ordering and FIFO sequence counters; changing launch geometry or memory ordering risks silent corruption or deadlock.
- **No built-in TLS, web UI, or router mode:** `nano-server` serves a single loaded model over HTTP (default `127.0.0.1:9931`) with optional bearer API-key auth and CORS controls. Terminate TLS externally if exposing beyond loopback.
- **Known synthetic op-test edge cases:** `test-backend-ops test -b CUDA0` reports 6 synthetic-input NaN failures on `DFLASH_PART(ffn)` out of 12,502 op tests.

---

## Build and Quickstart

### 1. Build (`sm_89` + `AVX2/AVX-VNNI`)

```bash
cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89-real \
    -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16" \
    -DGGML_CUDA_GRAPHS=ON

cmake --build build --target nano-server nano-perplexity -j
```

### 2. Run `nano-server` at 200k Context

```bash
./build/bin/nano-server \
    -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
    -md /path/to/dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf \
    -ctkd q8_0 -ctvd q8_0 \
    --spec-type draft-dflash2 \
    --spec-draft-n-max 7 \
    --spec-draft-p-path 0.4 \
    -c 204800 -b 512 -ub 512 -np 1 \
    -ctk q8_0 -ctv q8_0 -fa on --jinja \
    -cmoe \
    -lm dio -lzm off \
    --moe-cache-mib 7530 \
    --moe-cache-cpu-share 0.7 \
    -t 6 -tb 10
```

Operational notes:
- Passing `-md` with a DFlash2 GGUF (official: `dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`, `Hf_Dflash2_V9`) auto-selects `--spec-type draft-dflash2`, `--spec-draft-n-max 7`, `--spec-draft-p-path 0.4`, and `--spec-draft-vocab-limit 131072` (`FR-Spec` LM-head shortlist, `0` = full vocab) by default.
- `-lm dio -lzm off` loads shard 1 (dense weights + `~20.4 GiB` pinned `CUDA_Host` MoE experts) via `O_DIRECT` while keeping the `10.73 GiB` `IQ4_NL` PLE shard `MAP_SHARED` file-backed for async `io_uring` fetches behind Layer 0.
- `--moe-cache-mib 7530 --moe-cache-cpu-share 0.7` pairs `7,530 MiB` of dedicated VRAM cache with `~553 MiB` of borrowed prefill compute buffer during decode (`~8,083 MiB` total) and keeps CPU miss execution on 6 P-cores (`-t 6`).
- For long-prompt / heavy-prefill workloads, `-b 2048 -ub 2048 --moe-cache-mib 6880` unlocks `~1,374 tok/s` (`3.24x`) prefill throughput via inline `layer_inp_dev` scatter, side-stream batched D2D, and zero-bloat 3-stream HtoD/compute pipelining (`DEF-074`) while staying within the 12 GiB VRAM ceiling (lower to `--moe-cache-mib 6820` for extra headroom near 200k context).
- For verbatim code-edit workloads, `--spec-type context-copy,draft-dflash2` enables an opt-in zero-VRAM O(1) 5-token hash-chain copy lookup chained ahead of `DFlash v9 Q4_K` (`+0 MiB` VRAM, `91.7%` acceptance, `+1.81%` on Suite B with `20/20` exact SHA-256 parity).
- Default listen address is `http://127.0.0.1:9931`; pass `--host` / `--port` / `--api-key` to configure exposure.

### 3. Verify Build and Kernels

```bash
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bin/test-tiled-mulmat --fuzz
./build/bin/test-backend-ops test -b CUDA0
```

---

## Documentation

- [Technical Architecture, Execution Flows, and Failure Modes](docs/ARCHITECTURE_FLOWS.md) -- Layered DAG, decode round overlap, hybrid MoE pipeline, 3-tier 200k memory layout, DFlash2 sequence, hot-path kernel budget, and integrated invariants/hazards.
- [Bibliography and Scientific Context](docs/BIBLIOGRAPHY.md) -- Present-only scientific models, hardware ceilings, active subsystem context map, and open research directions.
- [Defect and Constraint Ledger](docs/DEFECTS.md) -- Active fixed defects, silicon ceilings, and disproved optimization hypotheses (`59` entries: `42` `FIXED`, `17` `WONTFIX`).
- [MoE Weight Cache](docs/moe-cache.md) -- In-graph lookup, compute-buffer borrowing, prompt learning, direct I/O, flags, and environment variables.
- [Speculative Decoding (DFlash2)](docs/speculative.md) -- Block-diffusion drafting, adaptive path truncation, CLI flags, stats, and pitfalls.
- [Function Calling and Tool Use](docs/function-calling.md) -- `--jinja`, Qwen3-Coder/Qwen4 parser, grammar constraints, and request examples.
- [Parsing Model Output](docs/development/parsing.md) -- `common_peg_*` / `common_chat_peg_*` combinators, special tokens, and GBNF generation.
- [HTTP Server Reference](tools/server/README.md) -- Complete endpoint, CLI, auth/CORS, and operational guide for `nano-server`.
- [Perplexity and KL-Divergence Tool](tools/perplexity/README.md) -- PPL evaluation and logit-level parity testing with `nano-perplexity`.

## License and Attribution

Released under the [MIT License](LICENSE). Built as a specialized fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml).
