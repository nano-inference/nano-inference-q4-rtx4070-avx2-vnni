# Bibliography and Scientific Context Registry

This index catalogs the 29 active bibliography entries serving as a **present-only rich context source** for `Nano Inference` (`Qwen4-35B-A3B-UD-Q4_K_XL` + official drafter `DFlash v9 Q4_K` at `-c 204800` on a single 12 GiB RTX 4070 `AD104` / `sm_89`, Intel Core `i5-12600K` `AVX2/AVX-VNNI`, 64 GiB DDR5-4800, PCIe 4.0 x8, Linux). Entry rules and provenance tags are in [bibliography/README.md](bibliography/README.md).

Scopes: `cuda` (CUDA/CPU backend and runtime), `model` (Qwen4/DFlash2 architecture), `quant` (active weight/activation formats), `kv` (KV cache and 3-tier memory), `spec` (DFlash2 speculative decoding), `method` (roofline, benchmarking, and numerical verification).

Evidence tags: `ref` (`STANDARD_REFERENCE`), `web` (`WEB_VERIFIED`), `code` (`VERIFIED_SOURCE_CODE`), `measured` (`MEASURED_LOCAL`), `derived` (`DERIVED`), `assumed` (`ASSUMED`), `candidate` (`CANDIDATE`).

## Summary

| ID | Topic | Scope | Evidence |
|---|---|---|---|
| [BIB-001](bibliography/BIB-001.md) | Ada Lovelace (AD104, sm_89) and i5-12600K roofline model | cuda | ref, code, measured, derived |
| [BIB-002](bibliography/BIB-002.md) | FlashAttention tiled online softmax, GQA-8 Q8_0 PTX, and KV window | cuda | ref, code, measured |
| [BIB-003](bibliography/BIB-003.md) | Gated DeltaNet linear attention, chunked WY recurrence, and F32 state | model | ref, code, measured |
| [BIB-004](bibliography/BIB-004.md) | Sparse MoE routing and hybrid GPU/CPU expert caching | cuda | ref, code, measured |
| [BIB-005](bibliography/BIB-005.md) | Qwen4 hyper-connections (dsv4_hc) and async io_uring PLE | model | ref, code, measured |
| [BIB-006](bibliography/BIB-006.md) | Qwen Sparse Attention lightning indexer and 11-bit radix top-k | model | ref, code, measured |
| [BIB-007](bibliography/BIB-007.md) | K-quant superblocks (Q4_K, Q5_K, Q6_K) on CUDA and AVX2/AVX-VNNI | quant | ref, code, measured |
| [BIB-008](bibliography/BIB-008.md) | IQ4_NL non-linear 4-bit lookup quantization for Per-Layer Embeddings | quant | ref, code, measured |
| [BIB-009](bibliography/BIB-009.md) | Dynamic Q8_0/Q8_1 and Q8_K quantization, q8_1_cache, and fusion | cuda | ref, code, measured |
| [BIB-010](bibliography/BIB-010.md) | INT8 DP4A and mma.sync GEMM (MMVQ, small-K PTX, MMQ-Few, MMQ) | cuda | ref, code, measured |
| [BIB-011](bibliography/BIB-011.md) | KV cache (F16, Q8_0, FWHT) and 12 GiB 3-tier memory capacity model | kv | ref, code, measured, derived |
| [BIB-012](bibliography/BIB-012.md) | Lossless DFlash2 block-diffusion speculative decoding | spec | ref, code, measured |
| [BIB-013](bibliography/BIB-013.md) | Warp/PTX sm_89 primitives, AVX2/VNNI idioms, and fast division | cuda | ref, code, measured |
| [BIB-014](bibliography/BIB-014.md) | Static CUDA graphs, launch ramp, and verification protocol | cuda | ref, code, measured |
| [BIB-016](bibliography/BIB-016.md) | Sparse-attention indexer acceleration and cost ceiling | model | web, code, measured, derived |
| [BIB-018](bibliography/BIB-018.md) | Prefix reuse and GDN state checkpoints for hybrid models | model | web, code, derived, candidate |
| [BIB-019](bibliography/BIB-019.md) | GDN F32 state under DFlash2 verification and rollback-free models | spec | web, code, derived, candidate |
| [BIB-020](bibliography/BIB-020.md) | Attention scheduling on Ada: Stream-K, Split-K, and FP8/INT8 rates | cuda | web, code, measured, candidate |
| [BIB-023](bibliography/BIB-023.md) | Ada sm_89 instruction facts and low-bit GEMV/GEMM decode idioms | cuda | web, code, measured |
| [BIB-024](bibliography/BIB-024.md) | GPU numeric primitives: fastdiv, radix top-k, split argmax, sampling | cuda | web, code, measured, candidate |
| [BIB-025](bibliography/BIB-025.md) | Speculative decoding cost model and DFlash2 adaptive path truncation | spec | web, code, measured |
| [BIB-026](bibliography/BIB-026.md) | Draft sources and MoE expert-union verification cost | spec | web, code, measured, candidate |
| [BIB-027](bibliography/BIB-027.md) | MoE expert offloading, Belady bounds, and hybrid CPU miss execution | cuda | web, code, measured, derived |
| [BIB-029](bibliography/BIB-029.md) | Reducing kernel launches on Ada: fusion, graphs, and persistent design | cuda | web, code, measured, candidate |
| [BIB-030](bibliography/BIB-030.md) | Decode kernel performance models: roofline, Little's law, occupancy | method | web, code, measured, derived |
| [BIB-031](bibliography/BIB-031.md) | Single-GPU benchmarking: pairing, bootstrap CI, tape replay, KLD | method | web, code, measured |
| [BIB-032](bibliography/BIB-032.md) | Small-batch quantized GEMM/GEMV decomposition and Stream-K tuning | cuda | web, code, measured, candidate |
| [BIB-033](bibliography/BIB-033.md) | Numerical verification: certified pruning, exact sums, error budgets | method | ref, code, derived, candidate |
| [BIB-034](bibliography/BIB-034.md) | Storage streaming, O_DIRECT rings, async io_uring PLE, and DDR5 limits | cuda | web, code, measured |

## Active Subsystem Context Map

| Subsystem | Bibliography | Defects / Constraints | Primary Source Paths |
|---|---|---|---|
| Silicon roofline and host interconnect | `BIB-001`, `BIB-023`, `BIB-030` | `DEF-003`, `DEF-006`, `DEF-007`, `DEF-008`, `DEF-021`, `DEF-044` | `ggml/src/ggml-cuda/runtime/`, `ggml/src/ggml-cpu/moe-fast/` |
| Sparse attention (QSA) and host KV window | `BIB-002`, `BIB-006`, `BIB-011`, `BIB-016`, `BIB-020` | `DEF-025`, `DEF-033`, `DEF-035`, `DEF-038`, `DEF-040`, `DEF-045`, `DEF-046`, `DEF-048`, `DEF-050` | `src/models/qwen4exp-qsa.cpp`, `src/memory/`, `ggml/src/ggml-cuda/attention/` |
| Gated DeltaNet (`F32` recurrent state) | `BIB-003`, `BIB-018`, `BIB-019` | `DEF-005`, `DEF-007`, `DEF-016` | `src/models/qwen4exp-gdn.cpp`, `src/memory/nano-memory-recurrent.cpp`, `ggml/src/ggml-cuda/recurrent/` |
| Hybrid GPU/CPU MoE cache and miss pool | `BIB-004`, `BIB-027`, `BIB-034` | `DEF-001`..`DEF-003`, `DEF-017`, `DEF-026`, `DEF-030`, `DEF-032`, `DEF-034`, `DEF-039`..`DEF-041`, `DEF-051`, `DEF-053`..`DEF-055` | `src/moe/`, `ggml/src/ggml-cuda/moe/`, `ggml/src/ggml-cpu/moe-fast/` |
| Hyper-connections (`dsv4_hc`) and `io_uring` PLE | `BIB-005`, `BIB-008`, `BIB-034` | `DEF-001`, `DEF-016`, `DEF-017`, `DEF-020`, `DEF-047`, `DEF-052`, `DEF-053`, `DEF-056`, `DEF-058` | `src/models/qwen4exp-{ple,graph}.cpp`, `src/model/nano-mmap.cpp`, `ggml/src/ggml-cuda/elementwise/dsv4-hc.cu`, `ggml/src/ggml-cuda/speculative/ple-sync.cu` |
| Active quantization and GEMM/GEMV kernels | `BIB-007`..`BIB-010`, `BIB-013`, `BIB-032` | `DEF-002`, `DEF-005`, `DEF-007`, `DEF-021`, `DEF-023`, `DEF-026`, `DEF-041`, `DEF-047`, `DEF-055`, `DEF-057`, `DEF-058` | `ggml/src/core/ggml-quants.c`, `ggml/src/ggml-cuda/matmul/`, `ggml/src/ggml-cpu/quants/` |
| `DFlash2` block-diffusion speculation (`DFlash v9 Q4_K`) | `BIB-012`, `BIB-019`, `BIB-025`, `BIB-026` | `DEF-009`, `DEF-031`, `DEF-040`, `DEF-042`, `DEF-043` | `common/speculative/`, `src/models/dflash2.cpp`, `ggml/src/ggml-cuda/speculative/dflash2-ops.cu`, `tools/server/server-spec.h` |
| CUDA graphs, primitives, and verification | `BIB-013`, `BIB-014`, `BIB-024`, `BIB-029`, `BIB-031`, `BIB-033` | `DEF-009`, `DEF-031`, `DEF-036`, `DEF-040`, `DEF-048`, `DEF-049`, `DEF-053`, `DEF-056`..`DEF-058` | `ggml/src/ggml-cuda/runtime/`, `ggml/src/ggml-cuda/elementwise/`, `src/runtime/`, `tools/perplexity/` |

## Active Research Directions

Open ideas that respect the engine invariants (untouched `UD-Q4_K_XL` weights, KV cache at least `Q8_0`, GDN state `F32`, 8 active routed experts, 12 GiB VRAM ceiling):

1. **Rollback-free GDN verification (`BIB-019`):** replace `rs_replay` state copies on rejected `DFlash2` drafts with a WY / ring-buffer recurrence if replay time becomes measurable.
2. **Tiered hybrid prefix reuse (`BIB-018`):** extend `--ctx-checkpoints` with FLOPs-per-byte eviction (Marconi-style) or shared-prefix two-pass attention for multi-agent workloads.
3. **Fused Stream-K fixup (`BIB-032`):** fold `mul_mat_q_stream_k_fixup` into the last CTA for prefill shapes that still trigger a separate fixup launch.
4. **FP8 prefill attention (`BIB-020`):** evaluate FP8 `mma.sync` in `fattn-mma-f16` for long-prompt prefill only (INT8 and FP8 share the 264 TOPS ceiling on `sm_89`).
5. **Fused Gumbel-max / deterministic top-p sampling (`BIB-024`):** move sampling into the LM-head epilogue for high-temperature workloads.
6. **Regional persistent MoE block kernel (`BIB-029`):** explore launch-count reduction across short-burst MoE layers on `sm_89` without Hopper PDL.
7. **Certified exact top-k pruning (`BIB-033`):** investigate upper-bound block pruning for QSA only if context scaling pushes indexer + top-k above its current ~0.29 ms/round share.
8. **Zero-VRAM auxiliary drafting (`BIB-026`):** suffix-automaton or cache-only self-drafting for code-edit workloads without sacrificing MoE cache VRAM.

## Ruled Out on This Hardware

- L2 persistence windows and `evict_first` / streaming `cs` hints on weights or cache fills (`DEF-025`, `DEF-044`).
- `LDG.128` / `cp.async` pipelines on short-burst `Q8_0` GEMVs (`DEF-021`).
- Routing narrow `Q8_0` matmuls (`ncols >= 5`) from `mmq-few` back to scalar `MMVQ` (`DEF-023`).
- Fusing `moe_weighted_reduction` into `dsv4_hc_post` (`DEF-017`) or `atomicAdd` router + top-k fusion (`DEF-026`).
- Optimizing asynchronous off-critical-path `cache_book` (`DEF-054`).
- Hopper/Blackwell-only primitives (PDL, clusters, DSMEM, TMA, `wgmma`) on `sm_89` (`DEF-008`).
