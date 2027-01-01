# Speculative Decoding (DFlash2)

Nano Inference implements speculative decoding with **`DFlash2`** (`draft-dflash2`, `common/speculative/speculative.cpp`, `src/models/dflash2.cpp`, `ggml/src/ggml-cuda/speculative/dflash2-ops.cu`) and an optional zero-VRAM O(1) hash-chain verbatim lookup (`context-copy`, `COMMON_SPECULATIVE_TYPE_CONTEXT_COPY`) that can be chained ahead of `draft-dflash2`.

The **official drafter** of Nano Inference is **`DFlash v9 Q4_K`** (`dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`, `general.name = Hf_Dflash2_V9`, `291.2 MiB` GGUF, tensor types `F32`/`Q4_K`/`Q8_0`, `block_size = 8`, `5` layers, `SWA = 2048`, `selector_rank = 256`, `selector_top_k = 16`). **`DFlash v9 Q8_0`** (`dflash-v9-Qwen4-35B-A3B-Q8_0-attn.gguf`, `411.2 MiB`) is an optional higher-VRAM variant (`+2.5%` decode throughput at `+116 MiB` peak VRAM). Base `DFlash` (`Hf_Dflash2`) remains loadable as a compatible DFlash2 GGUF, but is superseded by `v9`.

No other drafters (`draft-simple`, `eagle3`, `dspark`, `lilicorr`, `mtp`, or `ngram-*`) are compiled in (`common_speculative_all_types_str()` returns `"none,context-copy,draft-dflash2"`). Passing an unknown `--spec-type` value fails initialization, and initializing `draft-dflash2` against a non-DFlash2 draft GGUF asserts/fails.

## How DFlash2 Works

DFlash2 is a small 5-layer block-diffusion transformer trained for a specific target model (`Qwen4-35B-A3B`). Instead of drafting one token autoregressively:

1. **Feature injection:** Hidden features from selected target layers (`t_layer_inp`) are projected into the draft model's compact KV cache (`~7 MiB` VRAM, SWA-bounded).
2. **Single-pass block diffusion:** Given `[id_last, mask x 7]`, the drafter emits up to `7` candidate positions in one pass using fused local convolutions (`dflash2_conv_f32_vec4_k2_ptx`).
3. **Candidate selector lattice:** Top-k candidates and transition scores are combined via `dflash2_selector_kernel_ptx` using host-mapped `selector_prev` / `selector_next` tables (`~128.8 MiB` `CUDA0_Mapped`, `~35 KiB` read per round).
4. **Adaptive early truncation:** With `--spec-draft-p-path P` (recommended `0.4`), the driver walks the drafted path and truncates early as soon as the cumulative product of token probabilities drops below `P`. This avoids paying MoE expert routing cost for low-confidence tail tokens while keeping full `8`-token blocks on predictable code/math spans.
5. **Parallel verification and rollback:** The target verifies `2..8` tokens inside a cached shape-keyed CUDA graph. Accepted tokens plus one bonus token are committed; rejected draft tails roll back in O(1) on KV cells and GDN `F32` state.

## Quickstart

```bash
./build/bin/nano-server \
    -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
    -md /path/to/dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf \
    -ctkd q8_0 -ctvd q8_0 \
    --spec-type draft-dflash2 \
    --spec-draft-n-max 7 \
    --spec-draft-p-path 0.4 \
    -fa on --jinja
```

When `-md` points to a DFlash2 GGUF, `--spec-type draft-dflash2`, `--spec-draft-n-max 7`, and `--spec-draft-p-path 0.4` are already the built-in defaults (shown above explicitly for clarity).

## CLI Options

| Option | Env Var | Default / Notes |
|---|---|---|
| `--spec-type TYPE` | `NANO_ARG_SPEC_TYPE` | `none`, `context-copy`, `draft-dflash2`, or `context-copy,draft-dflash2` (auto-selected as `draft-dflash2` when `-md` points to a DFlash2 GGUF). |
| `--spec-context-copy-min-match N` | `NANO_ARG_SPEC_CONTEXT_COPY_MIN_MATCH` | Minimum matching suffix length for `context-copy` lookup (default: `15`, min: `5`). |
| `--spec-context-copy-n-max N` | `NANO_ARG_SPEC_CONTEXT_COPY_N_MAX` | Maximum tokens drafted per `context-copy` round (default: `7`, range: `1..64`; `<= 7` reuses cached `2..8` target CUDA graphs). |
| `-md, --spec-draft-model FNAME` | `NANO_ARG_SPEC_DRAFT_MODEL` | Path to the DFlash2 draft GGUF (official: `dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`). |
| `--spec-draft-n-max N` | `NANO_ARG_SPEC_DRAFT_N_MAX` | Max draft tokens per round (default: `7`, matching `DFlash v9`'s 8-token block; clamped to `block_size - 1`). |
| `--spec-draft-n-min N` | `NANO_ARG_SPEC_DRAFT_N_MIN` | Minimum draft tokens per round (default: `0`). |
| `--spec-draft-n-ubatch N` | `NANO_ARG_SPEC_DRAFT_N_UBATCH` | Draft physical batch size (`0` = same as target `--ubatch-size`). |
| `--spec-draft-p-min, --draft-p-min P` | `NANO_ARG_SPEC_DRAFT_P_MIN` | Stop draft at first step with selector probability below `P` (greedy; default: `0.00`). |
| `--spec-draft-p-path P` | `NANO_ARG_SPEC_DRAFT_P_PATH` | Stop draft where cumulative product of token probabilities falls below `P` (default: `0.40`; `0` = off). |
| `--spec-draft-vocab-limit N` | `NANO_ARG_SPEC_DRAFT_VOCAB_LIMIT` | `FR-Spec` drafter LM-head vocabulary prefix limit keeping trailing special tokens `[248044..248319]` (default: `131072`; `0` = off, full `248,320` vocab). |
| `--spec-draft-freelong N` | `NANO_ARG_SPEC_DRAFT_FREELONG` | Opt-in `FreeLong` distant-context token budget placed inside `DFlash2`'s `SWA = 2048` window at prefill end using an `F16` host feature bank and rare non-recent alpha-bigram selection (default: `0` = off; typical `256`). |
| `--spec-draft-sampling MODE` | `NANO_ARG_SPEC_DRAFT_SAMPLING` | `greedy` (default) or `probabilistic` (samples draft and verifies by rejection sampling). |
| `--spec-draft-backend-sampling` / `--no-spec-draft-backend-sampling` | `NANO_ARG_SPEC_DRAFT_BACKEND_SAMPLING` | Offload draft sampling to backend (default: enabled). |
| `--spec-draft-type-k, -ctkd TYPE` | `NANO_ARG_SPEC_DRAFT_CACHE_TYPE_K` | Draft K cache type. |
| `--spec-draft-type-v, -ctvd TYPE` | `NANO_ARG_SPEC_DRAFT_CACHE_TYPE_V` | Draft V cache type. |
| `--spec-draft-ngl, -ngld N` | `NANO_ARG_N_GPU_LAYERS_DRAFT` | Draft layers on GPU (`auto`, `all`, or integer). |
| `--spec-draft-device, -devd LIST` | -- | Device override for draft model. |
| `--spec-draft-override-tensor, -otd` | -- | Tensor buffer type overrides for draft model. |
| `--spec-draft-cpu-moe, -cmoed` | `NANO_ARG_SPEC_DRAFT_CPU_MOE` | Keep draft MoE weights in CPU memory (if applicable). |
| `--spec-draft-n-cpu-moe, -ncmoed N` | `NANO_ARG_SPEC_DRAFT_N_CPU_MOE` | First `N` draft MoE layers on CPU. |
| `--spec-draft-threads, -td N` | -- | Draft CPU thread count (`-tbd` for batch). |
| `--spec-synth-len L` | `NANO_ARG_SPEC_SYNTH_LEN` | Benchmark-only synthetic mean acceptance length in `[1, K+1]`. Output is invalid. |
| `--spec-synth-rates P0,P1,...` | `NANO_ARG_SPEC_SYNTH_RATES` | Benchmark-only unconditional per-position acceptance rates (non-increasing in `[0, 1]`). Output is invalid. |

## Environment Variables (Testing and Diagnostics)

| Variable | Effect |
|---|---|
| `NANO_DFLASH_DEV` | Overrides device-feature transfer behavior in `common/speculative/speculative.cpp`. |
| `NANO_DFLASH_VOCAB_LIMIT` | Env override for `--spec-draft-vocab-limit` (`0` = full vocab; `src/models/dflash2.cpp`). |
| `NANO_SPEC_TAPE` | Path to record/replay fixed speculative draft tapes in `tools/server/server-spec.h` for deterministic A/B benchmarking. |
| `NANO_SPEC_TAPE_TEXT` | When set, replays text-mode fixed speculative draft tape (`tools/server/server-spec.h`). |

## Statistics Output

At end of request or shutdown, `common_speculative_print_stats` reports:

- `draft acceptance rate`: accepted draft tokens divided by generated draft tokens.
- `#calls`: counts of `begin`, `draft`, and `accept` invocations.
- `#gen drafts`, `#acc drafts`, `#gen tokens`, `#acc tokens`, and per-position acceptance counts.
- `dur(b,g,a)`: accumulated time spent in begin, draft generation, and acceptance processing.

## Benchmarks: Official `DFlash v9 Q4_K` vs Base `DFlash` and `no-draft`

Controlled A/B benchmark on RTX 4070 (`sm_89`, `11,924 MiB` usable VRAM), `i5-12600K`, `Qwen4-35B-A3B-UD-Q4_K_XL`, `-c 204800 -b 512 -ub 512 -np 1 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -fa on -cmoe -lm dio -lzm off --moe-cache-mib 7530 --moe-cache-cpu-share 0.7 -t 6 -tb 10 --cache-ram 0`, greedy (`temperature: 0`, `top_p: 1.0`, `top_k: 1`, `max_tokens: 512`), 2 rounds x 4 workloads (`prose`, `code`, `math`, `tool_call` = `4,096` predicted tokens/config, `cache_n = 0`, `0` OOMs, `0` graph reallocs):

| Config | `tok/s` | vs `no-draft` | vs base `Q4_K_M` / `Q8_0` | Acc (`acc/gen`) | `meanL` (verified) | `tok/step` | `ms/step` | Peak VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `no-draft` | `105.38` | `1.00x` | `-36.6%` / `-33.1%` | -- | -- | `1.00` | `9.49` | `11,283` |
| `base-q4km` (`p=0.4`) | `166.25` | `1.58x` (`+57.8%`) | `0.0%` / `+5.5%` | `68.0%` | `2.72` | `2.35` | `14.12` | `11,659` |
| `base-q8_0` (`p=0.4`) | `157.57` | `1.50x` (`+49.5%`) | `-5.2%` / `0.0%` | `66.4%` | `2.63` | `2.25` | `14.25` | `11,765` |
| **`v9-q4k` (`p=0.4`, official)** | **`177.63`** | **`1.69x` (`+68.6%`)** | **`+6.8%` / `+12.7%`** | `61.9%` | `2.88` | `2.62` | `14.74` | **`11,647`** |
| `v9-q8_0` (`p=0.4`, optional) | `182.10` | `1.73x` (`+72.8%`) | `+9.5%` / `+15.6%` | `64.9%` | `3.08` | `2.75` | `15.13` | `11,763` |

Per-workload throughput (`R1 + R2` aggregate, `tok/s`):
- `prose`: `no-draft` `106.41` | `base-q4km` `131.49` | `base-q8_0` `127.74` | **`v9-q4k` `139.12`** | `v9-q8_0` `143.65`
- `code`: `no-draft` `104.60` | `base-q4km` `169.47` | `base-q8_0` `164.46` | **`v9-q4k` `189.82`** (`+12.0%` vs `base-q4km`) | `v9-q8_0` `194.12`
- `math`: `no-draft` `106.44` | `base-q4km` `259.58` | `base-q8_0` `241.51` | **`v9-q4k` `256.85`** | `v9-q8_0` `263.74`
- `tool_call`: `no-draft` `104.14` | `base-q4km` `149.21` | `base-q8_0` `136.31` | **`v9-q4k` `162.10`** (`+8.6%` vs `base-q4km`) | `v9-q8_0` `164.96`

Adaptive truncation ablation (`--spec-draft-p-path 0`, 1 round, `2,048` tokens/config):
- `base-q4km-p0`: `142.64 tok/s`, `23.3%` acceptance, `meanL = 2.62`, `18.36 ms/step`, peak `11,513 MiB`
- `v9-q4k-p0`: `154.08 tok/s` (`+8.0%` raw prediction gain), `26.4%` acceptance, `meanL = 2.83`, `18.41 ms/step`, peak `11,501 MiB`
- Enabling `--spec-draft-p-path 0.4` adds `+15.3%` on `v9 Q4_K` and `+16.6%` on base `Q4_K_M`.

*Note on metrics:* with `--spec-draft-p-path 0.4`, low-confidence steps emit `0` draft tokens (1-token fallback, `~9.5 ms`), so `meanL` measures verified draft rounds only while `tok/step` and `ms/step` divide by total target forward steps (`graphs_reused`). On 12 GiB VRAM, **`DFlash v9 Q4_K`** is preferred over `v9 Q8_0` because `v9 Q8_0` adds only `+2.5%` throughput at the cost of `+116 MiB` peak VRAM (`11,763` vs `11,647 MiB`, shrinking usable headroom from `~277 MiB` to `~161 MiB`).

### Accepted Optimizations

#### `FR-Spec` — Drafter LM-Head Vocabulary Shortlist (`BIB-041`) — **APPLIED & DEFAULT (`--spec-draft-vocab-limit 131072`)**

- **Motivation (`nsys` finding):** Although `DFlash v9 Q4_K` uses a host-mapped rank-256 selector lattice for pairwise transition scoring, it **still** runs a dense `248,320 x 2,048` `Q6_K` target-shared LM head (`output.weight`, `~417.2 MiB`) once per speculative round (`mul_mat_q_few`, `gridX = 15,520`, `921.14 us/call`). Slicing the drafter's `build_logits` (`src/models/dflash2.cpp`) into the frequency-ordered prefix `[0..prefix)` plus the `276` trailing special tokens `[248044..248319]` (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`) and remapping IDs inside `dflash2_selector_kernel_ptx` (`ggml/src/ggml-cuda/speculative/dflash2-ops.cu`) preserves **exact target verification** (`0.0` KLD, lossless).
- **Correctness fix:** Added `t_logits->ne[0] == (int64_t) n_vocab` guard in `src/runtime/nano-context.cpp` so `common_context_can_seq_rm` does not copy past the shortened draft logits tensor.
- **Phase 1 sweep (`vocab_limit` in `{0, 65536, 98304, 131072}`, `NANO_SPEC_TAPE_TEXT=1`, `0` reallocs, `0` warnings):**
  - `65536` drops acceptance (`Suite B`: `81.03% -> 78.19%`, `-2.11%` `tok/s`; `Suite C pt-BR`: `61.71% -> 60.36%`).
  - `98304` preserves `Suite B` (`240.41 tok/s`, `+3.44%`, `acc 81.03%`) and `Suite C` (`184.56 tok/s`, `+2.23%`), while `131072` ties `Suite B` (`239.12 tok/s`, `+2.89%`, `acc 81.03%`) and beats `98304` on both `Suite A` (`190.60` vs `188.24 tok/s`) and `Suite C pt-BR` (`186.76` vs `184.56 tok/s`, `+3.45%`). Selected default: **`131072`**.
- **Phase 2 A-B-B-A (`0` vs `131072`, clean `swap = 0` runs, 2 rounds/pass, exact SHA-256 parity `20/20`, `0` reallocs, `0` warnings):**

| Suite | `vocab_limit = 0` (`tok/s`) | `vocab_limit = 131072` (`tok/s`) | Delta (`CI95`) | `ms/step` | `acc%` | SHA Parity | Peak VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Suite A (`prose`, `code`, `math`, `tool_call`) | `178.39` | **`183.73`** | **`+2.99%`** (`[+2.10%, +3.62%]`) | `14.681 -> 14.227` | `61.94 -> 61.85` | `8/8` | `11,647 -> 11,651` |
| Suite B (`refactor`, `bugfix`, `json`, `log`) | `231.43` | **`238.64`** | **`+3.12%`** (`[+2.27%, +4.07%]`) | `22.346 -> 21.671` | `82.48 -> 82.48` | `8/8` | `11,821 -> 11,823` |
| Suite C (`pt_prose`, `pt_code`) | `176.85` | **`181.94`** | **`+2.88%`** (`[+0.65%, +5.00%]`) | `15.544 -> 14.968` | `62.30 -> 61.37` | `4/4` | `11,645 -> 11,647` |

- **Per-workload deltas (all `10/10` positive):** `prose +3.02%`, `code +3.72%`, `math +1.30%`, `tool_call +3.46%`, `code_refactor +3.66%`, `code_bugfix +2.26%`, `json_inventory +1.90%`, `log_triage +4.53%`, `pt_prose +2.30%`, `pt_code +3.53%`.
- **Kernel proof (`nsys --cuda-graph-trace=node`, `131072`):** `mul_mat_q_few` `gridX` shrunk from `15,520` (`57x`, `921.14 us/call`, target) to `8,192` (`160x`, **`494.10 us/call`**, drafter — **`1.86x` faster, `-427.04 us/call`**). Persistent weight VRAM delta is `0 MiB` (peak compute/alignment delta `+2..4 MiB`).
- **Host contention note:** On the second benchmark pass, transient external host memory/CPU spikes hit `P1_A_0/65536` (`swap 1.2-1.8 GiB`), `P2_B_A2` (`swap 1.6 GiB`, `189.29 tok/s` while `B1/B2 = 239.05/238.97` vs clean `A1 = 232.39`), and `P2_C_B1` (`112.3 W`, `121.24 tok/s`); clean `swap = 0` runs across both passes match within `0.2%`.

#### `context-copy` — O(1) 5-Token Hash-Chain Context-Copy Lookup (`COMMON_SPECULATIVE_TYPE_CONTEXT_COPY`, `BIB-041`) — **APPLIED (opt-in via `--spec-type context-copy,draft-dflash2`)**

- **Design vs rejected `EXP-01`:** Unlike `EXP-01` (blind `>= 5`-token suffix automaton matching), `context-copy` (`common/speculative/speculative.cpp`) uses an incremental O(1) newest-first 5-token hash chain (`BUCKET_BITS = 19`, `max_visits = 48`, rollback on prompt truncation), requires `min_match = 15` (`--spec-context-copy-min-match`), and applies a second-best agreement rule (abstain when `second_len >= 8`, `best_len < 2 * second_len`, and the next token disagrees). Drafts are capped at `n_max = 7` (`--spec-context-copy-n-max`) to reuse cached `2..8` target CUDA graphs, clear `result_q` for exact lossless target verification, and skip `draft-dflash2::draft()` on hit while `process()` keeps drafter SWA state in sync.
- **Unit test (`test-context-copy`):** Exact parity against brute-force backward scan across `2,500` tokens (repeats, rollbacks, conversation switches), second-best agreement & `n_max` clamping, and `400,000`-token microbenchmark (`build = 5.56 ms`, `lookup = 0.08 us/round`, ALL PASS).
- **Interleaved A-B-B-A (`-c 204800 -b 2048 -ub 2048 --moe-cache-mib 6880 --moe-cache-cpu-share 0.7 --cache-ram 0`, `NANO_SPEC_TAPE_TEXT=1`, `20/20` exact SHA-256 parity, `0/0` graph reallocs, `0` swap, `0` warnings):**

| Suite | `draft-dflash2` (`tok/s`) | `context-copy,draft-dflash2` (`tok/s`) | Delta (`CI95`) | `tok/step` | `context-copy` triggers / acc | SHA Parity | Peak VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Suite B (`refactor`, `bugfix`, `json`, `log`) | `241.61` | **`245.98`** | **`+1.81%`** (`[+1.18%, +2.43%]`) | `5.044 -> 5.185` | `68/458` rounds, `433/472` (`91.7%`), mean len `7.37`, `dur_g = 0.584 ms` | `8/8` | `11,785 -> 11,785` |
| Suite A (`prose`, `code`, `math`, `tool_call`) | `193.49` | `192.66` | `-0.43%` (`[-1.05%, +0.33%]`) | `2.702 -> 2.705` | `1/810` rounds, `4/7` (`57.1%`), `dur_g = 0.501 ms` | `8/8` | `11,611 -> 11,611` |
| Suite C (`pt_prose`, `pt_code`) | `186.31` | `183.82` | `-1.34%` (`[-3.09%, -0.05%]`) | `2.695 -> 2.695` | `0/434` rounds, `dur_g = 0.367 ms` | `4/4` | `11,607 -> 11,607` |

- **Suite B per-workload deltas (`4/4` positive):** `code_refactor +2.29%` (`219.54 -> 224.56`), `code_bugfix +2.94%` (`268.03 -> 275.90`), `json_inventory +1.55%` (`233.74 -> 237.36`), `log_triage +0.52%` (`250.55 -> 251.85`).
- **Disposition:** Kept **opt-in** via `--spec-type context-copy,draft-dflash2` (default remains `draft-dflash2`). On verbatim code-edit prompts it delivers a clean `+1.81%` (`+0 MiB` VRAM, `91.7%` acceptance, `7.37` mean len); on non-copy prose/pt-BR workloads it triggers `0-1` times and adds only `~0.37-0.50 ms` of total host lookup time across the suite.

#### `FreeLong` — Opt-In Long-Context Distant-Span Placement Inside `SWA = 2048` (`BIB-012`) — **APPLIED (opt-in via `--spec-draft-freelong N`, default `0`)**

- **Motivation (`SWA = 2048` blind spot):** Removing `DFlash v9 Q4_K`'s `SWA = 2048` mask across an `18.7k` prompt caused attention softmax dilution and out-of-distribution RoPE collapse across **every** workload (`early_json 164.54 -> 78.27 tok/s`, `67.9% -> 15.3%`; `late_json_2 275.94 -> 94.96 tok/s`, `84.2% -> 25.5%`; `summary 166.43 -> 82.01 tok/s`, `59.4% -> 14.1%`), even though a short `205`-token sanity prompt was identical (`209/253 = 82.61%`, `mean len 5.64`). By contrast, placing only `K = 200` distant target `layer_inp` rows immediately before `1,600` recent rows inside the trained `SWA = 2048` window with compact contiguous RoPE positions lifted an oracle probe to `early_json 156.78 -> 193.65 tok/s` (`+23.5%`, `mean len 4.06 -> 6.05`) and `early_verbatim 166.67 -> 293.36 tok/s` (`+76.0%`, `mean len 3.23 -> 7.85`, `99.3%` acceptance) with `+0 MiB` extra VRAM.
- **Design:** Added `nano_get_embeddings_layer_inp_dev_rows()` (`include/nano.h`, `src/runtime/nano-context.{h,cpp}`) and opt-in `--spec-draft-freelong N` (`common/cli/arg.cpp`, `common/cli/common.h`, `common/speculative/speculative.cpp`). When `N > 0`, prefill chunks (`n_rows > 16`) store `F16` target `layer_inp` rows (`20 KiB/tok` host RAM; `0` overhead on decode steps and `0` bytes when disabled). Once per `> n_swa` prefill before drafting, pure-CPU retrieval scores `32`-token distant blocks by rare non-special alphabetic bigrams (`>= 4` ASCII letters) from the trailing user query (stopping at the last blank-line paragraph break) that do **not** already appear in the recent `SWA` window. On a strong match (`>= 2` rare hits with IDF `>= 9.0`, or a unique `df == 1` bigram with `>= 6` letters and IDF `>= 5.2`), it places up to `N` distant rows (contiguous span starting at the first matched block within `5` blocks before `best_blk`) immediately ahead of `1,600` recent rows inside `ctx_dft`; when a later turn skips FreeLong, it restores the clean `n_swa - 64` recent window.
- **Interleaved A-B-B-A (`18.7k` context + `short_code`, `NANO_SPEC_TAPE_TEXT=1`, `20/20` exact SHA-256 parity, `0/0` graph reallocs, `16/16` behavior tests, `0` warnings, `VmSwap = 0 kB`, peak VRAM `11,037 -> 11,037 MiB`, `VmRSS 23,493 -> 23,863 MiB` `+370 MiB`):**

| Workload | `freelong = 0` (`tok/s`, `acc%`) | `freelong = 256` (`tok/s`, `acc%`) | Delta (`tok/s`) | `prompt_ms` | Parity |
|---|---:|---:|---:|---:|---:|
| `early_json` (non-verbatim `<2k` schema) | `163.72` (`67.9%`) | **`196.37` (`79.7%`)** | **`+19.94%`** | `16,643.4 -> 17,262.3` (`+3.72%`) | `4/4` |
| `early_verbatim` (`<2k` schema) | `170.39` (`63.9%`) | **`275.84` (`95.8%`)** | **`+61.88%`** | `1,823.5 -> 1,844.7` (`+1.16%`) | `4/4` |
| `late_json` (control inside SWA) | `263.26` (`87.3%`) | `233.68` (`84.4%`) | `-11.24%` | `1,827.7 -> 1,867.0` (`+2.15%`) | `4/4` |
| `summary` (control generic prose) | `159.58` (`60.9%`) | `172.25` (`62.6%`) | `+7.94%` | `1,840.1 -> 1,845.2` (`+0.28%`) | `4/4` |
| `short_code` (`< 2k` prompt) | `192.63` (`66.3%`) | `205.73` (`68.5%`) | `+6.80%` | `225.0 -> 200.7` (`-10.79%`) | `4/4` |

- **Combo check (`context-copy,draft-dflash2 --spec-draft-freelong 256`):** `5/5` exact SHA-256 parity, `0/0` reallocs, `11,039 MiB` VRAM (`early_json 180.79`, `early_verbatim 235.74`, `late_json 216.87`, `summary 166.09`, `short_code 177.55 tok/s`).
- **Disposition:** Kept **opt-in** (`default: 0`) because enabling it adds `20 KiB/tok` host RAM (`~370 MiB` at `18.7k` tokens, `~3.8 GiB` at `200k`), `+2.4%..+3.7%` synchronous `layer_inp_dev` D2H prefill overhead, and minor `F16` rounding drift on clean-window restore (`late_json 87.3% -> 84.4%`). Ideal for long-context code/schema/RAG sessions referencing definitions beyond `2,048` tokens.

### Evaluated and Rejected Experiments

#### `EXP-01` — Zero-VRAM Host `SAM / SuffixDecoding` Auxiliary Drafter (`BIB-041`) — **REJECTED (NO-GO, reverted)**

- **Setup:** An O(1)-amortized host-RAM suffix automaton (`common/speculative/sam.h`, `0 MiB` VRAM, `14.06 MiB` host RAM at `200k` context, `0.286 us/call` on `i5-12600K`) was gated ahead of `DFlash v9 Q4_K` whenever the prompt/history suffix match length reached `>= tau`, capping proposals to `2..8` target verify tokens to reuse cached CUDA graphs. Evaluated on RTX 4070 (`-c 204800 --moe-cache-mib 7530 --moe-cache-cpu-share 0.7 --cache-ram 1024`) with tape-locked A-B-B-A (`NANO_SPEC_TAPE_TEXT=1`, `8,192` predicted tokens/side per suite, `8/8` exact SHA-256 parity, `0` graph reallocs, `0` warnings).
- **Suite B threshold sweep** (code-edit/structured copy): `tau = 4` `183.74 tok/s` (`73.7%` SAM acc), `tau = 5` `229.25 tok/s` (`78.5%` SAM acc, selected best), `tau = 6` `228.45 tok/s` (`79.7%` SAM acc).
- **Suite B A-B-B-A** (`code_refactor`, `code_bugfix`, `json_inventory`, `log_triage`; `tau = 0` vs `tau = 5`):
  - Aggregate: `226.57` -> `228.96 tok/s` (**`+1.06%`**, paired bootstrap `CI95: [-1.90%, +4.26%]`) — missed the `>= +3%` Go gate and is statistically indistinguishable from zero.
  - Step/acceptance metrics: overall draft acc `82.48%` -> `78.10%`, `tok/step` `5.172` -> `5.126`, `ms/step` `22.83` -> `22.39`, peak VRAM `11,821` vs `11,823 MiB`. SAM fired on `269/834` rounds (`78.5%` acc, `1,427/1,817` tokens, `18.16 us/sam_draft`).
  - Per-workload: `code_refactor` `203.86` -> `209.72` (`+2.87%`), `code_bugfix` `244.71` -> `260.25` (`+6.35%`), `json_inventory` `230.83` -> `228.04` (`-1.21%`), `log_triage` `230.93` -> `223.51` (`-3.21%`).
- **Suite A A-B-B-A** (`prose`, `code`, `math`, `tool_call`; `tau = 0` vs `tau = 5`):
  - Aggregate: `176.29` -> `175.33 tok/s` (**`-0.55%`**, paired bootstrap `CI95: [-1.84%, +0.16%]`) — failed the non-regression gate.
  - Per-workload: `prose` `137.85` -> `139.11` (`+0.91%`), `code` `187.16` -> `184.87` (`-1.22%`), `math` `254.22` -> `247.48` (`-2.65%`), `tool_call` `162.36` -> `161.92` (`-0.27%`).
  - SAM fired on `21/1,394` rounds with only **`35.3%`** acceptance (`48/136` tokens), lowering `tok/step` from `2.619` to `2.601` (overall acc `61.94%` -> `60.91%`, peak VRAM `11,649` vs `11,647 MiB`).
- **Root cause and disposition:** `DFlash v9 Q4_K` already runs in `~1-2 ms/round` and achieves `82.5%` acceptance (`5.17 tok/step`, up to `6.28` on JSON) on copy-heavy prompts. Skipping `DFlash v9` on a blind `>= 5`-token suffix match loses more `tok/step` on small mutations (indices, timestamps, math steps, renamed identifiers) than skipping the neural drafter saves. The `EXP-01` implementation was cleanly reverted.

#### `EXP-02` — `SVIP` Per-Step Shannon Entropy Stopping & `p_path` Recalibration (`BIB-040`) — **REJECTED (NO-GO, reverted)**

- **Setup:** Added `--spec-draft-max-entropy H` (nats) stopping `DFlash v9 Q4_K` drafting whenever conditional step entropy $H(q_i) > \tau_H$ over the `selector_top_k = 16` distribution (`common/speculative/speculative.cpp`). Evaluated via a 15-config Phase 1 sweep on Suite A (`prose`, `code`, `math`, `tool_call`, `2,048` predicted tokens/config, `NANO_SPEC_TAPE_TEXT=1`, `15/15` exact SHA-256 parity across all 4 workloads, peak VRAM `11,645-11,647 MiB`, `0` graph reallocs, `0` warnings, GPU clock `2820-2835 MHz`, `48-55 C`).
- **Baseline `(p_path = 0.40, H = 0.00)`:** **`184.70 tok/s`** (`prose 140.50`, `code 205.48`, `math 257.63`, `tool_call 171.42`, `acc 65.7%`, `meanL 3.10`, `tok/step 2.720`, `ms/step 14.726`).
- **`p_path` recalibration (`H = 0.00`):** `0.20` `183.71` (`-0.54%`, `tok/step 2.864`, `ms/step 15.592`), `0.25` `182.46` (`-1.21%`), `0.30` `181.35` (`-1.81%`), `0.35` `183.40` (`-0.70%`), `0.45` `181.34` (`-1.82%`), `0.50` `181.71` (`-1.62%`), `0.60` `174.48` (`-5.53%`, `tok/step 2.444`, `ms/step 14.007`). Confirms built-in default **`p_path = 0.40`** is empirically optimal on RTX 4070.
- **Pure `SVIP` (`p_path = 0.00`):** `H = 0.60` `159.43` (`-13.68%`), `H = 0.80` `168.16` (`-8.96%`), `H = 1.00` `174.43` (`-5.56%`), `H = 1.25` `177.81` (`-3.73%`, `acc 67.3%`, `tok/step 2.573`, `ms/step 14.470`).
- **Hybrid `(p_path, H)`:** `(0.25, 1.00)` `174.20` (`-5.68%`), `(0.30, 1.00)` `174.36` (`-5.60%`), `(0.35, 1.10)` `176.36` (`-4.52%`).
- **Root cause and disposition:** Phase 2 A-B-B-A was skipped (best non-baseline `-0.54% < +1.0%` gate). At matched acceptance and step latency (`H = 1.25`: `acc 67.3%`, `14.470 ms/step` vs `p_path = 0.45`: `acc 68.4%`, `14.535 ms/step`), `SVIP` yields fewer `tok/step` (`2.573` vs `2.636`, `-2.0%` slower) because per-step Shannon entropy ignores cumulative chain survival probability $\prod_{j=1}^{k} p_j$, which equals the exact marginal expected accepted tokens of appending step $k$. The `EXP-02` implementation was cleanly reverted.

#### `EXP-06` — Exact Bellman Expected-Accepted & Viterbi MAP Lattice Decoding (`BIB-052`) — **REJECTED (NO-GO, reverted)**

- **Setup:** Added standalone `common/speculative/dflash2-lattice.h` and `--spec-draft-lattice {greedy,bellman,viterbi}` over `DFlash2`'s already-materialized `16 x 16` bilinear transition lattice (`common/speculative/speculative.cpp`). Unit-tested in `tests/test-dflash-lattice.cpp` against brute-force enumeration across 50 random `4 x 5` trellises (`p_path` in `{0.0, 0.25}`), coherent-branch recovery, trap rejection, and edge cases; `i5-12600K` cost `greedy 0.048 us/call`, `bellman 5.118 us/call`, `viterbi 0.089 us/call` (`13/13` CTest pass). Evaluated on RTX 4070 (`NANO_SPEC_TAPE_TEXT=1`, 1 round = `2,048` predicted tokens/config, `5/5` exact SHA-256 parity on Suite A, `3/3` on Suite B, peak VRAM `11,647 MiB` Suite A / `11,819-11,823 MiB` Suite B, `0` graph reallocs, `0` warnings).
- **Suite A (`prose`, `code`, `math`, `tool_call`):**
  - `greedy (p_path = 0.40)`: **`184.42 tok/s`** (`acc 65.7%`, `meanL 3.10`, `tok/step 2.720`, `ms/step 14.748`).
  - `bellman (p_path = 0.40)`: `181.65 tok/s` (`-1.50%`, branched `6/816 = 0.7%`, `acc 64.6%`, `meanL 3.06`, `tok/step 2.681`).
  - `viterbi (p_path = 0.40)`: `178.37 tok/s` (`-3.28%`, branched `5/813 = 0.6%`, `acc 65.2%`, `meanL 3.09`, `tok/step 2.691`).
  - `bellman (p_path = 0.35)`: `180.89 tok/s` (`-1.91%`, branched `9/791 = 1.1%`, `acc 63.8%`, `meanL 3.13`, `tok/step 2.768`).
  - `viterbi (p_path = 0.35)`: `178.86 tok/s` (`-3.01%`, branched `8/800 = 1.0%`, `acc 61.8%`, `meanL 3.08`, `tok/step 2.734`).
- **Suite B (`code_refactor`, `code_bugfix`, `json_inventory`, `log_triage`):**
  - `greedy (p_path = 0.40)`: `221.60 tok/s` (`acc 81.0%`, `meanL 5.21`, `tok/step 4.983`, `ms/step 22.486`).
  - `bellman (p_path = 0.40)`: `224.05 tok/s` (`+1.11%`, branched `3/466 = 0.6%`, `acc 81.8%`, `meanL 5.24`, `tok/step 5.020`).
  - `viterbi (p_path = 0.40)`: `224.26 tok/s` (`+1.20%`, branched `3/462 = 0.6%`, `acc 80.9%`, `meanL 5.28`, `tok/step 5.069`).
- **Root cause and disposition:** Phase 2 A-B-B-A was skipped (Suite A regressed below the `-0.5%` gate). `DFlash v9 Q4_K`'s `16 x 16` bilinear transition lattice is sharply peaked, so exact Bellman and Viterbi DP agree with greedy `std::max_element` on **`98.9%-99.4%`** of rounds (`0.6%-0.7%` branching at `p_path = 0.40`, `1.0%-1.1%` at `p_path = 0.35`), leaving negligible headroom. The `EXP-06` implementation was cleanly reverted.

## Trade-offs and Known Pitfalls

- **Acceptance sensitivity:** Throughput varies sharply by workload predictability (`~141 tok/s` prose vs `~271 tok/s` code at 190k context). High request temperatures reduce draft acceptance and push MoE layers toward higher miss counts.
- **Draft vs target VRAM:** Raising `--spec-draft-n-ubatch` or using higher-precision draft KV eats into the tight `12 GiB` VRAM budget reserved for the target MoE cache.
- **Graph shape count:** Target decode keeps up to `16` captured CUDA graphs (`12` decode slots) to cover variable truncated lengths `2..8`. Disabling `--spec-draft-p-path` forces full 8-token verification on uncertain steps and increases MoE routing waste.
- **Synthetic acceptance flags:** `--spec-synth-len` and `--spec-synth-rates` accept tokens without verifying against target logits; never enable them outside benchmarking.
