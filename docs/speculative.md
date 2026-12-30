# Speculative Decoding (DFlash2)

Nano Inference implements speculative decoding exclusively with **DFlash2** (`draft-dflash2`, `common/speculative/speculative.cpp`, `src/models/dflash2.cpp`, `ggml/src/ggml-cuda/speculative/dflash2-ops.cu`).

The **official drafter** of Nano Inference is **`DFlash v9 Q4_K`** (`dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`, `general.name = Hf_Dflash2_V9`, `291.2 MiB` GGUF, tensor types `F32`/`Q4_K`/`Q8_0`, `block_size = 8`, `5` layers, `SWA = 2048`, `selector_rank = 256`, `selector_top_k = 16`). **`DFlash v9 Q8_0`** (`dflash-v9-Qwen4-35B-A3B-Q8_0-attn.gguf`, `411.2 MiB`) is an optional higher-VRAM variant (`+2.5%` decode throughput at `+116 MiB` peak VRAM). Base `DFlash` (`Hf_Dflash2`) remains loadable as a compatible DFlash2 GGUF, but is superseded by `v9`.

No other drafters (`draft-simple`, `eagle3`, `dspark`, `lilicorr`, `mtp`, or `ngram-*`) are compiled in. Passing an unknown `--spec-type` value fails initialization, and initializing `draft-dflash2` against a non-DFlash2 draft GGUF asserts/fails.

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
| `--spec-type TYPE` | `NANO_ARG_SPEC_TYPE` | `none` or `draft-dflash2` (auto-selected when `-md` points to a DFlash2 GGUF). |
| `-md, --spec-draft-model FNAME` | `NANO_ARG_SPEC_DRAFT_MODEL` | Path to the DFlash2 draft GGUF (official: `dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`). |
| `--spec-draft-n-max N` | `NANO_ARG_SPEC_DRAFT_N_MAX` | Max draft tokens per round (default: `7`, matching `DFlash v9`'s 8-token block; clamped to `block_size - 1`). |
| `--spec-draft-n-min N` | `NANO_ARG_SPEC_DRAFT_N_MIN` | Minimum draft tokens per round (default: `0`). |
| `--spec-draft-n-ubatch N` | `NANO_ARG_SPEC_DRAFT_N_UBATCH` | Draft physical batch size (`0` = same as target `--ubatch-size`). |
| `--spec-draft-p-min, --draft-p-min P` | `NANO_ARG_SPEC_DRAFT_P_MIN` | Stop draft at first step with selector probability below `P` (greedy; default: `0.00`). |
| `--spec-draft-p-path P` | `NANO_ARG_SPEC_DRAFT_P_PATH` | Stop draft where cumulative product of token probabilities falls below `P` (default: `0.40`; `0` = off). |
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

## Trade-offs and Known Pitfalls

- **Acceptance sensitivity:** Throughput varies sharply by workload predictability (`~141 tok/s` prose vs `~271 tok/s` code at 190k context). High request temperatures reduce draft acceptance and push MoE layers toward higher miss counts.
- **Draft vs target VRAM:** Raising `--spec-draft-n-ubatch` or using higher-precision draft KV eats into the tight `12 GiB` VRAM budget reserved for the target MoE cache.
- **Graph shape count:** Target decode keeps up to `16` captured CUDA graphs (`12` decode slots) to cover variable truncated lengths `2..8`. Disabling `--spec-draft-p-path` forces full 8-token verification on uncertain steps and increases MoE routing waste.
- **Synthetic acceptance flags:** `--spec-synth-len` and `--spec-synth-rates` accept tokens without verifying against target logits; never enable them outside benchmarking.
