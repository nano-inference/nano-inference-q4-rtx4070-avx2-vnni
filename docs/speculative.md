# Speculative Decoding (DFlash2)

Nano Inference implements speculative decoding exclusively with **DFlash2** (`draft-dflash2`, `common/speculative/speculative.cpp`, `src/models/dflash2.cpp`, `ggml/src/ggml-cuda/speculative/dflash2-ops.cu`).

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
    -md /path/to/DFlash-v9-Q4_K.gguf \
    --spec-type draft-dflash2 \
    --spec-draft-n-max 7 \
    --spec-draft-p-path 0.4 \
    -fa on --jinja
```

## CLI Options

| Option | Env Var | Default / Notes |
|---|---|---|
| `--spec-type TYPE` | `NANO_ARG_SPEC_TYPE` | `none` or `draft-dflash2`. |
| `-md, --spec-draft-model FNAME` | `NANO_ARG_SPEC_DRAFT_MODEL` | Path to the DFlash2 draft GGUF. |
| `--spec-draft-n-max N` | `NANO_ARG_SPEC_DRAFT_N_MAX` | Max draft tokens per round (default: `3`; clamped to draft block size, `7` for `DFlash v9`). |
| `--spec-draft-n-min N` | `NANO_ARG_SPEC_DRAFT_N_MIN` | Minimum draft tokens per round (default: `0`). |
| `--spec-draft-n-ubatch N` | `NANO_ARG_SPEC_DRAFT_N_UBATCH` | Draft physical batch size (`0` = same as target `--ubatch-size`). |
| `--spec-draft-p-min, --draft-p-min P` | `NANO_ARG_SPEC_DRAFT_P_MIN` | Stop draft at first step with selector probability below `P` (greedy; default: `0.00`). |
| `--spec-draft-p-path P` | `NANO_ARG_SPEC_DRAFT_P_PATH` | Stop draft where cumulative product of token probabilities falls below `P` (`0` = off; recommended: `0.4`). |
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

## Trade-offs and Known Pitfalls

- **Acceptance sensitivity:** Throughput varies sharply by workload predictability (`~141 tok/s` prose vs `~271 tok/s` code at 190k context). High request temperatures reduce draft acceptance and push MoE layers toward higher miss counts.
- **Draft vs target VRAM:** Raising `--spec-draft-n-ubatch` or using higher-precision draft KV eats into the tight `12 GiB` VRAM budget reserved for the target MoE cache.
- **Graph shape count:** Target decode keeps up to `16` captured CUDA graphs (`12` decode slots) to cover variable truncated lengths `2..8`. Disabling `--spec-draft-p-path` forces full 8-token verification on uncertain steps and increases MoE routing waste.
- **Synthetic acceptance flags:** `--spec-synth-len` and `--spec-synth-rates` accept tokens without verifying against target logits; never enable them outside benchmarking.
