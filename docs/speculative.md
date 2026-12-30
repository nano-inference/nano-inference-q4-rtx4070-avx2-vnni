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
