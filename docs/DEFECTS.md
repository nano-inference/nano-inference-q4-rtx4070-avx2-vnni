# Defect and constraint ledger

> For current architecture diagrams, execution flows, and 200k memory layouts, see [ARCHITECTURE_FLOWS.md](ARCHITECTURE_FLOWS.md). For scientific models, hardware ceilings, and source-verified subsystem context, see [BIBLIOGRAPHY.md](BIBLIOGRAPHY.md).

This ledger tracks the active fixed defects, hardware/OS constraints, and disproved optimization hypotheses relevant to `Nano Inference` (`Qwen4-35B-A3B-UD-Q4_K_XL` + official drafter `DFlash v9 Q4_K` on RTX 4070 `AD104` / `sm_89`, `i5-12600K` `AVX2/AVX-VNNI`, Linux).
It uses a one-file-per-entry layout (`docs/DEFECTS.md` index + one file per entry at `docs/defects/DEF-<NNN>.md`, with no non-entry files inside `docs/defects/`). Numeric IDs are stable and are not renumbered when obsolete entries are pruned.

Status values:

- `FIXED`: the change exists in the codebase and its verification check passed.
- `WONTFIX`: kept as is (physical hardware/architectural ceiling or disproved optimization hypothesis recorded so future sessions do not repeat it), with the evidence recorded.

The summary table is an index in numeric ID order (63 active entries: 46 `FIXED`, 17 `WONTFIX`). If a cell disagrees with the latest status line of its entry, the entry line is authoritative.

## Hardware constraints and disproved hypotheses

Hardware ceilings (`DEF-003`, `DEF-006`, `DEF-007`, `DEF-008`, `DEF-009`) and reverted optimization experiments (`DEF-017`, `DEF-020`, `DEF-021`, `DEF-023`, `DEF-025`, `DEF-026`, `DEF-030`, `DEF-044`, `DEF-054`, `DEF-067`, `DEF-068`, `DEF-070`) are tracked alongside active fixes so that negative results and silicon laws remain visible across sessions.

## Summary

| ID | Found | Area | Status |
|---|---|---|---|
| [DEF-001](defects/DEF-001.md) | 2026-12-16 | Linux MoE cache, pinned host DMA, hybrid model loading | FIXED |
| [DEF-002](defects/DEF-002.md) | 2026-12-16 | ggml-cuda, q8_1_cache, MoE cache async side streams | FIXED |
| [DEF-003](defects/DEF-003.md) | 2026-12-16 | ggml-cuda, MoE cache_fill SM contention | WONTFIX |
| [DEF-005](defects/DEF-005.md) | 2026-12-13 | ggml-cuda, local memory register spills | FIXED |
| [DEF-006](defects/DEF-006.md) | 2026-12-16 | RTX 4070 hardware, 12 GiB VRAM capacity ceilings | WONTFIX |
| [DEF-007](defects/DEF-007.md) | 2026-12-14 | RTX 4070 hardware, AD104 shared memory 1 KiB CTA reservation | WONTFIX |
| [DEF-008](defects/DEF-008.md) | 2026-12-13 | RTX 4070 hardware, bandwidth, SM count, PCIe, and PDL ceilings | WONTFIX |
| [DEF-009](defects/DEF-009.md) | 2026-12-16 | ggml-cuda, CUDA Graph capture, async streams and dynamic shapes | WONTFIX |
| [DEF-016](defects/DEF-016.md) | 2026-12-16 | ggml-cuda, dsv4-hc Q4_K lane mapping, nt>1 weight re-read, and GDN BF16 precision | FIXED |
| [DEF-017](defects/DEF-017.md) | 2026-12-16 | negative experiment, moe_weighted_reduction into dsv4_hc_post fusion | WONTFIX |
| [DEF-020](defects/DEF-020.md) | 2026-12-14 | negative experiment, dsv4_hc_post_rms_norm_mul L2 thrash above 128 tokens | WONTFIX |
| [DEF-021](defects/DEF-021.md) | 2026-12-14 | negative experiment, mmvq Q8_0 LDG.128 and cp.async | WONTFIX |
| [DEF-023](defects/DEF-023.md) | 2026-12-14 | negative experiment, routing narrow Q8_0 from mmq-few to MMVQ | WONTFIX |
| [DEF-025](defects/DEF-025.md) | 2026-12-13 | negative experiment, L2 persistence window and PTX L1/L2 evict_first hints | WONTFIX |
| [DEF-026](defects/DEF-026.md) | 2026-12-13 | negative experiment, consumer Q8_1, wide small_k, MoE rows_innermost, and atomicAdd router fusion | WONTFIX |
| [DEF-030](defects/DEF-030.md) | 2026-12-27 | negative experiments, copies of the MoE cache misses on the RTX 4070 (UD-Q4_K_XL, 190k tokens) | WONTFIX |
| [DEF-031](defects/DEF-031.md) | 2026-12-28 | drafts of a changing length lost the compute graphs, the draft now ends when the drafter is not sure | FIXED |
| [DEF-032](defects/DEF-032.md) | 2026-12-28 | the CPU workers of the MoE cache misses had equal parts and read shared experts twice | FIXED |
| [DEF-033](defects/DEF-033.md) | 2026-12-28 | the sparse attention converted all its pooled keys to F32 in each layer | FIXED |
| [DEF-034](defects/DEF-034.md) | 2026-12-28 | 540 MiB of the compute buffer are idle during generation, and the KV of the sparse attention is mostly unread | FIXED |
| [DEF-035](defects/DEF-035.md) | 2026-12-28 | 2125 MiB of K and V stayed in the VRAM, and a round reads 43 MiB of them | FIXED |
| [DEF-036](defects/DEF-036.md) | 2026-12-28 | the full test-backend-ops aborted at a convolution, and failed at random when two experts had almost the same logit | FIXED |
| [DEF-038](defects/DEF-038.md) | 2026-12-28 | each round sent the table of all the blocks of the sparse attention to the device, and asked the system for the number of CPUs 40 times | FIXED |
| [DEF-039](defects/DEF-039.md) | 2026-12-28 | large prompt ubatches left the MoE cache cold for subsequent generation | FIXED |
| [DEF-040](defects/DEF-040.md) | 2026-12-28 | host-mapped token_embd and raw indexer_k, compute-buffer borrowing with decode graphs, small DFlash2 reserve, and 16-graph cache cap | FIXED |
| [DEF-041](defects/DEF-041.md) | 2026-12-28 | ggml-cpu, x86-64 AVX2/AVX-VNNI inline assembly for MoE cache miss execution (Q4_K, Q5_K, Q6_K) | FIXED |
| [DEF-042](defects/DEF-042.md) | 2026-12-28 | ggml-cuda, fused PTX sm_89 kernels for ggml_internal_dflash2_conv and ggml_internal_dflash2_selector | FIXED |
| [DEF-043](defects/DEF-043.md) | 2026-12-28 | nano-model-loader, host-map DFlash2 selector_predecessor and selector_successor tables (+129 MiB MoE cache VRAM) | FIXED |
| [DEF-044](defects/DEF-044.md) | 2026-12-28 | negative experiment, PTX sm_89 streaming ld.global.cs/st.global.cs in cache_fill and kv_window_copy | WONTFIX |
| [DEF-045](defects/DEF-045.md) | 2026-12-28 | ggml-cuda, PTX sm_89 Tensor Core GQA-8 Q8_0 FlashAttention kernel for D=256 (flash_attn_ext_vec_gqa8_q8_0_ptx) | FIXED |
| [DEF-046](defects/DEF-046.md) | 2026-12-28 | ggml-cuda, PTX sm_89 Tensor Core lightning_indexer Q8_0 kernel for N_EMBD=128, N_HEAD=4, n_batch<=8 | FIXED |
| [DEF-047](defects/DEF-047.md) | 2026-12-28 | ggml-cuda, PTX sm_89 Tensor Core small-K Q8_0 matmul (K=256, 512; ncols=5..8) with inline Q8_1 quantization | FIXED |
| [DEF-048](defects/DEF-048.md) | 2026-12-28 | ggml-cuda, PTX sm_89 3-launch 11-bit radix top-k kernel (top_k_fast11_ptx) for large ncols (> 8192) | FIXED |
| [DEF-049](defects/DEF-049.md) | 2026-12-28 | ggml-cuda, PTX sm_89 multi-block vectorized argmax_f32 kernel (argmax_f32_split_stage1_ptx / stage2_ptx) | FIXED |
| [DEF-050](defects/DEF-050.md) | 2026-12-28 | nano-kv-cells / nano-kv-cache, flat bitset, sorted seq_pos vector, and x86-64 AVX2 inline assembly for KV cell extraction and attention mask fill | FIXED |
| [DEF-051](defects/DEF-051.md) | 2026-12-28 | ggml-cuda, PTX sm_89 cache_assign_ptx, host_call_store_ptx, and host_call_wait_ptx for MoE cache lookup and host-call synchronization | FIXED |
| [DEF-052](defects/DEF-052.md) | 2026-12-28 | nano-model-loader / nano-mmap / ggml-cuda, file-backed lazy PLE under -lm dio -lzm off with async io_uring overlap and PTX sm_89 IQ4_NL dequantization | FIXED |
| [DEF-053](defects/DEF-053.md) | 2026-12-28 | nano-moe-cache / ggml-cpu / ggml-cuda, CPU-side AVX2 weighted MoE reduction, overlapped GPU moe_weighted_reduction, PTX sm_89 host_add_ptx, and async_reorder fusion fix | FIXED |
| [DEF-054](defects/DEF-054.md) | 2026-12-29 | negative experiment, PTX sm_89 cache_book_ptx with SMEM head/tail and zero-collision parallel unlink | WONTFIX |
| [DEF-055](defects/DEF-055.md) | 2026-12-29 | ggml-cpu, x86-64 AVX2/AVX-VNNI inline assembly for quantize_row_q8_K and bulk hid_vec quantization | FIXED |
| [DEF-056](defects/DEF-056.md) | 2026-12-29 | ggml-cuda / nano-mmap, fix non-coherent ld.global.nc and pipelined multi-ubatch slot race in async PLE (DEF-052) and final 200+ tok/s verification | FIXED |
| [DEF-057](defects/DEF-057.md) | 2026-12-29 | repo-wide refactor, dead-code elimination (-383k LOC, 73->34 MiB), monolith decomposition, 0-warning audit, and 190k zero-regression verification | FIXED |
| [DEF-058](defects/DEF-058.md) | 2026-12-30 | deep dead-code elimination (-44k LOC, 33.9->30.5 MiB), layer DAG decoupling, single-implementation collapse, 0-warning audit, and 190k zero-regression verification | FIXED |
| [DEF-059](defects/DEF-059.md) | 2026-12-30 | sparse `Q8_0` KV bitset row deduplication in FlashAttention prefill (`15.5x` faster dequant `7.67 s -> 0.49 s`, `-11.33%` 22.9k TTFT, `0` extra VRAM, `4/4` + `8/8` exact SHA parity) | FIXED |
| [DEF-060](defects/DEF-060.md) | 2026-12-30 | ggml-cpu, eliminate `ggml_cpu_moe_fast::resize()` thread-pool thrash on `6 <-> 10` transitions + single-load `is_new` (`Layer-0 host_call_wait_ptx 97.58 -> 39.49 us`, `6.5x-9.2x` less wait under load, `+1.51%` idle Suite A, `+1.03%` Suite B, `8/8` parity) | FIXED |
| [DEF-061](defects/DEF-061.md) | 2026-12-30 | ggml-cuda / moe-cache-host, skip inactive token rows in `host_call_store_ptx` PCIe activation copy (`p50 7.07 -> 5.22 us` `-26.2%`, `avg 9.817 -> 8.662 us` `-11.77%`, Suite B `+0.639%` `CI95 [+0.21%, +1.17%]`, clean Suite A `+0.59%`, `0 MiB` VRAM, `16/16` parity) | FIXED |
| [DEF-062](defects/DEF-062.md) | 2026-12-30 | ggml-cuda / nano-kv-cache, parallel multi-CTA `SIEVE`, overlapped `int4` K+V copy, `self_v_idxs` sharing, and deduplicated `kv_window_drop` (`kv_window* 67.804 -> 54.044 ms` `-20.29%`, `-4,299` launches, `copy -21.59%`, `assign -13.41%`, `drop -50.0%` calls, clean Suite A `+0.96%`, `18/18` parity; 1-CTA fusion rejected at `+49.1%`) | FIXED |
| [DEF-063](defects/DEF-063.md) | 2026-12-30 | qwen4exp-gdn, in-place `spv` pending-value replay (`k_get_rows_float_vec` `spv 19.907 -> 0.150 ms`, `-12,780` launches, net `get_rows+gdn -11.347 ms` `-5.97%`, clean Suite A `+0.91%`, `4/4` workloads positive, `39/39` exact SHA-256 parity, `0` reallocs) | FIXED |
| [DEF-064](defects/DEF-064.md) | 2026-12-30 | nano-mmap / qwen4exp-ple, fix `IORING_REGISTER_FILES` enum guard, add `IORING_REGISTER_BUFFERS`/`READ_FIXED`, inline CQ fast-reap, lock-free `wait_async`, and PLE `idx`/`ctx` scratch reuse (`5,494/5,494` inline reaps, Gap 1 `p50 -44.7%`, clean Suite A `+0.68%`, Suite B `+3.57%` [settled neutral vs `A2`], `LONG22K +1.87%` `CI95 [+1.57%, +2.10%]`, `18/18` parity; `COOP_TASKRUN` rejected) | FIXED |
| [DEF-065](defects/DEF-065.md) | 2026-12-31 | ggml-cuda, compute-op geometric CUDA graph chunking (`32, 96, 288, 864, 2048` instead of raw-node `64, 256, 512`; target chunks `14-15 -> 5`, `ch0` gap `41.18 -> 1.70 us`, all-gap `131.62 -> 9.38 us`, `inst 267 -> 96`, Suite A `+0.59%`, Suite B `+1.85%`, `LONG22K +2.46%`, all `CI95 > 0`, VRAM `-20` to `-50 MiB`, `18/18` parity) | FIXED |
| [DEF-066](defects/DEF-066.md) | 2026-12-31 | ggml-cuda / nano-context / server-loop, `1 MiB` pinned async H2D staging ring (`64 KiB` cap), async `ev_layer_inp_written` event wait before `nano_synchronize(ctx_tgt)`, and same-stream `sched_active` sync skip (syncs `-18%` to `-20%`, `Gap 2` `-32%` to `-36%`, Suite A `+0.25%`, Suite B `+1.20%`, `LONG22K +1.07%`, all `CI95 > 0`, `+0 MiB` VRAM, `18/18` parity) | FIXED |
| [DEF-067](defects/DEF-067.md) | 2026-12-31 | negative experiment, `sched_active_synced` tracking + unconditional `sched_active_gpu` (eliminated `Gap 2` `-73%` to `-83%` and `sync_cpu` `-74%` to `-89%`, but widened `Gap 3` `+9` to `+23 us` and raised `host_call_wait_ptx` `+1.7` to `+6.8 ms` via P-core contention; pooled Suite A `+0.07%`, Suite B `-0.17%`, balanced `LONG22K +0.14%`, `36/36` parity; reverted) | WONTFIX |
| [DEF-068](defects/DEF-068.md) | 2026-12-31 | negative experiment, concave-cost `BudgetSpec`/`TableTune` verify-length selection vs `p_path = 0.40` (34-config live sweep + `T_round(1..8)` + 5,125-token calibration, simulator `r = 0.9957`, `MAE = 1.44%`; flat `0.40` already hits `99.4%-100.2%` of in-sample Bayes-optimal SSP ceiling; `~95%+` of Oracle gap is aleatoric top-16 softmax noise; kept `0.40`) | WONTFIX |
| [DEF-069](defects/DEF-069.md) | 2026-12-31 | ggml-cuda / nano-moe-cache, 1-warp 8-class hyperbolic decode eviction (`cn/(age+1)`) + `crf * mult` CPU-miss admission + classic `age/2^c` `learn()` + `cache_victim` `dm.x` reuse (live decode misses `-3.17%` to `-4.86%`, PCIe uploads `-3.05%` to `-4.63%`, exact-tape Suite A `+0.56%`, Suite B `+1.16%`, Suite C `+0.23%`, `REG:56 to 48`, `STACK:0`, `40/40` parity, `+0 MiB` VRAM, `22/22` SHA parity) | FIXED |
| [DEF-070](defects/DEF-070.md) | 2026-12-31 | negative experiment, promoting static `--moe-cache-cpu-share 0.85` post-`DEF-069` (`BIB-074`; short/22k exact A-B-B-A `4/4` positive `+0.57%` to `+1.07%` and `text` A `+1.83%` / C `+1.73%` / `LONG22K +0.40%`, `cache_fill -22.9%` to `-32.3%`, **but 190.7k context regressed `-1.627%` `CI95 [-3.128%, -0.357%]`** with `small_misses +15.36%` and `cpu_misses +30.29%`; kept `0.7` preset) | WONTFIX |
| [DEF-071](defects/DEF-071.md) | 2026-12-31 | ggml-cpu, sequential short-row `phase2` (`Q5_K`/`Q6_K`, `nb <= 2`) lookahead prefetch `pf_rows = 6` with `SelfPf = false` (`BIB-035`, `BIB-062`; cold-ring `phase2 -15.93%`, hybrid `p1+p2 -6.67%` bit-exact `0.00e+00`, `nsys host_call_wait_ptx -3.15%` to `-8.14%`, exact Suite A `+0.25%` / B `+1.43%` / C `+0.41%` / `LONG22K +0.68%`, pooled `LONG22K +0.37%`, `190.7k A1/B1_try2 +0.94%`, `0` warnings, `13/13` CTest, `44/44` ops, `+0 MiB` VRAM, `50/50` SHA parity) | FIXED |
| [DEF-072](defects/DEF-072.md) | 2026-12-31 | nano-context / ggml-cuda / nano-mmap, `sched_dirty` + clearing stale `sched_active`, single-poller `ggml_cuda_internal_async_serve` delegation (`n_waiters`), and single-issuer background `io_uring` PLE (`IORING_SETUP_SINGLE_ISSUER \| COOP_TASKRUN \| DEFER_TASKRUN`) (`BIB-054`, `BIB-029`; target CUPTI sync `1.37M` to `1.36k-1.99k`, `g1_m1 -64%` to `-69%`, `ple_max 8,031` to `54.7 us`, `text` A-B-B-A Suite A `+2.113%` / B `+4.072%` / C `+1.201%` / `LONG22K +1.605%`, all `CI95 > 0`, `22/22` SHA parity, `+0 MiB` VRAM, `0` swap, `0` reallocs, `0` warnings; `batch-copy.cu` staging rejected at `+24.4%` to `+25.2%` slower on cold mmap) | FIXED |
| [DEF-073](defects/DEF-073.md) | 2026-12-31 | tools/server, splice matching prompt-cache entry (`take_better`) before `slot.prompt_save` to prevent Marconi ping-pong self-eviction between alternating long sessions (skips save when outgoing slot is a prefix of `taken`, preserves retry via `restore`/`return_taken`; `test-prompt-cache` `9/9`, behavior CTest passed, `0` warnings) | FIXED |
| [DEF-074](defects/DEF-074.md) | 2026-12-31 | ggml-backend / ggml-cuda / nano-moe-cache / nano-context, inline `layer_inp_dev` scatter (`-80 MiB` at `ub=2048`, `-15 MiB` at `ub=512`), side-stream batched D2D + async `store_learned` (`Legacy DtoD 323.1 -> 1.86 ms`, `-99.4%`), and zero-bloat 3-stream hoisted H2D-compute pipelining (`69.39%` GPU compute hidden behind PCIe H2D, `D2D_NUM_SLOTS=16`; `22.9k` prefill `54.0 -> 16.65 s` `3.243x`, Suite B `-49.6%` to `-52.3%`, `36/36` SHA parity, `<= 11,785 MiB` VRAM, `0` reallocs, `0` swap, `0` warnings) | FIXED |
| [DEF-075](defects/DEF-075.md) | 2026-12-31 | ggml-cuda, decouple post-graph output D2H and `ev_layer_inp_written` from trailing `cache_fill`/`cache_book` joins via `cudaEventRecordExternal` and high-priority `out_stream` (`code_190k` `argmax_d2h_stall 28.56 -> 0.00 ms`, Suite A `3-pair +0.296%`, B `+0.678%`, C `+1.272%`, `190k +0.380%`, all `CI95 > 0`, `LONG22K -0.004%`, `72/72` SHA parity, `+0 MiB` VRAM, `0` reallocs, `0` swap, `0` warnings) | FIXED |
| [DEF-076](defects/DEF-076.md) | 2027-01-01 | nano-grammar, lazy flat UTF-8 vocab decode cache (`8.71 MiB` RAM, `0 MiB` VRAM, shared across clones) and empty `opaque_tokens` fast-path (`n_vocab = 248,320`: pre-patch `18.90 ms/call` decode-only to `3.08 ms/call` decode+reject, `6.14x`; cold first call `17.65 ms`; `ctest -L behavior 16/16`, `0` warnings) | FIXED |
| [DEF-077](defects/DEF-077.md) | 2027-01-01 | common/sampling, keep `backend_sampling` and `n_best` active with `rbudget` and short-circuit `REASONING_BUDGET_FORCING` via `common_reasoning_budget_get_forced_token()` without full-logit readback (`13/13` `test-reasoning-budget`, `16/16` behavior CTest, live `--reasoning-budget 64` greedy `225.90/228.45` default and `198.36/225.12` `--backend-sampling` with `0` warnings, `0` steady-state reallocs, `VmSwap = 0`, `0` warnings) | FIXED |
| [DEF-078](defects/DEF-078.md) | 2027-01-01 | ggml-cuda, 1-column gather fast-path `k_get_rows_float_col1` in `getrows.cu` (`ne00=1`, `248,320` blocks to `970`; `752.12 -> 6.89 ms`, `109.2x`, `12.1% -> 0.1%` GPU time; live `--backend-sampling` `top_p=0.95` `123.14 -> 146.07 tok/s` `+18.6%`, with `--reasoning-budget 64` `116.14 -> 143.49 tok/s` `+23.6%`, `GET_ROWS 97/97`, `0` warnings) | FIXED |
