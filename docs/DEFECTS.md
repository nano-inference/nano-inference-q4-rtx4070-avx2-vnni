# Defect ledger

> For **Nano Inference** visual architecture diagrams, execution flows, 200k memory maps, and measured throughput/latency progression charts built from this ledger, see [ARCHITECTURE_FLOWS.md](ARCHITECTURE_FLOWS.md).

This is the project's running record of defects, hardware/OS/toolchain constraints, and disproved optimization hypotheses discovered during the `Nano Inference` RTX 4070 (`AD104` / `sm_89`) optimization work.
It uses a one-file-per-entry ledger layout (`docs/DEFECTS.md` index + one file per entry at `docs/defects/DEF-<NNN>.md`, with no non-entry files inside `docs/defects/`).
Entries are never deleted. A status changes only with measured evidence.

Status values:

- `OPEN`: found, not fixed.
- `FIXED-UNVERIFIED`: a change exists, but its check has not run or has not passed yet.
- `FIXED`: the change exists and the named verification/ABBA/regression check passes.
- `WONTFIX`: kept as is (physical hardware/OS/toolchain ceiling, CLI design split, or disproved optimization hypothesis recorded so future sessions do not repeat it), with the evidence recorded.
- `NOT-A-DEFECT`: investigated; the behavior is expected or an upstream item is redundant/inapplicable, with the measurement recorded.

The summary table is an index in numeric ID order. If a cell disagrees with the latest status line of its entry, the entry line is authoritative.

## Hardware constraints and disproved hypotheses

Hardware ceilings (`DEF-003`, `DEF-006`, `DEF-007`, `DEF-008`, `DEF-009`), host toolchain/CLI rules (`DEF-011`, `DEF-012`, `DEF-013`, `DEF-015`), and reverted optimization experiments (`DEF-017` through `DEF-029`) are tracked in this ledger alongside software bugs (`DEF-001`, `DEF-002`, `DEF-004`, `DEF-005`, `DEF-010`, `DEF-016`) so that negative results and silicon laws survive session boundaries. Sources: `profiling/RTX4070_OPTIMIZATION_REPORT.md`, `profiling/HANDOVER_WAVE9.md`, and `profiling/wave14/` JSON/nsys archives.

## Summary

| ID | Found | Area | Status |
|---|---|---|---|
| [DEF-001](defects/DEF-001.md) | 2026-12-16 | Linux MoE cache, pinned host DMA, hybrid model loading | FIXED |
| [DEF-002](defects/DEF-002.md) | 2026-12-16 | ggml-cuda, q8_1_cache, MoE cache async side streams | FIXED |
| [DEF-003](defects/DEF-003.md) | 2026-12-16 | ggml-cuda, MoE cache_fill SM contention | WONTFIX |
| [DEF-004](defects/DEF-004.md) | 2026-12-13 | ggml-cuda, FP64 SASS penalty on sm_89 | FIXED |
| [DEF-005](defects/DEF-005.md) | 2026-12-13 | ggml-cuda, local memory register spills | FIXED |
| [DEF-006](defects/DEF-006.md) | 2026-12-16 | RTX 4070 hardware, 12 GiB VRAM capacity ceilings | WONTFIX |
| [DEF-007](defects/DEF-007.md) | 2026-12-14 | RTX 4070 hardware, AD104 shared memory 1 KiB CTA reservation | WONTFIX |
| [DEF-008](defects/DEF-008.md) | 2026-12-13 | RTX 4070 hardware, bandwidth, SM count, PCIe, and PDL ceilings | WONTFIX |
| [DEF-009](defects/DEF-009.md) | 2026-12-16 | ggml-cuda, CUDA Graph capture, async streams and dynamic shapes | WONTFIX |
| [DEF-010](defects/DEF-010.md) | 2026-12-14 | NVCC compiler, SMEM addrspace(3) pointer alignment and IQ byte casts | FIXED |
| [DEF-011](defects/DEF-011.md) | 2026-12-13 | CUDA toolchain, ncu profiling binary and clock-control traps | WONTFIX |
| [DEF-012](defects/DEF-012.md) | 2026-12-13 | benchmarking harness, external GPU contention and clock jitter | WONTFIX |
| [DEF-013](defects/DEF-013.md) | 2026-12-14 | Qwen 4 CLI, NTFS-3G FUSE seek jitter and PLE loading (-lzm off) | WONTFIX |
| [DEF-014](defects/DEF-014.md) | 2026-12-16 | speculative decoding, 12 GiB VRAM MoE cache trade-off on UD-IQ4_XS | NOT-A-DEFECT |
| [DEF-015](defects/DEF-015.md) | 2026-12-16 | CLI tooling, nano-completion vs nano-cli flag differences | WONTFIX |
| [DEF-016](defects/DEF-016.md) | 2026-12-16 | ggml-cuda, dsv4-hc Q4_K lane mapping, nt>1 weight re-read, and GDN BF16 precision | FIXED |
| [DEF-017](defects/DEF-017.md) | 2026-12-16 | negative experiment, moe_weighted_reduction into dsv4_hc_post fusion | WONTFIX |
| [DEF-018](defects/DEF-018.md) | 2026-12-14 | negative experiment, mmq split-padded 2x LDS.32 IQ LUT | WONTFIX |
| [DEF-019](defects/DEF-019.md) | 2026-12-14 | negative experiment, IQ2_S SMEM LUT removal in mmq vs addition in mmvq half-warp | WONTFIX |
| [DEF-020](defects/DEF-020.md) | 2026-12-14 | negative experiment, dsv4_hc_post_rms_norm_mul L2 thrash above 128 tokens | WONTFIX |
| [DEF-021](defects/DEF-021.md) | 2026-12-14 | negative experiment, mmvq Q8_0 LDG.128 and cp.async | WONTFIX |
| [DEF-022](defects/DEF-022.md) | 2026-12-14 | negative experiment, mmq-few __funnelshift_r and pipeline variants | WONTFIX |
| [DEF-023](defects/DEF-023.md) | 2026-12-14 | negative experiment, routing narrow Q8_0 from mmq-few to MMVQ | WONTFIX |
| [DEF-024](defects/DEF-024.md) | 2026-12-14 | upstream sync audit, PR #34122 TAG_CONVERT_SCRATCH and inapplicable PRs | NOT-A-DEFECT |
| [DEF-025](defects/DEF-025.md) | 2026-12-13 | negative experiment, L2 persistence window and PTX L1/L2 evict_first hints | WONTFIX |
| [DEF-026](defects/DEF-026.md) | 2026-12-13 | negative experiment, consumer Q8_1, wide small_k, MoE rows_innermost, and atomicAdd router fusion | WONTFIX |
| [DEF-027](defects/DEF-027.md) | 2026-12-16 | negative experiment, IQ4_XS 1-row/warp and 32-row/CTA inline Q8_1, Q8_0 sk_unroll=4, dsv4_hc Q6_K nw=8 | WONTFIX |
| [DEF-028](defects/DEF-028.md) | 2026-12-16 | negative simulation, causal LFU expert eviction vs ClassLRU on UD-IQ4_XS | WONTFIX |
| [DEF-029](defects/DEF-029.md) | 2026-12-16 | negative experiment, CPU execution of MoE cache misses and host KV (-nkvo) on UD-IQ4_XS | WONTFIX |
| [DEF-030](defects/DEF-030.md) | 2026-12-27 | negative experiments, copies of the MoE cache misses on the RTX 4070 (UD-Q4_K_XL, 190k tokens) | WONTFIX |
| [DEF-031](defects/DEF-031.md) | 2026-12-28 | drafts of a changing length lost the compute graphs, the draft now ends when the drafter is not sure | FIXED |
| [DEF-032](defects/DEF-032.md) | 2026-12-28 | the CPU workers of the MoE cache misses had equal parts and read shared experts twice | FIXED |
| [DEF-033](defects/DEF-033.md) | 2026-12-28 | the sparse attention converted all its pooled keys to F32 in each layer | FIXED |
| [DEF-034](defects/DEF-034.md) | 2026-12-28 | 540 MiB of the compute buffer are idle during generation, and the KV of the sparse attention is mostly unread | FIXED |
| [DEF-035](defects/DEF-035.md) | 2026-12-28 | 2125 MiB of K and V stayed in the VRAM, and a round reads 43 MiB of them | FIXED |
| [DEF-036](defects/DEF-036.md) | 2026-12-28 | the full test-backend-ops aborted at a convolution, and failed at random when two experts had almost the same logit | FIXED |
| [DEF-037](defects/DEF-037.md) | 2026-12-28 | the copies to the MoE cache slow down the CPU part, and a prefetch of the experts did not gain yet | OPEN |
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
| [DEF-058](defects/DEF-058.md) | 2026-12-30 | deep dead-code elimination (-44k LOC, 33.9->30.5 MiB), layer DAG decoupling, single-impl collapse, 0-warning audit, and 190k zero-regression verification | FIXED |
