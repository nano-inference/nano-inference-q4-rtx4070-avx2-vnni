# Bibliography and Scientific Context Registry

This index catalogs the 77 active bibliography entries serving as a **present-only rich context source** for `Nano Inference` (`Qwen4-35B-A3B-UD-Q4_K_XL` + official drafter `DFlash v9 Q4_K` at `-c 204800` on a single 12 GiB RTX 4070 `AD104` / `sm_89`, Intel Core `i5-12600K` `AVX2/AVX-VNNI`, 64 GiB DDR5-4800, PCIe 4.0 x8, Linux). Entry rules and provenance tags are in [bibliography/README.md](bibliography/README.md).

Scopes: `cuda` (CUDA/CPU backend and runtime), `model` (Qwen4/DFlash2 architecture), `quant` (active weight/activation formats), `kv` (KV cache and 3-tier memory), `spec` (DFlash2 speculative decoding), `method` (roofline, benchmarking, and numerical verification).

Evidence tags: `ref` (`STANDARD_REFERENCE`), `web` (`WEB_VERIFIED`), `code` (`VERIFIED_SOURCE_CODE`), `measured` (`MEASURED_LOCAL`), `derived` (`DERIVED`), `assumed` (`ASSUMED`), `candidate` (`CANDIDATE`).

## Summary

| ID | Topic | Scope | Evidence |
|---|---|---|---|
| [BIB-001](bibliography/BIB-001.md) | Ada Lovelace (AD104, sm_89) and i5-12600K roofline model | cuda | ref, code, measured, derived |
| [BIB-002](bibliography/BIB-002.md) | FlashAttention tiled online softmax, GQA-8 Q8_0 PTX, and KV window | cuda | ref, code, measured |
| [BIB-003](bibliography/BIB-003.md) | Gated DeltaNet linear attention, chunked WY recurrence, and F32 state | model | ref, code, measured |
| [BIB-004](bibliography/BIB-004.md) | Sparse MoE routing and hybrid GPU/CPU expert caching | cuda | ref, code, measured |
| [BIB-005](bibliography/BIB-005.md) | Qwen4 hyper-connections (dsv4_hc) and async io_uring PLE | model | ref, web, code, measured |
| [BIB-006](bibliography/BIB-006.md) | Qwen Sparse Attention lightning indexer and 11-bit radix top-k | model | ref, code, measured |
| [BIB-007](bibliography/BIB-007.md) | K-quant superblocks (Q4_K, Q5_K, Q6_K) on CUDA and AVX2/AVX-VNNI | quant | ref, code, measured |
| [BIB-008](bibliography/BIB-008.md) | IQ4_NL non-linear 4-bit lookup quantization for Per-Layer Embeddings | quant | ref, code, measured |
| [BIB-009](bibliography/BIB-009.md) | Dynamic Q8_0/Q8_1 and Q8_K quantization, q8_1_cache, and fusion | cuda | ref, code, measured |
| [BIB-010](bibliography/BIB-010.md) | INT8 DP4A and mma.sync GEMM (MMVQ, small-K PTX, MMQ-Few, MMQ) | cuda | ref, code, measured |
| [BIB-011](bibliography/BIB-011.md) | KV cache (F16, Q8_0, FWHT) and 12 GiB 3-tier memory capacity model | kv | ref, web, code, measured |
| [BIB-012](bibliography/BIB-012.md) | Lossless DFlash2 block-diffusion speculative decoding | spec | ref, web, code, measured, candidate |
| [BIB-013](bibliography/BIB-013.md) | Warp/PTX sm_89 primitives, AVX2/VNNI idioms, and fast division | cuda | ref, code, measured |
| [BIB-014](bibliography/BIB-014.md) | Static CUDA graphs, launch ramp, and verification protocol | cuda | ref, web, code, measured |
| [BIB-016](bibliography/BIB-016.md) | Sparse-attention indexer acceleration and cost ceiling | model | web, code, measured, derived |
| [BIB-018](bibliography/BIB-018.md) | Prefix reuse and GDN state checkpoints for hybrid models | model | web, code, derived, candidate |
| [BIB-019](bibliography/BIB-019.md) | GDN F32 state under DFlash2 verification and rollback-free models | spec | web, code, derived, candidate |
| [BIB-020](bibliography/BIB-020.md) | Attention scheduling on Ada: Stream-K, Split-K, and FP8/INT8 rates | cuda | ref, web, code, measured, candidate |
| [BIB-023](bibliography/BIB-023.md) | Ada sm_89 instruction facts and low-bit GEMV/GEMM decode idioms | cuda | ref, code, measured |
| [BIB-024](bibliography/BIB-024.md) | GPU numeric primitives: fastdiv, radix top-k, split argmax, sampling | cuda | web, code, measured, candidate |
| [BIB-025](bibliography/BIB-025.md) | Speculative decoding cost model and DFlash2 adaptive path truncation | spec | web, code, measured |
| [BIB-026](bibliography/BIB-026.md) | Draft sources and MoE expert-union verification cost | spec | web, code, measured, candidate |
| [BIB-027](bibliography/BIB-027.md) | MoE expert offloading, Belady bounds, and hybrid CPU miss execution | cuda | ref, web, code, measured |
| [BIB-029](bibliography/BIB-029.md) | Reducing kernel launches on Ada: fusion, graphs, and persistent design | cuda | ref, web, code, measured, candidate |
| [BIB-030](bibliography/BIB-030.md) | Decode kernel performance models: roofline, Little's law, occupancy | method | web, code, measured, derived |
| [BIB-031](bibliography/BIB-031.md) | Single-GPU benchmarking: pairing, bootstrap CI, tape replay, KLD | method | web, code, measured |
| [BIB-032](bibliography/BIB-032.md) | Small-batch quantized GEMM/GEMV decomposition and Stream-K tuning | cuda | web, code, candidate |
| [BIB-033](bibliography/BIB-033.md) | Numerical verification: certified pruning, exact sums, error budgets | method | ref, web, code, derived, candidate |
| [BIB-034](bibliography/BIB-034.md) | Storage streaming, O_DIRECT rings, async io_uring PLE, and DDR5 limits | cuda | web, code, measured |
| [BIB-035](bibliography/BIB-035.md) | Active CPU-GPU MoE co-execution and intra-layer scheduling | cuda | web, code, measured, derived |
| [BIB-036](bibliography/BIB-036.md) | Proactive MoE caching, routing prediction, and speculative offload hiding | cuda | web, code, measured, derived, candidate |
| [BIB-037](bibliography/BIB-037.md) | Alder Lake AVX2/AVX-VNNI microarchitecture and low-bit CPU GEMM | cuda | ref, web, code, measured, derived, candidate |
| [BIB-038](bibliography/BIB-038.md) | Block-diffusion parallel drafting and information-theoretic acceptance bounds | spec | ref, web, code, measured, derived |
| [BIB-039](bibliography/BIB-039.md) | MoE expert-union scattering and cost-aware speculative verification | spec | web, code, measured, derived, candidate |
| [BIB-040](bibliography/BIB-040.md) | Adaptive draft stopping, speculation trees vs chains, and grammar masking | spec | web, code, measured, derived, candidate |
| [BIB-041](bibliography/BIB-041.md) | Zero-VRAM auxiliary drafting via suffix structures and vocabulary shortlists | spec | web, code, measured, derived |
| [BIB-042](bibliography/BIB-042.md) | Persistent megakernels and SM-level task graphs without Hopper PDL | cuda | ref, web, code, derived, candidate |
| [BIB-043](bibliography/BIB-043.md) | Mixed-precision GPU GEMM pipelining and fused Stream-K epilogues | cuda | web, code, measured, derived, candidate |
| [BIB-044](bibliography/BIB-044.md) | Ada sm_89 FP8 Tensor Core accumulation precision and prefill attention | cuda | ref, web, code, derived, candidate |
| [BIB-045](bibliography/BIB-045.md) | Sorting-free GPU sampling and fused LM-head epilogues | cuda | ref, web, code, measured, derived |
| [BIB-046](bibliography/BIB-046.md) | Rollback-free Gated DeltaNet verification and Householder state stability | model | web, code, derived, candidate |
| [BIB-047](bibliography/BIB-047.md) | Sparse attention retrieval theory, Shadow KV, and certified exact top-k pruning | model | web, code, measured, derived, candidate |
| [BIB-048](bibliography/BIB-048.md) | Hybrid prefix caching, Hadamard KV rotation, and long-context RoPE | kv | web, code, derived, candidate |
| [BIB-049](bibliography/BIB-049.md) | Manifold-constrained hyper-connections and mixed-precision error bounds | method | ref, web, code, derived |
| [BIB-050](bibliography/BIB-050.md) | Storage-backed weight streaming and lossless GPU entropy compression | cuda | web, code, measured, derived, candidate |
| [BIB-051](bibliography/BIB-051.md) | Scan-resistant GPU KV window eviction and vectorized row copies | kv | web, code, measured, derived, candidate |
| [BIB-052](bibliography/BIB-052.md) | Exact Viterbi MAP lattice decoding for block-diffusion drafters | spec | ref, web, code, measured, derived |
| [BIB-053](bibliography/BIB-053.md) | CUDA device-side graph conditional nodes and dynamic control flow | cuda | web, code, derived, candidate |
| [BIB-054](bibliography/BIB-054.md) | Low-latency Linux io_uring setup and active-row PCIe handshake compaction | cuda | web, code, measured, derived, candidate |
| [BIB-055](bibliography/BIB-055.md) | Base-2 online softmax, lazy rescaling, and SFU-aware FlashAttention | cuda | web, code, measured, derived, candidate |
| [BIB-056](bibliography/BIB-056.md) | Small-K quantized GEMM scheduling, block alignment, and inline Q8_1 fusion | cuda | web, code, derived, candidate |
| [BIB-057](bibliography/BIB-057.md) | MoE routing skewness, auxiliary-loss-free balancing, and memory-constrained pipelining | model | web, code, derived, candidate |
| [BIB-058](bibliography/BIB-058.md) | Asynchronous decode scheduling, inter-graph host overlap, and chunked prefill | method | web, code, derived, candidate |
| [BIB-059](bibliography/BIB-059.md) | Parallel GPU radix top-k and fused sparse indexer selection | cuda | web, code, measured, derived, candidate |
| [BIB-060](bibliography/BIB-060.md) | Narrow-batch quantized Tensor Core GEMM and lookup-table dequantization | cuda | web, code, derived, candidate |
| [BIB-061](bibliography/BIB-061.md) | Sparse MoE dispatch, GPU cache assignment, and scatter-reduce combine | cuda | web, code, measured, derived, candidate |
| [BIB-062](bibliography/BIB-062.md) | Analytical CPU microkernel blocking and x86-64 AVX-VNNI MoE assembly | cuda | ref, code, measured, derived, candidate |
| [BIB-063](bibliography/BIB-063.md) | Memory-bound operator fusion for RMSNorm, hyper-connections, and RoPE | cuda | ref, web, code, derived, candidate |
| [BIB-064](bibliography/BIB-064.md) | SIMD bitset scanning, vectorized KV masking, and multi-block GPU reductions | cuda | ref, code, measured, derived, candidate |
| [BIB-065](bibliography/BIB-065.md) | Multi-word BF16x3 Tensor Core emulation and compact shared-memory recurrence | cuda | ref, web, code, derived, candidate |
| [BIB-066](bibliography/BIB-066.md) | Selective state-space depthwise convolutions and replay buffering | model | web, code, derived, candidate |
| [BIB-067](bibliography/BIB-067.md) | Multi-head n-gram feature hashing for Per-Layer Embeddings | model | ref, web, code, derived, candidate |
| [BIB-068](bibliography/BIB-068.md) | Structured guided generation, triggered grammars, and speculative masking | spec | web, code, derived, candidate |
| [BIB-069](bibliography/BIB-069.md) | Aho-Corasick multi-pattern control and zero-readback reasoning budgets | spec | ref, code, derived, candidate |
| [BIB-070](bibliography/BIB-070.md) | Hyper-connections, dual-expert SwiGLU fusion, and HC-aligned speculation | model | web, code, derived, candidate |
| [BIB-071](bibliography/BIB-071.md) | Work-centric Stream-K decomposition and partial-sum rounding semantics | cuda | web, code, derived, candidate |
| [BIB-072](bibliography/BIB-072.md) | Throughput-aware speculative verification for hybrid GDN-MoE models | spec | web, code, derived, candidate |
| [BIB-073](bibliography/BIB-073.md) | Adjacent causal injection through depth for block-parallel drafters | spec | web, code, derived, candidate |
| [BIB-074](bibliography/BIB-074.md) | Speculative activation utility for heterogeneous CPU-GPU MoE offloading | cuda | web, code, measured, derived, candidate |
| [BIB-075](bibliography/BIB-075.md) | Gated DeltaNet state-drift KV cache retention | kv | web, code, derived, candidate |
| [BIB-076](bibliography/BIB-076.md) | Dual-memory quantization asymmetry in hybrid linear-attention LLMs | kv | ref, web, code, derived |
| [BIB-077](bibliography/BIB-077.md) | Grammar-as-a-Drafter and agentic structured speculative decoding | spec | web, code, derived, candidate |
| [BIB-078](bibliography/BIB-078.md) | Native-exact CPU-GPU MoE parity and tensor-granularity scheduling | cuda | web, code, derived, candidate |
| [BIB-079](bibliography/BIB-079.md) | CUDA-Graph-aware speculative budgeting and draft-verify overlap | spec | web, code, derived, candidate |
| [BIB-080](bibliography/BIB-080.md) | MoE expert eviction Belady gaps and trace replay hygiene | cuda | web, code, derived, candidate |
| [BIB-081](bibliography/BIB-081.md) | Gather-free and self-planning ragged sparse GQA decoding | cuda | web, code, derived, candidate |
| [BIB-082](bibliography/BIB-082.md) | Self-adaptive shared-deque CPU-GPU MoE scheduling and tail racing | cuda | web, code, derived, candidate |

## Active Subsystem Context Map

| Subsystem | Bibliography | Defects / Constraints | Primary Source Paths |
|---|---|---|---|
| Silicon roofline and host interconnect | `BIB-001`, `BIB-023`, `BIB-030`, `BIB-037`, `BIB-044` | `DEF-003`, `DEF-006`, `DEF-007`, `DEF-008`, `DEF-021`, `DEF-044` | `ggml/src/ggml-cuda/runtime/`, `ggml/src/ggml-cpu/moe-fast/` |
| Sparse attention (QSA) and host KV window | `BIB-002`, `BIB-006`, `BIB-011`, `BIB-016`, `BIB-020`, `BIB-044`, `BIB-047`, `BIB-048`, `BIB-051`, `BIB-055`, `BIB-059`, `BIB-064`, `BIB-075`, `BIB-076`, `BIB-081` | `DEF-025`, `DEF-033`, `DEF-035`, `DEF-038`, `DEF-040`, `DEF-045`, `DEF-046`, `DEF-048`, `DEF-050`, `DEF-059`, `DEF-062` | `src/models/qwen4exp-qsa.cpp`, `src/memory/`, `ggml/src/ggml-cuda/attention/` |
| Gated DeltaNet (`F32` recurrent state) | `BIB-003`, `BIB-018`, `BIB-019`, `BIB-046`, `BIB-048`, `BIB-065`, `BIB-066`, `BIB-072`, `BIB-075`, `BIB-076` | `DEF-005`, `DEF-007`, `DEF-016` | `src/models/qwen4exp-gdn.cpp`, `src/memory/nano-memory-recurrent.cpp`, `ggml/src/ggml-cuda/recurrent/` |
| Hybrid GPU/CPU MoE cache and miss pool | `BIB-004`, `BIB-027`, `BIB-034`, `BIB-035`, `BIB-036`, `BIB-037`, `BIB-050`, `BIB-054`, `BIB-057`, `BIB-061`, `BIB-062`, `BIB-074`, `BIB-078`, `BIB-080`, `BIB-082` | `DEF-001`..`DEF-003`, `DEF-017`, `DEF-026`, `DEF-030`, `DEF-032`, `DEF-034`, `DEF-039`..`DEF-041`, `DEF-051`, `DEF-053`..`DEF-055`, `DEF-060`, `DEF-061` | `src/moe/`, `ggml/src/ggml-cuda/moe/`, `ggml/src/ggml-cpu/moe-fast/` |
| Hyper-connections (`dsv4_hc`) and `io_uring` PLE | `BIB-005`, `BIB-008`, `BIB-034`, `BIB-049`, `BIB-050`, `BIB-054`, `BIB-060`, `BIB-063`, `BIB-067`, `BIB-070` | `DEF-001`, `DEF-016`, `DEF-017`, `DEF-020`, `DEF-047`, `DEF-052`, `DEF-053`, `DEF-056`, `DEF-058` | `src/models/qwen4exp-{ple,graph}.cpp`, `src/model/nano-mmap.cpp`, `ggml/src/ggml-cuda/elementwise/dsv4-hc.cu`, `ggml/src/ggml-cuda/speculative/ple-sync.cu` |
| Active quantization and GEMM/GEMV kernels | `BIB-007`..`BIB-010`, `BIB-013`, `BIB-032`, `BIB-037`, `BIB-043`, `BIB-049`, `BIB-056`, `BIB-060`, `BIB-062`, `BIB-063`, `BIB-065`, `BIB-071` | `DEF-002`, `DEF-005`, `DEF-007`, `DEF-021`, `DEF-023`, `DEF-026`, `DEF-041`, `DEF-047`, `DEF-055`, `DEF-057`, `DEF-058` | `ggml/src/core/ggml-quants.c`, `ggml/src/ggml-cuda/matmul/`, `ggml/src/ggml-cpu/quants/` |
| `DFlash2` block-diffusion speculation (`DFlash v9 Q4_K`) | `BIB-012`, `BIB-019`, `BIB-025`, `BIB-026`, `BIB-038`, `BIB-039`, `BIB-040`, `BIB-041`, `BIB-052`, `BIB-068`, `BIB-069`, `BIB-070`, `BIB-072`, `BIB-073`, `BIB-077`, `BIB-079` | `DEF-009`, `DEF-031`, `DEF-040`, `DEF-042`, `DEF-043` | `common/speculative/`, `src/models/dflash2.cpp`, `ggml/src/ggml-cuda/speculative/dflash2-ops.cu`, `tools/server/server-spec.h` |
| CUDA graphs, primitives, and verification | `BIB-013`, `BIB-014`, `BIB-024`, `BIB-029`, `BIB-031`, `BIB-033`, `BIB-042`, `BIB-045`, `BIB-049`, `BIB-053`, `BIB-058`, `BIB-059`, `BIB-064` | `DEF-009`, `DEF-031`, `DEF-036`, `DEF-040`, `DEF-048`, `DEF-049`, `DEF-053`, `DEF-056`..`DEF-058` | `ggml/src/ggml-cuda/runtime/`, `ggml/src/ggml-cuda/elementwise/`, `src/runtime/`, `tools/perplexity/` |

## Active Research Directions

Open ideas that respect the engine invariants (untouched `UD-Q4_K_XL` weights, KV cache at least `Q8_0`, GDN state `F32`, 8 active routed experts, 12 GiB VRAM ceiling):

1. **Rollback-free GDN verification (`BIB-019`, `BIB-046`):** `rs_replay` is already snapshot-free (`1` committed `F32` state + pending `spk`/`spv`/`spgb` inputs) and `C = 16` chunked WY already exists in `gated-delta-net-mma.cu`; evaluate `DeltaLog`-style (`arXiv:2608.15533`) / `KVBuffer`-style (`arXiv:2605.19049`) deferred dense `S` merge (skipping per-round `60 MiB` write-back between merges) or `TreeWY` only if `nsys` shows GDN write-back or `n_r`-token replay is measurable or if branching draft trees are explored.
2. **Tiered hybrid prefix reuse (`BIB-018`, `BIB-048`):** Marconi FLOPs-per-byte admission and eviction is now **APPLIED** in `tools/server/server-slot-sched.cpp` (`marconi_work`, `marconi_utility`, `select_victim`, `pop_victim`, tested by `tests/test-prompt-cache.cpp`), and `FolioKV`'s state-complete indexer+KV prefix contract (`arXiv:2612.34721`) is already upheld by `nano_memory_hybrid`; remaining open candidates are `Hydragen` two-pass shared-prefix attention (only relevant above `-np 1`) and an optional KLD/PPL A/B check of adding `QuaRot` random diagonal $D$ or `GHA` (`arXiv:2612.01389`) calibrated signed-permutation preconditioning to `ggml_gen_hadamard`.
3. **Fused Stream-K fixup (`BIB-032`, `BIB-043`):** fold `mul_mat_q_stream_k_fixup` into the last CTA via MARLIN-style deterministic turn-based reduction in `mmq.cuh` for prefill shapes that still trigger a separate fixup launch.
4. **FP8 prefill attention (`BIB-020`, `BIB-044`):** evaluate SageAttention2++ FP8 `f16`-accumulate `mma.sync` with periodic `FP32` promotion in `fattn-mma-f16` for long-prompt prefill only (INT8 and FP8 share the 264 TOPS ceiling on `sm_89`).
5. **Sorting-free GPU sampling (`BIB-024`, `BIB-045`):** replace full `ggml_argsort` in `nano_sampler_top_p_backend_apply` (`src/runtime/nano-sampler.cpp`) with FlashInfer Dual-Pivot sorting-free `top_p`, and evaluate FlashSampling / Filtered Gumbel Sampling epilogue fusion plus minimal `<= 8`-logit PCIe return for high-temperature `DFlash2` workloads (target `backend_sampling` currently defaults to `false`).
6. **Regional persistent MoE block kernel (`BIB-029`, `BIB-042`):** explore MPK-inspired launch-count reduction across short-burst GPU-local MoE layers on `sm_89` without Hopper PDL (only if `nsys` shows inter-kernel gaps above `0.5 ms/round`); whole-decode draft+verify SM-narrowing megakernels (`Spec-MK`, `arXiv:2612.30452`) conflict with RTX 4070 `host_call` CPU MoE overlap, keeping exploration strictly regional and GPU-local.
7. **Certified exact top-k pruning (`BIB-033`, `BIB-047`):** investigate RaBitQ certified exact upper-bound block pruning or `DoSA` lossless seed-set rejection certificates (`arXiv:2610.13990`) for QSA (long prefill or beyond 200k context) or a two-stage exact LM head if sketch VRAM beats allocating that space to the MoE cache.
8. **Zero-VRAM auxiliary drafting and `FR-Spec` shortlist (`BIB-026`, `BIB-041`):** `SAM / SuffixDecoding` **REJECTED / REVERTED (`EXP-01`)** (`Suite B +1.06% [CI95: -1.90%, +4.26%]`, `Suite A -0.55%`, SAM acc `35.3%`). **`FR-Spec` APPLIED + DEFAULT (`--spec-draft-vocab-limit 131072`)**: slicing `DFlash v9 Q4_K`'s dense `248,320 x 2,048` LM head to `[0..131072)` + `276` trailing special tokens measured `Suite A +2.99% [CI95: +2.10%, +3.62%]`, `Suite B +3.12% [CI95: +2.27%, +4.07%]`, `Suite C pt-BR +2.88% [CI95: +0.65%, +5.00%]` (`20/20` exact SHA-256 parity, `mul_mat_q_few` `921.14 to 494.10 us/call`, `1.86x` faster); see [speculative.md](speculative.md) and [BIB-041](bibliography/BIB-041.md).
9. **Exact Viterbi MAP decoding on the DFlash2 lattice (`BIB-052`):** **REJECTED / REVERTED (`EXP-06`).** Exact Bellman expected-accepted and feasible-prefix Viterbi MAP DP over the `16 x 16` lattice diverged from greedy `std::max_element` on only `0.6%-0.7%` of rounds at `p_path = 0.40` (`Suite A -1.50%/-3.28%`, `Suite B +1.11%/+1.20%`); see [speculative.md](speculative.md) and [BIB-052](bibliography/BIB-052.md).
10. **Scan-resistant KV window eviction, `int4` copy, and deduplicated drops (`BIB-051`):** **APPLIED (`DEF-062`)** in `ggml/src/ggml-cuda/attention/kv-window.cu` (parallel multi-CTA `SIEVE`, overlapped `int4` K+V copy without `cs` hints, bit-shift indexing, `self_v_idxs` reuse when `!v_trans`, and exact per-evaluation `kv_window_drop` deduplication; corroborated by `RetroInferV2`'s parallel GPU `CLOCK` kernel, `arXiv:2612.25912`): `kv_window*` `67.804 to 54.044 ms` (`-20.29%`), launches `23,678 to 19,379` (`-4,299`, drops `-50.0%`), `copy -21.59%`, `assign -13.41%`, clean Suite A `+0.96%`, `18/18` exact SHA-256 parity. Single-CTA `mark+assign+rows<<<1, 512>>>` fusion was **REJECTED** (`+49.1%` LRU / `+41.5%` SIEVE control slowdown). Remaining optional follow-up: `S3-FIFO`/`W-TinyLFU` admission audit on 190k miss traces.
11. **Base-2 online softmax and lazy `VKQ` rescaling in FlashAttention (`BIB-055`):** base-2 `exp2f` + warp-uniform `__any_sync` lazy `VKQ` rescale in `flash_attn_ext_vec_gqa8_q8_0_ptx` is **REJECTED / REVERTED (`EXP-07`)** (`168` regs, `0` spills, `1,270/1,270` `FLASH_ATTN_EXT`, **but `+5.21%` slower** at 22.9k QSA `23.675 to 24.909 us`, flat Suite A `+0.033%`, `0/3` non-tape greedy SHA-256 parity; kernel is KV memory/latency bound, not SFU-bound). Remaining open item: evaluate widening `gqa8_q8_0_ptx` to `ne[1] = 2..8` for `DFlash2` verification.
12. **Low-latency `io_uring` setup flags and active-row host-call compaction (`BIB-054`):** active-token row skip in `host_call_store_ptx` is now **APPLIED (`DEF-061`)** (`p50 7.07 to 5.22 us`, `-26.2%`; clean Suite B `+0.639%`, `CI95: [+0.206%, +1.173%]`; clean Suite A `+0.59%`, `0 MiB` VRAM, `16/16` parity). Remaining open candidate: add `IORING_SETUP_COOP_TASKRUN` and `IORING_REGISTER_BUFFERS` / `IORING_OP_READ_FIXED` in `src/model/nano-mmap.cpp` (preserving `DEF-056`; `IORING_SETUP_SINGLE_ISSUER` / `DEFER_TASKRUN` require consolidating `submit_async` and `reap_thread` onto one owning task).
13. **CUDA 12.4+ device-side conditional graph nodes and inter-graph host overlap (`BIB-053`, `BIB-058`):** benchmark `cudaGraphCondTypeIf` around MoE miss handling and `cudaGraphCondTypeSwitch` across `2..8` verify widths on CUDA 13.4 / `sm_89`, and profile inter-graph host bubbles in `tools/server/server-loop.cpp` via `nsys` before decoupling host post-processing.
14. **Fused lightning-indexer + 11-bit radix histogram epilogue (`BIB-059`):** emit the 2048-bin MSB histogram directly from `lightning_indexer_kernel_gather_q8_0_ptx` (skipping `top_k_fast11_hist_ptx` and `15.0 MiB/round` of VRAM reads) and evaluate parity-aware 32-bit `Q8_0` loads on odd `ib` blocks (`Prof-K`, `arXiv:2608.12573`, applies only if `n_kv` grows past `2^16` out of the sub-ms launch regime).
15. **Fused MoE scatter-reduce down-projection epilogue (`BIB-061`):** evaluate deterministic `ScatterMoE`-style weighted accumulate from `MUL_MAT_ID` down-projection directly into the per-token output buffer to avoid `40.0 MiB/round` of intermediate write+read traffic (respecting `DEF-017`, `DEF-053`, and `BIB-049`).
16. **Pre-decoded UTF-8 vocab piece cache for triggered grammars (`BIB-068`):** eliminate per-candidate heap `std::vector<uint32_t>` allocations and UTF-8 re-decodes inside `nano_grammar_apply_impl` (`src/runtime/nano-grammar.cpp`) on grammar-rejection resamples, `grammar_first == true`, and stochastic speculative `--tools` verification (`common_sampler_sample_and_accept_n_rejection`) ahead of full `XGrammar` bitmask pre-partitioning.
17. **Transpose-free `ssm_conv` replay and PLE hash scratch reuse (`BIB-066`, `BIB-067`):** measure `ggml_cont(transpose)` across 30 GDN layers in `src/models/qwen4exp-gdn.cpp` via `nsys` and hoist per-round `idx`/`ctx` heap allocations out of `llm_graph_input_qwen4exp_ple::set_input` (`src/models/qwen4exp-ple.cpp`).
18. **State-aware `backend_sampling` / `FORCING` short-circuit with `--reasoning-budget` (`BIB-069`):** `logits_on_demand` already keeps greedy and `top-k <= 64` on-device in `nano-server`; bypass full-logit fallback for `n_best == 0` stochastic chains, `REASONING_BUDGET_FORCING` (`forced_tokens[force_pos]` injection), and explicit `backend_sampling`.
19. **HC-aligned future drafter conditioning (`BIB-070`):** track `HyperDFlash` (`arXiv:2606.26744`) pre-collapse HC conditioning + inherited `hc_head` reduction for future `DFlash v10+` checkpoints (`OUT OF INVARIANT` on current `DFlash v9 Q4_K`).
20. **`FP32`-clean Stream-K `BF16` partial accumulation (`BIB-071`):** if `nsys` confirms `mul_mat_q_stream_k_fixup` is worth fusing (`BIB-043`), retain the final CTA's partial sum in `FP32` registers before casting to `BF16` `dst`.
21. **Layer-0 router-observed marginal-token pruning (`BIB-072`):** verify correlation between Layer-0 `cache_assign_ptx` misses and total 40-layer misses using `"MCT1"` traces (`src/moe/moe-cache-copy.cpp`), then test a lossless `HybridSpec` gate dropping tail token $\gamma + 1$ before executing Layer-0 experts.
22. **Depth-wise adjacent causal injection and future `DFlash v10+` drafters (`BIB-012`, `BIB-073`):** track `DSpine` (`arXiv:2609.36173`), `DSpine2` (`arXiv:2612.42290`, evaluated on `Qwen4-35B-A3B`), `Carryover Drafting` (`arXiv:2609.14717`), `H-Spec` (`arXiv:2609.24197`), `XPress` (`arXiv:2608.02438`), `DSparse` (`arXiv:2612.45354`), and `Bifocal` (`arXiv:2612.47059`) alongside `HyperDFlash` (`BIB-070`) as evaluation criteria for future `DFlash v10+` checkpoints (`OUT OF INVARIANT` on current `DFlash v9 Q4_K`), plus training-free `LEND` (`arXiv:2612.45079`) only if profiling confirms acceptance drops past `SWA = 2048`.
23. **CPU-GPU MoE share sweep ahead of online `MoE-SpAc` balancing (`BIB-074`):** short-context and 22.9k sweep across `{0.50..1.00}` completed (`8/8` parity on Suites A/B, `0` reallocs): post `FR-Spec` and `DEF-060/061/062`, the optimum shifted upward from `0.70` to `0.80-0.90` (Suite A clean `181.44 to 182.47/182.81 tok/s`, `+0.57%/+0.76%`; Suite B A-B-B-A `0.90` vs `0.70` `232.38 to 238.94 tok/s`, `+2.823%`, `CI95: [+1.420%, +5.141%]`; `LONG22K` `ms/step 17.532 to 17.383/16.924`; `0.50-0.60` saturate DDR5/PCIe and `1.00` freezes cache adaptation). Official preset stays `0.70` pending clean 190k verification of `0.90` vs `0.70` before deciding on online `[0.70, 0.95]` control.
24. **Lossless GDN state-drift hints for GPU KV window (`BIB-075`):** under `DEF-062` (`SIEVE` + overlapped `int4` copies in `kv-window.cu`), test whether cheap in-register $\Delta S$ novelty scores further reduce 190k GPU-window PCIe reloads while leaving host `Q8_0` KV intact (skip if `SIEVE` or optional `S3-FIFO` already absorbs working-set thrashing).
25. **Dual-memory precision boundary (`BIB-076`):** retain `F32` GDN state (`~60 MiB`, `< 0.5%` VRAM) and `Q8_0` KV cache; do not pursue sub-`F32` recurrent states, sub-`Q8_0` KV, or `NVFP4 W4A4` repacking on `sm_89`.
26. **Grammar-as-a-Drafter and `XGrammar-2` `TagDispatch` (`BIB-077`):** measure forced out-degree-1 token fraction on `--tools` traces, then merge grammar-forced tokens with `DFlash2` draft rows (`common/speculative/speculative.cpp`) while keeping target trunk GDN/KV forward passes exact within `MAX_DECODE_GRAPHS = 12`.
27. **Native-exact CPU-GPU parity tracking (`BIB-078`):** `nano-inference` already shares one pinned host layout (`moe-cache-host.cpp`); revisit `TwinCore` `Q8_1`-aligned CPU arithmetic only if `-np > 1` multi-turn logs show prefix-cache thrashing from CPU-vs-GPU greedy flips.
28. **CUDA-Graph-aware lossless verify budgeting (`BIB-039`, `BIB-079`):** fit discrete `T_graph(2..8)` latencies, IPF-adjusted empirical `U(B)` (`arXiv:2610.38981`), and live position-calibrated acceptance rates (`BudgetSpec` / `TableTune`, `arXiv:2610.38968`, via `n_acc_tokens_per_pos`) to replace fixed `p_path = 0.4` inside `common_speculative_impl_dflash2::draft`, plus skip unused tail selector rows (`0 MiB` VRAM).
29. **Offline Belady MIN gap and nonuniform slot-budget audit on `"MCT1"` MoE traces (`BIB-057`, `BIB-080`):** build a disjoint-workload trace simulator over `NANO_MOE_CACHE_TRACE` (`src/moe/moe-cache-copy.cpp`, never used for latency per `moe-cache.cpp:181`) comparing `moe_cache_lru` (`crf_half_life in {32..512}`), `LRU`, `SIEVE`/`S3-FIFO`, Belady MIN, and nonuniform per-layer slot budgeting (`Ostinato`, `arXiv:2611.11533`) before modifying `cache-ops.cu`.
30. **Gather-free sparse GQA verification baseline (`BIB-081`):** `qsa_top_k_rows`, `sel_direct`, and `flash_attn_ext_vec_gqa8_q8_0_ptx` already match the CUDA-graph-safe gather-free pattern of `MOIRA`/`JSSA`/`MSA2`; keep dynamic mass pruning and learned projections out of invariant, and consider self-planning ragged dispatch only if QSA moves off fixed `K_b = 512`.
31. **Shared-PC CPU-GPU MoE contention guard (`BIB-082`):** measure `host_call_wait_ptx` skew under idle vs background-contended P-cores before considering `Apto`-style cross-device stealing (GPU-stealing missed experts loses to idle DDR5 over PCIe 4.0 x8, whereas CPU-stealing cached experts needs zero extra VRAM); independently evaluate collapsing the 4 sequential `ggml_cpu_moe_fast::run` barrier generations and `n_active < 16` single-threaded `quant_hid` in `ggml_cpu_moe_fast` (`BIB-035`).

## Ruled Out on This Hardware

- L2 persistence windows and `evict_first` / streaming `cs` hints on weights or cache fills (`DEF-025`, `DEF-044`).
- `LDG.128` / `cp.async` pipelines on short-burst `Q8_0` GEMVs (`DEF-021`).
- Routing narrow `Q8_0` matmuls (`ncols >= 5`) from `mmq-few` back to scalar `MMVQ` (`DEF-023`).
- Fusing `moe_weighted_reduction` into `dsv4_hc_post` (`DEF-017`) or `atomicAdd` router + top-k fusion (`DEF-026`).
- Optimizing asynchronous off-critical-path `cache_book` (`DEF-054`).
- `SAM / SuffixDecoding` host suffix automaton gated ahead of `DFlash v9 Q4_K` (`EXP-01`, `BIB-041`, reverted; see [speculative.md](speculative.md)).
- `SVIP` per-step Shannon entropy stopping and `p_path` recalibration (`EXP-02`, `BIB-040`, reverted; see [speculative.md](speculative.md)).
- Exact Bellman/Viterbi MAP DP over the `16 x 16` `DFlash2` lattice (`EXP-06`, `BIB-052`, reverted; see [speculative.md](speculative.md)).
- Base-2 `exp2f` + warp-uniform `__any_sync` lazy `VKQ` rescaling in `flash_attn_ext_vec_gqa8_q8_0_ptx` (`EXP-07`, `BIB-055`, reverted; KV memory/latency bound on `sm_89`).
- Hopper/Blackwell-only primitives (PDL, clusters, DSMEM, TMA, `wgmma`) on `sm_89` (`DEF-008`).
