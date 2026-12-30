# Bibliography and scientific model registry

This index lists the entries behind the CUDA backend optimization effort in this repository on an RTX 4070 (`AD104`, `sm_89`). A row says what an entry is about and what kind of evidence it holds. It does not say whether an idea works. The rules for entries are in [bibliography/README.md](bibliography/README.md).

Scope:
- `cuda`: kernels and runtime of the CUDA backend. A number in such an entry holds for the RTX 4070 only.
- `spec`, `model`, `quant`, `kv`, `method`: speculative decoding, model architecture, weight formats, KV cache, and measuring or analysis methods. They hold for more than one backend.
- `+` after the scope: the entry also has sections on chip, package or power physics. No code here uses them.
- `off`: the entry is mostly outside the scope of this project. It stays because ids are never reused.

Evidence, as stated by the entry itself (the full tag names and rules are in [bibliography/README.md](bibliography/README.md)):
- `ref`: published work or a vendor manual that was cited but not opened. `web`: the cited page was opened and its title and identifier match.
- `code`: read in the source. `derived`: calculated. `assumed`: a guess that fits the tested models.
- `measured`: a number taken on this machine.

Note: only for entries that were checked again. An empty note does not mean that the entry was confirmed.

Entry `BIB-033` collects numerical verification methods (certified pruning, exact sums, error budgets, measurement statistics). Entries `BIB-015` to `BIB-032` are a literature survey (2023-2026 plus older foundations) that was checked against the negative results of the CUDA work in [DEFECTS.md](DEFECTS.md).

## Summary

| ID | Topic | Scope | Evidence | Note |
|---|---|---|---|---|
| [BIB-001](bibliography/BIB-001.md) | Ada Lovelace (AD104) microarchitecture and roofline model | cuda | ref, measured, derived | |
| [BIB-002](bibliography/BIB-002.md) | FlashAttention: tiled online softmax and mask skipping | cuda | ref, code, measured | |
| [BIB-003](bibliography/BIB-003.md) | Gated DeltaNet: recurrence, chunked WY form, F16 state | model | ref, code, measured | |
| [BIB-004](bibliography/BIB-004.md) | MoE routing and the two-pass GPU/host expert cache | cuda | ref, code, measured | |
| [BIB-005](bibliography/BIB-005.md) | Hyper-connections (dsv4_hc) and per-layer embeddings of Qwen4 | model | ref, code, measured | |
| [BIB-006](bibliography/BIB-006.md) | Qwen sparse attention: indexer and grouped top-k selection | model | ref, code, measured | |
| [BIB-007](bibliography/BIB-007.md) | K-quant formats (Q2_K to Q6_K): superblocks and scales | quant | ref, code, measured | |
| [BIB-008](bibliography/BIB-008.md) | IQ formats (IQ1 to IQ4): codebooks, integer folding, lookup tables | quant | ref, code, measured | |
| [BIB-009](bibliography/BIB-009.md) | Q8_0/Q8_1 activation quantization, the q8_1 cache and producer fusion | cuda | ref, code, measured | |
| [BIB-010](bibliography/BIB-010.md) | INT8 dot products and tensor-core GEMM: MMVQ, MMQ-few, MMQ | cuda | ref, code, measured | |
| [BIB-011](bibliography/BIB-011.md) | KV cache quantization (F16, Q8_0, Q4_0) and capacity in 12 GiB | kv | ref, code, measured | |
| [BIB-012](bibliography/BIB-012.md) | Lossless speculative decoding: MTP, DFlash, n-gram suffix extension | spec | ref, code, measured | |
| [BIB-013](bibliography/BIB-013.md) | CUDA warp primitives, LOP3/PRMT/REDUX idioms, fast division | cuda | ref, code, measured | |
| [BIB-014](bibliography/BIB-014.md) | CUDA graphs, launch cost of the first kernels, benchmark protocol | cuda | ref, code, measured | |
| [BIB-015](bibliography/BIB-015.md) | KV page selection for long context (Quest, Twilight and others) | kv | web, code, derived | |
| [BIB-016](bibliography/BIB-016.md) | Faster indexers for sparse attention: fused top-k, pre-filter, index reuse | model | web, code, measured, derived | |
| [BIB-017](bibliography/BIB-017.md) | Low-bit rotated KV caches (TurboQuant, PolarQuant, KIVI, KVQuant) | kv | web, code, derived | |
| [BIB-018](bibliography/BIB-018.md) | Prefix reuse for hybrid attention and GDN models, KV sharing between agents | model | web, code, derived | |
| [BIB-019](bibliography/BIB-019.md) | GDN state under speculative verification: replay, rollback, low-precision state | spec | web, code, derived | |
| [BIB-020](bibliography/BIB-020.md) | Attention scheduling on Ada: Split-KV, Stream-K, FP8/INT8 prefill | cuda | web, code, measured | |
| [BIB-021](bibliography/BIB-021.md) | Rotation plus formats that are cheap to decode (Hadamard, Q2_0, small grids) | quant | web, code, derived | |
| [BIB-022](bibliography/BIB-022.md) | Codebook, lattice and trellis quantization and their theory | quant | web, code, derived, assumed | |
| [BIB-023](bibliography/BIB-023.md) | Low-bit GEMV/GEMM decode idioms and Ada instruction facts | cuda | web, code, measured | |
| [BIB-024](bibliography/BIB-024.md) | GPU numeric primitives: division, reproducible sums, top-k, sampling without sorting | cuda | web, code | |
| [BIB-025](bibliography/BIB-025.md) | Cost model of speculative decoding, adaptive draft length, trees | spec | web, code, measured | |
| [BIB-026](bibliography/BIB-026.md) | Draft sources and MoE verification cost: suffix automata, MTP, expert union | spec | web, code, measured | |
| [BIB-027](bibliography/BIB-027.md) | Expert offloading: Belady eviction, prefetch, admission, CPU misses | cuda | web, code, measured, derived | |
| [BIB-028](bibliography/BIB-028.md) | Lossy MoE reduction: fewer experts, cache-aware routing, mixed precision | quant | web, code | |
| [BIB-029](bibliography/BIB-029.md) | Fewer kernel launches on Ada: persistent kernels, fusion, graph features | cuda | web, code, measured | |
| [BIB-030](bibliography/BIB-030.md) | Performance models for decode kernels: roofline, Little's law, microbenchmarks | method | web, measured, derived, assumed | |
| [BIB-031](bibliography/BIB-031.md) | Benchmarking small effects on one GPU: pairing, bootstrap, steady state, clocks | method | web, code, measured | |
| [BIB-032](bibliography/BIB-032.md) | Small-batch GEMM/GEMV decomposition and tuning: Stream-K, crossover points | cuda | web, code, measured | |
| [BIB-033](bibliography/BIB-033.md) | Numerical verification: certified pruning, exact sums, error budgets | method | ref, code, derived | |
| [BIB-034](bibliography/BIB-034.md) | Expert streaming and prefetch: page cache, layout, learned eviction | cuda | web, code, measured | |

## Candidate techniques ranked for this machine

This list is a log of proposals and keeps their ids. The gains in it are estimates unless a measurement is named, and later results have overtaken parts of it.

The ranking orders `CANDIDATE` techniques by expected gain on the RTX 4070 for the project workloads (`Qwen3.8-27B`, `Qwen4-35B-A3B` with `-lzm off`, speculative MTP/DFlash, `UD-IQ4_XS` with PCIe-streamed experts), divided by effort and risk. Gains quoted are from the cited papers or `DERIVED` bounds, not local measurements. Lossless means the greedy SHA-256 output gate must stay exact. Each technique has a stable `CAND-NN` id. Cite it in commit messages, `DEF` entries and wave reports. When one is implemented and measured, mark it here as done with its commit and ABBA result, and move its entry's tag from `CANDIDATE` to `MEASURED_LOCAL`. If it loses, open a `DEF` entry for the negative result.

Measured on 2026-12-16 (`MEASURED_LOCAL`, data in `profiling/wave15_research/`):
- Offloaded `UD-IQ4_XS` at 256K (`--moe-cache-mib 5200`): an expert miss costs about 83 us on the critical path, which is the full PCIe time of one 1.625 MiB expert at ~21 GB/s. The slope comes from 9.74 ms/token at 5200 MiB vs 12.28 ms/token at 2900 MiB (Wave 14 runs, same 582-token prompt) against 30.27 vs 60.71 simulated misses per token. Misses take about 2.5 ms of 9.74 ms per token (26%). The overlap inside a layer hides almost none of it.
- On the same trace, Belady MIN needs 14.60 misses per token, 52% fewer than the current ClassLRU (`DEF-028`). Decayed LFU and plain LRU are worse than ClassLRU. 52% of layer steps have no miss, 30% one, 18% two or more, and misses are spread evenly over the 40 layers.
- Next-layer expert prediction on `UD-IQ4_XS` (1024 greedy decode tokens, `CAND-25`, `profiling/wave15_research/route_predict/`): the FFN hc mixer and router of layer $j$ are run on an earlier residual. Recall of the 8 routed experts: 73.6% at top-8 and 88.7% at top-16 from the post-attention residual of layer $j-1$ (point A); 77.9% and 91.4% from the post-FFN residual of layer $j-1$ (point B); 60.8% and 76.6% two layers ahead. The sanity run on the residual of layer $j$ itself gives 98.3%. Layers 0-2 and 6 predict poorly (0.36-0.52 at A). Misses are the hard cases: at 5200 MiB the top-8 of A covers only 50.2% of the cache misses (B: 62.3%) and starts 29.8 useless transfers per token.
- A per-layer timeline model calibrated to the measured 83 us per miss (base 9.51 ms/token vs 9.74 measured) gives +9.2% for top-8 prefetch at point A, +4.9% for top-4, and +2.9% for top-12. Wider prefetch loses because wasted copies delay demand misses and evict useful experts. Prefetched experts are inserted into the cache like a fill in this model.
- Exchange rate of VRAM for this config: +1000 MiB of expert cache (5200 -> 6200 MiB) removes 7.5 misses per token, about 0.63 ms/token (+6.9% t/s).
- Verify cost of `Qwen4-35B-A3B-UD-IQ1_M` at depth 512 (median of 7): batch k costs 1.14, 1.21, 1.29, 1.39, 1.48, 1.64, 2.00 and 2.12 times one token for k = 2, 3, 4, 5, 6, 8, 12, 16, so $\beta \approx 0.10$ per extra token, not 0.25.
- In-graph gaps between kernels average 0.05-0.13 us (Wave 13 traces, `profiling/wave13/nsys_deep_analysis.json`): gaps up to 50 us are 1.8% of GPU time on `Q4_tg64` and 0.6% on `Q38_tg32`. The per-kernel cost is inside short kernels (ramp and tail, `DEF-021`): such kernels take 15.0% of GPU time on `Q4_tg64` and 4.2% on `Q38_tg32`.

Tier 0: measure first. These are cheap, need no engine change, and decide the order of the tiers below.
1. `CAND-01` (done 2026-12-16: $\beta \approx 0.10$ on `UD-IQ1_M`, see above) Verify-cost slope $\beta$ per graph slot: `nano-bench -p 1,2,4,5,8,16 -n 64 -d 512 -r 5` (`BIB-025`). If $\beta \approx 0.25$, as measured on an RTX 3090, verify cost limits the speculative path more than acceptance does.
2. `CAND-02` (answered from Wave 13 traces: gaps are not the cost, short kernels are, see above) Per-node graph floor $t_b$, read from the gap histogram of a real decode nsys trace (busy-union accounting, `BIB-033` method 6) or from the `cudaGraphsPerfScaling` sample, times the node count per token (`BIB-029`). This gives the upper bound for all fusion work.
3. `CAND-03` Indexer + top-k share of Qwen4 decode at 32K-256K (`BIB-016`), and attention share of Qwen3.8-27B decode at depth (`BIB-015`).
4. `CAND-04` `Q2_0` vs `IQ2_S`/`IQ2_XXS` MMVQ on the Qwen4 expert shapes (`BIB-021`).
5. `CAND-05` Benchmark harness: GPU-busy guard, NVML clock and power logging, variance components and a bootstrap interval on the ratio (`BIB-031`), plus a sign test, order-statistic median intervals and a best-of-N threshold for sweeps (`BIB-033` method 7). A "3/3" win has one-sided sign-test $p = 0.125$.
6. `CAND-06` Pruning share of a certified exact top-k for the Qwen4 indexer at 64K-256K (`BIB-033` method 1a).
7. `CAND-25` (done 2026-12-16, see the measured block above) Top-8 recall of next-layer expert prediction for `Qwen4-35B-A3B` on real decode hidden states: router of layer $l+1$ on the residual of layer $l$, with and without the mean-residual correction, plus the share of true misses it covers at 5200 MiB. Dump with the graph eval callback, score offline against the routing trace. This decides `CAND-24`.
8. `CAND-26` Learned eviction trained on Belady labels (FlashMoE, `BIB-034`), tested offline on the routing trace with the policy simulator: train on the first half, replay the second. Reported prior on Qwen3-30B-A3B: +7% decode.

Tier 1: lossless, largest expected gain.
0. `CAND-24` Next-layer expert prefetch for offloaded `UD-IQ4_XS` (`BIB-027`). While layer $l$ runs, predict the experts of layer $l+1$ with its router applied to the current residual plus a calibrated mean correction (DALI), and start `cache_fill` for the predicted misses on the existing side streams. Upper bound from the measurements above: all 2.5 ms/token of transfer overlapped with about 7.2 ms of compute, so 9.74 -> about 7.2 ms/token (+35% t/s). With the measured predictor (`CAND-25`, done) the modeled gain is +5% to +9% (top-4 to top-8 at point A), because the predictor misses half of the cache misses. Variants tested in the same model on a second identical-routing run with predictor logits (`timeline3.py`): inserting prefetched experts at the lowest cache priority, protected from eviction until their layer runs, raises top-8 at point A from +9.0% to +9.8% (8.66 ms/token, 17.9 demand misses and 39.7 prefetches per token, 15.7 of them used); skipping layers 0-3 changes nothing; a threshold on the predicted router probability loses to a fixed top-8 at every level, because the router distribution is flat (top-1 probability about 2.4% of 256) and high-precision thresholds cover few misses (p >= 1%: +4.0%). PCIe note (2026-12-16): with the default Intel IOMMU DMA translation (group type DMA-FQ) the host-to-device copy ran at 13.1 GB/s on Gen4 x16; with `iommu=pt` it runs at 24.7 GB/s. Decode moved from about 101 to 102.9 t/s (miss cost 83 -> 73 us), prefill from 332 to about 540 t/s; greedy SHA unchanged (`profiling/wave15_research/pcie/README.md`). Predictor cost: point A recomputes the FFN hc mixer of layer $j$ (Q8_0 8192x260, Q6_K 256x8192, F32 router), about 6 MB of weights per layer or 240 MB per token, about 0.3-0.5 ms/token if L2 does not keep them, so the net gain is about +4% to +6%. The cheap variant (router of layer $j$ on the FFN input of layer $j-1$, no mixer, 2 MB per layer) has recall@8 of 58.0% and models at only +4.5% gross (top-6). Engine design target: top-8 at point A, lowest-priority protected insertion, and a check that the extra copy traffic (PCIe about 54% busy) does not hit the SM contention of `DEF-003`. It is lossless because only weight placement changes. A wrong prediction costs PCIe bandwidth and may evict a useful expert. First measure the top-8 recall of the predictor on real hidden states (`CAND-25`). Prior from `BIB-034`: this parameter-free predictor reaches about 90% recall@k on Qwen3-30B-A3B beyond the first two layers (2603.19289), and a lossless prefetch of this kind gave +8% on NVMe (SpecPrefetch); learned heads and temporal reuse did poorly (Flash-MoE, Edge0).
1. `CAND-07` Rollback-free GDN verification (TreeWY / ReplaySSM ring buffer, `BIB-019`) together with adaptive verify length over the 4 graph slots (`BIB-025`). This targets the speculative path, the fork's largest t/s multiplier. The literature reports 1.3x end to end for hybrid GDN-MoE models (HybridSpec), and it is the prerequisite for trees.
2. `CAND-08` Draft-aware Belady eviction plus residual-corrected next-layer prefetch for `UD-IQ4_XS` (`BIB-027`). The paper reports that 96% of the oracle gain is reachable with a 16-token lookahead. The miss cost model is $T_{\text{miss}} = 320 (1 - h) \cdot 85$ us per token, confirmed locally at about 83 us per miss and $h = 0.905$. The Belady bound is 52% fewer misses (about 1.3 ms/token, +15% t/s); causal policies do not reach it (`DEF-028`), and the draft lookahead conflicts with `DEF-014`, so `CAND-24` comes first.
3. `CAND-09` Cache-only self-drafting for offloaded MoE (CCAMoE, `BIB-026`). It needs no draft weights in VRAM, which removes the `DEF-014` trade-off by construction.
4. `CAND-10` Suffix-automaton drafting over context plus the global history (`BIB-026`). It is host-side, needs no VRAM, and replaces the fixed 8-gram tail. Measured 2026-12-16 on UD-IQ4_XS 256K (cache 5200 MiB, `iommu=pt`, nano-server chat, greedy, first request per server): the existing `--spec-type ngram-mod` with default parameters gives 131.7 t/s vs 93.1 t/s on a code edit (rename and re-emit 120 lines, 84% of drafts accepted) and 97.4 vs 97.0 t/s on new text; `ngram-simple` gives 139.1 / 89.0 and `ngram-cache` 110.2 / 70.3. The edit output SHA matches the no-draft run; the new-text output differs after a tie (batched verification). A suffix automaton must beat `ngram-mod` to be worth the code (`profiling/wave15_research/pcie/README.md`).

Tier 2: lossless, medium gain or higher effort.
1. `CAND-11` Regional persistent kernel for the Qwen4 MoE block (`BIB-029`). The small GEMVs there sit on the short-burst floor (`DEF-021`), and PDL does nothing on sm_89. Ada-class papers report +14-24% at batch 1. The effort is high, and `DEF-017` and `DEF-027` show which fusions lose.
2. `CAND-12` Fused in-kernel Stream-K fixup for the MMQ configs that still launch `mul_mat_q_stream_k_fixup` (`BIB-032`), mainly for prefill and verify widths.
3. `CAND-13` Top-k fused into the existing 4-head QSA indexer, plus seeded top-k made exact by certified block pruning (`BIB-016`, `BIB-033`). This only matters at depth.
4. `CAND-14` Fused Gumbel-max / deterministic top-p sampling in the LM-head epilogue (`BIB-024`). This only matters for `--temp > 0` workloads.
5. `CAND-15` Speculative conditional WHILE nodes and device-updatable kernel nodes to avoid re-capture (`BIB-029`, `DEF-009`). This conflicts with the `cudaGraphExecUpdate` path.

Tier 3: long context and multi-agent.
1. `CAND-16` Quest-style page selection for the 16 attention layers of Qwen3.8-27B at depth (`BIB-015`).
2. `CAND-17` GDN state checkpoints at chat-message boundaries with cost-aware eviction (`BIB-018`).
3. `CAND-18` Low-bit rotated KV (`TQ3`/`TQ4` on the existing FWHT, `BIB-017`). This lets the 12 GiB VRAM hold a longer context; it is near-lossless, not exact.

Tier 4: weight formats (requantization, quality checks with KLD).
1. `CAND-19` Hadamard-folded Qwen4 plus cheap-decode types on issue-bound tensors (`BIB-021`). First validate CUDA numerical equivalence of #34647.
2. `CAND-20` A learned 16-entry int8 table, or a GPTQ/LDLQ error-feedback pass in `nano-quantize` (`BIB-022`, `BIB-023`).

Tier 5: lossy, opt-in only.
1. `CAND-21` Static or dynamic expert count below 8 (`BIB-028`). The fast router kernel is specialized for `k = 8`.
2. `CAND-22` Cross-layer index reuse (IndexCache) and HISA coarse level (`BIB-016`).
3. `CAND-23` Judge or fuzzy acceptance in speculation (`BIB-025`).

Not worth it on this machine (evidence in the cited entries):
- L2 persistence windows and `evict_first` hints on weights (`DEF-025`).
- More bytes in flight via `LDG.128` / `cp.async` on short GEMVs (`DEF-021`).
- FP8 `mma` instead of INT8 for decode GEMV. The rates are equal (264 TOPS, `BIB-020`) and decode is memory-bound. FP8 is useful only for prefill attention (`BIB-020`).
- Green-context SM partitioning and nano-batching at batch <= 16 (`BIB-029`).
- Cluster, DSMEM, TMA and wgmma techniques (sm_90+ only).
- Trees at batch >= 8 (DominoTree, `BIB-025`).
