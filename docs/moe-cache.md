# MoE Weight Cache

When Mixture-of-Experts (MoE) layers keep their routed expert weights in host memory (`-cmoe`, `-ncmoe`, or `-ot`), the MoE cache keeps the most active experts in GPU VRAM for small batches (decode and speculative verification). Larger prompt batches (`n_tokens > 32`) stream the experts they need over PCIe and record routing statistics for subsequent decode rounds.

## CLI Options

| Argument | Env Var | Effect |
|---|---|---|
| `--moe-cache-mib N` | `NANO_ARG_MOE_CACHE_MIB` | Dedicated GPU cache size in MiB (default: `0`, disabled). |
| `--moe-cache-cpu-share F` | `NANO_ARG_MOE_CACHE_CPU_SHARE` | Fraction (`0.0` to `1.0`) of cache misses not copied into the GPU cache once full (default: `0.00`). On the in-graph path, the CPU computes all misses of a round. |

## Execution Regimes

### Small-Batch In-Graph Path (`n_tokens <= 8`)

With CUDA and pinned host experts (`-lm none`, `-lm mlock`, or `-lm dio`, without `--no-host`), batches up to `8` tokens execute cache lookup, miss partitioning, CPU dispatch, and post-wait merge directly inside the captured CUDA graph without host round trips per layer:

- `cache_assign_ptx` checks cache membership in VRAM. When all routed experts hit, execution takes a zero-fence fast path that skips PCIe writes and `fence.sc.sys`.
- When misses occur, `host_call_store_ptx` posts a ticket and inputs to the host CPU worker pool while the GPU computes cached experts, reduces them, and executes `ffn_shexp` in parallel.
- The CPU computes all missed experts using `AVX2/AVX-VNNI` assembly and reduces their weighted outputs on the host (`<= 64 KiB` `[n_tokens, 2048]` returned over PCIe instead of raw expert rows).
- CUDA side streams asynchronously upload `1 - F` of the misses into VRAM cache banks (`cache_fill`) and update LRU/CRF metadata (`cache_book`) behind the graph so no main-stream node blocks on H2D transfers.

Requirements for the in-graph path:
- Experts reside in pinned host memory (not pageable mmap and not `--no-host`).
- CPU thread configuration (`-t`, `-tb`) leaves at least 2 CPUs free. On the target `i5-12600K`, pin `-t 6` to the 6 P-cores; including E-cores introduces tail stalls under host load because the slowest worker holds the layer barrier.

### Large Prompt Ubatches (`n_tokens > 32`)

During prompt processing, the cache releases any borrowed compute-buffer banks back to the prefill scratch buffer, updates CRF/LRU statistics token by token, uploads needed experts for the batch into staging memory, and queues deferred device-to-device copies (`store_learned()`) into cache banks so decode starts warm after prompt processing or topic shifts.

### Decode-Time Compute-Buffer Borrowing

When enabled (default on CUDA), idle prefill compute-buffer memory (`~553 MiB` at `-c 204800`) is repurposed as additional MoE cache banks during small-batch decode and returned whenever a large prompt ubatch runs. Disable with `NANO_SHARE_COMPUTE_BUFFERS=0`.

## Direct I/O for Oversized Models

If unpinned mmap'd host experts exceed `1.2x` available host memory (smaller of free RAM and cgroup limit), the cache reads them through Linux `O_DIRECT` using `8` reader threads into a `64 MiB` pinned staging ring instead of relying on mmap page faults. Reads overlap PCIe uploads for both cache misses and prompt ubatches.

When the model fits comfortably inside page cache near the threshold, mmap can remain faster. Override detection with `NANO_MOE_CACHE_DIRECT_IO=0` or `1`.

## Tuning for This Hardware

- With pinned `CUDA_Host` experts on PCIe 4.0 x8 (`~12.7 GB/s`) and DDR5-4800 (`65-67 GB/s`), the 6 P-cores read host experts roughly `4.5x` faster than PCIe uploads them.
- Setting `--moe-cache-cpu-share 0.7` keeps decode responsive by computing misses on CPU while copying `30%` asynchronously behind the graph to adapt to topic shifts.
- Values near `0.0` stall PCIe and compete with CPU reads on DDR5 channels; values near `1.0` prevent the cache from adapting after domain switches.

## Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `NANO_MOE_CACHE_WARMUP` | on | `0`: skip filling the cache with whole layers, front to back, at context creation. |
| `NANO_MOE_CACHE_IN_GRAPH` | on (when eligible) | `0`: force host-side cache lookup on all ubatches instead of in-graph lookup. |
| `NANO_MOE_CACHE_DIRECT_IO` | auto (`> 1.2x` avail RAM) | `0`: force mmap reads; `1`: force `O_DIRECT` for unpinned mmap'd host experts. |
| `NANO_MOE_CACHE_TRACE` | unset | `<file>`: write per-lookup expert routing traces to a file; disables in-graph lookup. |
| `NANO_SHARE_COMPUTE_BUFFERS` | on | `0`: disable borrowing idle prefill compute-buffer memory as extra decode MoE cache banks. |

## Operational Pitfalls

- **Non-host / repacked buffers:** CPU extra buffer types (repacked weights) cannot be read back, so those layers are excluded from caching. Non-host custom CPU buffers require `-ub <= 32`, `-np <= 32`, a non-zero cache size, and no CPU miss split.
- **Oversubscribing CPU threads:** Running heavy background host tasks or assigning `-t` to include E-cores directly stalls the GPU's `host_call_wait_ptx` barrier on every MoE layer with misses.
- **Disabling pinning disables in-graph lookup:** `--no-host` or `-lm mmap` drops off the fast in-graph path and adds per-layer host synchronization overhead.
- **Trace overhead:** Setting `NANO_MOE_CACHE_TRACE` turns off in-graph lookup and should only be used for offline routing analysis.
