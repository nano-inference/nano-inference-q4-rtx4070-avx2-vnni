# Nano Inference: Technical Architecture, Execution Flows, and Failure Modes

Nano Inference is a specialized inference engine for `Qwen4-35B-A3B-UD-Q4_K_XL` + official drafter `DFlash v9 Q4_K` (`dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`, `Hf_Dflash2_V9`) speculative decoding at 200k context (`-c 204800`, `Q8_0` KV cache, `F32` GDN recurrent state, 8 active routed experts) on a single 12 GiB NVIDIA RTX 4070 (`AD104`, `sm_89`) paired with an Intel Core `i5-12600K` and 64 GiB DDR5-4800 over PCIe 4.0 x8 (Linux).

Every component is sized directly to that target envelope: 2 model architectures (`qwen4exp`, `dflash2`), 2 binaries (`nano-server`, `nano-perplexity`), 47 forward-only GGML ops (`8` unary, `1` GLU: `SWIGLU`), and dual-engine CUDA `sm_89` PTX + x86-64 `AVX2/AVX-VNNI` execution.

---

## 1. Target Hardware Envelope and Physical Ceilings

| Subsystem / Resource | Specification | Operational Ceiling / Rule |
|---|---|---|
| GPU (`RTX 4070`, `AD104`, `sm_89`) | 46 SMs, 36 MiB L2, 12,288 MiB GDDR6X (`11,924 MiB` usable) | `504.2 GB/s` theoretical / `~477 GB/s` practical VRAM peak; 46-SM wave multiples (`46, 92, 138, 184`); 1 KiB CTA SMEM reserve; no Hopper PDL |
| Host Interconnect | PCIe 4.0 x8 (pinned DMA) | `~12.7-13.0 GB/s` effective pinned H2D/D2H ceiling; `2` CTAs per `cache_fill` stream saturate PCIe |
| Host CPU (`i5-12600K`) | 6 P-cores + 4 E-cores (`AVX2`, `AVX-VNNI`, `F16C`) | Pin MoE miss workers to the 6 P-cores (`-t 6`, leaving >= 2 CPUs free); dynamic 64 KiB work-stealing |
| Host Memory | 64 GiB DDR5-4800 | `65-67 GB/s` DRAM read bandwidth shared between CPU MoE miss compute and PCIe DMA copies (`--moe-cache-cpu-share 0.7`) |
| Target Model (`Qwen4-35B-A3B-UD-Q4_K_XL`) | 40 layers (30 GDN `F32` + 10 QSA `Q8_0` sparse attn), 256 routed experts (top-8, `n_embd=2048`, `n_ff_exp=512`) + shared expert, `hc=4`, `248,320` vocab, `10.73 GiB` `IQ4_NL` PLE | `-lm dio -lzm off --moe-cache-mib 7530 --moe-cache-cpu-share 0.7`; `~8,083 MiB` effective MoE VRAM cache with compute-buffer borrowing |
| Official Drafter (`DFlash v9 Q4_K`) | `dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf` (`Hf_Dflash2_V9`, `291.2 MiB` GGUF, `F32`/`Q4_K`/`Q8_0`), 5 block-diffusion layers (20 local convs/round) + rank-256 top-k candidate selector lattice | Block size 8 (1 anchor + up to 7 draft tokens, default `n_max=7`, `p_path=0.4`), `15.9 MiB` reserve; `+6.8%` vs base `Q4_K_M` / `1.69x` vs `no-draft`, `116 MiB` lower peak VRAM than `v9 Q8_0` |
| Engine Surface | `tools/` + `common/` + `include/` + `src/` + `ggml/` | 47 forward-only GGML ops, single-direction acyclic include DAG, no virtual dispatch on model/chat/memory hot paths |

---

## 2. Layered Codebase Architecture

The codebase enforces a strict single-direction 4-layer dependency DAG (`tools -> common -> src -> include/ggml`) with zero cross-layer cycles and public boundary headers isolated in `include/nano.h` and `include/nano-ext.h`.

```mermaid
flowchart LR
    subgraph tier_tools ["Layer 1: Entrypoints (tools/)"]
        TS1["tools/server/: server.cpp, server-http.cpp, server-routes.cpp, server-schema.cpp"]
        TS2["tools/server/ Core Loop: server-context.cpp, server-context-impl.h, server-loop.cpp, server-slot.h, server-spec.h"]
        TP1["tools/perplexity/: main.cpp, perplexity.cpp (PPL & KLD Gate)"]
    end

    subgraph tier_common ["Layer 2: Control, Chat & Speculation (common/)"]
        CC1["common/cli/: arg.cpp, common.cpp, log.cpp"]
        CC2["common/chat/: chat.cpp, jinja/, parsers/qwen3-coder.cpp, peg-parser.cpp, utf8.cpp, json-schema.cpp"]
        CC3["common/sampling/: sampling.cpp, reasoning-budget.cpp"]
        CC4["common/speculative/: speculative.cpp (DFlash2 Driver & p_path=0.4 Early Stop)"]
    end

    subgraph tier_src ["Layer 3: Engine Orchestration (include/ + src/)"]
        SR0["include/: nano.h, nano-ext.h (public layer boundary)"]
        SR1["src/runtime/: nano.cpp, nano-context.cpp, nano-graph.cpp, nano-batch.cpp, nano-grammar.cpp"]
        SR2["src/model/: nano-model.cpp, nano-model-loader.cpp, nano-mmap.cpp (O_DIRECT + io_uring PLE), nano-hparams.cpp"]
        SR3["src/models/: qwen4exp-{model,ple,qsa,gdn,graph}.cpp, dflash2.cpp"]
        SR4["src/memory/: nano-kv-cache.cpp, nano-kv-cells.h (AVX2), nano-memory-hybrid.cpp, nano-memory-recurrent.cpp"]
        SR5["src/moe/: moe-cache.cpp, moe-cache-{borrow,copy,host}.cpp, moe-cache-lru.h"]
    end

    subgraph tier_ggml ["Layer 4: Tensor IR & Hardware Kernels (ggml/src/)"]
        GG1["ggml/src/core/: ggml.c (47 Forward Ops), ggml-alloc.c, ggml-backend.cpp, ggml-quants.c, gguf.cpp"]
        GG2["ggml/src/ggml-cuda/runtime/ & elementwise/: ggml-cuda.cu, common.cuh, graph.cuh, fusion.cu, internal-ops.cu, argmax.cu, argsort.cu, dsv4-hc.cu"]
        GG3["ggml/src/ggml-cuda/attention/ & matmul/: fattn-vec-quant.cuh, lightning-indexer.cu, kv-window.cu, mm-small-k.cu, mmvq.cu, mmq.cu"]
        GG4["ggml/src/ggml-cuda/moe/, recurrent/ & speculative/: cache-ops.cu, host-call.cu, gated_delta_net.cu, dflash2-ops.cu, ple-sync.cu"]
        GG5["ggml/src/ggml-cpu/: moe-fast/ (Q4K/Q5K/Q6K/Reduce ASM), quants/ (AVX2/VNNI q8_K), runtime/ (cpu-common.h), ops/, tiled/"]
    end

    TS1 --> CC1
    TS1 --> CC2
    TS2 --> CC3
    TS2 --> CC4
    TP1 --> CC1
    CC4 --> SR0
    CC1 --> SR0
    SR0 --> SR1
    SR1 --> SR2
    SR1 --> SR3
    SR1 --> SR4
    SR1 --> SR5
    SR2 --> GG1
    SR3 --> GG1
    SR4 --> GG1
    GG1 --> GG2
    GG1 --> GG3
    SR5 --> GG4
    SR5 --> GG5
    GG1 --> GG5
```

Design traits of note:
- **Flat concrete hierarchies:** Model graph construction (`nano_model` + `qwen4exp-*.cpp` / `dflash2.cpp`), hybrid KV/recurrent memory (`nano-memory-hybrid.cpp` with optional `filter_idx`), and chat dialect dispatch (`common_chat_is_qwen3_coder`, `common_chat_params_qwen3_coder`) avoid single-implementation virtual interfaces.
- **Minimal tensor IR:** `GGML_OP_COUNT = 47` (`8` unary ops, `1` GLU op: `SWIGLU`), forward-only, with no backward/autodiff graph builders and no unused quant formats.
- **Co-located reference code:** Hand-scheduled `sm_89` PTX and `AVX2/AVX-VNNI` assembly kernels keep their C++/CUDA equivalents commented in-place for auditability and debugging.

---

## 3. End-to-End 190k-Context Speculative Decode Round

Each speculative verification round evaluates `n_tokens = 2..8` tokens (1 confirmed anchor + 1..7 DFlash2 draft tokens) inside **one unbroken `CUDA0` captured graph** (`<= 16` cached shape-keyed CUDA graphs, `MAX_DECODE_GRAPHS = 12`). Three asynchronous engines overlap throughout the round:

1. **Linux `io_uring` reaper thread** reading `IQ4_NL` Per-Layer Embeddings (`PLE`) into a pinned `2 x 32 KiB` ping-pong buffer while Layer 0 runs (`src/model/nano-mmap.cpp` -> `ggml/src/ggml-cuda/speculative/ple-sync.cu`).
2. **Six-P-core CPU `AVX2/AVX-VNNI` pool** computing all MoE cache misses concurrently with GPU cached experts and `ffn_shexp` (`src/moe/moe-cache-host.cpp` -> `ggml/src/ggml-cpu/moe-fast/`).
3. **Non-blocking CUDA side streams** copying 30% of misses into VRAM cache banks and updating LRU/CRF metadata behind the main graph (`ggml/src/ggml-cuda/moe/cache-ops.cu`).

### 3.1 System Execution Topology

```mermaid
flowchart TD
    subgraph host_prep ["Host Control Thread (i5-12600K, ~0.3 ms inter-graph gap)"]
        H1["DFlash2 Draft Ready: n_tokens = 2..8 (p_path = 0.4)"]
        H2["Host KV Metadata & 190k Mask: Flat Bitset + AVX2 ASM (~18 us)"]
        H3["Direct Indexer Range: Zero Block Tables Sent"]
        H4["Submit Async io_uring PLE Read (IQ4_NL, 2x32 KiB Ping-Pong)"]
    end

    subgraph io_bg ["Async Storage / Page Cache (NVMe + MAP_SHARED RssFile)"]
        IO1["io_uring Reaper Thread (IORING_REGISTER_FILES, hidden behind L0)"]
    end

    subgraph gpu_graph ["RTX 4070 sm_89 Captured CUDA Graph (1 Unbroken CUDA0 Split)"]
        G0["Token Embed Lookup (CUDA0_Mapped) -> HC Wide Residual (hc = 4)"]
        G1["Layer 0 (GDN F32 + MoE) Executes While PLE io_uring Is In-Flight"]
        G2["Layer 1 Entry: ple_sync_dequant_iq4_nl_ptx (~7.3 us, ld.global.cv + FIFO gpu_done_seq)"]
        G3{"Layer Type (40 Layers Total)"}
        G4["30x GDN Recurrent Layers (F32 State, 77 MiB VRAM)"]
        G5["10x QSA Sparse Attn: lightning_indexer_ptx (~16.7 us) -> top_k_fast11_ptx (~12.0 us)"]
        G6["VRAM KV Window (362 MiB, 4-cell blocks) -> flash_attn_ext_vec_gqa8_q8_0_ptx (~29.1 us)"]
        G7["Dense Small-K Q8_0 (hc_up 256x8192, mul_mat_q8_0_smallk_ptx)"]
        G8["Hybrid MoE FFN (40x): GPU Cached Experts + GPU Weighted Reduce + ffn_shexp"]
        G9["Merge CPU Misses (host_call_wait_ptx -> host_add_ptx ~4.7 us) + Fused dsv4_hc_post"]
        G10["Head Mix -> LM Head (248,320 vocab) -> argmax_f32_split_ptx (~20.4 us)"]
    end

    subgraph cpu_pool ["6 P-Core CPU Worker Pool (DDR5-4800, 65-67 GB/s)"]
        C1["Dynamic 64 KiB Chunks + AVX2/VNNI ASM quantize_row_q8_K"]
        C2["AVX2/VNNI ASM Q4_K/Q5_K/Q6_K Multi-Token Dots + AVX2 Weighted Reduce"]
    end

    subgraph gpu_side ["GPU Side Streams (Behind Graph, Non-Blocking)"]
        S1["cache_fill (3 Streams x 2 CTAs, PCIe ~12.7 GB/s) + cache_book (1 CTA)"]
    end

    H1 --> H2 --> H3 --> H4
    H4 -->|"non-blocking submit"| IO1
    H4 -->|"launch cached graph"| G0
    G0 --> G1 --> G2 --> G3
    IO1 -->|"PCIe pinned slot (ready_seq published)"| G2
    G3 -->|"3 of every 4 layers"| G4
    G3 -->|"1 of every 4 layers"| G5 --> G6
    G4 --> G7
    G6 --> G7
    G7 --> G8
    G8 -->|"host_call_store_ptx (<= 64 KiB input)"| C1
    C1 --> C2
    C2 -->|"<= 64 KiB reduced (n_tok x 2048) over PCIe"| G9
    G8 --> G9
    G8 -.->|"30% misses async fill"| S1
    G9 -->|"next layer (il + 1)"| G3
    G9 -->|"after Layer 39"| G10
    G10 -->|"accepted tokens + layer_inp features"| H1
```

### 3.2 Per-Round Asynchronous Overlap Timeline

```mermaid
sequenceDiagram
    participant Host as Host Thread
    participant IOU as io_uring Reaper
    participant GPU as GPU Main Stream (sm_89)
    participant CPU as CPU 6 P-Core Pool
    participant Side as GPU Side Streams

    Host->>Host: AVX2 KV extract & 190k F16 mask (~18 us)
    Host->>IOU: submit_async PLE IQ4_NL rows (2-slot ping-pong, FIFO check)
    Host->>GPU: Launch captured CUDA Graph (n_tokens = 2..8)

    par Layer 0 Compute Overlaps PLE Read
        GPU->>GPU: Layer 0 GDN + MoE (~0.45 ms)
    and Async PLE Gather
        IOU->>IOU: io_uring_enter fixed-file read -> pinned CUDA0_Mapped slot
        IOU-->>GPU: Publish hdr[1] = seq (release)
    end

    GPU->>GPU: Layer 1 ple_sync_dequant_iq4_nl_ptx (~7.3 us, ld.global.cv, hdr[2]=seq)

    loop Layers il = 0..39 (30 GDN + 10 QSA Sparse Attention)
        alt QSA Layer (10 layers)
            GPU->>GPU: lightning_indexer_ptx (~16.7 us) -> top_k_fast11_ptx (~12.0 us)
            GPU->>GPU: kv_window mark/pick/copy/xlate (362 MiB VRAM window, ~3.6 MiB/r PCIe)
            GPU->>GPU: flash_attn_ext_vec_gqa8_q8_0_ptx (~29.1 us at ntok=8)
        else GDN Layer (30 layers)
            GPU->>GPU: Gated DeltaNet F32 recurrent step (77 MiB VRAM state)
        end

        GPU->>GPU: cache_assign_ptx (~2.8 us all-hit / ~6.9-13.5 us miss)
        alt Misses > 0 (CPU computes misses, Side copies 30%)
            GPU->>CPU: host_call_store_ptx (ticket + inputs + router weights)
            par GPU Cached Work Overlaps CPU Miss Compute & Async Fill
                GPU->>GPU: Cached VRAM experts + moe_weighted_reduction + ffn_shexp
            and CPU P-Core Miss Execution
                CPU->>CPU: AVX2/VNNI quantize_row_q8_K + Q4_K/Q5_K/Q6_K ASM + AVX2 reduce
                CPU-->>GPU: Write <= 64 KiB reduced [n_tok, 2048] + ticket done
            and Background Cache Refill
                Side->>Side: cache_fill (3 streams x 2 CTAs) + cache_book (no wait)
            end
            GPU->>GPU: host_call_wait_ptx -> host_add_ptx (~4.7 us) -> fused dsv4_hc_post
        else All Hits (count == 0)
            GPU->>GPU: Zero-fence fast skip (host_call_store ~1.6 us, wait ~1.25 us) + fused dsv4_hc_post
        end
    end

    GPU->>GPU: LM Head + argmax_f32_split_ptx (~20.4 us)
    GPU-->>Host: Return verified token IDs (~17.8 ms avg round)
```

---

## 4. Hybrid GPU/CPU MoE Weight Cache

`Qwen4-35B-A3B-UD-Q4_K_XL` holds `~20.4 GiB` of routed MoE experts (`256` experts/layer x `40` layers), exceeding the RTX 4070's `11,924 MiB` usable VRAM. Experts reside in pinned `CUDA_Host` memory (`-lm dio` shard 1) and are served through a hybrid cache combining:

- `~8,083 MiB` effective VRAM capacity (`7,530 MiB` dedicated banks + `~553 MiB` dynamically borrowed from the idle prefill compute buffer in `src/moe/moe-cache-borrow.cpp` during decode).
- In-graph GPU routing and miss partitioning (`ggml/src/ggml-cuda/moe/cache-ops.cu`, `host-call.cu`) so no host round trip interrupts CUDA graph execution.
- Concurrent 6-P-core CPU `AVX2/AVX-VNNI` execution of all misses while GPU computes cached experts and `ffn_shexp` (`src/moe/moe-cache-host.cpp`, `ggml/src/ggml-cpu/moe-fast/`).
- Non-blocking background refill of 30% of misses (`--moe-cache-cpu-share 0.7`) into VRAM cache banks for subsequent rounds.

```mermaid
flowchart TD
    IN["MoE Layer Input (n_tokens = 2..8, n_embd = 2048)"]
    RTR["Router F32 Vector Kernel (2048 -> 256, Top-8 Experts, n_ids <= 64)"]
    UB{"Batch Regime?"}

    subgraph decode_path ["Small-Batch Decode / Speculative Path (n_tokens <= 8, In-Graph)"]
        CA["cache_assign_ptx (64 Threads / 2 Warps, 0 Spills)"]
        HIT{"All n_ids Cached? (count == 0)"}

        FAST1["All-Hit Fast Path (~2.8 us): Skip L1 Prefetch & Sort"]
        FAST2["GPU Cached Experts + moe_weighted_reduction + ffn_shexp"]
        FAST3["host_call_store_ptx (~1.6 us) & wait_ptx (~1.25 us): Zero PCIe Write, Zero fence.sc.sys"]

        MISS1["Miss Partition: SMEM atomicMin + Ballot + Bitonic Sort (~6.9-13.5 us)"]
        MISS2["CPU Computes All Misses | Side-Stream cache_fill Copies 30%"]

        subgraph gpu_ov ["GPU Main Stream (Overlapped)"]
            G_EXP["Compute Cached Experts in VRAM (7,530 MiB Dedicated + ~553 MiB Borrowed)"]
            G_RED["GPU moe_weighted_reduction Before Wait"]
            G_SH["Overlapped ffn_shexp (mul_mat_q8_0_smallk_ptx ~5.3 us at nc=8)"]
        end

        subgraph cpu_ov ["CPU 6 P-Core Pool (Overlapped, DDR5 65-67 GB/s)"]
            C_Q1["AVX2/VNNI ASM quantize_row_q8_K on in_vec (~1.1 us for 8x2048)"]
            C_P1["Dynamic 64 KiB Chunks, Read Shared Expert Once"]
            C_ASM["x86-64 AVX2/VNNI ASM Q4_K/Q5_K/Q6_K (NT=1..4, 0 Spills, 54-59 GB/s)"]
            C_Q2["Bulk quantize_row_q8_K on hid_vec (MT when n_active >= 16)"]
            C_P3["AVX2 ASM Weighted Reduction (~1.9 us, Outputs <= 64 KiB)"]
        end

        subgraph side_ov ["GPU Side Streams (Behind Graph, Non-Blocking)"]
            S_FILL["cache_fill (3 Streams x 2 CTAs, Pinned CUDA_Host -> VRAM Banks)"]
            S_BOOK["cache_book (1 CTA Async LRU + Decayed CRF Update)"]
        end

        WAIT["host_call_wait_ptx (ld.global.cv + fence.sc.sys)"]
        ADD["host_add_ptx (~4.7 us, Ballot Skip 0-Miss Tokens, <= 64 KiB PCIe Read)"]
        POST["Fused dsv4_hc_post_rms_norm_mul (~2.6 us)"]
    end

    subgraph prompt_path ["Large Prompt Ubatch Path (n_tokens > 32, Warmup Learning)"]
        P1["Release Borrowed Compute-Buffer Banks (~597 MiB Returned to Prefill)"]
        P2["learn(): Update Token-by-Token CRF & LRU Stats, Pick Uncached CRF >= 3.0"]
        P3["flush_uploads(): Stream Needed Experts H2D into Compute Staging"]
        P4["store_learned() -> flush_copies(): Deferred D2D Copy into Cache Banks"]
    end

    IN --> RTR --> UB
    UB -->|"n_tokens <= 8 (Borrow Active: 252 q6_K Slots)"| CA
    UB -->|"n_tokens > 32 (Prompt Prefill)"| P1 --> P2 --> P3 --> P4

    CA --> HIT
    HIT -->|"Yes"| FAST1 --> FAST2 --> FAST3 --> POST
    HIT -->|"No"| MISS1 --> MISS2

    MISS2 --> G_EXP --> G_RED --> G_SH --> WAIT
    MISS2 -->|"host_call_store_ptx"| C_Q1 --> C_P1 --> C_ASM --> C_Q2 --> C_P3 --> WAIT
    MISS2 -.->|"async behind graph"| S_FILL --> S_BOOK

    WAIT --> ADD --> POST
```

Why the pipeline is shaped this way:
- **Balancing DDR5-4800 vs PCIe 4.0 x8 (`--moe-cache-cpu-share 0.7`):** On this machine the 6 P-cores read pinned host experts from DDR5 (`54-59 GB/s` sustained) roughly `4.5x` faster than PCIe 4.0 x8 can upload them (`~12.7 GB/s`). Copying every miss wastes DDR5 and PCIe bandwidth; copying `0%` freezes cache contents across topic shifts. Computing misses on CPU while asynchronously uploading 30% behind the graph keeps the cache adaptive without starving the critical path.
- **CPU-side weighted reduction:** Reducing missed expert outputs on the CPU (`<= 64 KiB/layer` `[n_tokens, 2048]`) instead of transferring up to 64 raw expert rows (`176-280 KiB/layer`) cuts the post-wait PCIe read in `host_add_ptx` by roughly `3x-5x`.
- **Prefill cache warmup:** Large prompt ubatches (`n_tokens > 32`) accumulate CRF/LRU routing statistics and issue deferred device-to-device `store_learned()` copies after `flush_uploads()`, avoiding cold-cache thrash right after prompt processing ends.

---

## 5. 200k-Context Three-Tier Memory Architecture

At `-c 204800`, keeping everything in VRAM is impossible (`2,125 MiB` KV + `667 MiB` cold tables + `~553 MiB` prefill scratch would starve MoE caching), while loading the `10.73 GiB` `IQ4_NL` Per-Layer Embedding shard into anonymous RAM pushes `RssAnon` past `11 GiB` and causes OOM pressure during long prefills. Nano Inference splits state across three tiers:

```mermaid
flowchart LR
    subgraph tier_nvme ["Tier 3: NVMe + Linux Page Cache (Reclaimable RssFile, 0 RssAnon)"]
        PLE_FILE["Shard 2: per_layer_token_embd.weight (10,986.6 MiB IQ4_NL, MAP_SHARED Lazy)"]
    end

    subgraph tier_ram ["Tier 2: 64 GiB DDR5-4800 Host RAM (~23.5-24.2 GiB VmRSS, ~0.6-1.2 GiB RssAnon, VmSwap 0)"]
        H_EXPS["CUDA_Host Pinned (O_DIRECT Shard 1): ~20,400 MiB MoE Expert Weights"]
        H_KV["CUDA0_KV Pinned: 2,125 MiB Full 200k Q8_0 K+V (10 Sparse Layers)"]
        H_MAP1["CUDA0_Mapped: token_embd.weight (272.8 MiB, <= 8 rows/r)"]
        H_MAP2["CUDA0_Mapped: Raw indexer_k idx_ (265.6 MiB, <= 8 rows/r)"]
        H_MAP3["CUDA0_Mapped: DFlash2 selector_prev + selector_next (128.8 MiB Q8_0, ~35 KiB/r)"]
        H_PLE_BUF["CUDA0_Mapped Ping-Pong: 2 x 32 KiB + 64B FIFO Header"]
    end

    subgraph tier_vram ["Tier 1: RTX 4070 12 GiB GDDR6X (11,924 MiB Usable, Peak ~11.5-11.8 GiB, ~477 GB/s)"]
        V_MOE["Dedicated MoE Weight Cache: 7,530 MiB"]
        V_BORROW["Borrowed Compute-Buffer MoE Banks: ~553 MiB (252 q6_K Slots at <= 8 tok)"]
        V_WT["Target Non-MoE Dense/Shared Weights: ~2,324 MiB"]
        V_KVWIN["VRAM KV Window: 362 MiB (10 Layers x 512 Sets x 16 Blocks x 4 Cells)"]
        V_DFT["DFlash2 Weights (~152 MiB) + KV (7 MiB) + layer_inp Taps (20 MiB) + Reserve (15.9 MiB)"]
        V_GDN["GDN F32 Recurrent State (30 Layers): 77 MiB"]
        V_KPOOL["Scanned Pooled kpool_keys (4-Cell Compressed Q8_0, 49k Keys): 69 MiB"]
        V_SCRATCH["Decode Active Scratch (~25 MiB) + <= 16 CUDA Graphs + Runtime"]
    end

    PLE_FILE -->|"io_uring Fixed-File Read (Hidden Behind L0)"| H_PLE_BUF
    H_PLE_BUF -->|"ld.global.cv.v4.u32 -> PTX IQ4_NL Dequant (~7.3 us)"| V_SCRATCH
    H_EXPS -->|"PCIe 4.0 x8 cache_fill (30% misses)"| V_MOE
    H_EXPS -.->|"DDR5 65-67 GB/s (misses -> CPU P-Cores)"| V_SCRATCH
    H_KV -->|"kv_window_copy (~3.63 MiB/r avg)"| V_KVWIN
    H_MAP1 -->|"GET_ROWS <= 8 tok/r"| V_WT
    H_MAP2 -->|"4-Cell Pool Update"| V_KPOOL
    H_MAP3 -->|"~35 KiB/r (< 3 us PCIe)"| V_DFT
```

### Memory Allocation Summary (`-c 204800`, `-ctk q8_0 -ctv q8_0 -lm dio -lzm off`)

| Tier | Region | Allocated Size | Notes |
|---|---|---:|---|
| VRAM | Dedicated MoE weight cache | `7,530 MiB` | Persistent across prompt and decode |
| VRAM | Borrowed MoE compute banks | `~553 MiB` | Active at `n_tokens <= 8` (`252` `q6_K` slots); returned on `n_tokens > 32` |
| VRAM | Non-MoE target weights | `~2,324 MiB` | Dense attention, GDN, routers, shared experts, `lm_head` |
| VRAM | Sparse attention KV window | `362 MiB` | `10` layers x `512` sets x `16`-way `4`-cell blocks (`~3.63 MiB/r` fill) |
| VRAM | DFlash2 drafter total | `~195 MiB` | Weights (`~152`), KV (`7`), `layer_inp` taps (`20`), compute reserve (`15.9`) |
| VRAM | GDN `F32` recurrent state | `77 MiB` | `30` Gated DeltaNet layers |
| VRAM | Pooled `kpool_keys` | `69 MiB` | `4`-cell compressed `Q8_0` keys scanned by `lightning_indexer` |
| VRAM | Decode scratch & graphs | `~25 MiB` + runtime | Up to `16` captured graphs (`MAX_DECODE_GRAPHS = 12`), LRU eviction on OOM |
| Host RAM | Pinned MoE expert weights | `~20,400 MiB` | `O_DIRECT` shard 1 in `CUDA_Host` pinned memory |
| Host RAM | Full 200k `Q8_0` K+V | `2,125 MiB` | `CUDA0_KV` pinned backing store for the 10 QSA layers |
| Host RAM | Cold mapped lookup tables | `~667 MiB` | `token_embd` (`272.8`), raw `indexer_k` (`265.6`), DFlash2 selectors (`128.8`) |
| Host RAM | PLE ping-pong buffer | `2 x 32 KiB + 64B` | `CUDA0_Mapped` with FIFO completion header |
| NVMe / Page Cache | PLE `IQ4_NL` shard | `10,986.6 MiB` | `MAP_SHARED` file-backed (`RssFile`, reclaimable, zero `RssAnon`) |

---

## 6. DFlash2 Speculative Decoding Pipeline (`DFlash v9 Q4_K`)

The official drafter `DFlash v9 Q4_K` (`dflash-v9-Qwen4-35B-A3B-Q4_K-attn.gguf`, `Hf_Dflash2_V9`) generates up to `7` candidate draft tokens in a single parallel block-diffusion pass conditioned on target hidden features (`t_layer_inp`). Built-in defaults (`--spec-type draft-dflash2` auto-selected for DFlash2 GGUFs, `--spec-draft-n-max 7`, `--spec-draft-p-path 0.4`) avoid the MoE routing penalty of full 8-token verification on low-confidence steps while preserving 8-token bursts when the draft is confident.

```mermaid
sequenceDiagram
    participant Driver as Speculative Loop (common/speculative/speculative.cpp)
    participant DFlash as DFlash2 Drafter (src/models/dflash2.cpp, CUDA0)
    participant Sel as Fused PTX Selector (speculative/dflash2-ops.cu)
    participant Target as Target Qwen4-35B-A3B (src/models/qwen4exp-*.cpp)
    participant State as KV Cells (src/memory/) + GDN F32 State

    Note over Driver,DFlash: Step 1 - Target Feature Injection (SWA-Bounded)
    Driver->>DFlash: Inject accepted target t_layer_inp rows via build_inject()
    DFlash->>DFlash: Project target features (fc) -> update DFlash2 KV (7 MiB VRAM)

    Note over Driver,Sel: Step 2 - Single-Pass Block Diffusion Draft (1 Anchor + 7 Masks)
    Driver->>DFlash: Launch DFlash2 decode (8 tokens: [id_last, mask x 7])
    DFlash->>DFlash: 5 Layers x 4 Fused PTX dflash2_conv_f32_vec4_k2_ptx (~24.4 us total)
    DFlash->>Sel: top_k_fast11_ptx candidates + gate projection
    Sel->>Sel: Fetch <= 16 rows/pos from CUDA0_Mapped selector_prev/next (~35 KiB)
    Sel->>Sel: Fused PTX dflash2_selector_kernel_ptx (~4.7 us)
    Sel-->>Driver: Return packed top-k candidate & transition score lattice

    Note over Driver,Target: Step 3 - Adaptive Early Truncation (p_path = 0.4)
    Driver->>Driver: Walk greedy/sampled path through lattice and accumulate p_path
    alt p_path < 0.4 at step i
        Driver->>Driver: Truncate draft early (fewer routed MoE experts)
    else Confident through step 7
        Driver->>Driver: Emit full 7 draft tokens (n_verify = 8 tokens)
    end

    Note over Driver,State: Step 4 - Parallel Target Verification (Cached CUDA Graph)
    Driver->>State: Append n_verify KV cells (O(1) flat bitset + sorted seq_pos)
    Driver->>State: Fill 190k F16 attention mask via AVX2 ASM (~17.7 us)
    Driver->>Target: Dispatch shape-keyed CUDA graph (n_tokens = 2..8, 0 reallocs)
    Target->>Target: 40-Layer Hybrid Forward + argmax_f32_split_ptx (~20.4 us)
    Target-->>Driver: Return target argmax tokens [t_0 .. t_{n_verify-1}] + t_layer_inp

    Note over Driver,State: Step 5 - Verification, Acceptance, and O(1) Rollback
    Driver->>Driver: Compare drafted tokens against target tokens -> accept k + 1 bonus
    alt Rejected draft tail exists (k < n_draft)
        Driver->>State: O(1) tail rollback on nano_kv_seq_pos & GDN state commit
    else All draft tokens accepted
        Driver->>State: Commit all verified cells and advance seq_pos
    end
```

---

## 7. Active Hot-Path Kernels and Steady-State Latency Budget

At 190k active context (`n_tokens = 8`, `-c 204800`), a typical speculative round averages `~17.8 ms/round` (`~206 tok/s` overall on real `--tools` workloads; `~141` prose, `~215` tool calls, `~265` math, `~271` code).

| Subsystem / Kernel | Source File | Active Implementation | Calls / Round | Typical Latency / Round |
|---|---|---|---:|---:|
| Dense small-K `Q8_0` (`hc_up` + `shexp`) | `ggml/src/ggml-cuda/matmul/mm-small-k.cu` | `sm_89` PTX INT8 `mma.sync.m16n8k32` + inline `Q8_1` quant | `120` | `~0.80 ms` |
| Sparse FlashAttention (`D=256`, `GQA=8`, `Q8_0`) | `ggml/src/ggml-cuda/attention/fattn-vec-quant.cuh` | `sm_89` PTX INT8 `Q*K^T` + FP16 `P*V` + `movmatrix` | `10` | `~0.29 ms` |
| MoE host miss merge (`host_add`) | `ggml/src/ggml-cuda/moe/host-call.cu` | PTX `host_add_ptx` (ballot skip on 0-miss tokens, `<= 64 KiB` read) | `40` | `~0.19 ms` |
| Lightning Indexer (49k pooled `Q8_0` keys) | `ggml/src/ggml-cuda/attention/lightning-indexer.cu` | `sm_89` PTX FP16 `mma.sync.m16n8k16` direct gather | `10` | `~0.17 ms` |
| Radix `top_k` (10x 49k + 1x 248k) | `ggml/src/ggml-cuda/attention/top-k.cu`, `elementwise/argsort.cu` | PTX 3-launch 11-bit radix + SMEM `red.shared.add.u32` histogram | `11` | `~0.14 ms` |
| MoE cache routing & host handshake | `ggml/src/ggml-cuda/moe/cache-ops.cu`, `host-call.cu` | 2-warp `cache_assign_ptx` + zero-fence all-hit skip | `40` | `~0.11-0.54 ms` |
| Fused `dsv4_hc_post_rms_norm_mul` | `ggml/src/ggml-cuda/elementwise/dsv4-hc.cu` | Single fused post-residual norm/mul kernel | `40` | `~0.10 ms` |
| DFlash2 conv + candidate selector | `ggml/src/ggml-cuda/speculative/dflash2-ops.cu` | Fused PTX `dflash2_conv_f32_vec4_k2_ptx` + `dflash2_selector_kernel_ptx` | `21` | `~0.03 ms` |
| Greedy `argmax_f32` (`8 x 248,320`) | `ggml/src/ggml-cuda/elementwise/argmax.cu` | Multi-block (`192` CTAs) `float4` split argmax | `1` | `~0.02 ms` |
| Host KV extract + 190k F16 mask | `src/memory/nano-kv-cells.h`, `nano-kv-cache.cpp` | Flat bitset + sorted `seq_pos` + CPUID-guarded AVX2 ASM | `1` | `~0.02 ms` |
| Async PLE sync & `IQ4_NL` dequant | `ggml/src/ggml-cuda/speculative/ple-sync.cu` | Coherent `ld.global.cv.v4.u32` + FIFO `hdr[2]` PTX kernel | `1` | `~0.007 ms` (I/O hidden) |
| CPU MoE miss dots, `q8_K`, & reduce | `ggml/src/ggml-cpu/moe-fast/`, `quants/x86-quants.c` | `{vex} vpdpwssd` / `vpdpbusd` / 4-YMM FMA ASM (`0` spills, `54-59 GB/s`) | `<= 40` | Overlapped behind GPU |

---

## 8. Integrated Trade-offs, Hard Invariants, and Failure Modes

### 8.1 Silicon and Bandwidth Walls

- **PCIe 4.0 x8 ceiling (`~12.7-13.0 GB/s`):** More than `2` CTAs per `cache_fill` stream does not raise copy bandwidth and contends with Pass 1 compute on the 46 SMs. Early DtoH staging of the 64 KiB MoE input collides with in-flight `cache_fill` traffic. Changing copy ordering or lowering `--moe-cache-cpu-share` during topic shifts amplifies stalls.
- **DDR5-4800 shared ceiling (`65-67 GB/s`):** CPU miss workers and PCIe DMA share the same DRAM channels. Speculative next-layer router prefetch starves CPU miss compute because each prefetched expert displaces roughly two CPU-computed expert reads.
- **36 MiB L2 and 46 SMs:** Streaming stores (`st.global.cs`) in `cache_fill` evict hot experts from L2 and degrade steady-state decode. Ada (`sm_89`) lacks Hopper PDL, so kernel launches within a CUDA graph drain sequentially.
- **Off-critical-path side streams:** `cache_book` runs asynchronously on a 1-CTA side stream well off the critical path; optimizing it in isolation yields negligible end-to-end gain.

### 8.2 Lock-Free PCIe and `io_uring` Coherence

- **Strict memory ordering in `ple_sync_dequant_iq4_nl_ptx` and `host_call_*_ptx`:** Both kernels poll pinned host memory written by CPU threads over PCIe. Using `ld.global.cv`, `fence.sc.sys`, and `st.global.wt` (plus FIFO sequence tracking in `hdr[2]` for the `2 x 32 KiB` PLE ping-pong slots) is mandatory. Relaxing cache-bypass or fence qualifiers risks stale reads, silent token corruption, or slot-overwrite deadlocks.
- **File-backed lazy PLE vs Linux VM:** Keeping the `10.73 GiB` `IQ4_NL` PLE shard `MAP_SHARED` avoids `~11 GiB` of unreclaimable `RssAnon`. Forcing startup `RssFile` prefault triggers `kswapd` major-fault storms; synchronous serial `pread()` (`QD=1`) exposes disk latency directly on the critical path; splitting `ple_sync` out of the CUDA graph fragments graph execution into multiple splits.

### 8.3 CUDA Graph Fusion and Capture Fragility

- **`async_reorder` fusion guard:** `ggml/src/ggml-cuda/runtime/internal-ops.cuh` / `.cu` must keep heavy-compute nodes ordered so `dsv4_hc_post_rms_norm_mul` remains fused into a single kernel per layer instead of splitting back into separate kernels.
- **Bounded graph cache:** Up to `16` graphs are retained (`MAX_DECODE_GRAPHS = 12`) with LRU eviction on OOM. Introducing new batch shapes or dynamic host synchronizations causes graph recapture or splits.
- **Borrowed compute-buffer lifecycle:** Borrowed MoE banks (`~553 MiB`) alias prefill compute scratch. Any batch with `n_tokens > 32` must release borrowed banks before prefill execution (`NANO_SHARE_COMPUTE_BUFFERS=0` disables sharing for diagnostics).

### 8.4 Hybrid CPU Threading and Host Load

- **P-cores vs E-cores:** Including the 4 E-cores of the `i5-12600K` in `-t` causes wide tail-latency spikes under any background host activity because the slowest worker stalls the whole MoE layer barrier. Pin `-t 6` to the 6 P-cores and keep at least 2 CPUs free.
- **Diagnostic environment overrides:** Set `NANO_MOE_CACHE_IN_GRAPH=0` to force host lookup on all ubatches, `NANO_MOE_CACHE_DIRECT_IO=0/1` to override `O_DIRECT` threshold detection, `NANO_MOE_CACHE_WARMUP=0` to skip front-to-back startup fill, or `NANO_SHARE_COMPUTE_BUFFERS=0` to disable compute-buffer borrowing.

### 8.5 Numerical, Maintenance, and Test Edge Cases

- **Precision invariants:** Do not drop KV cache below `Q8_0`, GDN state below `F32`, or active routed experts below `8`. Altering `UD-Q4_K_XL` weights or floating-point reduction order breaks parity gates (`nano-perplexity --kl-divergence`).
- **In-place reference kernels:** Phase 1 C++/CUDA implementations remain commented alongside active `sm_89` PTX / `AVX2-VNNI` assembly kernels. Keep both in sync when modifying math or tensor layouts.
- **Known synthetic backend-op edge case:** `test-backend-ops test -b CUDA0` reports 6 synthetic-input NaN cases on `DFLASH_PART(ffn)` out of 12,502 tests.
