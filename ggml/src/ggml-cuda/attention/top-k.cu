#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static __global__ void top_k_iota_kernel(int * __restrict__ dst, const int k, const int64_t nrows) {
    const int64_t row_stride = (int64_t) gridDim.y;
    for (int64_t row = blockIdx.y; row < nrows; row += row_stride) {
        int * row_dst = dst + row * k;
        for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < k; col += gridDim.x * blockDim.x) {
            row_dst[col] = col;
        }
    }
}

// one block per row, the row in registers: a 4-pass radix select on 8 bits per pass, for ncols <= BLOCK_SIZE * IPT
// it writes the k columns in ascending order, the lowest column wins a tie; top_k_rows then needs no sort
template <int BLOCK_SIZE, int IPT>
static __global__ void top_k_block_radix_kernel(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int     ncols,
        const int64_t nrows,
        const int     k) {
    constexpr int NBINS      = 256;
    constexpr int NWARPS     = BLOCK_SIZE / 32;
    constexpr int BIN_WARPS  = NBINS / 32;
    static_assert(BLOCK_SIZE >= NBINS && BLOCK_SIZE % 32 == 0, "BLOCK_SIZE must be a multiple of 32 and >= 256");

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ int s_hist[NBINS];
    __shared__ int s_warp[BIN_WARPS];
    __shared__ int s_sel_bin;
    __shared__ int s_sel_excl;
    __shared__ int s_gt[2][NWARPS];
    __shared__ int s_eq[2][NWARPS];


    for (int64_t row = blockIdx.x; row < nrows; row += gridDim.x) {
        const float * row_src = src + row * ncols;
        int         * row_dst = dst + row * k;

        uint32_t keys[IPT];
#pragma unroll
        for (int i = 0; i < IPT; ++i) {
            if (i * BLOCK_SIZE >= ncols) {
                break;
            }
            const int col = tid + i * BLOCK_SIZE;
            keys[i] = (col < ncols) ? top_k_float_to_ordered(row_src[col]) : 0u;
        }

        uint32_t prefix      = 0u;
        uint32_t prefix_mask = 0u;
        int      rem_k       = k;

#pragma unroll
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < NBINS) {
                s_hist[tid] = 0;
            }
            __syncthreads();

#pragma unroll
            for (int i = 0; i < IPT; ++i) {
                if (i * BLOCK_SIZE >= ncols) {
                    break;
                }
                const int col = tid + i * BLOCK_SIZE;
                if (col < ncols && (keys[i] & prefix_mask) == prefix) {
                    const uint32_t bin = (keys[i] >> shift) & 255u;
                    const uint32_t peers  = __match_any_sync(__activemask(), bin);
                    const int      leader = __ffs(peers) - 1;
                    if (lane == leader) {
                        atomicAdd(&s_hist[bin], __popc(peers));
                    }
                }
            }
            __syncthreads();

            // Descending suffix scan over bins 255..0: thread tid < 256 handles bin (255 - tid).
            int c    = 0;
            int wsum = 0;
            if (tid < NBINS) {
                c    = s_hist[255 - tid];
                wsum = warp_prefix_inclusive_sum<int, 32>(c);
                if (lane == 31) {
                    s_warp[warp] = wsum;
                }
            }
            __syncthreads();

            if (warp == 0) {
                const int wc    = (lane < BIN_WARPS) ? s_warp[lane] : 0;
                const int wscan = warp_prefix_inclusive_sum<int, 32>(wc);
                if (lane < BIN_WARPS) {
                    s_warp[lane] = wscan - wc;
                }
            }
            __syncthreads();

            if (tid < NBINS) {
                const int incl = wsum + s_warp[warp];
                const int excl = incl - c;
                if (excl < rem_k && incl >= rem_k) {
                    s_sel_bin  = 255 - tid;
                    s_sel_excl = excl;
                }
            }
            __syncthreads();

            rem_k       -= s_sel_excl;
            prefix      |= ((uint32_t) s_sel_bin << shift);
            prefix_mask |= (255u << shift);
        }

        const uint32_t threshold = prefix;
        int out_pos  = 0;
        int ties_rem = rem_k;

#pragma unroll
        for (int i = 0; i < IPT; ++i) {
            if (i * BLOCK_SIZE >= ncols || out_pos >= k) {
                break;
            }
            const int  col   = tid + i * BLOCK_SIZE;
            const bool valid = col < ncols;
            const bool is_gt = valid && (keys[i] > threshold);
            const bool is_eq = valid && (keys[i] == threshold);

            const uint32_t gt_mask = ggml_cuda_ballot(is_gt);
            const uint32_t eq_mask = ggml_cuda_ballot(is_eq);
            const int      buf     = i & 1;
            if (lane == 0) {
                s_gt[buf][warp] = ggml_cuda_popc(gt_mask);
                s_eq[buf][warp] = ggml_cuda_popc(eq_mask);
            }
            __syncthreads();

            int eq_before   = 0;
            int keep_before = 0;
            int eq_total    = 0;
            int keep_total  = 0;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                const int wg  = s_gt[buf][w];
                const int we  = s_eq[buf][w];
                const int rem = ties_rem - eq_total;
                const int wke = rem > 0 ? (we < rem ? we : rem) : 0;
                if (w < warp) {
                    eq_before   += we;
                    keep_before += wg + wke;
                }
                eq_total   += we;
                keep_total += wg + wke;
            }

            const int  eq_in_warp = ggml_cuda_popc(eq_mask & ((1u << lane) - 1u));
            const bool keep       = is_gt || (is_eq && (eq_before + eq_in_warp < ties_rem));
            const uint32_t k_mask = ggml_cuda_ballot(keep);
            if (keep) {
                const int pos = out_pos + keep_before + ggml_cuda_popc(k_mask & ((1u << lane) - 1u));
                row_dst[pos] = col;
            }
            out_pos  += keep_total;
            ties_rem  = ties_rem > eq_total ? (ties_rem - eq_total) : 0;
        }

        if (row + gridDim.x < nrows) {
            __syncthreads();
        }
    }
}

template <int block_size, int ipt>
static void top_k_block_radix_cuda(const float * src, int * dst, int64_t ncols, int64_t nrows, int64_t k, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) std::min<int64_t>(nrows, 65535), 1, 1), dim3(block_size, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(top_k_block_radix_kernel<block_size, ipt>, lp, src, dst, (int) ncols, nrows, (int) k);
}

// ============================================================================
// Fast 3-launch 11-bit Radix Top-K for large ncols (> 8192) on sm_89 (DEF-048)
// Replaces 10-launch 8-bit radix (init + 4x hist + 4x serial select + gather)
// with 3 launches (11-bit hist -> parallel 512-thread select -> gather + last-block 11+10 exact finish).
// Two-phase optimization history (RTX 4070 sm_89, bench_topk_ptx2 / bench_topk_2l):
//   Baseline (10-launch 8-bit radix, serial tid==0 select):
//     sparse 190k (8 x 49152, k=512, 10x/r): 43.94 us (34.68 us in CUDA graph)
//     vocab  248k (8 x 248320, k=64,  1x/r): 57.90 us (58.81 us in CUDA graph)
//   Phase 1 (high-level CUDA C++, 3-launch 11-bit radix + parallel warp scan, commented below):
//     sparse 190k (bpr=8): 13.63 us (2.94x vs base) | vocab 248k (bpr=8): 21.92 us (2.64x vs base)
//
// // Phase 1 C++ helpers (replaced by Phase 2 PTX sm_89 below):
// // static __device__ __forceinline__ uint32_t fast11_f2o_cpp(float v) { return top_k_float_to_ordered(v); }
// // static __device__ __forceinline__ void fast11_smem_inc_cpp(int * p) { atomicAdd(p, 1); }
// // static __device__ __forceinline__ int fast11_warp_scan_cpp(int v) {
// //     for (int off = 1; off < 32; off <<= 1) { int n = __shfl_up_sync(0xffffffff, v, off); if ((threadIdx.x & 31) >= off) v += n; }
// //     return v;
// // }
//
//   Phase 2 (active below): PTX sm_89 assembly (shr.s32 + lop3.b32 0x1E float-to-ordered,
//     ld.global.nc.v4.f32 streaming loads, red.shared.add.u32 fire-and-forget SMEM histogram,
//     shfl.sync.up.b32 parallel 512-thread descending prefix scan, ld.global.cg.v2.u32 L2-coherent finish):
//     sparse 190k (bpr=8, 0 spills): 13.52 us (11.95 us in CUDA graph, 2.90x vs base; 10x: 0.347 -> 0.120 ms/r)
//     vocab  248k (bpr=8, 0 spills): 21.84 us (23.12 us in CUDA graph, 2.54x vs base;  1x: 0.059 -> 0.023 ms/r)
// ============================================================================
struct alignas(128) top_k_fast11_state {
    uint32_t prefix_hi;
    int      rem_k;
    int      bin_count;
    int      greater_count;
    int      cand_count;
    int      arrived_p2;
};

struct alignas(8) top_k_fast11_cand {
    uint32_t key;
    int      col;
};

static constexpr int TOP_K_FAST11_NBINS    = 2048;
static constexpr int TOP_K_FAST11_MAX_CAND = 4096;

#if defined(__CUDA_ARCH__)
static __device__ __forceinline__ uint32_t top_k_fast11_f2o_ptx(float value) {
    const uint32_t bits = __float_as_uint(value);
    uint32_t mask, out;
    asm("shr.s32 %0, %1, 31;" : "=r"(mask) : "r"(bits));
    asm("lop3.b32 %0, %1, %2, 0x80000000, 0x1E;" : "=r"(out) : "r"(bits), "r"(mask));
    return out;
}

static __device__ __forceinline__ void top_k_fast11_smem_inc_ptx(int * ptr) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("red.shared.add.u32 [%0], 1;" :: "r"(saddr));
}

static __device__ __forceinline__ float4 top_k_fast11_ldg_f4_ptx(const float * ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint2 top_k_fast11_ldcg_u2_ptx(const void * ptr) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ int top_k_fast11_warp_scan_ptx(int v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n;
        asm("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;" : "=r"(n) : "r"(v), "r"(off));
        if (lane >= off) {
            v += n;
        }
    }
    return v;
}
#endif // defined(__CUDA_ARCH__)

static __global__ __launch_bounds__(512, 3) void top_k_fast11_hist_ptx(
        const float * __restrict__ src,
        int * __restrict__ block_hist,
        const int ncols,
        const int bpr) {
#if defined(__CUDA_ARCH__)
    const int row = blockIdx.x / bpr;
    const int rb  = blockIdx.x % bpr;
    const int tid = threadIdx.x;

    __shared__ int s_hist[TOP_K_FAST11_NBINS];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_hist[tid + i * 512] = 0;
    }
    __syncthreads();

    const float * rs = src + (size_t) row * ncols;
    const int cols_per_blk = ((ncols + bpr - 1) / bpr + 3) & ~3;
    const int c0 = min(rb * cols_per_blk, ncols);
    const int c1 = min(c0 + cols_per_blk, ncols);
    if (c0 < c1) {
        const int c1_v4 = c1 & ~3;
        if ((c0 & 3) == 0 && ((((uintptr_t) (rs + c0)) & 15u) == 0)) {
            for (int c = c0 + tid * 4; c < c1_v4; c += 512 * 4) {
                const float4 v = top_k_fast11_ldg_f4_ptx(rs + c);
                top_k_fast11_smem_inc_ptx(&s_hist[top_k_fast11_f2o_ptx(v.x) >> 21]);
                top_k_fast11_smem_inc_ptx(&s_hist[top_k_fast11_f2o_ptx(v.y) >> 21]);
                top_k_fast11_smem_inc_ptx(&s_hist[top_k_fast11_f2o_ptx(v.z) >> 21]);
                top_k_fast11_smem_inc_ptx(&s_hist[top_k_fast11_f2o_ptx(v.w) >> 21]);
            }
            for (int c = c1_v4 + tid; c < c1; c += 512) {
                top_k_fast11_smem_inc_ptx(&s_hist[top_k_fast11_f2o_ptx(rs[c]) >> 21]);
            }
        } else {
            for (int c = c0 + tid; c < c1; c += 512) {
                top_k_fast11_smem_inc_ptx(&s_hist[top_k_fast11_f2o_ptx(rs[c]) >> 21]);
            }
        }
    }
    __syncthreads();

    int4 * dst4 = (int4 *) (block_hist + ((size_t) row * bpr + rb) * TOP_K_FAST11_NBINS);
    dst4[tid] = ((const int4 *) s_hist)[tid];
#else
    GGML_UNUSED_VARS(src, block_hist, ncols, bpr);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(512, 3) void top_k_fast11_select_ptx(
        const int * __restrict__ block_hist,
        top_k_fast11_state * __restrict__ states,
        const int bpr,
        const int k) {
#if defined(__CUDA_ARCH__)
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int s_warp[16];

    const int b_hi = (TOP_K_FAST11_NBINS - 1) - 4 * tid;
    const int b_lo = b_hi - 3;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int b = 0; b < bpr; ++b) {
        const int4 v = __ldg((const int4 *) (block_hist + ((size_t) row * bpr + b) * TOP_K_FAST11_NBINS + b_lo));
        c3 += v.x;
        c2 += v.y;
        c1 += v.z;
        c0 += v.w;
    }
    const int sum  = c0 + c1 + c2 + c3;
    const int wsum = top_k_fast11_warp_scan_ptx(sum);
    if (lane == 31) {
        s_warp[warp] = wsum;
    }
    __syncthreads();
    if (warp == 0) {
        const int wc  = (lane < 16) ? s_warp[lane] : 0;
        const int wsc = top_k_fast11_warp_scan_ptx(wc);
        if (lane < 16) {
            s_warp[lane] = wsc - wc;
        }
    }
    __syncthreads();

    const int incl = wsum + s_warp[warp];
    const int excl = incl - sum;
    if (excl < k && incl >= k) {
        const int cnt[4] = { c0, c1, c2, c3 };
        int acc = excl;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (acc + cnt[j] >= k) {
                states[row] = { (uint32_t) (b_hi - j), k - acc, cnt[j], 0, 0, 0 };
                break;
            }
            acc += cnt[j];
        }
    }
#else
    GGML_UNUSED_VARS(block_hist, states, bpr, k);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(512, 3) void top_k_fast11_gather_finish_ptx(
        const float * __restrict__ src,
        int * __restrict__ dst,
        top_k_fast11_state * __restrict__ states,
        top_k_fast11_cand * __restrict__ cand_buf,
        const int ncols,
        const int k,
        const int bpr) {
#if defined(__CUDA_ARCH__)
    const int row  = blockIdx.x / bpr;
    const int rb   = blockIdx.x % bpr;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    top_k_fast11_state * st = &states[row];
    const uint32_t phi      = st->prefix_hi;
    const int      orig_rem = st->rem_k;
    const int      bcnt     = st->bin_count;
    const bool     take_all = (orig_rem == bcnt);
    const bool     save_cnd = (!take_all) && (bcnt <= TOP_K_FAST11_MAX_CAND);

    const float *       rs = src      + (size_t) row * ncols;
    int *               rd = dst      + (size_t) row * k;
    top_k_fast11_cand * rc = cand_buf + (size_t) row * TOP_K_FAST11_MAX_CAND;

    const int cols_per_blk = ((ncols + bpr - 1) / bpr + 3) & ~3;
    const int c0 = min(rb * cols_per_blk, ncols);
    const int c1 = min(c0 + cols_per_blk, ncols);

    auto emit = [&](int col, uint32_t key, bool valid) {
        const uint32_t hi    = key >> 21;
        const bool     is_gt = valid && (take_all ? (hi >= phi) : (hi > phi));
        const bool     is_eq = valid && save_cnd && (hi == phi);
        const uint32_t gm    = __ballot_sync(0xffffffff, is_gt);
        if (gm) {
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(&st->greater_count, __popc(gm));
            }
            base = __shfl_sync(0xffffffff, base, 0);
            if (is_gt) {
                rd[base + __popc(gm & ((1u << lane) - 1u))] = col;
            }
        }
        if (save_cnd) {
            const uint32_t em = __ballot_sync(0xffffffff, is_eq);
            if (em) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&st->cand_count, __popc(em));
                }
                base = __shfl_sync(0xffffffff, base, 0);
                if (is_eq) {
                    rc[base + __popc(em & ((1u << lane) - 1u))] = { key, col };
                }
            }
        }
    };

    if (c0 < c1) {
        const int c1_v4 = c1 & ~3;
        if ((c0 & 3) == 0 && ((((uintptr_t) (rs + c0)) & 15u) == 0)) {
            for (int base = c0; base < c1_v4; base += 512 * 4) {
                const int    c  = base + tid * 4;
                const bool   ok = (c < c1_v4);
                const float4 v  = ok ? top_k_fast11_ldg_f4_ptx(rs + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                emit(c + 0, top_k_fast11_f2o_ptx(v.x), ok);
                emit(c + 1, top_k_fast11_f2o_ptx(v.y), ok);
                emit(c + 2, top_k_fast11_f2o_ptx(v.z), ok);
                emit(c + 3, top_k_fast11_f2o_ptx(v.w), ok);
            }
            if (c1_v4 < c1) {
                const int  c  = c1_v4 + tid;
                const bool ok = (c < c1);
                emit(c, ok ? top_k_fast11_f2o_ptx(rs[c]) : 0u, ok);
            }
        } else {
            for (int base = c0; base < c1; base += 512) {
                const int  c  = base + tid;
                const bool ok = (c < c1);
                emit(c, ok ? top_k_fast11_f2o_ptx(rs[c]) : 0u, ok);
            }
        }
    }

    __syncthreads();
    __threadfence();

    __shared__ int is_last;
    if (tid == 0) {
        is_last = (atomicAdd(&st->arrived_p2, 1) == bpr - 1);
    }
    __syncthreads();
    if (!is_last || orig_rem <= 0 || take_all) {
        return;
    }

    __shared__ int s_hist[TOP_K_FAST11_NBINS];
    __shared__ int s_warp[16];
    __shared__ int s_sel_bin;
    __shared__ int s_sel_excl;

    const bool use_cand = (bcnt <= TOP_K_FAST11_MAX_CAND);
    uint32_t r_key[8];
    int      r_col[8];
    if (use_cand) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 512;
            if (idx < bcnt) {
                const uint2 p = top_k_fast11_ldcg_u2_ptx(rc + idx);
                r_key[i] = p.x;
                r_col[i] = (int) p.y;
            }
        }
    }

    int      rem_k  = orig_rem;
    uint32_t prefix = phi << 21;
    uint32_t mask   = 0xffe00000u;

    auto do_pass = [&](int shift, int nbins) {
        const int      per_t = nbins / 512; // 4 (2048) or 2 (1024)
        const uint32_t bmask = (uint32_t) (nbins - 1);
        for (int i = 0; i < per_t; ++i) {
            s_hist[tid + i * 512] = 0;
        }
        __syncthreads();

        if (use_cand) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 512;
                if (idx < bcnt && (r_key[i] & mask) == prefix) {
                    top_k_fast11_smem_inc_ptx(&s_hist[(r_key[i] >> shift) & bmask]);
                }
            }
        } else {
            for (int c = tid; c < ncols; c += 512) {
                const uint32_t key = top_k_fast11_f2o_ptx(rs[c]);
                if ((key & mask) == prefix) {
                    top_k_fast11_smem_inc_ptx(&s_hist[(key >> shift) & bmask]);
                }
            }
        }
        __syncthreads();

        const int b_hi = (nbins - 1) - per_t * tid;
        int sum = 0, cnt[4];
        for (int j = 0; j < per_t; ++j) {
            cnt[j] = s_hist[b_hi - j];
            sum   += cnt[j];
        }
        const int wsum = top_k_fast11_warp_scan_ptx(sum);
        if (lane == 31) {
            s_warp[warp] = wsum;
        }
        __syncthreads();
        if (warp == 0) {
            const int wc  = (lane < 16) ? s_warp[lane] : 0;
            const int wsc = top_k_fast11_warp_scan_ptx(wc);
            if (lane < 16) {
                s_warp[lane] = wsc - wc;
            }
        }
        __syncthreads();

        const int incl = wsum + s_warp[warp];
        const int excl = incl - sum;
        if (excl < rem_k && incl >= rem_k) {
            int acc = excl;
            for (int j = 0; j < per_t; ++j) {
                if (acc + cnt[j] >= rem_k) {
                    s_sel_bin  = b_hi - j;
                    s_sel_excl = acc;
                    break;
                }
                acc += cnt[j];
            }
        }
        __syncthreads();

        rem_k  -= s_sel_excl;
        prefix |= ((uint32_t) s_sel_bin << shift);
        mask   |= (bmask << shift);
    };

    do_pass(10, 2048);
    do_pass(0,  1024);

    const uint32_t thr        = prefix;
    const int      total_ties = s_hist[thr & 1023];
    const int      rem_ties   = rem_k;
    const int      gt_base    = k - orig_rem;
    const int      tie_base   = k - rem_ties;
    __shared__ int s_gt_cnt;
    __shared__ int s_tie_cnt;
    if (tid == 0) {
        s_gt_cnt  = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    if (use_cand) {
        const bool all_ties_fit = (total_ties == rem_ties);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int  idx    = tid + i * 512;
            const bool is_gt  = (idx < bcnt) && (r_key[i] > thr);
            const bool is_tie = (idx < bcnt) && (r_key[i] == thr);
            const uint32_t gm = __ballot_sync(0xffffffff, is_gt);
            if (gm) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_gt_cnt, __popc(gm));
                }
                base = __shfl_sync(0xffffffff, base, 0);
                if (is_gt) {
                    rd[gt_base + base + __popc(gm & ((1u << lane) - 1u))] = r_col[i];
                }
            }
            if (all_ties_fit) {
                const uint32_t tm = __ballot_sync(0xffffffff, is_tie);
                if (tm) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_tie_cnt, __popc(tm));
                    }
                    base = __shfl_sync(0xffffffff, base, 0);
                    if (is_tie) {
                        rd[tie_base + base + __popc(tm & ((1u << lane) - 1u))] = r_col[i];
                    }
                }
            }
        }
        if (!all_ties_fit) {
            int written = 0;
            for (int base = 0; base < ncols && written < rem_ties; base += 512) {
                const int  c      = base + tid;
                const bool is_tie = (c < ncols) && (top_k_fast11_f2o_ptx(rs[c]) == thr);
                const uint32_t tm = __ballot_sync(0xffffffff, is_tie);
                if (lane == 0) {
                    s_warp[warp] = __popc(tm);
                }
                __syncthreads();
                int before = 0, tot = 0;
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    if (w < warp) {
                        before += s_warp[w];
                    }
                    tot += s_warp[w];
                }
                const int pos = written + before + __popc(tm & ((1u << lane) - 1u));
                if (is_tie && pos < rem_ties) {
                    rd[tie_base + pos] = c;
                }
                written += tot;
                __syncthreads();
            }
        }
    } else {
        int tie_written = 0;
        for (int base = 0; base < ncols; base += 512) {
            const int      c      = base + tid;
            const uint32_t key    = (c < ncols) ? top_k_fast11_f2o_ptx(rs[c]) : 0u;
            const bool     in_bin = (c < ncols) && ((key >> 21) == phi);
            const bool     is_gt  = in_bin && (key > thr);
            const bool     is_tie = in_bin && (key == thr) && (tie_written < rem_ties);
            const uint32_t gm     = __ballot_sync(0xffffffff, is_gt);
            if (gm) {
                int b0 = 0;
                if (lane == 0) {
                    b0 = atomicAdd(&s_gt_cnt, __popc(gm));
                }
                b0 = __shfl_sync(0xffffffff, b0, 0);
                if (is_gt) {
                    rd[gt_base + b0 + __popc(gm & ((1u << lane) - 1u))] = c;
                }
            }
            if (tie_written < rem_ties) {
                const uint32_t tm = __ballot_sync(0xffffffff, is_tie);
                if (lane == 0) {
                    s_warp[warp] = __popc(tm);
                }
                __syncthreads();
                int before = 0, tot = 0;
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    if (w < warp) {
                        before += s_warp[w];
                    }
                    tot += s_warp[w];
                }
                const int pos = tie_written + before + __popc(tm & ((1u << lane) - 1u));
                if (is_tie && pos < rem_ties) {
                    rd[tie_base + pos] = c;
                }
                tie_written += tot;
                __syncthreads();
            }
        }
    }
#else
    GGML_UNUSED_VARS(src, dst, states, cand_buf, ncols, k, bpr);
    NO_DEVICE_CODE;
#endif
}

static void top_k_fast11_ptx_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    const int dev     = ggml_cuda_get_device();
    const int nsm     = ggml_cuda_info().devices[dev].nsm;
    const int max_bpr = std::max(1, std::min(16, (ncols + 4095) / 4096));
    const int want    = (nrows <= 16)
        ? std::max(8, (nsm + (int) nrows - 1) / (int) nrows)
        : std::max(1, (nsm * 2) / (int) nrows);
    const int bpr     = std::min(max_bpr, want);

    const size_t per_row_bytes =
        (size_t) bpr * TOP_K_FAST11_NBINS * sizeof(int) +
        (size_t) TOP_K_FAST11_MAX_CAND * sizeof(top_k_fast11_cand) +
        sizeof(top_k_fast11_state);
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows(per_row_bytes, nrows);

    ggml_cuda_pool_alloc<top_k_fast11_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int>                hist_alloc(pool, (size_t) chunk_nrows * bpr * TOP_K_FAST11_NBINS);
    ggml_cuda_pool_alloc<top_k_fast11_cand>  cand_alloc(pool, (size_t) chunk_nrows * TOP_K_FAST11_MAX_CAND);

    top_k_fast11_state * states   = states_alloc.get();
    int *                hist     = hist_alloc.get();
    top_k_fast11_cand *  cand_buf = cand_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = (int) std::min(chunk_nrows, nrows - i);
        const dim3 row_grid((unsigned int) (bpr * iter_nrows), 1, 1);
        const dim3 blk(512, 1, 1);

        top_k_fast11_hist_ptx<<<row_grid, blk, 0, stream>>>(src, hist, ncols, bpr);
        top_k_fast11_select_ptx<<<(unsigned int) iter_nrows, blk, 0, stream>>>(hist, states, bpr, k);
        top_k_fast11_gather_finish_ptx<<<row_grid, blk, 0, stream>>>(src, dst, states, cand_buf, ncols, k, bpr);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    if (ncols >= 4096) {
        top_k_fast11_ptx_cuda(pool, src, dst, ncols, nrows, k, stream);
        return;
    }

    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    if (k <= 0 || nrows <= 0) {
        return;
    }

    if (k >= ncols) {
        const int block_size = 256;
        const dim3 grid_dims((unsigned int) std::min<int64_t>((k + block_size - 1) / block_size, 65535),
                             (unsigned int) std::min<int64_t>(nrows, 65535), 1);
        const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(top_k_iota_kernel, lp, dst_d, (int) k, nrows);
        return;
    }

    const int device = ggml_cuda_get_device();

    if (ncols <= 8192 && ggml_cuda_info().devices[device].warp_size == 32) {
        // for few rows, 512 threads per row use more of the GPU
        if (nrows <= ggml_cuda_info().devices[device].nsm && ncols > 1024) {
            if (ncols <= 2048) {
                top_k_block_radix_cuda<512, 4>(src0_d, dst_d, ncols, nrows, k, stream);
            } else if (ncols <= 4096) {
                top_k_block_radix_cuda<512, 8>(src0_d, dst_d, ncols, nrows, k, stream);
            } else {
                top_k_block_radix_cuda<512, 16>(src0_d, dst_d, ncols, nrows, k, stream);
            }
        } else if (ncols <= 256) {
            top_k_block_radix_cuda<256, 1>(src0_d, dst_d, ncols, nrows, k, stream);
        } else if (ncols <= 1024) {
            top_k_block_radix_cuda<256, 4>(src0_d, dst_d, ncols, nrows, k, stream);
        } else if (ncols <= 2048) {
            top_k_block_radix_cuda<256, 8>(src0_d, dst_d, ncols, nrows, k, stream);
        } else if (ncols <= 4096) {
            top_k_block_radix_cuda<256, 16>(src0_d, dst_d, ncols, nrows, k, stream);
        } else {
            top_k_block_radix_cuda<256, 32>(src0_d, dst_d, ncols, nrows, k, stream);
        }
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of upstream PR #28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
