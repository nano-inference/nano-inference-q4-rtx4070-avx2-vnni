#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// tokens that one launch of the gather kernel scores, a larger batch is a prompt
#define LIGHTNING_INDEXER_GATHER_TOKENS 8

// heads whose queries the tile kernel stages per pass
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4

// the mask of key i_kv: M is a row of F16 values, or with range the first visible key and the end of the visible keys
static __device__ __forceinline__ float lightning_indexer_mask(const char * M, const int i_kv, const bool range) {
    if (range) {
        const int2 r = *(const int2 *) M;
        return i_kv >= r.x && i_kv < r.y ? 0.0f : -INFINITY;
    }
    return __half2float(((const half *) M)[i_kv]);
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const char * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        uint3 nem3_fd,
        float const_w,
        bool range
    ) {

    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    static_assert(N_HEAD <= 8, "only N_HEAD == 4 is supported");
    // few heads: all warps read Q through L1, no shared memory and no barriers in the loop
#pragma unroll
    for (int i_head = 0; i_head < N_HEAD; ++i_head) {
        const float  w_val = W ? w_base[i_head] : const_w;
        const float4 q_vec = *(const float4 *) (q_base + i_head*nbq1 + i_lane*sizeof(float4));
        float qk[K_VECS_PER_WARP] = { 0.0f };
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
            ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
            ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
            ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
        }
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);
            if (i_lane == 0) {
                score_k[k] += fmaxf(sum, 0.0f) * w_val;
            }
        }
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const uint32_t i_stream_m = fastmodulo(i_stream, nem3_fd);
            const char * m_base = M + i_batch*nbm1 + i_stream_m*nbm3;
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + lightning_indexer_mask(m_base, i_kv, range);
        }
    }
}

/*
// Phase 1 high-level CUDA C++ gather kernel (kept commented for reference, see benchmark numbers below):
template <int N>
static __device__ __forceinline__ void sums_to_lanes(float * v, const int i_lane) {
    const bool upper = i_lane & N;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float keep = upper ? v[i + N] : v[i];
        const float send = upper ? v[i] : v[i + N];
        v[i] = keep + __shfl_xor_sync(0xffffffff, send, N);
    }
}

template <int WARPS_PER_BLOCK, bool GATHER>
__launch_bounds__(WARPS_PER_BLOCK * WARP_SIZE)
static __global__ void lightning_indexer_kernel_gather_q8_0(
        const float * Q, const char * K, const char * M, float * dst, const int32_t * rows,
        int64_t n_kv, int64_t n_batch, int64_t n_rows, size_t nb1, size_t nbq1, size_t nbq2, size_t nbk1, size_t nbm1, float w, bool range) {
    constexpr int N_HEAD = 4;
    constexpr int N_KEY  = 8;
    const int i_lane   = threadIdx.x;
    const int start_kv = (blockIdx.x * WARPS_PER_BLOCK + threadIdx.y) * N_KEY;
    int row_lane = -1;
    if (GATHER && i_lane < N_KEY && start_kv + i_lane < n_kv) {
        const int row = rows[start_kv + i_lane];
        row_lane = row >= 0 && row < n_rows ? row : -1;
    }
    const int ib  = i_lane / 8;
    const int iqs = (i_lane % 8) * 4;
    float4 k_reg[N_KEY];
    for (int k = 0; k < N_KEY; ++k) {
        const int row = GATHER ? __shfl_sync(0xffffffff, row_lane, k) : start_kv + k < n_kv ? start_kv + k : -1;
        k_reg[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row >= 0) {
            const block_q8_0 * x = (const block_q8_0 *) (K + row*nbk1) + ib;
            const float d = __half2float(x->d);
            int q_raw;
            ggml_cuda_memcpy_1<4, 2>(&q_raw, x->qs + iqs);
            const int8_t * qs = (const int8_t *) &q_raw;
            k_reg[k] = make_float4(d * qs[0], d * qs[1], d * qs[2], d * qs[3]);
        }
    }
    for (int i_batch = 0; i_batch < n_batch; ++i_batch) {
        float qk[WARP_SIZE];
        for (int i_head = 0; i_head < N_HEAD; ++i_head) {
            const float4 q_vec = *(const float4 *) ((const char *) Q + i_batch*nbq2 + i_head*nbq1 + i_lane*sizeof(float4));
            for (int k = 0; k < N_KEY; ++k) {
                float sum = 0.0f;
                ggml_cuda_mad(sum, q_vec.x, k_reg[k].x);
                ggml_cuda_mad(sum, q_vec.y, k_reg[k].y);
                ggml_cuda_mad(sum, q_vec.z, k_reg[k].z);
                ggml_cuda_mad(sum, q_vec.w, k_reg[k].w);
                qk[i_head*N_KEY + k] = sum;
            }
        }
        sums_to_lanes<16>(qk, i_lane);
        sums_to_lanes< 8>(qk, i_lane);
        sums_to_lanes< 4>(qk, i_lane);
        sums_to_lanes< 2>(qk, i_lane);
        sums_to_lanes< 1>(qk, i_lane);
        const float head_sum = fmaxf(qk[0], 0.0f);
        float score = 0.0f;
        for (int i_head = 0; i_head < N_HEAD; ++i_head) {
            score += __shfl_sync(0xffffffff, head_sum, i_head*N_KEY + i_lane % N_KEY) * w;
        }
        const int i_kv = start_kv + i_lane;
        if (i_lane < N_KEY && i_kv < n_kv) {
            const char * m_base   = M + i_batch*nbm1;
            float *      dst_base = (float *) ((char *) dst + i_batch*nb1);
            dst_base[i_kv] = score + lightning_indexer_mask(m_base, i_kv, range);
        }
    }
}
*/

// ============================================================================
// Phase 2 PTX sm_89 Tensor Core kernel for lightning_indexer Q8_0 (N_EMBD=128, N_HEAD=4, n_batch<=8)
// Two-phase optimization history (RTX 4070 sm_89, bench_li_ptx, n_kv=49152, N_EMBD=128, N_HEAD=4, Q8_0):
//   Phase 1 (existing high-level CUDA C++ lightning_indexer_kernel_gather_q8_0 above, scalar FMA + sums_to_lanes, 80 regs):
//     nb=1: 17.00 us | nb=2: 21.88 us | nb=4: 31.76 us | nb=6: 41.31 us | nb=8: 51.79 us (10 layers = 0.518 ms/r)
//   Phase 2A (PTX sm_89 INT8 mma.m16n8k32, rejected: 256B stack frame + Q quant error 2.75e-01):
//     nb=1: 11.45 us | nb=2: 11.79 us | nb=4: 18.66 us | nb=6: 25.49 us | nb=8: 31.77 us
//   Phase 2B (active below, PTX sm_89 FP16 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, 128 regs, 0 spills, 4 blocks/SM):
//     nb=1: 11.77 us (1.45x) | nb=2: 12.12 us (1.80x) | nb=4: 13.62 us (2.33x)
//     nb=6: 15.34 us (2.69x) | nb=8: 16.67 us (3.11x, max_err=2.21e-02, 10 layers = 0.167 ms/r)
// ============================================================================
template <bool GATHER>
__launch_bounds__(128, 4)
static __global__ void lightning_indexer_kernel_gather_q8_0_ptx(
        const float * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ M,
        float * __restrict__ dst, const int32_t * __restrict__ rows,
        int64_t n_kv, int64_t n_batch, int64_t n_rows,
        size_t nb1, size_t nbq1, size_t nbq2, size_t nbk1, size_t nbm1, float w, bool range) {
#if defined(__CUDA_ARCH__)
    constexpr int N_HEAD        = 4;
    constexpr int WARPS         = 4;
    constexpr int KEYS_PER_WARP = 16;
    constexpr int KEYS_PER_CTA  = WARPS * KEYS_PER_WARP; // 64

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    __shared__ __align__(16) half s_Q[32][128]; // 8 KiB
    const int n_q_rows = (int) n_batch * N_HEAD;
    for (int qr = warp; qr < n_q_rows; qr += WARPS) {
        const int ibatch = qr >> 2;
        const int ihead  = qr & 3;
        const float4 v = *(const float4 *) ((const char *) Q + ibatch * nbq2 + ihead * nbq1 + lane * sizeof(float4));
        half2 * dst_h2 = (half2 *) (&s_Q[qr][lane * 4]);
        dst_h2[0] = __floats2half2_rn(v.x, v.y);
        dst_h2[1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int n_groups = ((int) n_batch + 1) >> 1; // 1..4 groups of 2 tokens (8 Q rows)
    int Qb0[4][8], Qb1[4][8];
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        if (grp < n_groups) {
            const int qr = grp * 8 + g;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                if (qr < n_q_rows) {
                    const half2 * qh = (const half2 *) (&s_Q[qr][kt * 16]);
                    Qb0[grp][kt] = *((const int *) &qh[t]);
                    Qb1[grp][kt] = *((const int *) &qh[4 + t]);
                } else {
                    Qb0[grp][kt] = 0;
                    Qb1[grp][kt] = 0;
                }
            }
        }
    }

    const int num_blocks = (int) ((n_kv + KEYS_PER_CTA - 1) / KEYS_PER_CTA);
    for (int blk = blockIdx.x; blk < num_blocks; blk += gridDim.x) {
        const int r_base = blk * KEYS_PER_CTA + warp * KEYS_PER_WARP;
        const int idx_lo = r_base + g;
        const int idx_hi = r_base + g + 8;

        int row_lo = -1;
        int row_hi = -1;
        if (idx_lo < n_kv) {
            const int r = GATHER ? rows[idx_lo] : idx_lo;
            row_lo = (r >= 0 && r < n_rows) ? r : -1;
        }
        if (idx_hi < n_kv) {
            const int r = GATHER ? rows[idx_hi] : idx_hi;
            row_hi = (r >= 0 && r < n_rows) ? r : -1;
        }

        const block_q8_0 * K_lo = row_lo >= 0 ? (const block_q8_0 *) (K + (size_t) row_lo * nbk1) : nullptr;
        const block_q8_0 * K_hi = row_hi >= 0 ? (const block_q8_0 *) (K + (size_t) row_hi * nbk1) : nullptr;

        float acc[4][4];
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            acc[grp][0] = 0.0f;
            acc[grp][1] = 0.0f;
            acc[grp][2] = 0.0f;
            acc[grp][3] = 0.0f;
        }

#pragma unroll
        for (int ib = 0; ib < 4; ++ib) {
            int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            if (K_lo != nullptr) {
                const float dk_lo = __half2float(__ldg(&K_lo[ib].d));
                const int16_t lo_p0 = __ldg((const int16_t *) (K_lo[ib].qs + 2 * t));
                const int16_t lo_p1 = __ldg((const int16_t *) (K_lo[ib].qs + 8 + 2 * t));
                const int16_t lo_p2 = __ldg((const int16_t *) (K_lo[ib].qs + 16 + 2 * t));
                const int16_t lo_p3 = __ldg((const int16_t *) (K_lo[ib].qs + 24 + 2 * t));
                const int8_t * s0 = (const int8_t *) &lo_p0;
                const int8_t * s1 = (const int8_t *) &lo_p1;
                const int8_t * s2 = (const int8_t *) &lo_p2;
                const int8_t * s3 = (const int8_t *) &lo_p3;
                const half2 h0 = __floats2half2_rn(dk_lo * s0[0], dk_lo * s0[1]);
                const half2 h1 = __floats2half2_rn(dk_lo * s1[0], dk_lo * s1[1]);
                const half2 h2 = __floats2half2_rn(dk_lo * s2[0], dk_lo * s2[1]);
                const half2 h3 = __floats2half2_rn(dk_lo * s3[0], dk_lo * s3[1]);
                a0 = *((const int *) &h0);
                a2 = *((const int *) &h1);
                b0 = *((const int *) &h2);
                b2 = *((const int *) &h3);
            }
            if (K_hi != nullptr) {
                const float dk_hi = __half2float(__ldg(&K_hi[ib].d));
                const int16_t hi_p0 = __ldg((const int16_t *) (K_hi[ib].qs + 2 * t));
                const int16_t hi_p1 = __ldg((const int16_t *) (K_hi[ib].qs + 8 + 2 * t));
                const int16_t hi_p2 = __ldg((const int16_t *) (K_hi[ib].qs + 16 + 2 * t));
                const int16_t hi_p3 = __ldg((const int16_t *) (K_hi[ib].qs + 24 + 2 * t));
                const int8_t * s0 = (const int8_t *) &hi_p0;
                const int8_t * s1 = (const int8_t *) &hi_p1;
                const int8_t * s2 = (const int8_t *) &hi_p2;
                const int8_t * s3 = (const int8_t *) &hi_p3;
                const half2 h0 = __floats2half2_rn(dk_hi * s0[0], dk_hi * s0[1]);
                const half2 h1 = __floats2half2_rn(dk_hi * s1[0], dk_hi * s1[1]);
                const half2 h2 = __floats2half2_rn(dk_hi * s2[0], dk_hi * s2[1]);
                const half2 h3 = __floats2half2_rn(dk_hi * s3[0], dk_hi * s3[1]);
                a1 = *((const int *) &h0);
                a3 = *((const int *) &h1);
                b1 = *((const int *) &h2);
                b3 = *((const int *) &h3);
            }

#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                if (grp < n_groups) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(acc[grp][0]), "+f"(acc[grp][1]), "+f"(acc[grp][2]), "+f"(acc[grp][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(Qb0[grp][2 * ib + 0]), "r"(Qb1[grp][2 * ib + 0])
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(acc[grp][0]), "+f"(acc[grp][1]), "+f"(acc[grp][2]), "+f"(acc[grp][3])
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3),
                          "r"(Qb0[grp][2 * ib + 1]), "r"(Qb1[grp][2 * ib + 1])
                    );
                }
            }
        }

#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            if (grp < n_groups) {
                float r_lo = fmaxf(acc[grp][0], 0.0f) + fmaxf(acc[grp][1], 0.0f);
                float r_hi = fmaxf(acc[grp][2], 0.0f) + fmaxf(acc[grp][3], 0.0f);
                r_lo += __shfl_xor_sync(0xffffffff, r_lo, 1);
                r_hi += __shfl_xor_sync(0xffffffff, r_hi, 1);

                if ((t & 1) == 0) {
                    const int tok = 2 * grp + (t >> 1);
                    if (tok < n_batch) {
                        const char * m_base   = M + tok * nbm1;
                        float      * dst_base = (float *) ((char *) dst + tok * nb1);
                        if (idx_lo < n_kv) {
                            dst_base[idx_lo] = r_lo * w + lightning_indexer_mask(m_base, idx_lo, range);
                        }
                        if (idx_hi < n_kv) {
                            dst_base[idx_hi] = r_hi * w + lightning_indexer_mask(m_base, idx_hi, range);
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, M, dst, rows, n_kv, n_batch, n_rows, nb1, nbq1, nbq2, nbk1, nbm1, w, range);
    NO_DEVICE_CODE;
#endif
}

// tensor core tile kernel for 4 heads and F32 or Q8_0 keys: TOKENS_PER_BLOCK tokens x 4 heads give the rows of the Q tiles
// the Q fragments and weights stay in registers while the block loops over tiles of 64 keys
// Q is staged in the same shared memory as the two K tile slots
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, int TOKENS_PER_BLOCK, ggml_type TYPE_K>
__launch_bounds__(WARPS_PER_BLOCK * WARP_SIZE, 2)
static __global__ void lightning_indexer_kernel_tile_mma(
        const float * Q, const char * K, const float * W, const char * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        uint3 nem3_fd,
        float const_w,
        bool range
    ) {
    constexpr int MMA_DIM           = 16;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int N_EMBD_PADDED     = N_EMBD + 8;
    constexpr int N_Q_ROWS          = TOKENS_PER_BLOCK * N_HEAD;
    constexpr int N_Q_TILES         = N_Q_ROWS / MMA_DIM;
    constexpr int N_EMBD_TILES      = N_EMBD / MMA_DIM;
    constexpr int N_KV_TILES        = K_VECS_PER_BLOCK / MMA_DIM;
    // For tok=8/16: 2 Q-groups x 4 KV-warps (1 KV-tile/warp). For tok=32: 4 Q-groups x 2 KV-warps (2 KV-tiles/warp).
    constexpr int KV_WARP_GROUPS    = TOKENS_PER_BLOCK == 32 ? 2 : N_KV_TILES;
    constexpr int KV_TILES_PER_WARP = N_KV_TILES / KV_WARP_GROUPS;
    constexpr int Q_TILES_PER_WARP  = N_Q_TILES / (WARPS_PER_BLOCK / KV_WARP_GROUPS);

    static_assert(N_HEAD == 4 && (TOKENS_PER_BLOCK == 8 || TOKENS_PER_BLOCK == 16 || TOKENS_PER_BLOCK == 32), "expected 8, 16, or 32 tokens x 4 heads");
    static_assert(WARPS_PER_BLOCK == 8 && K_VECS_PER_BLOCK == 64 && N_KV_TILES == 4, "expected 8 warps covering 4 KV tiles");
    static_assert(N_EMBD % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(N_Q_ROWS <= 2 * K_VECS_PER_BLOCK, "q staging fits in 2-slot k_shared union");

    const int i_warp      = threadIdx.y;
    const int i_lane      = threadIdx.x;
    const int tid         = i_warp * WARP_SIZE + i_lane;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    __shared__ union {
        __align__(16) half q_shared[N_Q_ROWS][N_EMBD_PADDED];
        __align__(16) half k_shared[2][K_VECS_PER_BLOCK][N_EMBD_PADDED];
    } smem;
    __shared__ float w_shared[TOKENS_PER_BLOCK][N_HEAD];

    // Stage Q tile [N_Q_ROWS, 128] in half into smem.q_shared, packed as row = 4*tok + head
#pragma unroll 1
    for (int i = tid; i < N_Q_ROWS * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int row = i / (N_EMBD / 4);
        const int c4  = i % (N_EMBD / 4);
        const int t   = row / N_HEAD;
        const int h   = row % N_HEAD;
        half2 h2[2] = { make_half2(0.0f, 0.0f), make_half2(0.0f, 0.0f) };
        if (start_batch + t < n_batch) {
            const float4 v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + t)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            h2[0] = make_half2(v.x, v.y);
            h2[1] = make_half2(v.z, v.w);
        }
        ggml_cuda_memcpy_1<sizeof(h2)>(&smem.q_shared[row][c4 * 4], h2);
    }

    if (tid < TOKENS_PER_BLOCK * N_HEAD) {
        const int t = tid / N_HEAD;
        const int h = tid % N_HEAD;
        w_shared[t][h] = start_batch + t < n_batch ?
            (W ? ((const float *) ((const char *) W + (start_batch + t)*nbw1 + i_stream*nbw3))[h] : const_w) : 0.0f;
    }

    __syncthreads();

    const int th0 = (i_warp / KV_WARP_GROUPS) * Q_TILES_PER_WARP;
    const int kt0 = (i_warp % KV_WARP_GROUPS) * KV_TILES_PER_WARP;

    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    // Keep Q fragments and weights resident in registers across all K tiles visited by this CTA.
    ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq[Q_TILES_PER_WARP][N_EMBD_TILES];
#pragma unroll
    for (int qt = 0; qt < Q_TILES_PER_WARP; ++qt) {
#pragma unroll
        for (int et = 0; et < N_EMBD_TILES; ++et) {
            ggml_cuda_mma::load_ldmatrix(Aq[qt][et], (const half2 *) &smem.q_shared[(th0 + qt) * MMA_DIM][et * MMA_DIM], N_EMBD_PADDED / 2);
        }
    }

    const int g        = i_lane / 4; // 0..7; g & 3 == head 0..3
    const int head_loc = g & 3;
    const bool is_head0 = head_loc == 0;
    float w_reg[Q_TILES_PER_WARP][2];
#pragma unroll
    for (int qt = 0; qt < Q_TILES_PER_WARP; ++qt) {
        w_reg[qt][0] = w_shared[(th0 + qt) * 4 + (g >> 2)][head_loc];
        w_reg[qt][1] = w_shared[(th0 + qt) * 4 + ((g + 8) >> 2)][head_loc];
    }

    if constexpr (N_Q_ROWS > K_VECS_PER_BLOCK) {
        // q_shared overlaps both k_shared slots; ensure all warps finished LDSM before overwriting slot 0/1.
        __syncthreads();
    }

    const uint32_t i_stream_m = fastmodulo(i_stream, nem3_fd);
    const int num_kv_blocks = (int) ((n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK);

    // For N_Q_ROWS <= K_VECS_PER_BLOCK, start writing K into slot 1 to avoid a barrier after reading Q from slot 0.
    int buf = (N_Q_ROWS > K_VECS_PER_BLOCK) ? 0 : 1;
    for (int kv_blk = blockIdx.x; kv_blk < num_kv_blocks; kv_blk += gridDim.x, buf ^= 1) {
        const int start_kv = kv_blk * K_VECS_PER_BLOCK;

        // Stage K tile [64, 128] in half into smem.k_shared[buf]
#pragma unroll
        for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int r  = i / (N_EMBD / 4);
            const int c4 = i % (N_EMBD / 4);
            half2 h2[2] = { make_half2(0.0f, 0.0f), make_half2(0.0f, 0.0f) };
            if (start_kv + r < n_kv) {
                const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                h2[0] = make_half2(v.x, v.y);
                h2[1] = make_half2(v.z, v.w);
            }
            ggml_cuda_memcpy_1<sizeof(h2)>(&smem.k_shared[buf][r][c4 * 4], h2);
        }

        __syncthreads();

#pragma unroll 1
        for (int kw = 0; kw < KV_TILES_PER_WARP; ++kw) {
            const int kt = kt0 + kw;
            tile_qk Dqk[Q_TILES_PER_WARP];
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_ldmatrix(Bk, (const half2 *) &smem.k_shared[buf][kt * MMA_DIM][et * MMA_DIM], N_EMBD_PADDED / 2);
#pragma unroll
                for (int qt = 0; qt < Q_TILES_PER_WARP; ++qt) {
                    ggml_cuda_mma::mma(Dqk[qt], Aq[qt][et], Bk);
                }
            }

#pragma unroll
            for (int qt = 0; qt < Q_TILES_PER_WARP; ++qt) {
                // Pair adjacent columns (l0, l0+1): get_i(l0) == get_i(l0+1), get_j(l0+1) == get_j(l0) + 1 (even j0).
#pragma unroll
                for (int l0 = 0; l0 < tile_qk::ne; l0 += 2) {
                    const int half_idx = (l0 >> 1) & 1; // 0 -> rows 0..7 (g), 1 -> rows 8..15 (g+8)
                    const float wv = w_reg[qt][half_idx];
                    float s0 = fmaxf(Dqk[qt].x[l0 + 0], 0.0f) * wv;
                    float s1 = fmaxf(Dqk[qt].x[l0 + 1], 0.0f) * wv;
                    s0 += __shfl_xor_sync(0xffffffff, s0, 4);
                    s1 += __shfl_xor_sync(0xffffffff, s1, 4);
                    s0 += __shfl_xor_sync(0xffffffff, s0, 8);
                    s1 += __shfl_xor_sync(0xffffffff, s1, 8);
                    if (is_head0) {
                        const int tok_loc = (th0 + qt) * 4 + ((g + 8 * half_idx) >> 2);
                        const int i_batch = start_batch + tok_loc;
                        const int i_kv    = start_kv + kt * MMA_DIM + tile_qk::get_j(l0);
                        if (i_batch < n_batch && i_kv < n_kv) {
                            const char * m_base   = M + i_batch*nbm1 + i_stream_m*nbm3;
                            float      * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
                            const half * m_half = (const half *) m_base + i_kv;
                            if (!range && i_kv + 1 < n_kv && (((uintptr_t)(dst_base + i_kv) & 7u) == 0) && (((uintptr_t) m_half & 3u) == 0)) {
                                const float2 mv = __half22float2(*(const half2 *) m_half);
                                *(float2 *)(dst_base + i_kv) = make_float2(s0 + mv.x, s1 + mv.y);
                            } else {
                                dst_base[i_kv] = s0 + lightning_indexer_mask(m_base, i_kv, range);
                                if (i_kv + 1 < n_kv) {
                                    dst_base[i_kv + 1] = s1 + lightning_indexer_mask(m_base, i_kv + 1, range);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const char * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        uint3 nem3_fd,
        float const_w,
        bool range
    ) {

    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            (W ? ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : const_w) : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const uint32_t i_stream_m = fastmodulo(i_stream, nem3_fd);
    const char * m_base = M + i_batch*nbm1 + i_stream_m*nbm3;
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + lightning_indexer_mask(m_base, i_kv, range);
        }
    }
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3_fd,                                                                        \
            const_w, range                                                                  \
        );                                                                                  \
    } else

static void ggml_cuda_lightning_indexer_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool use_const_w, float const_w) {
    // the layers of a model share one FILL of the weights
    if (dst->src[2]->op == GGML_OP_FILL) {
        use_const_w = true;
        const_w     = ggml_get_op_params_f32(dst->src[2], 0);
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = use_const_w ? nullptr : (const float *) w->data;
    const char  *   m_d = (const char  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const uint3 nem3_fd = init_fastdiv_values(nem3);
    const bool  range   = m->type == GGML_TYPE_I32;

    if (n_embd == 128 && n_head == 4 && k->type == GGML_TYPE_Q8_0 && use_const_w && ggml_cuda_lightning_indexer_get_rows_supported(dst)) {
        const auto & dev = ggml_cuda_info().devices[device];
        constexpr int WARPS_PER_BLOCK  = 4;
        constexpr int K_VECS_PER_BLOCK = 64;
        const int num_blocks = (n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK;
        const dim3 block(WARP_SIZE, WARPS_PER_BLOCK);
        const dim3 grid(std::min(num_blocks, 4 * dev.nsm));

        lightning_indexer_kernel_gather_q8_0_ptx<false><<<grid, block, 0, ctx.stream()>>>(
            q_d, k_d, m_d, dst_d, nullptr, n_kv, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbm1, const_w, range);
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        if (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_Q8_0) {
            // the blocks of one token tile share K over a grid stride loop, a few blocks per SM balance the Q and K reads
            const int nsm = ggml_cuda_info().devices[device].nsm;
            auto launch_mma_type = [&](auto tokens_per_block, auto type_k, const int blocks_per_sm) {
                constexpr int       tokens = decltype(tokens_per_block)::value;
                constexpr ggml_type type   = decltype(type_k)::value;
                const int n_batch_blocks = (n_batch + tokens - 1) / tokens;
                const int n_kv_grid      = std::min(num_kv_blocks, std::max(1, blocks_per_sm * nsm / (n_batch_blocks * n_stream)));
                lightning_indexer_kernel_tile_mma<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, tokens, type>
                    <<<dim3(n_kv_grid, n_batch_blocks, n_stream), block, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv,
                    nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3,
                    nem3_fd, const_w, range);
            };
            auto launch_mma = [&](auto tokens_per_block, const int blocks_per_sm) {
                if (k->type == GGML_TYPE_F32) {
                    launch_mma_type(tokens_per_block, std::integral_constant<ggml_type, GGML_TYPE_F32>{}, blocks_per_sm);
                } else {
                    launch_mma_type(tokens_per_block, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, blocks_per_sm);
                }
            };
            if (n_batch >= 32) {
                launch_mma(std::integral_constant<int, 32>{}, 4);
            } else if (n_batch >= 16) {
                launch_mma(std::integral_constant<int, 16>{}, 6);
            } else {
                launch_mma(std::integral_constant<int, LIGHTNING_INDEXER_TILE_TOKENS>{}, 6);
            }
        } else {
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_lightning_indexer_impl(ctx, dst, false, 0.0f);
}

void ggml_cuda_lightning_indexer_const_w(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float const_w) {
    ggml_cuda_lightning_indexer_impl(ctx, dst, true, const_w);
}

void ggml_cuda_lightning_indexer_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * get_rows, bool copy_ids) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * m    = dst->src[3];
    const ggml_tensor * k    = get_rows->src[0];
    const ggml_tensor * ids  = get_rows->src[1];
    const float         w    = ggml_get_op_params_f32(dst->src[2], 0);
    const int32_t *     rows = (const int32_t *) ids->data;

    // The last layer can reuse the row indices for scores. Preserve them in the unused GET_ROWS output.
    if (copy_ids) {
        CUDA_CHECK(cudaMemcpyAsync(get_rows->data, ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToDevice, ctx.stream()));
        rows = (const int32_t *) get_rows->data;
    }

    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    constexpr int warps = 4;
    const int num_blocks = (int) ((ids->ne[0] + 63) / 64);
    const dim3 grid(std::min(num_blocks, 4 * dev.nsm));
    const dim3 block(WARP_SIZE, warps);

    lightning_indexer_kernel_gather_q8_0_ptx<true><<<grid, block, 0, ctx.stream()>>>(
        (const float *) q->data, (const char *) k->data, (const char *) m->data, (float *) dst->data, rows,
        ids->ne[0], q->ne[2], k->ne[1], dst->nb[1], q->nb[1], q->nb[2], k->nb[1], m->nb[1], w, false);
}

bool ggml_cuda_lightning_indexer_get_rows_supported(const ggml_tensor * dst) {
    return dst->ne[1] <= LIGHTNING_INDEXER_GATHER_TOKENS && dst->ne[2] == 1 && dst->ne[3] == 1;
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128 || neq1 != 4 || (m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_I32)) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch (k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}
