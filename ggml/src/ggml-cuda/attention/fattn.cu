#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "kv-window.cuh"

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33, const int nbatch_fa) {
    const half2 * __restrict__ mask   = mask_ptr;
    int         * __restrict__ KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    int thread_all_inf = 1;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }
        thread_all_inf = all_inf;

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    if (KV_max_sj < 0) {
        if (tid == 0) {
            KV_max[sequence*ne31 + jt] = 0;
        }
        return;
    }

    // Refine within the 256-column tile to nbatch_fa granularity so kernels with small nbatch_fa
    // (e.g. 32 on DKQ=256) skip trailing masked blocks without changing FATTN_KQ_STRIDE.
    int local_max = thread_all_inf ? 0 : (2*tid + 2);
    local_max = warp_reduce_max(local_max);
    if (tid % WARP_SIZE == 0) {
        buf_iw[tid / WARP_SIZE] = local_max;
    }
    __syncthreads();

    if (tid != 0) {
        return;
    }

    int tile_max = 0;
#pragma unroll
    for (int w = 0; w < (FATTN_KQ_STRIDE / 2) / WARP_SIZE; ++w) {
        tile_max = max(tile_max, buf_iw[w]);
    }
    const int step = (nbatch_fa > 0 && (FATTN_KQ_STRIDE % nbatch_fa) == 0) ? nbatch_fa : FATTN_KQ_STRIDE;
    const int rounded = ((tile_max + step - 1) / step) * step;
    KV_max[sequence*ne31 + jt] = KV_max_sj + rounded;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33, int nbatch_fa) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33, nbatch_fa);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t, int)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    const float  * __restrict__ VKQ_parts = VKQ_parts_ptr;
    const float2 * __restrict__ VKQ_meta  = VKQ_meta_ptr;
    float        * __restrict__ dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
template <int ncols1, bool oob, bool aligned, int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            uint32_t sel_l = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                const int w[4] = {tmp[q][l].x, tmp[q][l].y, tmp[q][l].z, tmp[q][l].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sel_l |= uint32_t((w[k] & 0x00007c00) != 0x00007c00) << (2*k + 0);
                    sel_l |= uint32_t((w[k] & 0x7c000000) != 0x7c000000) << (2*k + 1);
                }
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
}

template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                             flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const ggml_tensor * dst, const int ncols1, const int ncols2) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, 2*n_gather);
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];

    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 8) {
        if (Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static constexpr int ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(const int /*dkq*/) {
    return 8;
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    // the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(int(Q->ne[0]));

    // Minimize wasted compute vs. duplicate I/O for the mask:
    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * V    = dst->src[2];

    switch (Q->ne[0]) {
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)

    return nullptr;
}

// ============================================================================
// GQA-8 Q8_0 FlashAttention (D=256, ncols1=1, type_K=Q8_0, type_V=Q8_0, GQA%8==0)
// Two-phase optimization history (RTX 4070 sm_89, bench_fattn_gqa8, D=256, Q8_0, ne11=2048, gqa=8):
//   Baseline (flash_attn_ext_vec, ncols=1, 1 Q head/block, reads K/V 8x per token):
//     ntok=2: 41.39 us | ntok=4: 70.76 us | ntok=6: 95.34 us | ntok=8: 123.57 us (10 layers = 1.236 ms/r)
//   Phase 1 (high-level CUDA C++, GQA-8 scalar __dp4a + FMA, 255 regs + 236 B spills, commented below):
//     ntok=2: 41.18 us | ntok=4: 78.87 us | ntok=6: 111.51 us | ntok=8: 142.06 us (max_err=1.86e-08)
//
// static __global__ void fattn_gqa8_q8_0_phase1_cpp(...) {
//     // Quantize 8 Q heads to Q8_1 in SMEM; each warp loops over 16 KV rows:
//     //   for (int r = 0; r < 16; ++r)
//     //       for (int h = 0; h < 8; ++h)
//     //           scores[h][r] = warp_sum_32(kd0*Qd[h][0]*__dp4a(kv0,Qr[h][0],0) + ...);
//     //   for (int r = 0; r < 16; ++r)
//     //       for (int h = 0; h < 8; ++h)
//     //           for (int d = 0; d < 8; ++d) VKQ[h][d] = fmaf(P[h][r], vf[d], VKQ[h][d]);
// }
//
//   Phase 2 (active below): PTX sm_89 Tensor Core assembly (168 regs, 0 spills, 3 blocks/SM):
//     - mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 for Q*K^T (16 KV rows x 8 Q heads x 1 block_q8_0 per MMA)
//     - movmatrix.sync.aligned.m8n8.trans.b16 for zero-SMEM in-register P[16x8] -> B[8x16] transpose
//     - ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for P*V
//     ntok=2: 15.11 us (2.74x) | ntok=4: 20.22 us (3.50x) | ntok=6: 24.81 us (3.84x)
//     ntok=8: 29.06 us (4.25x vs baseline, 4.89x vs Phase 1, max_err=1.47e-05, 10 layers = 0.291 ms/r)
// ============================================================================
static __device__ __forceinline__ int fattn_gqa8_load_i32_u2(const void * ptr) {
    const uint16_t * p = (const uint16_t *) ptr;
    return (int) ((uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 16));
}

static __device__ __forceinline__ int fattn_gqa8_load_i32_q8_qs(const void * ptr, const int ib) {
    // When block_q8_0[0] is 4B-aligned, block_q8_0[ib].qs (offset 34*ib + 2) is 4B-aligned for odd ib.
    return (ib & 1) ? __ldg((const int *) ptr) : fattn_gqa8_load_i32_u2(ptr);
}

static __global__ __launch_bounds__(128, 3) void flash_attn_ext_vec_gqa8_q8_0_ptx(
        const float   * __restrict__ Q_ptr,
        const char    * __restrict__ K_ptr,
        const char    * __restrict__ V_ptr,
        const half    * __restrict__ mask_ptr,
        const float   * __restrict__ sinks_ptr,
        const int     * __restrict__ KV_max_ptr,
        const int32_t * __restrict__ KV_rows_ptr,
        float         * __restrict__ dst_ptr,
        float2        * __restrict__ meta_ptr,
        const float   scale,
        const int     ne02,
        const int     sq2,
        const int     sq3,
        const int     ne11,
        const int     ne12,
        const int     gqa_ratio,
        const int     ntiles_z_gqa,
        const int64_t s11,
        const int64_t s12,
        const int64_t s13,
        const int64_t s21,
        const int64_t s22,
        const int64_t s23,
        const int     ne33,
        const int64_t s33) {
#if defined(__CUDA_ARCH__)
    constexpr int D_HEAD        = 256;
    constexpr int N_BLK         = D_HEAD / QK8_0; // 8
    constexpr int GQA           = 8;
    constexpr int nwarps        = 4;
    constexpr int nthreads      = 128;
    constexpr int ROWS_PER_WARP = 16;
    constexpr int ROWS_PER_CTA  = nwarps * ROWS_PER_WARP; // 64

    const int z_per_seq = ntiles_z_gqa * ne12;
    const int sequence  = blockIdx.z / z_per_seq;
    const int rem       = blockIdx.z - sequence * z_per_seq;
    const int kv_head   = rem / ntiles_z_gqa;
    const int gqa_tile  = rem - kv_head * ntiles_z_gqa;
    const int head0     = kv_head * gqa_ratio + gqa_tile * GQA;

    const float   * Q_base   = Q_ptr + (size_t) sequence * sq3 + (size_t) head0 * sq2;
    const char    * K        = K_ptr + (int64_t) sequence * s13 + (int64_t) kv_head * s12;
    const char    * V        = V_ptr + (int64_t) sequence * s23 + (int64_t) kv_head * s22;
    const half    * mask_seq = mask_ptr ? (mask_ptr + (size_t) (sequence % ne33) * s33) : nullptr;
    const int32_t * rows     = KV_rows_ptr ? (KV_rows_ptr + (size_t) sequence * ne11) : nullptr;
    const int       k_max    = KV_max_ptr ? KV_max_ptr[sequence] : ne11;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    __shared__ union {
        struct {
            int   Q_i32[GQA][64];
            float Q_d[GQA][8];
            alignas(16) half V_tile[nwarps][16][40]; // stride 40 half (80 B): 16B-aligned, 0 bank conflicts for ldmatrix
        } work;
        struct {
            float red[nwarps][2][D_HEAD]; // 8 KiB
            float max_w[GQA][nwarps];
            float sum_w[GQA][nwarps];
        } out;
    } smem;

#pragma unroll
    for (int h = warp; h < GQA; h += nwarps) {
        const float * Qh = Q_base + (size_t) h * sq2;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int i = c * 32 + lane;
            float vals[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                vals[l] = scale * Qh[4 * i + l];
            }
            float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
            for (int m = 4; m > 0; m >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, m));
            }
            const float d = amax / 127.0f;
            int q32 = 0;
            int8_t * q8 = (int8_t *) &q32;
            if (d != 0.0f) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    q8[l] = (int8_t) roundf(vals[l] / d);
                }
            }
            smem.work.Q_i32[h][i] = q32;
            if ((i & 7) == 0) {
                smem.work.Q_d[h][i >> 3] = d;
            }
        }
    }
    __syncthreads();

    int   Q_b0[N_BLK], Q_b1[N_BLK];
    float dQ0[N_BLK],  dQ1[N_BLK];
#pragma unroll
    for (int ib = 0; ib < N_BLK; ++ib) {
        Q_b0[ib] = smem.work.Q_i32[g][ib * 8 + t];
        Q_b1[ib] = smem.work.Q_i32[g][ib * 8 + 4 + t];
        dQ0[ib]  = smem.work.Q_d[2 * t + 0][ib];
        dQ1[ib]  = smem.work.Q_d[2 * t + 1][ib];
    }

    float VKQ[16][4];
#pragma unroll
    for (int ti = 0; ti < 16; ++ti) {
        VKQ[ti][0] = 0.0f;
        VKQ[ti][1] = 0.0f;
        VKQ[ti][2] = 0.0f;
        VKQ[ti][3] = 0.0f;
    }

    float KQ_max0 = -FLT_MAX / 2.0f;
    float KQ_max1 = -FLT_MAX / 2.0f;
    float KQ_sum0 = 0.0f;
    float KQ_sum1 = 0.0f;

    const int ld_r      = lane & 15;
    const int ld_c_sub0 = (lane >> 4) * 8;
    const int ld_c_sub1 = 16 + (lane >> 4) * 8;
    const uint32_t smem_v_sub0 = (uint32_t) __cvta_generic_to_shared(&smem.work.V_tile[warp][ld_r][ld_c_sub0]);
    const uint32_t smem_v_sub1 = (uint32_t) __cvta_generic_to_shared(&smem.work.V_tile[warp][ld_r][ld_c_sub1]);

    const int v_row_l = lane >> 1; // 0..15
    const int v_half  = lane & 1;  // 0 or 1

    for (int k0 = blockIdx.y * ROWS_PER_CTA; k0 < k_max; k0 += gridDim.y * ROWS_PER_CTA) {
        const int r_base = k0 + warp * ROWS_PER_WARP;
        if (r_base >= k_max) {
            break;
        }

        const int   idx_lo = r_base + g;
        const int   idx_hi = r_base + g + 8;
        const float m_lo   = (idx_lo < k_max) ? (mask_seq ? __half2float(mask_seq[idx_lo]) : 0.0f) : -INFINITY;
        const float m_hi   = (idx_hi < k_max) ? (mask_seq ? __half2float(mask_seq[idx_hi]) : 0.0f) : -INFINITY;
        if (!__any_sync(0xffffffff, (m_lo != -INFINITY) || (m_hi != -INFINITY))) {
            continue;
        }

        const int row_lo = (idx_lo < k_max) ? (rows ? max(rows[idx_lo], 0) : idx_lo) : 0;
        const int row_hi = (idx_hi < k_max) ? (rows ? max(rows[idx_hi], 0) : idx_hi) : 0;
        const block_q8_0 * K_lo = (const block_q8_0 *) (K + (int64_t) row_lo * s11);
        const block_q8_0 * K_hi = (const block_q8_0 *) (K + (int64_t) row_hi * s11);

        // 1) Q * K^T via 8x PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int ib = 0; ib < N_BLK; ++ib) {
            const int a0 = fattn_gqa8_load_i32_q8_qs(K_lo[ib].qs + 4 * t,      ib);
            const int a2 = fattn_gqa8_load_i32_q8_qs(K_lo[ib].qs + 16 + 4 * t, ib);
            const int a1 = fattn_gqa8_load_i32_q8_qs(K_hi[ib].qs + 4 * t,      ib);
            const int a3 = fattn_gqa8_load_i32_q8_qs(K_hi[ib].qs + 16 + 4 * t, ib);
            const float dK_lo = __half2float(__ldg(&K_lo[ib].d));
            const float dK_hi = __half2float(__ldg(&K_hi[ib].d));

            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(Q_b0[ib]), "r"(Q_b1[ib])
            );
            s0 = fmaf(float(c0), dK_lo * dQ0[ib], s0);
            s1 = fmaf(float(c1), dK_lo * dQ1[ib], s1);
            s2 = fmaf(float(c2), dK_hi * dQ0[ib], s2);
            s3 = fmaf(float(c3), dK_hi * dQ1[ib], s3);
        }

        s0 = (m_lo == -INFINITY) ? -INFINITY : (s0 + m_lo);
        s1 = (m_lo == -INFINITY) ? -INFINITY : (s1 + m_lo);
        s2 = (m_hi == -INFINITY) ? -INFINITY : (s2 + m_hi);
        s3 = (m_hi == -INFINITY) ? -INFINITY : (s3 + m_hi);

        // 2) Online softmax across the 16 KV rows for heads (2*t) and (2*t + 1)
        float tile_max0 = fmaxf(s0, s2) + FATTN_KQ_MAX_OFFSET;
        float tile_max1 = fmaxf(s1, s3) + FATTN_KQ_MAX_OFFSET;
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, off));
            tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, off));
        }

        const float new_max0 = fmaxf(KQ_max0, tile_max0);
        const float new_max1 = fmaxf(KQ_max1, tile_max1);
        const float scale0   = expf(KQ_max0 - new_max0);
        const float scale1   = expf(KQ_max1 - new_max1);
        KQ_max0 = new_max0;
        KQ_max1 = new_max1;

        const float p0 = (m_lo == -INFINITY) ? 0.0f : expf(s0 - KQ_max0);
        const float p1 = (m_lo == -INFINITY) ? 0.0f : expf(s1 - KQ_max1);
        const float p2 = (m_hi == -INFINITY) ? 0.0f : expf(s2 - KQ_max0);
        const float p3 = (m_hi == -INFINITY) ? 0.0f : expf(s3 - KQ_max1);

        float sum0 = p0 + p2;
        float sum1 = p1 + p3;
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            sum0 += __shfl_xor_sync(0xffffffff, sum0, off);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, off);
        }
        KQ_sum0 = KQ_sum0 * scale0 + sum0;
        KQ_sum1 = KQ_sum1 * scale1 + sum1;

#pragma unroll
        for (int ti = 0; ti < 16; ++ti) {
            VKQ[ti][0] *= scale0;
            VKQ[ti][1] *= scale1;
            VKQ[ti][2] *= scale0;
            VKQ[ti][3] *= scale1;
        }

        const half2 p_lo_h2 = __floats2half2_rn(p0, p1);
        const half2 p_hi_h2 = __floats2half2_rn(p2, p3);
        int pb0, pb1;
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb0) : "r"(*((const int *) &p_lo_h2)));
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb1) : "r"(*((const int *) &p_hi_h2)));

        // 3) P * V via STS.128 + ldmatrix.trans + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        const int  v_r_idx = r_base + v_row_l;
        const bool v_valid = (v_r_idx < k_max) && (mask_seq == nullptr || __half2float(mask_seq[v_r_idx]) != -INFINITY);
        const int  v_row_g = v_valid ? (rows ? max(rows[v_r_idx], 0) : v_r_idx) : 0;
        const block_q8_0 * V_row_ptr = (const block_q8_0 *) (V + (int64_t) v_row_g * s21);

#pragma unroll
        for (int ib = 0; ib < N_BLK; ++ib) {
            int4 * dst4 = (int4 *) (&smem.work.V_tile[warp][v_row_l][v_half * 16]);
            if (v_valid) {
                const float vd = __half2float(__ldg(&V_row_ptr[ib].d));
                const int8_t * qs_p = V_row_ptr[ib].qs + v_half * 16;
                const int w0 = fattn_gqa8_load_i32_q8_qs(qs_p + 0,  ib);
                const int w1 = fattn_gqa8_load_i32_q8_qs(qs_p + 4,  ib);
                const int w2 = fattn_gqa8_load_i32_q8_qs(qs_p + 8,  ib);
                const int w3 = fattn_gqa8_load_i32_q8_qs(qs_p + 12, ib);
                const int8_t * q0 = (const int8_t *) &w0;
                const int8_t * q1 = (const int8_t *) &w1;
                const int8_t * q2 = (const int8_t *) &w2;
                const int8_t * q3 = (const int8_t *) &w3;

                const half2 h0 = __floats2half2_rn(vd * float(q0[0]), vd * float(q0[1]));
                const half2 h1 = __floats2half2_rn(vd * float(q0[2]), vd * float(q0[3]));
                const half2 h2 = __floats2half2_rn(vd * float(q1[0]), vd * float(q1[1]));
                const half2 h3 = __floats2half2_rn(vd * float(q1[2]), vd * float(q1[3]));
                const half2 h4 = __floats2half2_rn(vd * float(q2[0]), vd * float(q2[1]));
                const half2 h5 = __floats2half2_rn(vd * float(q2[2]), vd * float(q2[3]));
                const half2 h6 = __floats2half2_rn(vd * float(q3[0]), vd * float(q3[1]));
                const half2 h7 = __floats2half2_rn(vd * float(q3[2]), vd * float(q3[3]));
                dst4[0] = make_int4(*((const int *) &h0), *((const int *) &h1), *((const int *) &h2), *((const int *) &h3));
                dst4[1] = make_int4(*((const int *) &h4), *((const int *) &h5), *((const int *) &h6), *((const int *) &h7));
            } else {
                dst4[0] = make_int4(0, 0, 0, 0);
                dst4[1] = make_int4(0, 0, 0, 0);
            }
            __syncwarp();

            {
                int a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(a0), "=r"(a2), "=r"(a1), "=r"(a3) : "r"(smem_v_sub0));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(VKQ[2 * ib + 0][0]), "+f"(VKQ[2 * ib + 0][1]),
                      "+f"(VKQ[2 * ib + 0][2]), "+f"(VKQ[2 * ib + 0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1)
                );
            }
            {
                int a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(a0), "=r"(a2), "=r"(a1), "=r"(a3) : "r"(smem_v_sub1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(VKQ[2 * ib + 1][0]), "+f"(VKQ[2 * ib + 1][1]),
                      "+f"(VKQ[2 * ib + 1][2]), "+f"(VKQ[2 * ib + 1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1)
                );
            }
            __syncwarp();
        }
    }

    // Reduce across the 4 warps via smem.out (2 heads at a time)
    __syncthreads();
    if (g == 0) {
        smem.out.max_w[2 * t + 0][warp] = KQ_max0;
        smem.out.max_w[2 * t + 1][warp] = KQ_max1;
    }
    __syncthreads();

    float km0 = fmaxf(fmaxf(smem.out.max_w[2 * t + 0][0], smem.out.max_w[2 * t + 0][1]),
                      fmaxf(smem.out.max_w[2 * t + 0][2], smem.out.max_w[2 * t + 0][3]));
    float km1 = fmaxf(fmaxf(smem.out.max_w[2 * t + 1][0], smem.out.max_w[2 * t + 1][1]),
                      fmaxf(smem.out.max_w[2 * t + 1][2], smem.out.max_w[2 * t + 1][3]));
    if (sinks_ptr && blockIdx.y == 0) {
        km0 = fmaxf(km0, sinks_ptr[head0 + 2 * t + 0]);
        km1 = fmaxf(km1, sinks_ptr[head0 + 2 * t + 1]);
    }
    const float sc0 = expf(KQ_max0 - km0);
    const float sc1 = expf(KQ_max1 - km1);
    if (g == 0) {
        smem.out.sum_w[2 * t + 0][warp] = KQ_sum0 * sc0;
        smem.out.sum_w[2 * t + 1][warp] = KQ_sum1 * sc1;
    }
    __syncthreads();

#pragma unroll
    for (int ht = 0; ht < 4; ++ht) {
        if (t == ht) {
#pragma unroll
            for (int ti = 0; ti < 16; ++ti) {
                smem.out.red[warp][0][16 * ti + g]     = VKQ[ti][0] * sc0;
                smem.out.red[warp][1][16 * ti + g]     = VKQ[ti][1] * sc1;
                smem.out.red[warp][0][16 * ti + g + 8] = VKQ[ti][2] * sc0;
                smem.out.red[warp][1][16 * ti + g + 8] = VKQ[ti][3] * sc1;
            }
        }
        __syncthreads();

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int h = 2 * ht + p;
            float km_h = fmaxf(fmaxf(smem.out.max_w[h][0], smem.out.max_w[h][1]),
                               fmaxf(smem.out.max_w[h][2], smem.out.max_w[h][3]));
            float tot_sum = smem.out.sum_w[h][0] + smem.out.sum_w[h][1] +
                            smem.out.sum_w[h][2] + smem.out.sum_w[h][3];
            if (sinks_ptr && blockIdx.y == 0) {
                const float sink_h = sinks_ptr[head0 + h];
                km_h = fmaxf(km_h, sink_h);
                tot_sum += expf(sink_h - km_h);
            }
#pragma unroll
            for (int i0 = 0; i0 < D_HEAD; i0 += nthreads) {
                float val = smem.out.red[0][p][i0 + tid] + smem.out.red[1][p][i0 + tid] +
                            smem.out.red[2][p][i0 + tid] + smem.out.red[3][p][i0 + tid];
                if (gridDim.y == 1) {
                    val = fattn_normalize(val, tot_sum);
                }
                dst_ptr[(((size_t) sequence * ne02 + head0 + h) * gridDim.y + blockIdx.y) * D_HEAD + i0 + tid] = val;
            }
            if (gridDim.y != 1 && tid == 0) {
                meta_ptr[((size_t) sequence * ne02 + head0 + h) * gridDim.y + blockIdx.y] = make_float2(km_h, tot_sum);
            }
        }
        if (ht < 3) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr,
        dst_ptr, meta_ptr, scale, ne02, sq2, sq3, ne11, ne12, gqa_ratio, ntiles_z_gqa,
        s11, s12, s13, s21, s22, s23, ne33, s33);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_flash_attn_ext_vec_gqa8_q8_0_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 || Q->ne[1] != 1) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(block_q8_0) || V->nb[0] != sizeof(block_q8_0)) {
        return false;
    }
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1)) {
        return false;
    }
    const int gqa_ratio = (int) (Q->ne[2] / K->ne[2]);
    if (Q->ne[2] % K->ne[2] != 0 || gqa_ratio < 8 || gqa_ratio % 8 != 0) {
        return false;
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int id = ggml_cuda_get_device();
    const auto & dev = ggml_cuda_info().devices[id];

    // Require 4B alignment of K/V rows so odd block_q8_0.qs offsets are 4B-aligned at compile time.
    const uintptr_t kv_align_mask = (uintptr_t) K->data | (uintptr_t) V->data |
                                    (uintptr_t) K->nb[1] | (uintptr_t) K->nb[2] | (uintptr_t) K->nb[3] |
                                    (uintptr_t) V->nb[1] | (uintptr_t) V->nb[2] | (uintptr_t) V->nb[3];
    if ((kv_align_mask & 3u) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1];
    if (n_kv_cols <= 0) {
        return false;
    }

    ggml_cuda_pool_alloc<int> KV_max(pool);
    const bool scan_mask = mask != nullptr && mask->ne[2] == 1 && mask->ne[1] >= 1 &&
                           n_kv_cols % FATTN_KQ_STRIDE == 0 && (Q->ne[3] > 1 || kv_rows != nullptr);
    if (scan_mask) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);
        const dim3 blocks_num_KV_max(1, (unsigned) Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE / 2, 1, 1);
        const int iter_k = (int) (n_kv_cols / FATTN_KQ_STRIDE);
        KV_max.alloc((size_t) Q->ne[3]);
        const ggml_cuda_kernel_launch_params lp_mask(blocks_num_KV_max, block_dim_KV_max, 0, stream);
        launch_fattn_mask_to_KV_max<1>(lp_mask, (const half2 *) mask->data, KV_max.ptr,
            iter_k, s31, init_fastdiv_values((uint32_t) mask->ne[3]), s33, 64);
        CUDA_CHECK(cudaGetLastError());
    }

    const int ntiles_z_gqa = gqa_ratio / 8;
    const int ntiles_z     = ntiles_z_gqa * (int) K->ne[2] * (int) Q->ne[3];
    const int ntiles_kv    = (int) ((n_kv_cols + 63) / 64);

    int max_blocks_per_sm = 3;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, flash_attn_ext_vec_gqa8_q8_0_ptx, 128, 0));
    const int blocks_1wave = dev.nsm * std::max(1, max_blocks_per_sm);

    // Pick split-K so total blocks fit cleanly in 1 full GPU wave (avoids wave tail overhead).
    int parallel_blocks = std::max(1, blocks_1wave / std::max(1, ntiles_z));
    parallel_blocks = std::min(parallel_blocks, ntiles_kv);
    parallel_blocks = std::min(parallel_blocks, 32);

    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);
    if (parallel_blocks > 1) {
        dst_tmp.alloc((size_t) parallel_blocks * ggml_nelements(dst));
        dst_tmp_meta.alloc((size_t) parallel_blocks * ggml_nrows(dst));
    }

    const int64_t s13 = kv_rows ? 0 : (int64_t) K->nb[3];
    const int64_t s23 = kv_rows ? 0 : (int64_t) V->nb[3];

    const dim3 grid(1, (unsigned) parallel_blocks, (unsigned) ntiles_z);
    const dim3 block(32, 4, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
    ggml_cuda_kernel_launch(flash_attn_ext_vec_gqa8_q8_0_ptx, lp,
        (const float *) Q->data,
        (const char *)  K->data,
        (const char *)  V->data,
        mask    ? (const half *)    mask->data    : nullptr,
        sinks   ? (const float *)   sinks->data   : nullptr,
        KV_max.ptr,
        kv_rows ? (const int32_t *) kv_rows->data : nullptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) dst->data,
        dst_tmp_meta.ptr,
        scale,
        (int) Q->ne[2],
        (int) (Q->nb[2] / sizeof(float)),
        (int) (Q->nb[3] / sizeof(float)),
        (int) n_kv_cols,
        (int) K->ne[2],
        gqa_ratio,
        ntiles_z_gqa,
        (int64_t) K->nb[1], (int64_t) K->nb[2], s13,
        (int64_t) V->nb[1], (int64_t) V->nb[2], s23,
        mask ? (int) mask->ne[3] : 1,
        mask ? (int64_t) (mask->nb[3] / sizeof(half)) : 0);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 block_dim_combine(256, 1, 1);
        const dim3 blocks_num_combine((unsigned) Q->ne[1], (unsigned) Q->ne[2], (unsigned) Q->ne[3]);
        const size_t nbytes_shared_combine = (size_t) parallel_blocks * sizeof(float2);
        const ggml_cuda_kernel_launch_params lp_comb(blocks_num_combine, block_dim_combine, nbytes_shared_combine, stream);
        launch_fattn_combine_results<256>(lp_comb, dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);

    ggml_cuda_kv_window * window = ggml_cuda_kv_window_of(K);
    if (window && ggml_cuda_kv_window_supports(dst)) {
        ggml_tensor attn  = *dst;
        ggml_tensor K_win = *K;
        ggml_tensor V_win = *V;
        ggml_tensor rows  = *dst->src[5];
        ggml_cuda_pool_alloc<int32_t> rows_buf(ctx.pool(), ggml_nelements(&rows));
        rows.data = rows_buf.ptr;
        ggml_cuda_kv_window_load(window, ctx, dst, &K_win, &V_win, &rows);
        attn.src[1] = &K_win;
        attn.src[2] = &V_win;
        attn.src[5] = &rows;
        if (ggml_cuda_flash_attn_ext_vec_gqa8_q8_0_try(ctx, &attn)) {
            return;
        }
        vec_case(ctx, &attn);
        return;
    }
    if (ggml_cuda_flash_attn_ext_vec_gqa8_q8_0_try(ctx, dst)) {
        return;
    }
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types supported by FlashAttention (Q8_0 in-place via vec kernel, F16/F32/BF16 via F16):
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const ggml_tensor * dst) {

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (ggml_flash_attn_ext_has_bias(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    if ((K->ne[0] != 128 && K->ne[0] != 256) || V->ne[0] != K->ne[0]) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!mask) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized K/V in place, the MMA kernel would convert the whole cache to f16
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const bool can_use_vector_kernel = K->ne[1] % FATTN_KQ_STRIDE == 0;

    // Use tensor cores when available:
    if (can_use_vector_kernel) {
        const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

        // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
        const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
            (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
            ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
            ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(dst, 1, 8);
        if (!quantized) {
            if (!sparse_decode && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                    !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                return BEST_FATTN_KERNEL_VEC;
            }
        } else if (!sparse_decode) {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        if (!gqa_opt_applies && Q->ne[1] == 1) {
            return BEST_FATTN_KERNEL_VEC;
        }
    }
    return BEST_FATTN_KERNEL_MMA_F16;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    switch (ggml_cuda_get_best_fattn_kernel(dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(dst) != BEST_FATTN_KERNEL_NONE;
}
