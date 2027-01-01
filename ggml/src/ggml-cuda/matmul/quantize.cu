#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "quantize.cuh"
#include "convert.cuh"
#include <cstdint>

struct alignas(4) mmq_i8x4 { int8_t x, y, z, w; };
static_assert(sizeof(mmq_i8x4) == 4);

mmq_q8_1_ds_layout mmq_get_q8_1_ds_layout(const ggml_type type_x) {
    switch (type_x) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        default:
            GGML_ABORT("fatal error");
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename src_t>
static __device__ __forceinline__ float4 quantize_load4(const src_t * x, const int64_t i) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename src_t>
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const src_t * x_ptr, void * vy_ptr,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    const src_t * __restrict__ x  = x_ptr;
    void        * __restrict__ vy = vy_ptr;
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    const float xi = i0 < ne00 ? ggml_cuda_cast<float>(x[i03*s03 + i02*s02 + i01*s01 + i00]) : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
}

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool scatter>
static __global__ void quantize_mmq_q8_1(
        const src_t * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2, const int n_expert_used) {

    constexpr int vals_per_scale = 32;
    constexpr int vals_per_sum   = 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;

    int64_t base_idx;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3*s03 + i2*s02 + i01*s01;
    }

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs     = i0 % QK8_1_MMQ; // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? quantize_load4(x, (base_idx + i00)/4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }

        sum = d * float(sum_q);
    }

    // write the block once (normal) or to each of the token's compact rows (scatter)
    const int nwrite = scatter ? n_expert_used : 1;
#pragma unroll
    for (int slot = 0; slot < nwrite; ++slot) {
        int64_t ib;
        if constexpr (scatter) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            ib = k_block*ne1 + i;
        } else {
            const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
            ib = ib0 + k_block*ne1 + blockIdx.x;
        }

        // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
        ggml_cuda_memcpy_1<4>(y[ib].qs + iqs, &q);

        if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                y[ib].ds4[iqs/32] = make_half2(d, sum);
            } else {
                y[ib].d4[iqs/32]  = d;
            }
        }
    }
    GGML_UNUSED(n_expert_used);
}

// calls launch with x as const float * or const nv_bfloat16 *, the src1 types that the quantize kernels read
template <typename F>
static void quantize_launch_typed(const void * x, const ggml_type type_src1, const F & launch) {
    if (type_src1 == GGML_TYPE_BF16) {
        launch((const nv_bfloat16 *) x);
    } else {
        GGML_ASSERT(type_src1 == GGML_TYPE_F32);
        launch((const float *) x);
    }
}

template <typename src_t>
static void quantize_row_q8_1_cuda(
        const src_t * x, void * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    ggml_cuda_kernel_launch(quantize_q8_1<src_t>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
}

void quantize_row_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_row_q8_1_cuda(x_t, vy, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}

template <typename src_t>
static void quantize_mmq_q8_1_cuda(
        const src_t * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_mmq_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_q8_1_cuda(x_t, ids, vy, type_src0, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}

// Stores the 4 values xi of a thread, values [iu, iu + 4) of column g in a unit of 256 values, in the column group yg of the unit, see quantize.cuh for the layouts.
template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d*warp_reduce_sum<8, true>(q.x + q.y + q.z + q.w);
    }

    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    int32_t q4;
    memcpy(&q4, &q, sizeof(q4));
    const int q_y = __shfl_down_sync(0xffffffffu, q4, 4);
    const int q_z = __shfl_down_sync(0xffffffffu, q4, 8);
    const int q_w = __shfl_down_sync(0xffffffffu, q4, 12);
    if ((iu & 48) == 0) {
        yg[(s/2)*WARP_SIZE + 4*g + (k % 16)/4] = make_int4(q4, q_y, q_z, q_w);
    }
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

// Each thread quantizes 4 values of one column, see quantize.cuh for the layouts.
template <typename src_t, mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_few_q8_1(
        const src_t * x_ptr, void * vy_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
    const src_t * __restrict__ x  = x_ptr;
    int4        * __restrict__ vy = (int4 *) vy_ptr;
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne00) {
        return;
    }

    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((int) blockIdx.x < ne1) {
        const src_t * xc = x + i3*s03 + i2*s02 + blockIdx.x*s01;
        xi = quantize_load4(xc + i0, 0);
    }

    const int g = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout>(xi, yg, i0 % QK_K, g);
}

// MUL_MAT_ID: block x is the (token, slot) entry, ids are as in mm_ids_helper. Each block finds the pair of its entry in shared memory, block (0, 0) also writes all pairs.
// A skipped slot has no pair, its dst row is zeroed here.
// Entry rank r = number of earlier tokens with the same expert, pair = first pair of the expert + r/MMQ_FEW_NCOLS, column = r % MMQ_FEW_NCOLS.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, ggml_type type_dst>
static __global__ void quantize_mmq_few_id_q8_1(
        const src_t * x_ptr, const int32_t * ids, void * vy_ptr, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int ne11, const int n_experts, const int n_expert_used, const int64_t si1, const int npairs_max,
        ggml_cuda_float_type_t<type_dst> * dst, const int nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    // per expert: bit t set if token t uses it and the index of its first pair; then the total number of pairs
    extern __shared__ unsigned int data_mmq_few_id[];
    unsigned int * tokens = data_mmq_few_id;
    int          * pair0  = (int *) (tokens + n_experts);
    int          & npairs = pair0[n_experts];

    const src_t * __restrict__ x  = x_ptr;
    int4        * __restrict__ vy = (int4 *) vy_ptr;

    const int nentries = gridDim.x;
    auto expert_of = [&](const int i) {
        const int e = ids[(i / n_expert_used)*si1 + i % n_expert_used];
        return e >= 0 && e < n_experts ? e : -1; // other ids skip the slot
    };

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        tokens[e] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
        const int e = expert_of(i);
        if (e >= 0) {
            atomicOr(&tokens[e], 1u << (i / n_expert_used));
        }
    }
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        const int per_lane = (n_experts + WARP_SIZE - 1) / WARP_SIZE;
        const int e0       = min(int(threadIdx.x)*per_lane, n_experts);
        const int e1       = min(e0 + per_lane, n_experts);
        int n = 0;
        for (int e = e0; e < e1; ++e) {
            n += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        int p = warp_prefix_inclusive_sum<int>(n) - n;
        for (int e = e0; e < e1; ++e) {
            pair0[e] = p;
            p += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        if (threadIdx.x == WARP_SIZE - 1) {
            npairs = p;
        }
    }
    __syncthreads();

    auto rank = [&](const int i, const int e) {
        return __popc(tokens[e] & ((1u << (i / n_expert_used)) - 1u));
    };

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
            const int e = expert_of(i);
            if (e < 0) {
                continue;
            }
            const int r = rank(i, e);
            int * pair = pairs + (pair0[e] + r/MMQ_FEW_NCOLS)*MMQ_FEW_PAIR_INTS;
            pair[2 + r % MMQ_FEW_NCOLS] = i;
            if (r % MMQ_FEW_NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(__popc(tokens[e]) - r, MMQ_FEW_NCOLS);
            }
        }
        for (int p = npairs + threadIdx.x; p < npairs_max; p += blockDim.x) {
            pairs[p*MMQ_FEW_PAIR_INTS + 1] = 0;
        }
    }

    const int     e  = expert_of(blockIdx.x);
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    const int     it = blockIdx.x / n_expert_used;
    const int     is = blockIdx.x % n_expert_used;
    if (e < 0 && blockIdx.y == 0) {
        dst_t * dst_row = dst + it*stride_col_dst + is*stride_channel_dst;
        for (int i = threadIdx.x; i < nrows_dst; i += blockDim.x) {
            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
        }
    }
    if (e < 0 || i0 >= ne00) {
        return;
    }
    const float4 xi = quantize_load4(x + it*s12 + (is % ne11)*s11 + i0, 0);

    const int r = rank(blockIdx.x, e);
    int4 * yg = vy + (int64_t(pair0[e] + r/MMQ_FEW_NCOLS)*(ne00/QK_K) + i0/QK_K)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout>(xi, yg, i0 % QK_K, r % MMQ_FEW_NCOLS);
}

// MUL_MAT_ID with the layout of quantize_mmq_few_id_q8_1, but the rank r of an entry is the number of earlier entries with the same expert, so repeated ids in a token are allowed.
// Each block counts the entries per expert in a hash table in shared memory, its size does not depend on n_experts. Block (x, 0) writes the pair data of entry x.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, ggml_type type_dst>
static __global__ void quantize_mmq_few_id_q8_1_hash(
        const src_t * x_ptr, const int32_t * ids, void * vy_ptr, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int ne11, const int n_experts, const uint3 n_expert_used, const int64_t si1, const int npairs_max, const int table_bits,
        ggml_cuda_float_type_t<type_dst> * dst, const int nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int nwarps = CUDA_QUANTIZE_BLOCK_SIZE_MMQ / WARP_SIZE;
    constexpr int nload  = 2;
    extern __shared__ unsigned int table[]; // (expert + 1) << MMQ_FEW_ID_KEY_SHIFT | number of entries, 0 for an empty slot
    __shared__ int2 partial[nwarps];

    const src_t * __restrict__ x  = x_ptr;
    int4        * __restrict__ vy = (int4 *) vy_ptr;

    const int nentries = gridDim.x;
    auto expert_of = [&](const int i) {
        const uint2 ts = fast_div_modulo(i, n_expert_used); // token, slot
        const int   e  = ids[ts.x*si1 + ts.y];
        return e >= 0 && e < n_experts ? e : -1; // other ids skip the slot
    };

    const int     e  = expert_of(blockIdx.x);
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    const uint2   ts = fast_div_modulo(blockIdx.x, n_expert_used);
    const int     it = ts.x;
    const int     is = ts.y;
    const float4  xi = e >= 0 && i0 < ne00 ? quantize_load4(x + it*s12 + (is % ne11)*s11 + i0, 0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // the experts of the first entries are loaded before the table is cleared
    int ej[nload];
#pragma unroll
    for (int k = 0; k < nload; ++k) {
        const int j = k*blockDim.x + threadIdx.x;
        ej[k] = j < nentries ? expert_of(j) : -1;
    }

    const int table_size = 1 << table_bits;
    for (int s = threadIdx.x; s < table_size; s += blockDim.x) {
        table[s] = 0;
    }
    __syncthreads();

    int rank_count = 0; // entries of expert e: earlier ones in the low 16 bits, all in the high 16 bits
    auto insert = [&](const int j, const int ex) {
        if (ex < 0) {
            return;
        }
        rank_count += ex == e ? (1 << 16) + (j < (int) blockIdx.x) : 0;

        const unsigned int key = unsigned(ex + 1) << MMQ_FEW_ID_KEY_SHIFT;
        unsigned int s = (unsigned(ex)*2654435761u) >> (32 - table_bits); // multiplicative hash, then linear probing
        while (true) {
            const unsigned int old = atomicCAS(&table[s], 0u, key | 1u);
            if (old == 0u) {
                break;
            }
            if ((old & ~MMQ_FEW_ID_COUNT_MASK) == key) {
                atomicAdd(&table[s], 1u);
                break;
            }
            s = (s + 1) & (table_size - 1);
        }
    };
#pragma unroll
    for (int k = 0; k < nload; ++k) {
        insert(k*blockDim.x + threadIdx.x, ej[k]);
    }
    for (int j = nload*blockDim.x + threadIdx.x; j < nentries; j += blockDim.x) {
        insert(j, expert_of(j));
    }
    __syncthreads();

    int below_all = 0; // pairs of the experts below e in the low 16 bits, all pairs in the high 16 bits
    for (int s = threadIdx.x; s < table_size; s += blockDim.x) {
        const unsigned int v = table[s];
        if (v != 0u) {
            const int np = ((v & MMQ_FEW_ID_COUNT_MASK) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
            below_all += (np << 16) + (int(v >> MMQ_FEW_ID_KEY_SHIFT) - 1 < e ? np : 0);
        }
    }
    int2 sums = make_int2(warp_reduce_sum(below_all), warp_reduce_sum(rank_count));
    if (threadIdx.x % WARP_SIZE == 0) {
        partial[threadIdx.x / WARP_SIZE] = sums;
    }
    __syncthreads();
    sums = partial[0];
#pragma unroll
    for (int w = 1; w < nwarps; ++w) {
        sums.x += partial[w].x;
        sums.y += partial[w].y;
    }
    const int below    = sums.x & 0xFFFF;
    const int npairs   = sums.x >> 16;
    const int r        = sums.y & 0xFFFF;
    const int count    = sums.y >> 16;
    const int pair_idx = below + r/MMQ_FEW_NCOLS;

    if (blockIdx.y == 0 && threadIdx.x == 0) {
        if (e >= 0) {
            int * pair = pairs + pair_idx*MMQ_FEW_PAIR_INTS;
            pair[2 + r % MMQ_FEW_NCOLS] = blockIdx.x;
            if (r % MMQ_FEW_NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(count - r, MMQ_FEW_NCOLS);
            }
        }
        // npairs_max <= nentries, so the unused pairs are covered
        if (npairs + (int) blockIdx.x < npairs_max) {
            pairs[(npairs + blockIdx.x)*MMQ_FEW_PAIR_INTS + 1] = 0;
        }
    }

    if (e < 0 && blockIdx.y == 0) {
        dst_t * dst_row = dst + it*stride_col_dst + is*stride_channel_dst;
        for (int i = threadIdx.x; i < nrows_dst; i += blockDim.x) {
            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
        }
    }
    if (e < 0 || i0 >= ne00) {
        return;
    }
    int4 * yg = vy + (int64_t(pair_idx)*(ne00/QK_K) + i0/QK_K)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout>(xi, yg, i0 % QK_K, r % MMQ_FEW_NCOLS);
}

template <typename src_t>
static void quantize_mmq_few_q8_1_launch(
        const src_t * x, void * vy, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    const int64_t block_num_y = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(GGML_PAD(ne1, MMQ_FEW_NCOLS), block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_mmq_few_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_few_q8_1_launch(x_t, vy, ds_layout, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
    });
}

template <ggml_type type_dst, typename src_t>
static void quantize_mmq_few_id_q8_1_cuda(
        const src_t * x, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        ggml_cuda_float_type_t<type_dst> * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    const int64_t nentries    = n_tokens*n_expert_used;
    const int64_t block_num_y = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(nentries, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);

    if (quantize_mmq_few_id_use_hash(n_experts, n_expert_used, n_tokens)) {
        // at least 2 hash table slots per entry
        int table_bits = 1;
        while ((int64_t(1) << table_bits) < 2*nentries) {
            ++table_bits;
        }
        const size_t nbytes_shared    = (size_t(1) << table_bits)*sizeof(unsigned int);
        GGML_ASSERT(nbytes_shared + sizeof(int2)*(CUDA_QUANTIZE_BLOCK_SIZE_MMQ/WARP_SIZE) <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
        const uint3  n_expert_used_fd = init_fastdiv_values(n_expert_used);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, nbytes_shared, stream);
        switch (ds_layout) {
            case MMQ_Q8_1_DS_LAYOUT_D4:
                ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1_hash<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst>, launch_params,
                    x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, n_expert_used_fd, si1, (int) npairs_max, table_bits,
                    dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                break;
            case MMQ_Q8_1_DS_LAYOUT_DS4:
                ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1_hash<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, type_dst>, launch_params,
                    x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, n_expert_used_fd, si1, (int) npairs_max, table_bits,
                    dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                break;
            default:
                GGML_ABORT("fatal error");
        }
        return;
    }

    GGML_ASSERT(n_tokens <= 32); // one bit per token
    const size_t nbytes_shared = (2*n_experts + 1)*sizeof(int);
    GGML_ASSERT(nbytes_shared <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, nbytes_shared, stream);
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst>, launch_params,
                x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, type_dst>, launch_params,
                x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_mmq_few_id_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        void * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        switch (type_dst) {
            case GGML_TYPE_F32:
                quantize_mmq_few_id_q8_1_cuda<GGML_TYPE_F32>(x_t, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
                    si1, npairs_max, (float *) dst, nrows_dst, stride_channel_dst, stride_col_dst, stream);
                break;
            case GGML_TYPE_BF16:
                quantize_mmq_few_id_q8_1_cuda<GGML_TYPE_BF16>(x_t, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
                    si1, npairs_max, (nv_bfloat16 *) dst, nrows_dst, stride_channel_dst, stride_col_dst, stream);
                break;
            default:
                GGML_ABORT("fatal error");
        }
    });
}

// scatter=true reuses the quant kernel: grid over tokens, ids = inverse map (token slot -> compact row)
template <typename src_t>
static void quantize_scatter_mmq_q8_1_cuda(
        const src_t * x, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(n_tokens, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_scatter_mmq_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_scatter_mmq_q8_1_cuda(x_t, ids_src1_inv, vy, type_src0, ne00, stride_token, ne0, n_tokens, nrows_dst, n_expert_used, stream);
    });
}
