#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_K:   return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:   return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:   return vec_dot_q6_K_q8_1;
        default:               return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:   return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:   return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:   return VDR_Q6_K_Q8_1_MMVQ;
        default:               return 1;
    }
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, bool small_k = false, bool halve_iters = false) {
    switch (ncols_dst) {
        case 1:
            if (!small_k && halve_iters && type == GGML_TYPE_Q8_0) {
                return 8;
            }
            return 4;
        case 2:
        case 3:
        case 4:
            return 4;
        case 5:
        case 6:
        case 7:
        case 8:
            return 2;
        default:
            return 1;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, bool small_k = false, int nwarps = 1, bool half_warp = false) {
    GGML_UNUSED(type);
    switch (ncols_dst) {
        case 1:
            if (small_k) {
                return half_warp ? 2 * nwarps : nwarps;
            }
            return 1;
        case 2:
        case 3:
        case 4:
        case 5:
        case 6:
        case 7:
        case 8:
            if (small_k) {
                return half_warp ? 2 * nwarps : nwarps;
            }
            return 2;
        default:
            return 1;
    }
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_load_q8_1_for_q45_K(
        const block_q8_1 * __restrict__ bq8_1, const int iqs,
        int (&u)[2 * QR4_K], int (&sumu)[QR4_K], float (&d8)[QR4_K]) {
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q8_off     = (iqs / 2) % 4;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *) bq8i->qs + q8_off;
        u[2*i + 0] = q8[0];
        u[2*i + 1] = q8[4];
        sumu[i] = ggml_cuda_dp4a(0x01010101, u[2*i + 1], ggml_cuda_dp4a(0x01010101, u[2*i + 0], 0));
    }
}

template <ggml_type type>
static __device__ __forceinline__ float mmvq_vec_dot_q45_K_u(
        const void * __restrict__ vbq, const int (&u)[2 * QR4_K], const int (&sumu)[QR4_K],
        const float (&d8)[QR4_K], const int kbx_abs, const int iqs) {
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q_off      = (iqs / 2) % 4;
    if constexpr (type == GGML_TYPE_Q4_K) {
        const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx_abs;
        const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * q_off);
        const int v0 = q4[0];
        const int v1 = q4[4];
        const uint16_t * scales = (const uint16_t *) bq4_K->scales;
        const int j  = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const int v0i  = (v0 >> (4 * i)) & 0x0F0F0F0F;
            const int v1i  = (v1 >> (4 * i)) & 0x0F0F0F0F;
            const int dot1 = ggml_cuda_dp4a(v1i, u[2*i + 1], ggml_cuda_dp4a(v0i, u[2*i + 0], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (sumu[i] * m[i]);
        }
        const float2 dm4f = __half22float2(bq4_K->dm);
        return dm4f.x * sumf_d - dm4f.y * sumf_m;
    } else {
        const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx_abs;
        const int * ql = (const int *) (bq5_K->qs + 16 * bq8_offset + 4 * q_off);
        const int * qh = (const int *) (bq5_K->qh + 4 * q_off);
        const int vl0 = ql[0];
        const int vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset;
        const int vh1 = qh[4] >> bq8_offset;
        const uint16_t * scales = (const uint16_t *) bq5_K->scales;
        const int j  = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const int v0i  = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            const int v1i  = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
            const int dot1 = ggml_cuda_dp4a(v0i, u[2*i + 0], ggml_cuda_dp4a(v1i, u[2*i + 1], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (sumu[i] * m[i]);
        }
        const float2 dm5f = __half22float2(bq5_K->dm);
        return dm5f.x * sumf_d - dm5f.y * sumf_m;
    }
}

// Stores v to element i of dst, a tensor of type type_dst (F32 or BF16).
static __device__ __forceinline__ void mmvq_store_dst(void * dst, const ggml_type type_dst, const int64_t i, const float v) {
    if (type_dst == GGML_TYPE_BF16) {
        ((nv_bfloat16 *) dst)[i] = ggml_cuda_cast<nv_bfloat16>(v);
    } else {
        ((float *) dst)[i] = v;
    }
}

// Loads element i of a fused bias, F32 or BF16 (only with a BF16 dst).
static __device__ __forceinline__ float mmvq_load_bias(const void * bias, const ggml_type type_bias, const int64_t i) {
    if (type_bias == GGML_TYPE_BF16) {
        return ggml_cuda_cast<float>(((const nv_bfloat16 *) bias)[i]);
    }
    return ((const float *) bias)[i];
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool half_warp = false, typename... group_t>
__launch_bounds__(calc_nwarps(type, ncols_dst, small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one mmvq_group_args and no fusion");

    const void    * __restrict__ vx  = vx_ptr;
    const void    * __restrict__ vy  = vy_ptr;
    const int32_t * __restrict__ ids = ids_ptr;
    void          * __restrict__ dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int nwarps = calc_nwarps(type, ncols_dst, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, small_k, nwarps, half_warp);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    // the unrolled Q4_K and Q5_K paths: 2 rows per half warp, or 4 rows per warp
    constexpr int rows_per_half_warp = (half_warp && small_k && ncols_dst == 1 && !has_fusion &&
                                        rows_per_cuda_block == 2 * nwarps && warp_size == 32 && (qi / vdr <= 16) &&
                                        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) ? 2 : 1;
    constexpr int rows_per_warp      = (!half_warp && small_k && ncols_dst == 1 && !has_fusion && !is_group &&
                                        rows_per_cuda_block == nwarps && warp_size == 32 &&
                                        type == GGML_TYPE_Q4_K) ? 4 : 1;
    constexpr int cta_rows           = rows_per_cuda_block * rows_per_half_warp * rows_per_warp;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst                = args.dst[m];
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = cta_rows*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // rows past the end of a group matrix read its last row, their results are not written
    int row_offset[rows_per_cuda_block];
    if constexpr (is_group) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        }
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0) {
                const uint32_t block_step = gridDim.x * cta_rows;
                for (uint32_t r0 = row0; r0 < nrows_dst; r0 += block_step) {
                    for (uint32_t i = threadIdx.x; i < cta_rows; i += warp_size) {
                        if (r0 + i < nrows_dst) {
                            mmvq_store_dst(dst, type_dst, sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + r0 + i, 0.0f);
                        }
                    }
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
    }

    // Half warp per row, no barriers. With rows_per_half_warp == 2 a half warp computes 2 rows with the same y registers.
    constexpr int k_threads = qi / vdr;
    if constexpr (half_warp && small_k && ncols_dst == 1 && rows_per_cuda_block == 2 * nwarps && warp_size == 32 && k_threads <= 16) {
        constexpr int hw_size = 16;
        const int sub_warp = threadIdx.x / hw_size;
        const int sub_lane = threadIdx.x % hw_size;
        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        const int kbx = sub_lane / k_threads;
        const int kqs = vdr * (sub_lane % k_threads);

        if constexpr (rows_per_half_warp == 2) {
            const int row_base = row0 + (2 * threadIdx.y + sub_warp) * 2;
            if (uint32_t(row_base) >= nrows_dst) {
                return;
            }
            const int kbx_base = sample_x*stride_sample_x + channel_x*stride_channel_x;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            if (kbx < blocks_per_row_x) {
                const int kby = kbx * (qk / QK8_1);
                int   u[2 * QR4_K];
                int   sumu[QR4_K];
                float d8[QR4_K];
                mmvq_load_q8_1_for_q45_K<type>(&y[kby], kqs, u, sumu, d8);
                acc0 = mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + row_base*stride_row_x + kbx, kqs);
                if (uint32_t(row_base + 1) < nrows_dst) {
                    acc1 = mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (row_base + 1)*stride_row_x + kbx, kqs);
                }
            }
            acc0 = warp_reduce_sum<hw_size, true>(acc0);
            acc1 = warp_reduce_sum<hw_size, true>(acc1);
            if (sub_lane == 0) {
                const int64_t i_p = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row_base;
                float * dst_p = (float *) dst + i_p;
                if (type_dst == GGML_TYPE_F32 && uint32_t(row_base + 1) < nrows_dst && ((((uintptr_t) dst_p) & 7) == 0)) {
                    *(float2 *) dst_p = make_float2(acc0, acc1);
                } else {
                    mmvq_store_dst(dst, type_dst, i_p, acc0);
                    if (uint32_t(row_base + 1) < nrows_dst) {
                        mmvq_store_dst(dst, type_dst, i_p + 1, acc1);
                    }
                }
            }
            GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst, use_gate, use_bias, use_gate_bias, active_glu, glu_limit, gate_bias, x_bias);
            return;
        }

        const int row = row0 + 2 * threadIdx.y + sub_warp;

        float x_bias_val    = 0.0f;
        float gate_bias_val = 0.0f;
        if constexpr (has_fusion) {
            if (sub_lane == 0) {
                const uint32_t channel_bias = ids ? channel_x : channel_dst;
                if (use_bias) {
                    x_bias_val = mmvq_load_bias(fusion.x_bias, fusion.x_bias_type, sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row);
                }
                if (use_gate_bias) {
                    gate_bias_val = gate_bias[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row];
                }
            }
        }

        const int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;

        float acc = 0.0f;
        float acc_gate = 0.0f;
        if (kbx < blocks_per_row_x) {
            const int kby = kbx * (qk/QK8_1);
            acc = vec_dot_q_cuda(vx, &y[kby], kbx_row + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    acc_gate = vec_dot_q_cuda(vgate, &y[kby], kbx_row + kbx, kqs);
                }
            }
        }

        acc = warp_reduce_sum<hw_size, true>(acc);
        if constexpr (has_fusion) {
            if (use_gate) {
                acc_gate = warp_reduce_sum<hw_size, true>(acc_gate);
            }
        }

        if (sub_lane == 0) {
            float result = acc;
            if constexpr (has_fusion) {
                result += x_bias_val;
                if (use_gate) {
                    float gate_value = acc_gate + gate_bias_val;
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            mmvq_store_dst(dst, type_dst, sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row, result);
        }
        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, glu_limit, gate_bias, x_bias, acc_gate, x_bias_val, gate_bias_val);
        }
        GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst);
        return;
    } else if constexpr (!has_fusion && small_k && ncols_dst > 1 && warp_size == 32 && k_threads <= 16 &&
                         ((half_warp && rows_per_cuda_block == 2 * nwarps) || (!half_warp && rows_per_cuda_block == nwarps))) {
        // Short K and 2..8 columns, no barriers: 16 lanes per row with half_warp, else 32.
        // A row of blocks_per_row_x * k_threads iterations then fits in one group of lanes.
        constexpr int group_size = half_warp ? 16 : 32;
        const int sub_warp = half_warp ? (threadIdx.x / 16) : 0;
        const int sub_lane = half_warp ? (threadIdx.x % 16) : threadIdx.x;
        const int row      = row0 + (half_warp ? (2 * threadIdx.y + sub_warp) : threadIdx.y);

        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        const int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;
        const int kbx = sub_lane / k_threads;
        const int kqs = vdr * (sub_lane % k_threads);

        float acc[ncols_dst] = {0.0f};
        if (kbx < blocks_per_row_x) {
            const int kby = kbx * (qk/QK8_1);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                acc[j] = vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_row + kbx, kqs);
            }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] = warp_reduce_sum<group_size, true>(acc[j]);
        }

        if (sub_lane == 0) {
            const int64_t i_row = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                mmvq_store_dst(dst, type_dst, i_row + j*stride_col_dst, acc[j]);
            }
        }
        GGML_UNUSED_VARS(tid, blocks_per_iter, use_gate, use_bias, use_gate_bias, active_glu, glu_limit, gate_bias, x_bias);
        return;
    } else if constexpr (!half_warp && small_k && ncols_dst == 1 && rows_per_cuda_block == nwarps && vdr * warp_size >= qi &&
                         (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                          type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0)) {
        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        constexpr int blocks_per_iter_warp = vdr * warp_size / qi;
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

        if constexpr (rows_per_warp == 4) {
            const uint32_t row_base = row0 + threadIdx.y * 4;
            if (row_base >= nrows_dst) {
                return;
            }
            const int kbx_base = sample_x*stride_sample_x + channel_x*stride_channel_x;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            const bool v1 = row_base + 1 < nrows_dst;
            const bool v2 = row_base + 2 < nrows_dst;
            const bool v3 = row_base + 3 < nrows_dst;
            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter_warp) {
                const int kby = kbx * (qk/QK8_1);
                int   u[2 * QR4_K];
                int   sumu[QR4_K];
                float d8[QR4_K];
                mmvq_load_q8_1_for_q45_K<type>(&y[kby], kqs, u, sumu, d8);
                acc0 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 0) * (int) stride_row_x + kbx, kqs);
                if (v1) {
                    acc1 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 1) * (int) stride_row_x + kbx, kqs);
                }
                if (v2) {
                    acc2 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 2) * (int) stride_row_x + kbx, kqs);
                }
                if (v3) {
                    acc3 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 3) * (int) stride_row_x + kbx, kqs);
                }
            }
            acc0 = warp_reduce_sum<warp_size, true>(acc0);
            acc1 = warp_reduce_sum<warp_size, true>(acc1);
            acc2 = warp_reduce_sum<warp_size, true>(acc2);
            acc3 = warp_reduce_sum<warp_size, true>(acc3);
            if (threadIdx.x == 0) {
                const int64_t i_p = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row_base;
                float * dst_p = (float *) dst + i_p;
                if (type_dst == GGML_TYPE_F32 && v3 && ((((uintptr_t) dst_p) & 15) == 0)) {
                    *(float4 *) dst_p = make_float4(acc0, acc1, acc2, acc3);
                } else {
                    mmvq_store_dst(dst, type_dst, i_p, acc0);
                    if (v1) { mmvq_store_dst(dst, type_dst, i_p + 1, acc1); }
                    if (v2) { mmvq_store_dst(dst, type_dst, i_p + 2, acc2); }
                    if (v3) { mmvq_store_dst(dst, type_dst, i_p + 3, acc3); }
                }
            }
            GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst, use_gate, use_bias, use_gate_bias, active_glu, glu_limit, gate_bias, x_bias);
            return;
        }

        const uint32_t row = row0 + threadIdx.y;
        if (row < nrows_dst) {
            const int row_stride = is_group ? group_stride_row_x : stride_row_x;
            const int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + (int) row * row_stride;
            float acc = 0.0f;
            float acc_gate = 0.0f;

            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter_warp) {
                const int kby = kbx * (qk/QK8_1);
                acc += vec_dot_q_cuda(vx, &y[kby], kbx_row + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        acc_gate += vec_dot_q_cuda(vgate, &y[kby], kbx_row + kbx, kqs);
                    }
                }
            }

            acc = warp_reduce_sum<warp_size, true>(acc);
            if constexpr (has_fusion) {
                if (use_gate) {
                    acc_gate = warp_reduce_sum<warp_size, true>(acc_gate);
                }
            }

            if (threadIdx.x == 0) {
                float result = acc;
                if constexpr (has_fusion) {
                    const uint32_t channel_bias = ids ? channel_x : channel_dst;
                    if (use_bias) {
                        result += mmvq_load_bias(fusion.x_bias, fusion.x_bias_type, sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row);
                    }
                    if (use_gate) {
                        float gate_value = acc_gate;
                        if (use_gate_bias) {
                            gate_value += gate_bias[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row];
                        }
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                mmvq_store_dst(dst, type_dst, sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row, result);
            }
        }
        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, glu_limit, gate_bias, x_bias);
        }
        GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst);
        return;
    } else {

    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    if constexpr (has_fusion) {
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + i*stride_row_x) + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        result += x_biases[j];
                        if (use_gate) {
                            const float gate_value = tmp_gate[j][i] + gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, glu_limit, gate_bias, x_bias, tmp_gate);
    }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// Half-warp-per-row fires when blocks_per_row_x * (qi/vdr) <= 16 (2 rows in parallel per warp).
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst, bool half_warp = false, int min_blocks_per_sm = 1>
__launch_bounds__(MMVQ_MAX_BATCH_SIZE*ggml_cuda_get_physical_warp_size(), min_blocks_per_sm)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * __restrict__ vx  = vx_ptr;
    const void    * __restrict__ vy  = vy_ptr;
    const int32_t * __restrict__ ids = ids_ptr;
    dst_t         * __restrict__ dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;

    // Short-K half-warp-per-row fast path (16 lanes/row -> 2 rows computed in parallel per warp)
    constexpr int k_threads = qi / vdr;
    if constexpr (half_warp && (c_rows_per_block % 2 == 0) && warp_size == 32 && k_threads <= 16) {
        constexpr int pairs = c_rows_per_block / 2;
        const int sub_warp = threadIdx.x >> 4;
        const int sub_lane = threadIdx.x & 15;
        const int kbx = sub_lane / k_threads;
        const int kqs = vdr * (sub_lane % k_threads);

        float acc[pairs] = {0.0f};
        float acc_gate[pairs] = {0.0f};
        if (kbx < blocks_per_row_x) {
            const int kby = kbx * (qk/QK8_1);
#pragma unroll
            for (int p = 0; p < pairs; ++p) {
                const int row = row0 + p * 2 + sub_warp;
                if (uint32_t(row) < nrows_x) {
                    const int kbx_row = channel_x*stride_channel_x + row*stride_row_x;
                    acc[p] = vec_dot_q_cuda(vx, &y[kby], kbx_row + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            acc_gate[p] = vec_dot_q_cuda(vgate, &y[kby], kbx_row + kbx, kqs);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int p = 0; p < pairs; ++p) {
            acc[p] = warp_reduce_sum<16, true>(acc[p]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    acc_gate[p] = warp_reduce_sum<16, true>(acc_gate[p]);
                }
            }
        }

        if (sub_lane == 0) {
#pragma unroll
            for (int p = 0; p < pairs; ++p) {
                const int row = row0 + p * 2 + sub_warp;
                if (uint32_t(row) < nrows_x) {
                    float result = acc[p];
                    if constexpr (has_fusion) {
                        const uint32_t bias_idx = channel_x*stride_channel_dst + row;
                        if (x_bias) {
                            result += x_bias[bias_idx];
                        }
                        if (use_gate) {
                            float gate_value = acc_gate[p];
                            if (gate_bias) {
                                gate_value += gate_bias[bias_idx];
                            }
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, vgate, x_bias, gate_bias, active_glu, glu_limit);
        }
        GGML_UNUSED_VARS(blocks_per_iter);
        return;
    } else {

    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results (compile-time index selection avoids register-array local spills for c_rows_per_block > 2)
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = 0.0f;
        float gate_value = 0.0f;
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (threadIdx.x == i) {
                result = tmp[i];
                if constexpr (has_fusion) {
                    gate_value = tmp_gate[i];
                }
            }
        }
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit);
    }
    }
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
}

// the runtime arguments of mul_mat_vec_q_moe
struct mmvq_moe_args {
    const void *                    vx;
    const void *                    vy;
    const int32_t *                 ids;
    ggml_cuda_mm_fusion_args_device fusion;
    void *                          dst;
    uint32_t                        ncols_x;
    uint3                           nchannels_y;
    uint32_t                        nrows_x;
    uint32_t                        stride_row_x;
    uint32_t                        stride_col_y;
    uint32_t                        stride_col_dst;
    uint32_t                        stride_channel_x;
    uint32_t                        stride_channel_y;
    uint32_t                        stride_channel_dst;
    uint32_t                        ncols_dst;
    uint32_t                        ids_stride;
    int                             nchannels_dst;
    bool                            has_fusion;
    cudaStream_t                    stream;
};

template <ggml_type type, int rows_per_block, bool half_warp, int min_blocks_per_sm, ggml_type type_dst>
static void mul_mat_vec_q_moe_dispatch(const mmvq_moe_args & a, const int warp_size) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    // the shared expert up projection adds one channel
    const dim3 grid((a.nrows_x + rows_per_block - 1) / rows_per_block, a.nchannels_dst + (a.fusion.shared_up != nullptr));
    const ggml_cuda_kernel_launch_params lp(grid, dim3(warp_size, a.ncols_dst), 0, a.stream);
    auto launch = [&](auto has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, decltype(has_fusion)::value, type_dst, half_warp, min_blocks_per_sm>, lp,
            a.vx, a.vy, a.ids, a.fusion, (dst_t *) a.dst, a.ncols_x, a.nchannels_y, a.nrows_x,
            a.stride_row_x, a.stride_col_y, a.stride_col_dst,
            a.stride_channel_x, a.stride_channel_y, a.stride_channel_dst,
            a.ncols_dst, a.ids_stride);
    };
    a.has_fusion ? launch(std::true_type{}) : launch(std::false_type{});
}

static __device__ __forceinline__ void mmvq_load_q8_1_for_q6_K(
        const block_q8_1 * __restrict__ bq8_1, const int iqs,
        int (&u)[VDR_Q6_K_Q8_1_MMVQ * QR6_K], float (&d8)[QR6_K]) {
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            u[VDR_Q6_K_Q8_1_MMVQ * i + j] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1 + j);
        }
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
}

static __device__ __forceinline__ float mmvq_vec_dot_q6_K_u(
        const void * __restrict__ vbq, const int (&u)[VDR_Q6_K_Q8_1_MMVQ * QR6_K],
        const float (&d8)[QR6_K], const int kbx_abs, const int iqs) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx_abs;
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
    }
    const int8_t * scales = bq6_K->scales + scale_offset;
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, bq6_K->d, d8);
}

// Fast 4-row-per-block Q5_K/Q6_K MoE down kernel (ncols_x == 512, blocks_per_row_x == 2, ncols_dst <= 4):
// loads Q8_1 activations once per warp and reuses them across 4 rows (Q6_K: 64 regs, Q5_K: 53 regs, 0 spills, bit-exact).
template <ggml_type type, int c_rows_per_block>
__launch_bounds__(4 * 32, 1)
static __global__ void mul_mat_vec_q_moe_k2(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    static_assert(type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K, "Q5_K or Q6_K only");
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const uint32_t token_idx = threadIdx.y;
    if (token_idx >= ncols_dst) {
        return;
    }
    const uint32_t channel_dst = blockIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int32_t id = ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
            dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;

    const int kbx = threadIdx.x / (qi / vdr); // 0 or 1
    const int kqs = vdr * (threadIdx.x % (qi / vdr));
    const int kby = kbx * (QK_K / QK8_1);
    const int kbx_base = channel_x * stride_channel_x + row0 * stride_row_x + kbx;

    float tmp[c_rows_per_block];
    if constexpr (type == GGML_TYPE_Q6_K) {
        int   u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
        float d8[QR6_K];
        mmvq_load_q8_1_for_q6_K(&y[kby], kqs, u, d8);
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] = mmvq_vec_dot_q6_K_u(vx, u, d8, kbx_base + i * stride_row_x, kqs);
        }
    } else {
        int   u[2 * QR4_K];
        int   sumu[QR4_K];
        float d8[QR4_K];
        mmvq_load_q8_1_for_q45_K<GGML_TYPE_Q5_K>(&y[kby], kqs, u, sumu, d8);
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] = mmvq_vec_dot_q45_K_u<GGML_TYPE_Q5_K>(vx, u, sumu, d8, kbx_base + i * stride_row_x, kqs);
        }
    }
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<32, true>(tmp[i]) : warp_reduce_sum<32>(tmp[i]);
    }
    if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
        float result = 0.0f;
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (threadIdx.x == i) {
                result = tmp[i];
            }
        }
        dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] = result;
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(const mmvq_moe_args & a, const ggml_type type_dst, const int warp_size) {
    // a BF16 result uses only the baseline kernel
    if (type_dst == GGML_TYPE_BF16) {
        mul_mat_vec_q_moe_dispatch<type, 2, false, 1, GGML_TYPE_BF16>(a, warp_size);
        return;
    }
    GGML_ASSERT(type_dst == GGML_TYPE_F32);

    constexpr int qk               = ggml_cuda_type_traits<type>::qk;
    constexpr int k_threads        = ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type);
    const int     blocks_per_row_x = a.ncols_x / qk;

    if constexpr (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
        if (!a.has_fusion && a.fusion.shared_up == nullptr && warp_size == 32 &&
                blocks_per_row_x == 2 && a.ncols_dst <= 4 && (a.nrows_x % 4) == 0) {
            const dim3 grid(a.nrows_x / 4, a.nchannels_dst);
            const ggml_cuda_kernel_launch_params lp(grid, dim3(32, a.ncols_dst), 0, a.stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_k2<type, 4>, lp,
                a.vx, a.vy, a.ids, (float *) a.dst,
                a.nchannels_y, a.nrows_x,
                a.stride_row_x, a.stride_col_y, a.stride_col_dst,
                a.stride_channel_x, a.stride_channel_y, a.stride_channel_dst,
                a.ncols_dst, a.ids_stride);
            return;
        }
    }

    // a row that half a warp covers in one pass
    if constexpr (k_threads <= 16) {
        if (warp_size == 32 && blocks_per_row_x * k_threads <= 16) {
            mul_mat_vec_q_moe_dispatch<type, 2, true, 1, GGML_TYPE_F32>(a, warp_size);
            return;
        }
    }

    mul_mat_vec_q_moe_dispatch<type, 2, false, 1, GGML_TYPE_F32>(a, warp_size);
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int warp_size, const int ncols_x,
        const int nrows_x, const int nchannels_dst, const bool has_ids) {
    GGML_UNUSED(nchannels_dst);
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const int  nwarps  = calc_nwarps(type, 1);
    const bool small_k = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

    // on Ada, Q8_0 with few rows and a long K has too few warps per SM at 4 warps per block
    const bool halve_iters = !small_k && type == GGML_TYPE_Q8_0 && !has_ids &&
                             nrows_x <= 512 && blocks_per_row_x >= 64;
    return {small_k, halve_iters};
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    const bool has_ids = ids != nullptr;

    const bool has_fusion = mmvq_has_fusion(fusion);

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        const mmvq_moe_args args = {
            vx, vy, ids, fusion, dst, (uint32_t) ncols_x, nchannels_y_fd, (uint32_t) nrows_x,
            (uint32_t) stride_row_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
            (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
            (uint32_t) ncols_dst, (uint32_t) ids_stride, nchannels_dst, has_fusion, stream,
        };
        mul_mat_vec_q_moe_launch<type>(args, type_dst, warp_size);
        return;
    }

    GGML_ASSERT((ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    using yes = std::true_type;
    using no  = std::false_type;

    constexpr int k_threads        = ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type);
    const int     blocks_per_row_x = ncols_x / ggml_cuda_type_traits<type>::qk;

    const auto launch_variant = [&](auto ncols_tag, auto small_k, auto halve_iters, auto half_warp, auto adjust_grid) {
        constexpr int  c_ncols_dst   = decltype(ncols_tag)::value;
        constexpr bool c_small_k     = decltype(small_k)::value;
        constexpr bool c_halve_iters = decltype(halve_iters)::value;
        constexpr bool c_half_warp   = decltype(half_warp)::value;

        const int  nwarps        = calc_nwarps(type, c_ncols_dst, c_small_k, c_halve_iters);
        const int  rpb           = calc_rows_per_block(type, c_ncols_dst, c_small_k, nwarps, c_half_warp);
        const bool shared_expert = c_ncols_dst == 1 && fusion.shared_up != nullptr;
        dim3 block_nums((int64_t(nrows_x) + rpb - 1) / rpb, nchannels_dst + shared_expert, nsamples_dst);
        adjust_grid(block_nums, nwarps, rpb);
        const dim3 block_dims(warp_size, nwarps);
        const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

        const auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params,
                vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        };
        if constexpr (c_ncols_dst == 1) {
            if (has_fusion) {
                launch(mul_mat_vec_q<type, 1, true, c_small_k, c_halve_iters, c_half_warp>);
                return;
            }
        }
        launch(mul_mat_vec_q<type, c_ncols_dst, false, c_small_k, c_halve_iters, c_half_warp>);
    };
    const auto keep_grid = [](dim3 &, int, int) {};

    if (ncols_dst == 1) {
        static constexpr bool can_halve_iters =
            calc_nwarps(type, 1, false, true) != calc_nwarps(type, 1);

        const auto launch_single = [&](auto small_k_tag, auto halve_iters_tag, auto half_warp_tag) {
            constexpr bool c_small_k     = decltype(small_k_tag)::value;
            constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && can_halve_iters;
            constexpr bool c_half_warp   = decltype(half_warp_tag)::value && c_small_k && k_threads <= 16;

            launch_variant(std::integral_constant<int, 1>{}, std::bool_constant<c_small_k>{}, std::bool_constant<c_halve_iters>{},
                           std::bool_constant<c_half_warp>{}, [&](dim3 & grid, const int nwarps, const int rpb) {
                if constexpr (c_half_warp && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
                    if (!has_fusion && warp_size == 32 && rpb == 2 * nwarps) {
                        grid.x = (nrows_x + 2 * rpb - 1) / (2 * rpb);
                    }
                }
                if constexpr (!c_half_warp && c_small_k && type == GGML_TYPE_Q4_K) {
                    if (!has_fusion && warp_size == 32 && rpb == nwarps) {
                        grid.x = (nrows_x + 4 * rpb - 1) / (4 * rpb);
                    }
                }
                GGML_UNUSED_VARS(grid, nwarps, rpb);
            });
        };

        const auto [small_k, halve_iters] = mmvq_flags_ncols_dst_1<type>(warp_size, ncols_x, nrows_x, nchannels_dst, has_ids);
        if (small_k) {
            const int nwarps_sk = calc_nwarps(type, 1, true, false);
            const bool use_half_warp = warp_size == 32 && nwarps_sk > 1 &&
                k_threads <= 16 && blocks_per_row_x * k_threads <= 16 &&
                nrows_x % (2 * nwarps_sk) == 0 && (int64_t) nrows_x * nchannels_dst >= 512;
            if (use_half_warp) {
                launch_single(yes{}, no{}, yes{});
            } else {
                launch_single(yes{}, no{}, no{});
            }
        } else if (halve_iters) {
            launch_single(no{}, yes{}, no{});
        } else {
            launch_single(no{}, no{}, no{});
        }
        return;
    }

    const auto launch_mcol = [&](auto ncols_tag) {
        constexpr bool can_short_k_mc = k_threads <= 16;
        if constexpr (can_short_k_mc) {
            constexpr int c_ncols_dst = decltype(ncols_tag)::value;
            const int     nwarps      = calc_nwarps(type, c_ncols_dst);
            const int64_t nrows       = (int64_t) nrows_x * nchannels_dst;
            if (warp_size == 32 && nwarps > 1 && nrows >= 256) {
                if (blocks_per_row_x * k_threads <= 16 && nrows_x % (2 * nwarps) == 0) {
                    launch_variant(ncols_tag, yes{}, no{}, yes{}, keep_grid);
                    return;
                }
                if (blocks_per_row_x * k_threads <= 32 && nrows_x % nwarps == 0) {
                    launch_variant(ncols_tag, yes{}, no{}, no{}, keep_grid);
                    return;
                }
            }
        }
        launch_variant(ncols_tag, no{}, no{}, no{}, keep_grid);
    };

    switch (ncols_dst) {
        case 2: launch_mcol(std::integral_constant<int, 2>{}); break;
        case 3: launch_mcol(std::integral_constant<int, 3>{}); break;
        case 4: launch_mcol(std::integral_constant<int, 4>{}); break;
        case 5: launch_mcol(std::integral_constant<int, 5>{}); break;
        case 6: launch_mcol(std::integral_constant<int, 6>{}); break;
        case 7: launch_mcol(std::integral_constant<int, 7>{}); break;
        case 8: launch_mcol(std::integral_constant<int, 8>{}); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else the ones in the cache, else src1 quantized into the cache or src1_q8_1
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t  nbytes      = src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;

    size_t nbytes_key = 0;
    const ggml_cuda_q8_1_cache::key_t cache_key = ggml_cuda_q8_1_cache::make_mmvq_key(src1, nbytes_key);
    GGML_ASSERT(nbytes_key == nbytes);

    bool   cache_hit   = false;
    void * src1_q8_1_d = ctx.q8_1_cache.lookup_or_acquire_mmvq(ctx.device, src1, cache_key, nbytes, cache_hit);
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(nbytes);
        src1_q8_1_d = src1_q8_1.get();
    }
    if (!cache_hit) {
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_d, src1->ne[0], src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
            ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    }
    return src1_q8_1_d;
}

// Grouped MMVQ is only used on NVIDIA GPUs, see ggml_cuda_mul_mat_vec_q_group_supported.

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, small_k, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < args.n; ++m) {
        nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
        args.block_end[m] = nblocks;
    }

    const dim3 block_nums(nblocks, 1, 1);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, false, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;

    int nrows = 0;
    for (int m = 0; m < args.n; ++m) {
        nrows += args.stride_col_dst[m];
    }

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as one MUL_MAT with the rows of all gets it; halve_iters is for few rows or the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(warp_size, ncols_x, nrows, /*nchannels_dst =*/ 1, /*has_ids =*/ false).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q8_0:   f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});   return true;
        case GGML_TYPE_Q4_K:   f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});   return true;
        case GGML_TYPE_Q5_K:   f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});   return true;
        case GGML_TYPE_Q6_K:   f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});   return true;
        default:               return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion);

// ============================================================================
// Small-K Q8_0 Tensor Core matmul (K=256 and K=512, ncols=2..8, F32->F32)
// Eliminates separate quantize_row_q8_1_cuda launch + replaces scalar MMVQ dp4a.
// Two-phase optimization history (RTX 4070 sm_89, bench_smallk_q8 / test_shexp):
//   Baseline (quantize_row_q8_1 + scalar MMVQ):
//     (256, 8192) [80x/r hc_up]:  nc=2: 7.29 us | nc=4: 10.29 us | nc=6: 13.13 us | nc=8: 16.13 us (1.290 ms/r)
//     (512, 2048) [40x/r shexp]:  nc=2: 4.65 us | nc=4:  5.70 us | nc=6:  6.81 us | nc=8:  7.97 us (0.319 ms/r)
//   Phase 1 (high-level CUDA C++, inline Q8_1 quant + 4-warp coalesced __dp4a, commented below):
//     (256, 8192): nc=2: 5.79 us | nc=4: 8.42 us | nc=6: 12.19 us | nc=8: 15.50 us
//     (512, 2048): nc=2: 4.06 us | nc=4: 5.01 us | nc=6:  7.13 us | nc=8:  8.61 us
//
// template <int K, int ncols>
// static __global__ void smallk_q8_0_phase1_cpp(const block_q8_0 * x, const float * y, float * dst, int N) {
//     // Inline Q8_1 quant of y into SMEM, then 4 warps x 4 rows/warp scalar __dp4a + warp_reduce_sum.
// }
//
//   Phase 2 (active below): PTX sm_89 INT8 Tensor Core mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//     with 8-warp single-pass inline Q8_1 quantization (FP16-rounded scale matching quantize_row_q8_1_cuda)
//     and compile-time 4B-aligned odd-block Q8_0 loads (cold-VRAM 96 MiB rotating bench on RTX 4070 sm_89):
//     (256, 8192) [NWARPS_K=4, ROWS_WARPS=2, g=256, 0 spills], dispatched for ncols=5..8:
//       nc=5: 7.22 us | nc=6: 7.24 us (vs mmvq 11.84+1.56=13.40 us) | nc=8: 7.33 us (vs mmvq 14.68+1.58=16.26 us; 2.22x)
//     (512, 2048) [NWARPS_K=8, ROWS_WARPS=1, g=128, 0 spills], dispatched for ncols=6..8:
//       nc=6: 5.26 us (vs mmvq 5.65+1.44=7.09 us) | nc=8: 5.32 us (vs mmvq 6.69+1.45=8.14 us; 1.53x)
// ============================================================================
static __device__ __forceinline__ int smallk_q8_load_i32_u2(const void * ptr) {
    const uint16_t * p = (const uint16_t *) ptr;
    return (int) ((uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 16));
}

static __device__ __forceinline__ int smallk_q8_load_i32_qs(const void * ptr, const int parity_idx) {
    // When block_q8_0[0] is 4B-aligned, block_q8_0[ib].qs (offset 34*ib + 2) is 4B-aligned iff (ib & 1) == 1.
    return (parity_idx & 1) ? __ldg((const int *) ptr) : smallk_q8_load_i32_u2(ptr);
}

template <int K, int NWARPS_K, int ROWS_WARPS>
static __global__ __launch_bounds__(NWARPS_K * ROWS_WARPS * 32, 2) void mul_mat_q8_0_smallk_ptx(
        const char  * __restrict__ x_ptr,
        const float * __restrict__ y_ptr,
        float       * __restrict__ dst_ptr,
        const int     N,
        const int     ncols,
        const int64_t nb01,
        const int64_t nb02,
        const int64_t nb03,
        const int64_t sy1,
        const int64_t sy2,
        const int64_t sy3,
        const int64_t sd1,
        const int64_t sd2,
        const int64_t sd3,
        const int     channel_ratio,
        const int     sample_ratio) {
#if defined(__CUDA_ARCH__)
    constexpr int N_BLK       = K / QK8_0;
    constexpr int TOTAL_WARPS = NWARPS_K * ROWS_WARPS;
    constexpr int BLK_PER_W   = N_BLK / NWARPS_K;
    static_assert(N_BLK % NWARPS_K == 0 && (BLK_PER_W % 2 == 0), "even blocks per K-warp required for compile-time alignment parity");

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int ch_dst = blockIdx.y;
    const int s_dst  = blockIdx.z;
    const char  * x_base   = x_ptr   + (int64_t) (s_dst / sample_ratio) * nb03 + (int64_t) (ch_dst / channel_ratio) * nb02;
    const float * y_base   = y_ptr   + (int64_t) s_dst * sy3 + (int64_t) ch_dst * sy2;
    float       * dst_base = dst_ptr + (int64_t) s_dst * sd3 + (int64_t) ch_dst * sd2;

    __shared__ int   s_y_q[8][K / 4];
    __shared__ float s_y_d[8][N_BLK];

    for (int c = warp; c < ncols; c += TOTAL_WARPS) {
        const float4 * yc = (const float4 *) (y_base + (int64_t) c * sy1);
#pragma unroll
        for (int k0 = 0; k0 < K / 4; k0 += 32) {
            const int k = k0 + lane;
            const float4 v = __ldg(yc + k);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            const float d = __half2float(__float2half(amax * (1.0f / 127.0f)));
            int q32 = 0;
            int8_t * q8 = (int8_t *) &q32;
            if (d > 1e-30f) {
                const float inv = 1.0f / d;
                q8[0] = (int8_t) roundf(v.x * inv);
                q8[1] = (int8_t) roundf(v.y * inv);
                q8[2] = (int8_t) roundf(v.z * inv);
                q8[3] = (int8_t) roundf(v.w * inv);
            }
            s_y_q[c][k] = q32;
            if ((k & 7) == 0) {
                s_y_d[c][k >> 3] = d;
            }
        }
    }
    __syncthreads();

    const int rw     = warp / NWARPS_K;
    const int kw     = warp % NWARPS_K;
    const int row0   = (blockIdx.x * ROWS_WARPS + rw) * 16;
    const int row_lo = row0 + g;
    const int row_hi = row0 + g + 8;

    const bool c_b_ok  = (g < ncols);
    const bool c_d0_ok = (2 * t + 0 < ncols);
    const bool c_d1_ok = (2 * t + 1 < ncols);

    const int ib_start = kw * BLK_PER_W;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (row0 < N) {
        const block_q8_0 * X_lo = (const block_q8_0 *) (x_base + (int64_t) min(row_lo, N - 1) * nb01);
        const block_q8_0 * X_hi = (const block_q8_0 *) (x_base + (int64_t) min(row_hi, N - 1) * nb01);
#pragma unroll
        for (int i = 0; i < BLK_PER_W; ++i) {
            const int ib = ib_start + i;
            const int a0 = smallk_q8_load_i32_qs(X_lo[ib].qs + 4 * t,      i);
            const int a2 = smallk_q8_load_i32_qs(X_lo[ib].qs + 16 + 4 * t, i);
            const int a1 = smallk_q8_load_i32_qs(X_hi[ib].qs + 4 * t,      i);
            const int a3 = smallk_q8_load_i32_qs(X_hi[ib].qs + 16 + 4 * t, i);
            const float dx_lo = __half2float(__ldg(&X_lo[ib].d));
            const float dx_hi = __half2float(__ldg(&X_hi[ib].d));

            const int b0 = c_b_ok ? s_y_q[g][ib * 8 + t]     : 0;
            const int b1 = c_b_ok ? s_y_q[g][ib * 8 + 4 + t] : 0;

            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            const float dy0 = c_d0_ok ? s_y_d[2 * t + 0][ib] : 0.0f;
            const float dy1 = c_d1_ok ? s_y_d[2 * t + 1][ib] : 0.0f;
            s0 = fmaf(float(c0), dx_lo * dy0, s0);
            s1 = fmaf(float(c1), dx_lo * dy1, s1);
            s2 = fmaf(float(c2), dx_hi * dy0, s2);
            s3 = fmaf(float(c3), dx_hi * dy1, s3);
        }
    }

    if constexpr (NWARPS_K > 1) {
        __shared__ float s_red[ROWS_WARPS][NWARPS_K][32][4];
        s_red[rw][kw][lane][0] = s0;
        s_red[rw][kw][lane][1] = s1;
        s_red[rw][kw][lane][2] = s2;
        s_red[rw][kw][lane][3] = s3;
        __syncthreads();
        if (kw != 0 || row0 >= N) {
            return;
        }
#pragma unroll
        for (int k = 1; k < NWARPS_K; ++k) {
            s0 += s_red[rw][k][lane][0];
            s1 += s_red[rw][k][lane][1];
            s2 += s_red[rw][k][lane][2];
            s3 += s_red[rw][k][lane][3];
        }
    } else if (row0 >= N) {
        return;
    }

    if (row_lo < N) {
        if (c_d0_ok) {
            dst_base[(int64_t) (2 * t + 0) * sd1 + row_lo] = s0;
        }
        if (c_d1_ok) {
            dst_base[(int64_t) (2 * t + 1) * sd1 + row_lo] = s1;
        }
    }
    if (row_hi < N) {
        if (c_d0_ok) {
            dst_base[(int64_t) (2 * t + 0) * sd1 + row_hi] = s2;
        }
        if (c_d1_ok) {
            dst_base[(int64_t) (2 * t + 1) * sd1 + row_hi] = s3;
        }
    }
#else
    GGML_UNUSED_VARS(x_ptr, y_ptr, dst_ptr, N, ncols, nb01, nb02, nb03, sy1, sy2, sy3, sd1, sd2, sd3, channel_ratio, sample_ratio);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_mul_mat_vec_q_smallk_q8_0_try(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (ids != nullptr || fusion != nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q8_0) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if ((src0->ne[0] != 256 && src0->ne[0] != 512) || src0->ne[1] < 256) {
        return false;
    }
    const int min_ncols = (src0->ne[0] == 256) ? 5 : 6;
    if (src1->ne[1] < min_ncols || src1->ne[1] > 8) {
        return false;
    }
    if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        return false;
    }
    if (src1->ne[2] > 65535 || src1->ne[3] > 65535) {
        return false;
    }
    const uintptr_t x_align = (uintptr_t) src0->data | (uintptr_t) src0->nb[1] | (uintptr_t) src0->nb[2] | (uintptr_t) src0->nb[3];
    const uintptr_t y_align = (uintptr_t) src1->data | (uintptr_t) src1->nb[1] | (uintptr_t) src1->nb[2] | (uintptr_t) src1->nb[3];
    if ((x_align & 3u) != 0 || (y_align & 15u) != 0) {
        return false;
    }

    const int N             = (int) src0->ne[1];
    const int ncols         = (int) src1->ne[1];
    const int channel_ratio = (int) (src1->ne[2] / src0->ne[2]);
    const int sample_ratio  = (int) (src1->ne[3] / src0->ne[3]);
    const int64_t sy1       = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t sy2       = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t sy3       = (int64_t) (src1->nb[3] / sizeof(float));
    const int64_t sd1       = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t sd2       = (int64_t) (dst->nb[2] / sizeof(float));
    const int64_t sd3       = (int64_t) (dst->nb[3] / sizeof(float));

    cudaStream_t stream = ctx.stream();
    if (src0->ne[0] == 256) {
        constexpr int NWARPS_K = 4, ROWS_WARPS = 2;
        const dim3 grid((N + ROWS_WARPS * 16 - 1) / (ROWS_WARPS * 16), (unsigned) src1->ne[2], (unsigned) src1->ne[3]);
        const dim3 block(32, NWARPS_K * ROWS_WARPS, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_q8_0_smallk_ptx<256, NWARPS_K, ROWS_WARPS>, lp,
            (const char *) src0->data, (const float *) src1->data, (float *) dst->data,
            N, ncols, (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3],
            sy1, sy2, sy3, sd1, sd2, sd3, channel_ratio, sample_ratio);
    } else {
        constexpr int NWARPS_K = 8, ROWS_WARPS = 1;
        const dim3 grid((N + ROWS_WARPS * 16 - 1) / (ROWS_WARPS * 16), (unsigned) src1->ne[2], (unsigned) src1->ne[3]);
        const dim3 block(32, NWARPS_K * ROWS_WARPS, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_q8_0_smallk_ptx<512, NWARPS_K, ROWS_WARPS>, lp,
            (const char *) src0->data, (const float *) src1->data, (float *) dst->data,
            N, ncols, (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3],
            sy1, sy2, sy3, sd1, sd2, sd3, channel_ratio, sample_ratio);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    if (ggml_cuda_mul_mat_vec_q_smallk_q8_0_try(ctx, src0, src1, ids, dst, fusion)) {
        return;
    }

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] <= MMVQ_MAX_BATCH_SIZE);
        GGML_ASSERT(  ids || dst->ne[1] == 1);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}
