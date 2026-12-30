#include "ggml.h"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "convert.cuh"

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float, typename T_dst = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> && std::is_same_v<T, nv_bfloat16>),
        "a BF16 src1 needs BF16 weights");
    static_assert(std::is_same_v<T_dst, float> || (std::is_same_v<T_dst, nv_bfloat16> && std::is_same_v<T, nv_bfloat16>),
        "a BF16 dst needs BF16 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * __restrict__ x   = x_ptr;
    const T_y     * __restrict__ y   = y_ptr;
    const int32_t * __restrict__ ids = ids_ptr;
    T_dst         * __restrict__ dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_bias_bf16 = false;
    bool use_gate_bias = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        if constexpr (!std::is_same_v<T_dst, float> && !is_multi_token_id) {
            // a BF16 result can have a BF16 bias (e.g. the residual), MUL_MAT_ID gets an F32 one
            use_bias_bf16 = use_bias && fusion.x_bias_type == GGML_TYPE_BF16;
            use_bias      = use_bias && !use_bias_bf16;
        }
        use_gate_bias = fusion.gate_bias != nullptr;
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + (block_size / warp_size)*sizeof(float));
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
                    (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
                    (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
            [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const nv_bfloat162 *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const nv_bfloat162 tmpx = x2[col2];
                [[maybe_unused]] nv_bfloat162 tmpx_gate;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    constexpr int nwarps_blk = block_size / warp_size;
    constexpr int red_width  = nwarps_blk <= 2 ? 2 : (nwarps_blk <= 4 ? 4 : (nwarps_blk <= 8 ? 8 : (nwarps_blk <= 16 ? 16 : 32)));
    const int wid  = tid / warp_size;
    const int lane = tid % warp_size;

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, true>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, true>(sumf_gate[j]);
            }
        }
    }

    if constexpr (block_size > warp_size) {
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                buf_iw[j * nwarps_blk + wid] = sumf[j];
            }
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[wid] = sumf_gate[0];
                }
            }
        }
        __syncthreads();

        if constexpr (ncols_dst == 1) {
            if (wid == 0) {
                float val = lane < nwarps_blk ? buf_iw[lane] : 0.0f;
                sumf[0] = warp_reduce_sum<red_width, true>(val);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float gval = lane < nwarps_blk ? buf_iw_gate[lane] : 0.0f;
                        sumf_gate[0] = warp_reduce_sum<red_width, true>(gval);
                    }
                }
            }
        } else {
            // !has_fusion is guaranteed for ncols_dst > 1; reduce all columns in parallel across warps with 1 total barrier.
            if constexpr (ncols_dst <= nwarps_blk) {
                if (wid < ncols_dst) {
                    float val = lane < nwarps_blk ? buf_iw[wid * nwarps_blk + lane] : 0.0f;
                    val = warp_reduce_sum<red_width, true>(val);
                    if (lane == 0) {
                        dst[wid * stride_col_dst + row] = ggml_cuda_cast<T_dst>(val);
                    }
                }
            } else {
#pragma unroll 1
                for (int j = wid; j < ncols_dst; j += nwarps_blk) {
                    float val = lane < nwarps_blk ? buf_iw[j * nwarps_blk + lane] : 0.0f;
                    val = warp_reduce_sum<red_width, true>(val);
                    if (lane == 0) {
                        dst[j * stride_col_dst + row] = ggml_cuda_cast<T_dst>(val);
                    }
                }
            }
            return;
        }
    } else if constexpr (ncols_dst > 1) {
        if (tid == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                dst[j * stride_col_dst + row] = ggml_cuda_cast<T_dst>(sumf[j]);
            }
        }
        return;
    }

    if (tid != 0) {
        return;
    }

    float value = sumf[0];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            dst[row] = ggml_cuda_cast<T_dst>(0.0f);
            return;
        }
        if (use_bias) {
            value += x_bias[row];
        }
        if (use_bias_bf16) {
            // a BF16 bias has the layout of dst
            const int64_t i_bias = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst + tid*stride_col_dst + row;
            value += ggml_cuda_cast<float>(static_cast<const nv_bfloat16 *>(fusion.x_bias)[i_bias]);
        }

        if (use_gate) {
            float gate_value = sumf_gate[0];
            if (use_gate_bias) {
                gate_value += gate_bias[row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                default:
                    break;
            }
        }
    }

    dst[row] = ggml_cuda_cast<T_dst>(value);

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_bias_bf16, use_gate_bias, glu_op, glu_limit, gate_x, x_bias, gate_bias, sumf_gate);
    }
}

// one warp per row at niter == 1; lane 0 replays mul_mat_vec_f's cross-warp reduction, so results are bitwise equal
template <int nw>
static __global__ void mul_mat_vec_f_bf16_warp_rows(
        const nv_bfloat16 * x_ptr, const float * y_ptr, const float * x_bias, float * dst_ptr,
        const int ncols2, const int nrows, const int stride_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "the replayed butterfly assumes 32 lanes");
    static_assert(nw >= 2 && nw <= 8, "the replayed butterfly covers at most 8 warps");

    const nv_bfloat16 * __restrict__ x   = x_ptr;
    const float       * __restrict__ y   = y_ptr;
    float             * __restrict__ dst = dst_ptr;

    const int row  = blockIdx.x*(blockDim.x/warp_size) + threadIdx.x/warp_size;
    const int lane = threadIdx.x % warp_size;

    if (row >= nrows) {
        return;
    }

    const nv_bfloat162 * x2 = (const nv_bfloat162 *) (x + int64_t(row)*stride_row);
    const float2       * y2 = (const float2 *) y;

    float sumw[nw];
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        float sumf = 0.0f;
        const int col2 = w*warp_size + lane;
        if (col2 < ncols2) {
            const nv_bfloat162 tmpx = x2[col2];
            const float2       tmpy = y2[col2];
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
        sumw[w] = sumf;
    }

#pragma unroll
    for (int w = 0; w < nw; ++w) {
        sumw[w] = warp_reduce_sum<warp_size, true>(sumw[w]);
    }

    if (lane != 0) {
        return;
    }

    // replays warp_reduce_sum over mul_mat_vec_f's buf_iw: offsets 16 and 8 add the zero lanes (+ 0.0f keeps signed zeros equal), offsets 4, 2 and 1 combine the warp sums
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = ((j < nw ? sumw[j] : 0.0f) + 0.0f) + 0.0f;
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = v[j] + v[j ^ offset];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = t[j];
        }
    }

    float value = v[0];
    if (x_bias) {
        value += x_bias[row];
    }
    dst[row] = value;
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float,
    typename T_dst = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y, T_dst>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, T_y, T_dst>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

// one block per row, 16 byte loads of aligned F32 or BF16 weights and F32 y, one barrier for the reduction of all columns
template <typename T, int ncols_dst, int block_size>
static __global__ __launch_bounds__(block_size, ncols_dst <= 2 ? (1536 / block_size) : (ncols_dst <= 6 ? (1024 / block_size) : (768 / block_size)))
void mul_mat_vec_f_vec4(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int stride_row, const int stride_col_y, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    constexpr int warp_size  = 32;
    constexpr int nwarps_blk = block_size / warp_size;
    constexpr int red_width  = nwarps_blk <= 2 ? 2 : (nwarps_blk <= 4 ? 4 : (nwarps_blk <= 8 ? 8 : 16));

    const int row         = blockIdx.x;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int tid         = threadIdx.x;
    const int wid         = tid >> 5;
    const int lane        = tid & 31;

    const int channel_x = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x  = fastdiv((uint32_t) sample_dst,  sample_ratio);

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_dst)*stride_sample_y   + int64_t(channel_dst)*stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    float sumf[ncols_dst] = { 0.0f };

    const float4 * y4            = (const float4 *) y;
    const int      stride_col_y4 = stride_col_y / 4;
    if constexpr (std::is_same_v<T, float>) {
        const float4 * x4 = (const float4 *) x;
#pragma unroll (ncols_dst > 2 ? 1 : 2)
        for (int col4 = tid; col4 < ncols / 4; col4 += block_size) {
            const float4 tx = x4[col4];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 ty = y4[j * stride_col_y4 + col4];
                sumf[j] = fmaf(tx.x, ty.x, sumf[j]);
                sumf[j] = fmaf(tx.y, ty.y, sumf[j]);
                sumf[j] = fmaf(tx.z, ty.z, sumf[j]);
                sumf[j] = fmaf(tx.w, ty.w, sumf[j]);
            }
        }
    } else {
        static_assert(std::is_same_v<T, nv_bfloat16>, "F32 or BF16 weights");
        const uint4 * x8 = (const uint4 *) x;
#pragma unroll 1
        for (int col8 = tid; col8 < ncols / 8; col8 += block_size) {
            const uint4 bx = x8[col8];
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) &bx;
            const float2 fx0 = __bfloat1622float2(x2[0]);
            const float2 fx1 = __bfloat1622float2(x2[1]);
            const float2 fx2 = __bfloat1622float2(x2[2]);
            const float2 fx3 = __bfloat1622float2(x2[3]);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 ty0 = y4[j * stride_col_y4 + 2*col8 + 0];
                const float4 ty1 = y4[j * stride_col_y4 + 2*col8 + 1];
                sumf[j] = fmaf(fx0.x, ty0.x, sumf[j]);
                sumf[j] = fmaf(fx0.y, ty0.y, sumf[j]);
                sumf[j] = fmaf(fx1.x, ty0.z, sumf[j]);
                sumf[j] = fmaf(fx1.y, ty0.w, sumf[j]);
                sumf[j] = fmaf(fx2.x, ty1.x, sumf[j]);
                sumf[j] = fmaf(fx2.y, ty1.y, sumf[j]);
                sumf[j] = fmaf(fx3.x, ty1.z, sumf[j]);
                sumf[j] = fmaf(fx3.y, ty1.w, sumf[j]);
            }
        }
    }

    __shared__ float buf_iw[ncols_dst * nwarps_blk];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, true>(sumf[j]);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            buf_iw[j * nwarps_blk + wid] = sumf[j];
        }
    }
    __syncthreads();

    if constexpr (ncols_dst <= nwarps_blk) {
        if (wid < ncols_dst) {
            float val = lane < nwarps_blk ? buf_iw[wid * nwarps_blk + lane] : 0.0f;
            val = warp_reduce_sum<red_width, true>(val);
            if (lane == 0) {
                dst[wid * stride_col_dst + row] = val;
            }
        }
    } else {
#pragma unroll 1
        for (int j = wid; j < ncols_dst; j += nwarps_blk) {
            float val = lane < nwarps_blk ? buf_iw[j * nwarps_blk + lane] : 0.0f;
            val = warp_reduce_sum<red_width, true>(val);
            if (lane == 0) {
                dst[j * stride_col_dst + row] = val;
            }
        }
    }
}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float, typename T_dst = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    const int64_t max_block_size = 256;
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    if constexpr (ncols_dst == 1 && !is_multi_token_id && std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float> &&
                  std::is_same_v<T_dst, float>) {
        // short BF16 rows (e.g. a vocab-wide projection of a small rank): one warp per row instead of a block-wide reduction through shared memory
        if (warp_size == 32 && !ids && niter_best == 1 && block_size_best > warp_size && nchannels_dst == 1 && nsamples_or_ntokens == 1 &&
                !fusion.gate && !fusion.gate_bias) {
            constexpr int rows_per_block = 8;
            const ggml_cuda_kernel_launch_params launch_params = {
                dim3((nrows + rows_per_block - 1) / rows_per_block, 1, 1), dim3(rows_per_block*warp_size, 1, 1), 0, stream};
            const float * x_bias = (const float *) fusion.x_bias;
            switch (block_size_best / warp_size) {
                case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<2>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<3>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<4>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<5>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<6>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<7>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<8>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                default: break;
            }
        }
    }

    if constexpr (!is_multi_token_id && std::is_same_v<T_y, float> && std::is_same_v<T_dst, float> && (std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>)) {
        constexpr int align = 16 / sizeof(T);
        if (warp_size == 32 && !ids && !has_fusion &&
            ncols >= 128 * align &&
            (ncols % align == 0) && (stride_row % align == 0) && (stride_col_y % 4 == 0) &&
            (stride_channel_x % align == 0) && (stride_channel_y % 4 == 0) &&
            (stride_sample_x  % align == 0) && (stride_sample_y  % 4 == 0) &&
            (((uintptr_t) x & 15) == 0) && (((uintptr_t) y & 15) == 0)) {
            auto launch = [&](auto block_size) {
                const ggml_cuda_kernel_launch_params lp(dim3(nrows, nchannels_dst, nsamples_or_ntokens), dim3(block_size, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_f_vec4<T, ncols_dst, decltype(block_size)::value>, lp,
                    x, y, dst, (int) ncols, (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
                    channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                    sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            };
            // short rows or a small F32 matrix: 128 threads give more blocks
            if (ncols < 256 * align || (std::is_same_v<T, float> && nrows <= 256 && ncols <= 2048)) {
                launch(std::integral_constant<int, 128>{});
            } else {
                launch(std::integral_constant<int, 256>{});
            }
            return;
        }
    }

    const int nwarps_best   = block_size_best / warp_size;
    const int nbytes_shared = nwarps_best > 1 ? (has_fusion ? 2 : ncols_dst) * nwarps_best * sizeof(float) : 0;
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc, typename T_y, typename T_dst>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename T, typename T_y, typename T_dst>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    // a BF16 src1 and a BF16 dst only for BF16 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && src0->type == GGML_TYPE_BF16));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32 ||
                       ( dst->type == GGML_TYPE_BF16 && src0->type == GGML_TYPE_BF16));

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const enum ggml_prec prec = !(fusion && fusion->gate) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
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

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // BF16 weights: an F32 or a BF16 src1, an F32 or a BF16 dst
    const auto launch_bf16 = [&](const nv_bfloat16 * src0_d) {
        const auto launch = [&](const auto * y, auto * d) {
            mul_mat_vec_f_cuda(src0_d, y, ids_d, fusion_local, d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        };
        if (src1->type == GGML_TYPE_BF16) {
            if (dst->type == GGML_TYPE_BF16) {
                launch((const nv_bfloat16 *) src1->data, (nv_bfloat16 *) dst->data);
            } else {
                launch((const nv_bfloat16 *) src1->data, (float *) dst->data);
            }
        } else {
            if (dst->type == GGML_TYPE_BF16) {
                launch((const float *) src1->data, (nv_bfloat16 *) dst->data);
            } else {
                launch((const float *) src1->data, (float *) dst->data);
            }
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            launch_bf16((const nv_bfloat16 *) src0->data);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, ggml_type type_dst, int warp_size, int64_t ne11,
        bool mul_mat_id, int64_t nchannels_y) {
    const ggml_type type_src0 = src0->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    if (!ggml_cuda_is_aligned(src0, 2*ts)) {
        return false;
    }

    // MMVF reads a BF16 src1 and writes a BF16 dst only for BF16 weights
    if ((type_src1 == GGML_TYPE_BF16 || type_dst == GGML_TYPE_BF16) && type_src0 != GGML_TYPE_BF16) {
        return false;
    }

    if (mul_mat_id) {
        // BF16 experts with a BF16 src1, which MMF cannot read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        return type_src0 == GGML_TYPE_BF16 && type_src1 == GGML_TYPE_BF16 && ne11 <= MMVF_MAX_BATCH_SIZE;
    }

    const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
    const bool src0_mmf   = src0_small && ggml_cuda_should_use_mmf(type_src0, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false);

    // MMF uses 32 rows per block, so a matrix with few rows leaves most SMs idle: with a long K, MMVF (one block per row) is faster at small batch sizes while rows x batch is small relative to the SM count
    // F32 only when src0 and src1 are 2D, because the budget does not count channels
    if (src0_mmf && src0_ne[0] >= 1024 &&
            (type_src0 == GGML_TYPE_BF16 || (type_src0 == GGML_TYPE_F32 && src0_ne[2]*src0_ne[3] == 1 && nchannels_y == 1))) {
        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        // on Ada, a 2D matrix with at most 256 rows gives MMF too few blocks, MMVF gives one block per row
        if (src0_ne[2]*src0_ne[3] == 1 && nchannels_y == 1 &&
                src0_ne[1] <= 256 && ne11 <= MMVF_MAX_BATCH_SIZE) {
            return true;
        }
        // F32 MMF runs as TF32 at half the BF16 MMA rate, so F32 keeps the 8-column limit on Ada
        const int64_t max_ncols = (type_src0 == GGML_TYPE_F32) ? MMVF_MAX_BATCH_SIZE : 5;
        const int64_t max_k     = 4096;
        if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
            return true;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            return ne11 <= 3;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
            if (src0_small && !src0_mmf) {
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return src0_small && ne11 == 1;
        default:
            return false;
    }
}
