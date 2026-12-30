#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "norm.cuh"
#include "convert.cuh"
#include "q8_1-store.cuh"
#include <cstdint>

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// converted copy of dst, see [TAG_CONVERT_SCRATCH]; strides in blocks
template <typename T_convert>
struct rms_norm_convert_dst {
    T_convert * data           = nullptr;
    int64_t     stride_row     = 0;
    int64_t     stride_channel = 0;
    int64_t     stride_sample  = 0;
};

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
// T_convert block_q8_1: also write dst as q8_1 rows in the MMVQ src1 layout, same bits as quantize_q8_1
// q8_mode: the ggml_cuda_q8_1_mode of the q8_1 copies
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float,
          typename T_convert = void, int q8_mode = 0>
static __global__ void __launch_bounds__(block_size, 1) rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f,
                                    const rms_norm_convert_dst<T_convert> convert = {},
                                    block_q8_1 *  q8_1_dst             = nullptr,
                                    int4 *        tile_d4              = nullptr,
                                    int4 *        tile_ds4             = nullptr,
                                    int           tile_collapse        = 0) {
    constexpr bool do_convert = !std::is_void_v<T_convert>;
    static_assert(!do_convert || q8_mode == GGML_CUDA_Q8_1_NONE, "the q8_1 conversion and the q8_1 targets are exclusive");
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");
    static_assert(!do_convert || std::is_same_v<T_convert, block_q8_1>, "only q8_1 conversion is supported");
    static_assert(!do_convert || (do_vec && block_size % 8 == 0), "q8_1 output needs the vec path, 8 lanes per block");

    extern __shared__ float s_sum[];


    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const int64_t row_flat = (int64_t(sample)*nchannels + channel)*nrows + row;
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + row_flat*ncols;
            // collapsed: the rows of a channel form one tile row
            [[maybe_unused]] ggml_cuda_q8_1_tiles t = {};
            [[maybe_unused]] int t_col4 = 0;
            if constexpr (ggml_cuda_q8_1_mode_tiles(q8_mode)) {
                if (tile_collapse) {
                    t      = ggml_cuda_q8_1_tiles_row<q8_mode>(channel, sample, nrows * ncols, nchannels);
                    t_col4 = row * (ncols / 4);
                } else {
                    t = ggml_cuda_q8_1_tiles_row<q8_mode>(row, sample * nchannels + channel, ncols, nrows);
                }
            }

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                [[maybe_unused]] const float4 * mul4 = (const float4 *) mulc;

                float4 xs[vpt];
                [[maybe_unused]] float4 ms[do_multiply && vpt <= 3 ? vpt : 1];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        if constexpr (do_multiply && vpt <= 3) {
                            ms[k] = mul4[i];
                        }
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            float4 m;
                            if constexpr (vpt <= 3) {
                                m = ms[k];
                            } else {
                                m = mul4[i];
                            }
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                        ggml_cuda_store_q8_1_copies_vec4<q8_mode>(q8_1_dst, row_flat * (ncols / QK8_1) + (i >> 3), tid & 7, tile_d4, tile_ds4, t, t_col4 + i, r);
                        if constexpr (do_convert) {
                            xs[k] = r;
                        }
                    }
                }

                if constexpr (do_convert) {
                    block_q8_1 * q8c = convert.data + sample*convert.stride_sample + channel*convert.stride_channel + row*convert.stride_row;

                    // one q8_1 block = 8 float4 on 8 consecutive lanes; ncols4 % 8 == 0, so a group agrees on i < ncols4
#pragma unroll
                    for (int k = 0; k < vpt; k++) {
                        const int  i     = tid + k*block_size;
                        const bool valid = i < ncols4;

                        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (valid) {
                            // quantize the value after the cast to T
                            v = make_float4(ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].x)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].y)),
                                            ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].z)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].w)));
                        }

                        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                        amax = warp_reduce_max<8>(amax);

                        const float d = amax / 127.0f;
                        const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
                        const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
                        const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
                        const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

                        const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

                        if (valid) {
                            block_q8_1 * b = q8c + i/8;
                            char4 qv;
                            qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                            ((char4 *) b->qs)[i % 8] = qv;
                            if (i % 8 == 0) {
                                b->ds = make_half2(d, d * sum);
                            }
                        }
                    }

                    // zero padding blocks, as quantize_q8_1 writes them
                    for (int ib = ncols/QK8_1 + tid; ib < GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1; ib += block_size) {
                        block_q8_1 * b = q8c + ib;
#pragma unroll
                        for (int j = 0; j < QK8_1/4; ++j) {
                            ((int *) b->qs)[j] = 0;
                        }
                        b->ds = make_half2(0.0f, 0.0f);
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is only needed when reusing s_sum across another block_reduce iteration, see #26385
                if (channel + gridDim.y < nchannels || sample + gridDim.z < nsamples) {
                    __syncthreads();
                }
            }
        }
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        if constexpr (VEC && std::is_same_v<T, float> && !do_add && !do_scale && std::is_void_v<T_convert>) { \
            if (q8_1.any()) { \
                ggml_cuda_q8_1_dispatch<GGML_CUDA_Q8_1_N_MODES>(q8_1.mode(), [&](auto mode) { \
                    ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, void, decltype(mode)::value>, \
                        launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
                        mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
                        add, add_stride_row, add_stride_channel, add_stride_sample, \
                        add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, rms_norm_convert_dst<void>{}, \
                        (block_q8_1 *) q8_1.mmvq, q8_1.d4, q8_1.ds4, (int) q8_1.collapse); \
                }); \
                break; \
            } \
        } \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, T_convert, 0>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, convert, \
            nullptr, nullptr, nullptr, 0); \
    } while (0)

// returns false (and launches nothing) only with T_convert when the row does not take the vec path
template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T_convert = void, typename T>
static bool rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f, const rms_norm_convert_dst<T_convert> convert = {},
        const ggml_cuda_q8_1_targets & q8_1 = {}) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
    GGML_ASSERT(!q8_1.any() || (vec && n4 <= 4096 && std::is_same_v<T, float> && !do_add && !do_scale));
    GGML_ASSERT(q8_1.mmvq == nullptr || ncols % QK8_1 == 0);
    GGML_ASSERT(!q8_1.has_few() || ncols % (q8_1.collapse ? 64 : QK_K) == 0);
    GGML_ASSERT(!q8_1.has_mmq() || ncols % (q8_1.collapse ? 128 : MATRIX_ROW_PADDING) == 0);
    if constexpr (!std::is_void_v<T_convert>) {
        if (!vec || ncols % QK8_1 != 0 || n4 > 4096) {
            return false;
        }
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else if (n4 <= 1536) {
            RMS_NORM_LAUNCH(512,  3, true);
        } else if (n4 <= 2048) {
            RMS_NORM_LAUNCH(1024, 2, true);
        } else {
            RMS_NORM_LAUNCH(1024, 4, true);
        }
        return true;
    } else if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            if constexpr (std::is_same_v<T, nv_bfloat16>) {
                // an SM with 1536 threads holds only one 1024-thread block, too few BF16 loads in flight
                RMS_NORM_LAUNCH(512,  2, true);
            } else {
                RMS_NORM_LAUNCH(1024, 1, true);
            }
        } else if (n4 <= 1536) {
            RMS_NORM_LAUNCH(512,  3, true);
        } else if (n4 <= 2048) {
            RMS_NORM_LAUNCH(1024, 2, true);
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
    return true;
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f, const ggml_cuda_q8_1_targets & q8_1 = {}) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out, {}, q8_1);
}

// with convert.data set: launches only if the q8_1 rows can be written too, returns whether it launched
template <typename T>
static bool rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  const rms_norm_convert_dst<block_q8_1> & convert = {},
                                  const ggml_cuda_q8_1_targets & q8_1 = {}) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        GGML_ASSERT(convert.data == nullptr);
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream, 1.0f, q8_1);
        return true;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (convert.data != nullptr) {
        GGML_ASSERT(add_t == nullptr && !q8_1.any());
        return rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false, float, block_q8_1>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, convert);
    }

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, {}, q8_1);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
    return true;
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rms_norm_q8_1(ctx, dst, {});
}

void ggml_cuda_op_rms_norm_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, 1.0f, q8_1);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

void ggml_cuda_op_rms_norm_fused_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor, const ggml_cuda_q8_1_targets & q8_1) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // [TAG_CONVERT_SCRATCH] also write the q8_1 rows for the matmuls linked by graph_optimize
    ggml_tensor * scratch = q8_1.any() ? nullptr : ggml_cuda_convert_scratch(mul_tensor);
    if (scratch != nullptr && ctx.curr_stream_no == 0) {
        const int64_t nrows = ne01*ne02*ne03;

        rms_norm_convert_dst<block_q8_1> convert;
        convert.data           = (block_q8_1 *) scratch->data;
        convert.stride_row     = GGML_PAD(ne00, MATRIX_ROW_PADDING)/QK8_1;
        convert.stride_channel = convert.stride_row*ne01;
        convert.stride_sample  = convert.stride_channel*ne02;

        if (nrows*convert.stride_row*(int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch) &&
                ggml_is_contiguous(mul_tensor) && ggml_are_same_shape(mul_tensor, rms_norm_src)) {
            bool written = false;
            rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
                written = rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                                      ne00, ne01, ne02, ne03,
                                      /*s00*/ s01, s02, s03,
                                      /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                                      mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                                      /*add_s00*/ 0, 0, 0,
                                      0, 0, 0, 0,
                                      eps, stream, convert);
            });
            if (written) {
                ctx.convert_scratch_set(scratch, nrows, GGML_TYPE_Q8_1);
                return;
            }
        }
    }

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream, {}, q8_1);
    });
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

static __device__ __forceinline__ float norm_gate_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float norm_gate_silu(float x) {
    return x / (1.0f + expf(-x));
}

// fused RMS_NORM + MUL(weight) + UNARY(SIGMOID|SILU, gate) + MUL (+ optional inline Q8_1), 4 columns per thread
template <int block_size, float (*gate_op)(float), int q8_mode>
static __global__ void rms_norm_mul_gate_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ mul,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        const int ncols,
        const int nchannels,
        const int nsamples,
        const int64_t x_s1, const int64_t x_s2, const int64_t x_s3,
        const int64_t m_s1, const int64_t m_s2, const int64_t m_s3,
        const uint3 m_nr_fd, const uint3 m_nc_fd, const uint3 m_ns_fd,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3,
        const float eps,
        block_q8_1 * __restrict__ q8_1_dst,
        int4 * __restrict__ tile_d4,
        int4 * __restrict__ tile_ds4,
        const int tile_collapse) {
    const int nrows  = gridDim.x;
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols / 4;

    extern __shared__ float s_sum[];

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const int64_t row_flat = (int64_t(sample) * nchannels + channel) * nrows + row;
            const float4 * xc = (const float4 *) (x + sample * x_s3 + channel * x_s2 + row * x_s1);
            const float4 * gc = (const float4 *) (gate + sample * g_s3 + channel * g_s2 + row * g_s1);
            float4       * dc = (float4       *) (dst + row_flat * ncols);

            const uint32_t mr = fastmodulo(row, m_nr_fd);
            const uint32_t mc = fastmodulo(channel, m_nc_fd);
            const uint32_t ms = fastmodulo(sample, m_ns_fd);
            const float4 * mul4 = (const float4 *) (mul + ms * m_s3 + mc * m_s2 + mr * m_s1);

            // collapsed: the rows of a channel form one tile row
            [[maybe_unused]] ggml_cuda_q8_1_tiles t = {};
            [[maybe_unused]] int t_col4 = 0;
            if constexpr (ggml_cuda_q8_1_mode_tiles(q8_mode)) {
                if (tile_collapse) {
                    t      = ggml_cuda_q8_1_tiles_row<q8_mode>(channel, sample, nrows * ncols, nchannels);
                    t_col4 = row * ncols4;
                } else {
                    t = ggml_cuda_q8_1_tiles_row<q8_mode>(row, sample * nchannels + channel, ncols, nrows);
                }
            }

            const bool active = tid < ncols4;
            float4 xs;
            float4 ws;
            float  tmp = 0.0f;
            if (active) {
                xs  = xc[tid];
                ws  = mul4[tid];
                tmp = xs.x * xs.x + xs.y * xs.y + xs.z * xs.z + xs.w * xs.w;
            }
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
            const float scale = rsqrtf(tmp / ncols + eps);

            if (active) {
                const float4 g4 = gc[tid];
                const float4 r = make_float4(
                    (scale * xs.x * ws.x) * gate_op(g4.x),
                    (scale * xs.y * ws.y) * gate_op(g4.y),
                    (scale * xs.z * ws.z) * gate_op(g4.z),
                    (scale * xs.w * ws.w) * gate_op(g4.w));
                dc[tid] = r;
                ggml_cuda_store_q8_1_copies_vec4<q8_mode>(q8_1_dst, row_flat * (ncols / QK8_1) + (tid >> 3), tid & 7, tile_d4, tile_ds4, t, t_col4 + tid, r);
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <float (*gate_op)(float)>
static void rms_norm_mul_gate_dispatch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * norm_w,
        const ggml_tensor * gate, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1) {
    const ggml_tensor * x = rms_norm->src[0];
    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols     = (int) x->ne[0];
    const int nrows     = (int) x->ne[1];
    const int nchannels = (int) x->ne[2];
    const int nsamples  = (int) x->ne[3];
    const int n4        = ncols / 4;
    GGML_ASSERT(ncols % 4 == 0 && n4 > 0 && n4 <= 256);
    GGML_ASSERT(q8_1.mmvq == nullptr || ncols % QK8_1 == 0);
    GGML_ASSERT(!q8_1.has_few() || (q8_1.collapse ? (ncols % 64 == 0 && (nrows * ncols) % QK_K == 0) : (ncols % QK_K == 0)));
    GGML_ASSERT(!q8_1.has_mmq() || (q8_1.collapse ? (ncols % 128 == 0 && (nrows * ncols) % MATRIX_ROW_PADDING == 0) : (ncols % MATRIX_ROW_PADDING == 0)));

    const int64_t x_s1 = x->nb[1] / sizeof(float);
    const int64_t x_s2 = x->nb[2] / sizeof(float);
    const int64_t x_s3 = x->nb[3] / sizeof(float);
    const int64_t m_s1 = norm_w->nb[1] / sizeof(float);
    const int64_t m_s2 = norm_w->nb[2] / sizeof(float);
    const int64_t m_s3 = norm_w->nb[3] / sizeof(float);
    const int64_t g_s1 = gate->nb[1] / sizeof(float);
    const int64_t g_s2 = gate->nb[2] / sizeof(float);
    const int64_t g_s3 = gate->nb[3] / sizeof(float);

    const uint3 m_nr_fd = init_fastdiv_values((uint32_t) norm_w->ne[1]);
    const uint3 m_nc_fd = init_fastdiv_values((uint32_t) norm_w->ne[2]);
    const uint3 m_ns_fd = init_fastdiv_values((uint32_t) norm_w->ne[3]);

    const dim3 blocks_num((unsigned int) nrows, (unsigned int) MIN(nchannels, UINT16_MAX), (unsigned int) MIN(nsamples, UINT16_MAX));
    cudaStream_t stream = ctx.stream();

    auto launch_bs = [&](auto bs_tag) {
        constexpr int bs = decltype(bs_tag)::value;
        const size_t shmem = bs > WARP_SIZE ? 32 * sizeof(float) : 0;
        const ggml_cuda_kernel_launch_params lp(blocks_num, dim3(bs, 1, 1), shmem, stream);
        ggml_cuda_q8_1_dispatch<GGML_CUDA_Q8_1_N_MODES>(q8_1.mode(), [&](auto mode) {
            ggml_cuda_kernel_launch(rms_norm_mul_gate_f32_vec4<bs, gate_op, decltype(mode)::value>, lp,
                (const float *) x->data, (const float *) norm_w->data, (const float *) gate->data, (float *) dst->data,
                ncols, nchannels, nsamples, x_s1, x_s2, x_s3, m_s1, m_s2, m_s3, m_nr_fd, m_nc_fd, m_ns_fd,
                g_s1, g_s2, g_s3, eps, (block_q8_1 *) q8_1.mmvq, q8_1.d4, q8_1.ds4, (int) q8_1.collapse);
        });
    };

    if (n4 <= 32) {
        launch_bs(std::integral_constant<int, 32>{});
    } else if (n4 <= 128) {
        launch_bs(std::integral_constant<int, 128>{});
    } else {
        launch_bs(std::integral_constant<int, 256>{});
    }
}

void ggml_cuda_op_rms_norm_mul_gate(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * norm_w,
        const ggml_tensor * gate, ggml_unary_op gate_op, ggml_tensor * dst,
        const ggml_cuda_q8_1_targets & q8_1) {
    if (gate_op == GGML_UNARY_OP_SIGMOID) {
        rms_norm_mul_gate_dispatch<norm_gate_sigmoid>(ctx, rms_norm, norm_w, gate, dst, q8_1);
    } else if (gate_op == GGML_UNARY_OP_SILU) {
        rms_norm_mul_gate_dispatch<norm_gate_silu>(ctx, rms_norm, norm_w, gate, dst, q8_1);
    } else {
        GGML_ABORT("unsupported gate op for rms_norm_mul_gate");
    }
}
