#pragma once

#include "common.cuh"

#define CUDA_DEQUANTIZE_BLOCK_SIZE 256

template<typename T>
using to_t_cuda_t = void (*)(const void * x, T * y, int64_t k, cudaStream_t stream);

typedef to_t_cuda_t<float> to_fp32_cuda_t;
typedef to_t_cuda_t<half> to_fp16_cuda_t;
typedef to_t_cuda_t<nv_bfloat16> to_bf16_cuda_t;

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type);
to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type);
to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type);

template<typename T>
using to_t_nc_cuda_t = void (*)(const void * x, T * y,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

typedef to_t_nc_cuda_t<float> to_fp32_nc_cuda_t;
typedef to_t_nc_cuda_t<half> to_fp16_nc_cuda_t;
typedef to_t_nc_cuda_t<nv_bfloat16> to_bf16_nc_cuda_t;

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type);
to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type);
to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type);

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0, negative entries are skipped
typedef void (*to_fp16_rows_cuda_t)(const void * x, half * y,
    int64_t ne00, int64_t ne01, const int32_t * rows, int64_t n_rows, cudaStream_t stream);

to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type type);

// Mark row 0 and all in-bounds row indices rows[0..n_rows) into a bitset of (ne01 + 31)/32 uint32_t words.
void ggml_cuda_q8_0_mark_rows(
    const int32_t * rows, int64_t n_rows, uint32_t * row_bits, int64_t ne01, cudaStream_t stream);

// Convert only Q8_0 rows marked in row_bits (0..ne01-1) to F16 in-place at row offset i01*ne00.
void ggml_cuda_dequantize_q8_0_f16_bitset(
    const void * x, half * y, int64_t ne00, int64_t ne01,
    const uint32_t * row_bits, cudaStream_t stream);

template<typename dst_t, typename src_t>
__host__ __device__ inline dst_t ggml_cuda_cast(src_t x) {
    if constexpr (std::is_same_v<dst_t, src_t>) {
        return x;
    } else if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
        return __float2bfloat16(float(x));
    } else if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        return __bfloat162float(x);
    } else if constexpr (std::is_same_v<src_t, float2> && std::is_same_v<dst_t, half2>) {
        return __float22half2_rn(x);
    } else if constexpr (std::is_same_v<src_t, nv_bfloat162> && std::is_same_v<dst_t, float2>) {
        return __bfloat1622float2(x);
    } else if constexpr (std::is_same_v<src_t, float2> && std::is_same_v<dst_t, nv_bfloat162>) {
        return {x.x, x.y};
    } else if constexpr (std::is_same_v<dst_t, int32_t>) {
        return int32_t(x);
    } else {
        return float(x);
    }
}

// The CUDA type of the values of a tensor of type `type`.
template <ggml_type type> struct ggml_cuda_float_type;
template <> struct ggml_cuda_float_type<GGML_TYPE_F32>  { typedef float       type; };
template <> struct ggml_cuda_float_type<GGML_TYPE_BF16> { typedef nv_bfloat16 type; };
template <ggml_type type> using ggml_cuda_float_type_t = typename ggml_cuda_float_type<type>::type;

// 4 half or nv_bfloat16 values packed in a uint2, to and from float4
template <typename T>
static __device__ __forceinline__ float4 ggml_cuda_unpack4(const uint2 u) {
    using T2 = std::conditional_t<std::is_same_v<T, half>, half2, nv_bfloat162>;
    T2 lo;
    T2 hi;
    memcpy(&lo, &u.x, sizeof(lo));
    memcpy(&hi, &u.y, sizeof(hi));
    float2 f0;
    float2 f1;
    if constexpr (std::is_same_v<T, half>) {
        f0 = __half22float2(lo);
        f1 = __half22float2(hi);
    } else {
        f0 = ggml_cuda_cast<float2>(lo);
        f1 = ggml_cuda_cast<float2>(hi);
    }
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <typename T>
static __device__ __forceinline__ uint2 ggml_cuda_pack4(const float4 v) {
    using T2 = std::conditional_t<std::is_same_v<T, half>, half2, nv_bfloat162>;
    const T2 lo = ggml_cuda_cast<T2>(make_float2(v.x, v.y));
    const T2 hi = ggml_cuda_cast<T2>(make_float2(v.z, v.w));
    uint2 u;
    memcpy(&u.x, &lo, sizeof(u.x));
    memcpy(&u.y, &hi, sizeof(u.y));
    return u;
}
