#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "dequantize.cuh"

#include <cstdint>

#define CUDA_Q8_0_NE_ALIGN 2048

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 2 * (int64_t(blockDim.x)*blockIdx.x + threadIdx.x);

    if (i00 >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

            const int64_t ib = ibx0 + i00/qk; // block index
            const int64_t iqs = (i00%qk)/qr; // quant index
            const int64_t iybs = i00 - i00%qk; // y block start index
            const int64_t y_offset = qr == 1 ? 1 : qk/2;

            float2 v;
            dequantize_kernel(vx, ib, iqs, v);

            const int64_t iy0 = (i0203*ne01 + i01)*ne00 + iybs + iqs;
            y[iy0 + 0]        = ggml_cuda_cast<dst_t>(v.x);
            y[iy0 + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

// has_rows: rows of k elements, block (x, y) converts part y of row rows[x] (row 0 for x == n_rows, nothing for negative entries)
template <bool need_check, bool has_rows>
static __global__ void dequantize_block_q8_0_f16(const void * __restrict__ vx, half * __restrict__ y, const int64_t k,
        const int32_t * __restrict__ rows, const int64_t n_rows) {
    constexpr int nint = CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    const int64_t i01   = has_rows && blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    const int64_t ipart = has_rows ? blockIdx.y : blockIdx.x;

    if (i01 < 0) {
        return; // padding
    }

    const int64_t   i0 = CUDA_Q8_0_NE_ALIGN*ipart;
    const int * x0 = ((const int *) vx) + i01*(k/QK8_0)*sizeof(block_q8_0)/sizeof(int) + ipart * nint;
    half2 * y2 = (half2 *) (y + i01*k + i0);

    __shared__ int vals[nint];

#pragma unroll
    for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
        if (need_check && i0*sizeof(block_q8_0)/QK8_0 + sizeof(int)*(ix0 + threadIdx.x) >= k*sizeof(block_q8_0)/QK8_0) {
            break;
        }

        const int ix = ix0 + threadIdx.x;
        vals[ix] = x0[ix];
    }

    __syncthreads();

#pragma unroll
    for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
        if (need_check && i0 + iy + 2*threadIdx.x >= k) {
            return;
        }

        const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
        const half    d = *b0;
        struct alignas(2) i8x2 { int8_t x, y; };
        i8x2 qs;
        ggml_cuda_memcpy_1<2>(&qs, (const int8_t *) (b0 + 1) + 2*(threadIdx.x % (QK8_0/2)));

        y2[iy/2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
    }
}

static __global__ void dequant_q8_0_mark_rows(
        const int32_t * __restrict__ rows,
        const int64_t   n_rows,
        uint32_t      * __restrict__ bits,
        const int64_t   ne01) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && ne01 > 0) {
        atomicOr(bits, 1u);
    }
    if (i >= n_rows) {
        return;
    }
    const int32_t r = rows[i];
    if (r >= 0 && r < ne01) {
        const uint32_t bit = 1u << (r & 31);
        uint32_t * p = bits + (r >> 5);
        if (!(*p & bit)) {
            atomicOr(p, bit);
        }
    }
}

template <bool need_check>
static __global__ void dequantize_block_q8_0_f16_bitset(
        const void     * __restrict__ vx,
        half           * __restrict__ y,
        const int64_t    k,
        const int64_t    ne01,
        const uint32_t * __restrict__ bits) {
    constexpr int nint = CUDA_Q8_0_NE_ALIGN / sizeof(int) + WARP_SIZE;

    const int64_t base_row = (int64_t) blockIdx.x * 16;
    const int64_t word_idx = (int64_t) blockIdx.x >> 1;
    const int     shift    = (blockIdx.x & 1) << 4;
    uint32_t mask = (bits[word_idx] >> shift) & 0xFFFFu;
    if (mask == 0) {
        return;
    }

    const int64_t ipart = blockIdx.y;
    const int64_t i0    = CUDA_Q8_0_NE_ALIGN * ipart;

    __shared__ int vals[nint];

    while (mask != 0) {
        const int bit = __ffs((int) mask) - 1;
        mask &= mask - 1u;
        const int64_t i01 = base_row + bit;
        if (i01 >= ne01) {
            break;
        }

        const int * x0 = ((const int *) vx) + i01 * (k / QK8_0) * sizeof(block_q8_0) / sizeof(int) + ipart * nint;
        half2 * y2 = (half2 *) (y + i01 * k + i0);

#pragma unroll
        for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
            if (need_check && i0 * sizeof(block_q8_0) / QK8_0 + sizeof(int) * (ix0 + threadIdx.x) >= k * sizeof(block_q8_0) / QK8_0) {
                break;
            }
            const int ix = ix0 + threadIdx.x;
            vals[ix] = x0[ix];
        }

        __syncthreads();

#pragma unroll
        for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2 * WARP_SIZE) {
            if (need_check && i0 + iy + 2 * threadIdx.x >= k) {
                break;
            }

            const half * b0 = ((const half *) vals) + (sizeof(block_q8_0) / sizeof(half)) * ((iy + 2 * threadIdx.x) / QK8_0);
            const half   d  = *b0;
            struct alignas(2) i8x2 { int8_t x, y; };
            i8x2 qs;
            ggml_cuda_memcpy_1<2>(&qs, (const int8_t *) (b0 + 1) + 2 * (threadIdx.x % (QK8_0 / 2)));

            y2[iy / 2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
        }

        __syncthreads();
    }
}

template<typename dst_t>
static __global__ void dequantize_block_q4_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    dequantize_q4_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q5_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    dequantize_q5_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    dequantize_q6_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {
    const int64_t i = blockIdx.x;

    const int64_t ib = 8*i + threadIdx.x%8;
    if (ib >= nb32) {
        return;
    }

    dequantize_iq4_nl(vx, i, yy + i*QK_K, threadIdx.x);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + 2*CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / (2*CUDA_DEQUANTIZE_BLOCK_SIZE), (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    dequantize_block<qk, qr, dequantize_kernel><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cont_cuda(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k, cudaStream_t stream) {
    dequantize_block_cuda<qk, qr, dequantize_kernel, dst_t>(vx, y, k, 1, 1, 1, k/qk, k/qk, k/qk, stream);
}

static void dequantize_block_q8_0_f16_cuda(const void * __restrict__ vx, half * __restrict__ y, const int64_t k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if (k % CUDA_Q8_0_NE_ALIGN == 0) {
        dequantize_block_q8_0_f16<false, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    } else {
        dequantize_block_q8_0_f16<true, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    }
}

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0
static void dequantize_block_q8_0_f16_rows_cuda(const void * vx, half * y, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, cudaStream_t stream) {
    const int64_t nparts     = (ne00 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    const int64_t nparts_all = (ne00*ne01 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 65535 || (ne00/QK8_0*sizeof(block_q8_0)) % sizeof(int) != 0) {
        dequantize_block_q8_0_f16_cuda(vx, y, ne00*ne01, stream);
        return;
    }
    const dim3 num_blocks(n_rows + 1, nparts, 1);
    if (ne00 % CUDA_Q8_0_NE_ALIGN == 0) {
        dequantize_block_q8_0_f16<false, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    } else {
        dequantize_block_q8_0_f16<true, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    }
}

template<typename dst_t>
static void dequantize_row_q4_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q4_K<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q5_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q6_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_nl_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / QK4_NL;
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_nl<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template <typename src_t, typename dst_t>
static __global__ void convert_unary(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i00 >= ne00) {
        return;
    }

    const src_t * x = (const src_t *) vx;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ix = i03*s03 + i02*s02 + i01*s01 + i00;
            const int64_t iy = (i0203*ne01 + i01)*ne00 + i00;
            y[iy] = ggml_cuda_cast<dst_t>(x[ix]);
        }
    }
}

template <typename T> struct alignas(sizeof(T)*4) cvt_vec4 { T v[4]; };

template <typename src_t, typename dst_t>
static __global__ void convert_unary_cont_vec4(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k4) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    const cvt_vec4<src_t> xv = ((const cvt_vec4<src_t> *) vx)[i];

    cvt_vec4<dst_t> yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yv.v[j] = ggml_cuda_cast<dst_t>(xv.v[j]);
    }

    ((cvt_vec4<dst_t> *) y)[i] = yv;
}

template <typename src_t, typename dst_t>
static void convert_unary_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE, (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    convert_unary<src_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <typename src_t, typename dst_t>
static void convert_unary_cont_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    if (k % 4 == 0 &&
        (uintptr_t) vx % alignof(cvt_vec4<src_t>) == 0 &&
        (uintptr_t) y  % alignof(cvt_vec4<dst_t>) == 0) {
        const int64_t k4 = k/4;
        const int64_t num_blocks = (k4 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
        convert_unary_cont_vec4<src_t, dst_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, y, k4);
        return;
    }

    convert_unary_cuda<src_t>(vx, y, k, 1, 1, 1, k, k, k, stream);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q4_K:   return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:   return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:   return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ4_NL: return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_F32:    return convert_unary_cont_cuda<float>;
        case GGML_TYPE_F16:    return convert_unary_cont_cuda<half>;
        default:               return nullptr;
    }
}

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return dequantize_block_q8_0_f16_cuda;
        case GGML_TYPE_Q4_K:   return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:   return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:   return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ4_NL: return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_F32:    return convert_unary_cont_cuda<float>;
        case GGML_TYPE_BF16:   return convert_unary_cont_cuda<nv_bfloat16>;
        default:               return nullptr;
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q4_K:   return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:   return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:   return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ4_NL: return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_F16:    return convert_unary_cont_cuda<half>;
        case GGML_TYPE_BF16:   return convert_unary_cont_cuda<nv_bfloat16>;
        default:               return nullptr;
    }
}

to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type type) {
    if (type == GGML_TYPE_Q8_0) {
        return dequantize_block_q8_0_f16_rows_cuda;
    }
    return nullptr;
}

void ggml_cuda_q8_0_mark_rows(
        const int32_t * rows, int64_t n_rows, uint32_t * row_bits, int64_t ne01, cudaStream_t stream) {
    if (ne01 <= 0) {
        return;
    }
    const int64_t n_words = (ne01 + 31) / 32;
    CUDA_CHECK(cudaMemsetAsync(row_bits, 0, (size_t) n_words * sizeof(uint32_t), stream));
    const int64_t n_blocks = std::max<int64_t>(1, (n_rows + 255) / 256);
    dequant_q8_0_mark_rows<<<(unsigned int) n_blocks, 256, 0, stream>>>(rows, n_rows, row_bits, ne01);
}

void ggml_cuda_dequantize_q8_0_f16_bitset(
        const void * x, half * y, int64_t ne00, int64_t ne01,
        const uint32_t * row_bits, cudaStream_t stream) {
    if (ne00 <= 0 || ne01 <= 0) {
        return;
    }
    const int64_t nparts      = (ne00 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    const int64_t n_halfwords = (ne01 + 15) / 16;
    const dim3 num_blocks((unsigned int) n_halfwords, (unsigned int) nparts, 1);
    if (ne00 % CUDA_Q8_0_NE_ALIGN == 0) {
        dequantize_block_q8_0_f16_bitset<false><<<num_blocks, WARP_SIZE, 0, stream>>>(x, y, ne00, ne01, row_bits);
    } else {
        dequantize_block_q8_0_f16_bitset<true><<<num_blocks, WARP_SIZE, 0, stream>>>(x, y, ne00, ne01, row_bits);
    }
}

to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return convert_unary_cuda<float>;
        case GGML_TYPE_Q8_0: return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_BF16: return convert_unary_cuda<nv_bfloat16>;
        default:             return nullptr;
    }
}

to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return convert_unary_cuda<float, nv_bfloat16>;
        case GGML_TYPE_Q8_0: return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F16:  return convert_unary_cuda<half, nv_bfloat16>;
        default:             return nullptr;
    }
}

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:  return convert_unary_cuda<half, float>;
        case GGML_TYPE_Q8_0: return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_BF16: return convert_unary_cuda<nv_bfloat16, float>;
        default:             return nullptr;
    }
}
