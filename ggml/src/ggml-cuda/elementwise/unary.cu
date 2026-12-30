#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "unary.cuh"
#include "convert.cuh"
#include "q8_1-store.cuh"

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel(const T * x, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[i])));
}

template <float (*op)(float), typename T>
static void unary_cuda(const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel<op, T>, launch_params, x, dst, k);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel_strided(
        const T * x, T * dst, const uint32_t k,
        const uint3 fd_ne00, const uint3 fd_ne01, const uint3 fd_ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3) {
    const uint32_t i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo(i,    fd_ne00);
    const uint2 d1 = fast_div_modulo(d0.x, fd_ne01);
    const uint2 d2 = fast_div_modulo(d1.x, fd_ne02);
    const size_t src_byte_offset = (size_t) d0.y * nb00 + (size_t) d1.y * nb01 + (size_t) d2.y * nb02 + (size_t) d2.x * nb03;
    const size_t dst_byte_offset = (size_t) d0.y * nb0  + (size_t) d1.y * nb1  + (size_t) d2.y * nb2  + (size_t) d2.x * nb3;
    const T * src_ptr = (const T *)((const char *)x   + src_byte_offset);
          T * dst_ptr = (      T *)((      char *)dst + dst_byte_offset);

    *dst_ptr = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(*src_ptr)));
}

template <float (*op)(float), typename T>
static void unary_cuda_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream) {
    if (k <= 0) {
        return;
    }
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel_strided<op, T>, launch_params,
        x, dst, (uint32_t) k,
        init_fastdiv_values(ne00), init_fastdiv_values(ne01), init_fastdiv_values(ne02),
        nb00, nb01, nb02, nb03, nb0, nb1, nb2, nb3);
}

template <float (*op)(float)>
void ggml_cuda_op_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), stream);
        } else {
            unary_cuda<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), stream);
        }
    } else {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda_strided<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda_strided<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else {
            unary_cuda_strided<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        }
    }
}

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_abs>(ctx, dst);
}

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sgn>(ctx, dst);
}

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_step>(ctx, dst);
}

// Contiguous F32 unary op with simultaneous bit-exact Q8_1 block emission (including zero-padded tail blocks).
template <float (*op)(float)>
static __global__ void unary_op_q8_1_kernel(
        const float * __restrict__ x, float * __restrict__ dst, block_q8_1 * __restrict__ y,
        const int64_t ne0, const int64_t ne0_padded, const int64_t nrows) {
    const int64_t i0  = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (i0 >= ne0_padded || row >= nrows) {
        return;
    }

    float v = 0.0f;
    if (i0 < ne0) {
        v = op(x[row * ne0 + i0]);
        dst[row * ne0 + i0] = v;
    }
    const int64_t ib = row * (ne0_padded / QK8_1) + (i0 >> 5);
    ggml_cuda_store_q8_1_warp32(y, ib, threadIdx.x & 31, v);
}

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_silu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1) {
    GGML_ASSERT(!q8_1.tiles());
    if (q8_1.mmvq != nullptr) {
        const ggml_tensor * src0 = dst->src[0];
        GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));
        const int64_t ne0        = dst->ne[0];
        const int64_t ne0_padded = GGML_PAD(ne0, MATRIX_ROW_PADDING);
        const int64_t nrows      = ggml_nrows(dst);
        GGML_ASSERT(ne0 % QK8_1 == 0);
        const dim3 block_dims(CUDA_SILU_BLOCK_SIZE, 1, 1);
        const dim3 grid_dims((unsigned int) ((ne0_padded + CUDA_SILU_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE), (unsigned int) nrows, 1);
        const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
        ggml_cuda_kernel_launch(unary_op_q8_1_kernel<op_silu>, launch_params,
            (const float *) src0->data, (float *) dst->data, (block_q8_1 *) q8_1.mmvq, ne0, ne0_padded, nrows);
        return;
    }
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_tanh>(ctx, dst);
}

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sigmoid>(ctx, dst);
}

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_exp>(ctx, dst);
}

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqrt>(ctx, dst);
}

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_log>(ctx, dst);
}

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_softplus>(ctx, dst);
}
/* gated ops */

template <float (*op)(float), typename T>
static __global__ void unary_gated_op_kernel(const T * x, const T * g, T * dst, const int64_t n, const int64_t nrows, const int64_t o0, const int64_t o1) {
    const int64_t col = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (col >= n) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t j0 = row * o0 + col;
        const int64_t j1 = row * o1 + col;
        dst[row * n + col] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[j0])) * ggml_cuda_cast<float>(g[j1]));
    }
}

template <float (*op)(float), int q8_kind = 0>
static __global__ void unary_gated_op_f32_vec4(
        const float4 * x4, const float4 * g4, float4 * dst4,
        block_q8_1 * __restrict__ q8_1_dst, int4 * __restrict__ tile_d4, int4 * __restrict__ tile_ds4,
        const int64_t n4, const int64_t nrows, const int64_t o0_4, const int64_t o1_4) {
    const int64_t col4 = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (col4 >= n4) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const float4 xv = x4[row * o0_4 + col4];
        const float4 gv = g4[row * o1_4 + col4];
        const float4 r  = make_float4(op(xv.x) * gv.x, op(xv.y) * gv.y, op(xv.z) * gv.z, op(xv.w) * gv.w);
        dst4[row * n4 + col4] = r;
        constexpr int q8_mode = ggml_cuda_q8_1_kind_mode(q8_kind);
        const ggml_cuda_q8_1_tiles t = ggml_cuda_q8_1_tiles_row<q8_mode>((int) row, 0, (int) (4 * n4), (int) nrows);
        ggml_cuda_store_q8_1_copies_vec4<q8_mode>(q8_1_dst, row * (n4 >> 3) + (col4 >> 3), threadIdx.x & 7, tile_d4, tile_ds4, t, (int) col4, r);
    }
}

template <float (*op)(float), typename T>
static void unary_gated_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream, const ggml_cuda_q8_1_targets & q8_1 = {}) {
    if (k == 0 || n == 0) {
        return;
    }
    const int64_t nrows = k / n;
    if constexpr (std::is_same_v<T, float>) {
        const bool can_vec4 = (n % 4) == 0 && (o0 % 4) == 0 && (o1 % 4) == 0 &&
            (((uintptr_t) x) & 15) == 0 && (((uintptr_t) g) & 15) == 0 && (((uintptr_t) dst) & 15) == 0;
        if (can_vec4) {
            const int64_t n4   = n / 4;
            const int64_t o0_4 = o0 / 4;
            const int64_t o1_4 = o1 / 4;
            const bool contiguous = o0_4 == n4 && o1_4 == n4;
            block_q8_1 * q8_1_rows = (block_q8_1 *) q8_1.mmvq;
            GGML_ASSERT(q8_1_rows == nullptr || k % MATRIX_ROW_PADDING == 0);
            if (q8_1.tiles()) {
                // a contiguous input takes the row shape of the tiles
                const int64_t t_n4    = contiguous ? q8_1.ne10 / 4 : n4;
                const int64_t t_nrows = contiguous ? q8_1.ne11 : nrows;
                GGML_ASSERT((t_n4 * 4) % (q8_1.mmq ? MATRIX_ROW_PADDING : QK_K) == 0);
                GGML_ASSERT(q8_1_rows == nullptr || t_n4 % 8 == 0);
                const int bs = t_n4 <= 128 ? 64 : (t_n4 <= 1024 ? 128 : CUDA_GLU_BLOCK_SIZE);
                const dim3 grid((unsigned int) ((t_n4 + bs - 1) / bs), (unsigned int) std::min<int64_t>(t_nrows, 65535), 1);
                const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(q8_1.mmq ? unary_gated_op_f32_vec4<op, GGML_CUDA_Q8_1_KIND_MMQ> : unary_gated_op_f32_vec4<op, GGML_CUDA_Q8_1_KIND_FEW>, lp,
                    (const float4 *) x, (const float4 *) g, (float4 *) dst, q8_1_rows, q8_1.d4, q8_1.ds4,
                    t_n4, t_nrows, contiguous ? t_n4 : o0_4, contiguous ? t_n4 : o1_4);
                return;
            }
            auto kernel = q8_1_rows != nullptr ? unary_gated_op_f32_vec4<op, GGML_CUDA_Q8_1_KIND_ROWS> : unary_gated_op_f32_vec4<op, GGML_CUDA_Q8_1_KIND_NONE>;
            if (contiguous) {
                const int64_t k4 = k / 4;
                const int bs = k4 <= 1024 ? 64 : (k4 <= 16384 ? 128 : CUDA_GLU_BLOCK_SIZE);
                const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) ((k4 + bs - 1) / bs), 1, 1), dim3(bs, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(kernel, lp, (const float4 *) x, (const float4 *) g, (float4 *) dst, q8_1_rows, nullptr, nullptr, k4, 1, k4, k4);
                return;
            }
            GGML_ASSERT(q8_1_rows == nullptr || n % QK8_1 == 0);
            const int bs = q8_1_rows != nullptr || n4 > 1024 ? CUDA_GLU_BLOCK_SIZE : (n4 <= 128 ? 64 : 128);
            const dim3 grid((unsigned int) ((n4 + bs - 1) / bs), (unsigned int) std::min<int64_t>(nrows, 65535), 1);
            const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(kernel, lp, (const float4 *) x, (const float4 *) g, (float4 *) dst, q8_1_rows, nullptr, nullptr, n4, nrows, o0_4, o1_4);
            return;
        }
    }
    GGML_ASSERT(!q8_1.any());
    const dim3 grid((unsigned int) ((n + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE), (unsigned int) std::min<int64_t>(nrows, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, CUDA_GLU_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_gated_op_kernel<op, T>, launch_params, x, g, dst, n, nrows, o0, o1);
}

template <float (*op)(float)>
void ggml_cuda_op_unary_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1 = {}) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ((const int32_t *) dst->op_params)[1];

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (half *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        nv_bfloat16 * src0_p = (nv_bfloat16 *) src0_d;
        nv_bfloat16 * src1_p = (nv_bfloat16 *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (nv_bfloat16 *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(nv_bfloat16), src1_o / sizeof(nv_bfloat16), stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), stream, q8_1);
    }
}

void ggml_cuda_op_swiglu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1) {
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst, q8_1);
}

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst);
}

/* silu_back */

/* leaky relu */

/* fused unary + mul */

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_impl(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node, const ggml_cuda_q8_1_targets & q8_1 = {}) {
    // unary_node: UNARY op applied to unary_node->src[0]
    // mul_node:   MUL(a, b) where one of a/b is unary_node
    // Output goes to mul_node->data

    const ggml_tensor * unary_src = unary_node->src[0];  // input to the unary op
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(unary_src));
    GGML_ASSERT(unary_src->nb[0] == ggml_element_size(unary_src));
    GGML_ASSERT(ggml_is_contiguous_1(other_src));
    GGML_ASSERT(other_src->nb[0] == ggml_element_size(other_src));
    GGML_ASSERT(ggml_are_same_shape(unary_src, other_src));

    GGML_ASSERT(unary_src->type == GGML_TYPE_F32 || unary_src->type == GGML_TYPE_F16 || unary_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(unary_src->type == other_src->type);
    GGML_ASSERT(unary_src->type == mul_node->type);

    cudaStream_t stream = ctx.stream();

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = unary_src->ne[0];
    const int64_t unary_stride = unary_src->nb[1];
    const int64_t other_stride = other_src->nb[1];

    if (q8_1.any()) {
        GGML_ASSERT(unary_src->type == GGML_TYPE_F32 && ggml_is_contiguous(unary_src) &&
                    ggml_is_contiguous(other_src) && ggml_is_contiguous(mul_node));
        const bool can_vec4 = (nc % 4) == 0 && (unary_stride % 16) == 0 && (other_stride % 16) == 0 &&
            ((((uintptr_t) unary_src->data | (uintptr_t) other_src->data | (uintptr_t) mul_node->data) & 15u) == 0);
        GGML_ASSERT(can_vec4);
        unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                             (float *) mul_node->data, k, nc,
                             unary_stride / sizeof(float), other_stride / sizeof(float), stream, q8_1);
        return;
    }

    if (unary_src->type == GGML_TYPE_F16) {
        unary_gated_cuda<op>((const half *) unary_src->data, (const half *) other_src->data,
                             (half *) mul_node->data, k, nc,
                             unary_stride / sizeof(half), other_stride / sizeof(half), stream);
    } else if (unary_src->type == GGML_TYPE_BF16) {
        unary_gated_cuda<op>((const nv_bfloat16 *) unary_src->data, (const nv_bfloat16 *) other_src->data,
                             (nv_bfloat16 *) mul_node->data, k, nc,
                             unary_stride / sizeof(nv_bfloat16), other_stride / sizeof(nv_bfloat16), stream);
    } else {
        unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                             (float *) mul_node->data, k, nc,
                             unary_stride / sizeof(float), other_stride / sizeof(float), stream);
    }
}

void ggml_cuda_op_unary_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node, const ggml_cuda_q8_1_targets & q8_1) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_mul_impl<op_silu>(ctx, unary_node, mul_node, q8_1);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_impl<op_sigmoid>(ctx, unary_node, mul_node, q8_1);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_mul_impl<op_softplus>(ctx, unary_node, mul_node, q8_1);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused unary+mul");
    }
}

/* fused CONT(2D strided F32 view) + UNARY(sigmoid/silu) + MUL */

template <float (*op)(float)>
static __global__ void unary_mul_strided2d_f32_vec4_kernel(
        const char * __restrict__ cont_src,
        const float4 * other4,
        float4 * dst4,
        const uint32_t n_vec4,
        const uint3 fd_ne0_4,
        const int64_t nb01) {
    const uint32_t idx4 = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx4 >= n_vec4) {
        return;
    }

    const uint2 d0 = fast_div_modulo(idx4, fd_ne0_4);
    const float4 * src4 = (const float4 *) (cont_src + (int64_t) d0.x * nb01) + d0.y;

    const float4 g = *src4;
    const float4 o = other4[idx4];
    dst4[idx4] = make_float4(op(g.x) * o.x, op(g.y) * o.y, op(g.z) * o.z, op(g.w) * o.w);
}

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_strided_cont_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * cont_src,
        ggml_tensor * unary_node, ggml_tensor * mul_node, const int64_t ne0_2d, const int64_t nb01_2d) {
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
    const int64_t k = ggml_nelements(mul_node);
    GGML_ASSERT(k > 0 && k <= INT32_MAX && ne0_2d > 0 && ne0_2d <= INT32_MAX);
    GGML_ASSERT(cont_src->type == GGML_TYPE_F32 && other_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(other_src) && ggml_is_contiguous(mul_node));
    GGML_ASSERT(ne0_2d % 4 == 0 && nb01_2d % 16 == 0);
    GGML_ASSERT((((uintptr_t) cont_src->data | (uintptr_t) other_src->data | (uintptr_t) mul_node->data) & 15u) == 0);

    const uint32_t n_vec4 = (uint32_t) (k / 4);
    constexpr int block_size = 128;
    const int64_t num_blocks = (n_vec4 + block_size - 1) / block_size;
    const ggml_cuda_kernel_launch_params launch_params((dim3) num_blocks, block_size, 0, ctx.stream());
    ggml_cuda_kernel_launch(unary_mul_strided2d_f32_vec4_kernel<op>, launch_params,
        (const char *) cont_src->data, (const float4 *) other_src->data, (float4 *) mul_node->data,
        n_vec4, init_fastdiv_values(ne0_2d / 4), nb01_2d);
}

void ggml_cuda_op_unary_mul_strided_cont(
        ggml_backend_cuda_context & ctx, const ggml_tensor * cont_src,
        ggml_tensor * unary_node, ggml_tensor * mul_node, int64_t ne0_2d, int64_t nb01_2d) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_mul_strided_cont_impl<op_silu>(ctx, cont_src, unary_node, mul_node, ne0_2d, nb01_2d);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_strided_cont_impl<op_sigmoid>(ctx, cont_src, unary_node, mul_node, ne0_2d, nb01_2d);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused cont+unary+mul");
    }
}

/* fused scale + [slice view] + silu (+ optional bit-exact Q8_1 emission) */

template <bool write_scale_dst, bool write_q8_1>
static __global__ void scale_silu_fused_kernel(
        const float * __restrict__ x,
        float * __restrict__ scale_dst,
        float * __restrict__ silu_dst,
        block_q8_1 * __restrict__ q8_1_dst,
        const float scale,
        const float bias,
        const int64_t ne_scale,
        const int64_t ne_silu,
        const int64_t ne_silu_padded,
        const int64_t nrows) {
    const int64_t i0  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (row >= nrows) {
        return;
    }
    float v = 0.0f;
    if (i0 < ne_scale) {
        const float s = scale * x[row * ne_scale + i0] + bias;
        if constexpr (write_scale_dst) {
            scale_dst[row * ne_scale + i0] = s;
        }
        if (i0 < ne_silu) {
            v = op_silu(s);
            silu_dst[row * ne_silu + i0] = v;
        }
    }
    if constexpr (write_q8_1) {
        if (i0 < ne_silu_padded) {
            const int64_t ib = row * (ne_silu_padded / QK8_1) + (i0 >> 5);
            ggml_cuda_store_q8_1_warp32(q8_1_dst, ib, threadIdx.x & 31, v);
        }
    }
}

void ggml_cuda_op_scale_silu_fused(
        ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * silu_node,
        bool write_scale_dst, void * q8_1_rows) {
    const ggml_tensor * src = scale_node->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_F32 && scale_node->type == GGML_TYPE_F32 && silu_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(scale_node) && ggml_is_contiguous(silu_node));

    float scale = 1.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scale_node->op_params + 1, sizeof(float));

    const int64_t ne_scale       = scale_node->ne[0];
    const int64_t ne_silu        = silu_node->ne[0];
    const int64_t nrows          = ggml_nrows(scale_node);
    const int64_t ne_silu_padded = GGML_PAD(ne_silu, MATRIX_ROW_PADDING);
    GGML_ASSERT(ne_silu <= ne_scale && nrows == ggml_nrows(silu_node) && nrows <= 65535);
    GGML_ASSERT(q8_1_rows == nullptr || ne_silu % QK8_1 == 0);

    const int64_t max_cols = q8_1_rows != nullptr ? std::max(ne_scale, ne_silu_padded) : ne_scale;
    const dim3 block_dims(CUDA_SILU_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims((unsigned int) ((max_cols + CUDA_SILU_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE), (unsigned int) nrows, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = write_scale_dst ?
        (q8_1_rows != nullptr ? scale_silu_fused_kernel<true, true>  : scale_silu_fused_kernel<true, false>) :
        (q8_1_rows != nullptr ? scale_silu_fused_kernel<false, true> : scale_silu_fused_kernel<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params, (const float *) src->data, (float *) scale_node->data, (float *) silu_node->data,
        (block_q8_1 *) q8_1_rows, scale, bias, ne_scale, ne_silu, ne_silu_padded, nrows);
}

/* fused sigmoid(scalar_gate) * shexp + moe_out (MoE shared-expert gated add) */

static __global__ void sigmoid_bcast_mul_add_f32_vec4(
        const float * __restrict__ gate_in,
        const float4 * __restrict__ shexp4,
        const float4 * __restrict__ moe4,
        float4 * __restrict__ dst4,
        const int64_t ne04,
        const int64_t nrows) {
    const int64_t i4  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (i4 >= ne04 || row >= nrows) {
        return;
    }
    const float g   = op_sigmoid(gate_in[row]);
    const int64_t o = row * ne04 + i4;
    const float4 s  = shexp4[o];
    const float4 m  = moe4[o];
    dst4[o] = make_float4(m.x + s.x * g, m.y + s.y * g, m.z + s.z * g, m.w + s.w * g);
}

void ggml_cuda_op_sigmoid_bcast_mul_add(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate_in,
        const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst) {
    GGML_ASSERT(gate_in->type == GGML_TYPE_F32 && shexp->type == GGML_TYPE_F32 &&
                moe_out->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(gate_in) && ggml_is_contiguous(shexp) &&
                ggml_is_contiguous(moe_out) && ggml_is_contiguous(dst));
    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    GGML_ASSERT(gate_in->ne[0] == 1 && ggml_nrows(gate_in) == nrows && nrows <= 65535);
    GGML_ASSERT(ne0 % 4 == 0 && (((uintptr_t) shexp->data | (uintptr_t) moe_out->data | (uintptr_t) dst->data) & 15u) == 0);

    const int64_t ne04 = ne0 / 4;
    const dim3 grid_dims((unsigned int) ((ne04 + CUDA_SIGMOID_BLOCK_SIZE - 1) / CUDA_SIGMOID_BLOCK_SIZE), (unsigned int) nrows, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, dim3(CUDA_SIGMOID_BLOCK_SIZE, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(sigmoid_bcast_mul_add_f32_vec4, launch_params,
        (const float *) gate_in->data, (const float4 *) shexp->data,
        (const float4 *) moe_out->data, (float4 *) dst->data, ne04, nrows);
}

/* fused dot(w_gate, x) -> sigmoid -> mul(shexp) -> add(moe_out) */

template <int block_size>
static __global__ void dot_sigmoid_bcast_mul_add_f32_vec4(
        const float4 * __restrict__ w4,
        const float4 * __restrict__ x4,
        const float4 * __restrict__ shexp4,
        const float4 * __restrict__ moe4,
        float4 * __restrict__ dst4,
        const int k4,
        const int ne04,
        const int nrows) {
    constexpr int nwarps = block_size / WARP_SIZE;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (row >= nrows) {
        return;
    }


    const float4 * x4_row = x4 + int64_t(row) * k4;
    float sum = 0.0f;
#pragma unroll 2
    for (int col4 = tid; col4 < k4; col4 += block_size) {
        const float4 tx = w4[col4];
        const float4 ty = x4_row[col4];
        sum = fmaf(tx.x, ty.x, sum);
        sum = fmaf(tx.y, ty.y, sum);
        sum = fmaf(tx.z, ty.z, sum);
        sum = fmaf(tx.w, ty.w, sum);
    }

    __shared__ float s_buf[nwarps + 1];
    sum = warp_reduce_sum<WARP_SIZE, true>(sum);
    if (lane == 0) {
        s_buf[wid] = sum;
    }
    __syncthreads();

    if (wid == 0) {
        float val = lane < nwarps ? s_buf[lane] : 0.0f;
        val = warp_reduce_sum<nwarps, true>(val);
        if (lane == 0) {
            s_buf[nwarps] = op_sigmoid(val);
        }
    }
    __syncthreads();

    const float g = s_buf[nwarps];
    const int64_t base = int64_t(row) * ne04;
    for (int col4 = tid; col4 < ne04; col4 += block_size) {
        const float4 s = shexp4[base + col4];
        const float4 m = moe4[base + col4];
        dst4[base + col4] = make_float4(m.x + s.x * g, m.y + s.y * g, m.z + s.z * g, m.w + s.w * g);
    }
}

void ggml_cuda_op_dot_sigmoid_bcast_mul_add(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * x,
        const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst) {
    GGML_ASSERT(w_gate->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                shexp->type == GGML_TYPE_F32 && moe_out->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w_gate) && ggml_is_contiguous(x) &&
                ggml_is_contiguous(shexp) && ggml_is_contiguous(moe_out) && ggml_is_contiguous(dst));
    const int64_t k     = w_gate->ne[0];
    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    GGML_ASSERT(k % 4 == 0 && ne0 % 4 == 0 && nrows > 0 && nrows <= 65535);
    GGML_ASSERT((((uintptr_t) w_gate->data | (uintptr_t) x->data |
                  (uintptr_t) shexp->data  | (uintptr_t) moe_out->data | (uintptr_t) dst->data) & 15u) == 0);

    const int k4   = (int) (k / 4);
    const int ne04 = (int) (ne0 / 4);
    const dim3 grid_dims((unsigned int) nrows, 1, 1);
    const bool use_bs128 = (k < 256 * 4) || (nrows <= 256 && k <= 2048);
    if (use_bs128) {
        const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(128, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(dot_sigmoid_bcast_mul_add_f32_vec4<128>, lp,
            (const float4 *) w_gate->data, (const float4 *) x->data,
            (const float4 *) shexp->data, (const float4 *) moe_out->data,
            (float4 *) dst->data, k4, ne04, (int) nrows);
    } else {
        const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(256, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(dot_sigmoid_bcast_mul_add_f32_vec4<256>, lp,
            (const float4 *) w_gate->data, (const float4 *) x->data,
            (const float4 *) shexp->data, (const float4 *) moe_out->data,
            (float4 *) dst->data, k4, ne04, (int) nrows);
    }
}

