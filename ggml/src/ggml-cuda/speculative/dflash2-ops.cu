#include "dflash2-ops.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "convert.cuh"

// ============================================================================
// DFlash2 fused local convolution ("ggml_internal_dflash2_conv")
// Two-phase optimization history (RTX 4070 sm_89, bench_dflash2, [2048, 8], k=2, g=16):
//   Unfused graph (20 convs/round): ~130 us kernel time + ~125 us mid-DFlash2 graph-chunk stall
//   Phase 1 (high-level CUDA C++ float4, commented below):
//     dflash2_conv x20: 27.44 us total (1.372 us / conv)
//
// static __global__ void dflash2_conv_f32_vec4_cpp(
//         const float * __restrict__ hidden, const float * __restrict__ dynamic,
//         const float * __restrict__ base_side, float * __restrict__ dst,
//         int hidden_size, int block_size, int kernel_size, int group_size,
//         int n_groups, int n_taps, int side) {
//     const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
//     const int c  = c4 * 4;
//     if (c >= hidden_size) return;
//     const int tok = blockIdx.y, t = tok % block_size, active_taps = min(n_taps, t + 1);
//     const int g = c / group_size, h4 = hidden_size / 4;
//     const float4 * hidden4 = (const float4 *) hidden, * base4 = (const float4 *) base_side;
//     float4 * dst4 = (float4 *) dst;
//     const float * dyn_tok = dynamic + ((size_t) (tok * 2 + side) * kernel_size) * n_groups + g;
//     float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
//     for (int tap = 0; tap < active_taps; ++tap) {
//         const float d = dyn_tok[(size_t) tap * n_groups];
//         const float4 b = base4[(size_t) tap * h4 + c4], h = hidden4[(size_t) (tok - tap) * h4 + c4];
//         acc.x = fmaf(b.x + d, h.x, acc.x); acc.y = fmaf(b.y + d, h.y, acc.y);
//         acc.z = fmaf(b.z + d, h.z, acc.z); acc.w = fmaf(b.w + d, h.w, acc.w);
//     }
//     dst4[(size_t) tok * h4 + c4] = acc;
// }
//
//   Phase 2 (active below): PTX inline assembly (sm_89) with fastdiv (zero runtime integer division),
//     specialized dual-tap overlapped ld.global.nc.v4.f32 for kernel_size == 2, and fma.rn.f32:
//     dflash2_conv x20: 24.44 us total (1.222 us / conv, -10.9% vs Phase 1, 5.3x vs unfused)
// ============================================================================

static __global__ void dflash2_conv_f32_vec4_k2_ptx(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base_side,
        float       * __restrict__ dst,
        const int   h4,
        const uint3 block_size_fd,
        const uint3 group_size4_fd,
        const int   n_groups,
        const int   side) {
    const int c4 = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c4 >= h4) {
        return;
    }
    const int tok = (int) blockIdx.y;
    const int t   = (int) fast_div_modulo((uint32_t) tok, block_size_fd).y;
    const int g   = (int) fastdiv((uint32_t) c4, group_size4_fd);

    const float4 * hidden4 = (const float4 *) hidden;
    const float4 * base4   = (const float4 *) base_side;
    float4       * dst4    = (float4 *) dst;

    const float  * p_d0 = dynamic + ((size_t) (tok * 2 + side) * 2) * n_groups + g;
    const float4 * p_b0 = base4 + c4;
    const float4 * p_h0 = hidden4 + (size_t) tok * h4 + c4;
    float4       * p_o  = dst4    + (size_t) tok * h4 + c4;

    if (t > 0) {
        const float  * p_d1 = p_d0 + n_groups;
        const float4 * p_b1 = p_b0 + h4;
        const float4 * p_h1 = p_h0 - h4;
        asm volatile(
            "{\n\t"
            ".reg .f32 d0, d1;\n\t"
            ".reg .f32 b0x, b0y, b0z, b0w, h0x, h0y, h0z, h0w;\n\t"
            ".reg .f32 b1x, b1y, b1z, b1w, h1x, h1y, h1z, h1w;\n\t"
            ".reg .f32 w0, w1, ox, oy, oz, ow;\n\t"
            "ld.global.nc.f32 d0, [%1];\n\t"
            "ld.global.nc.f32 d1, [%2];\n\t"
            "ld.global.nc.v4.f32 {b0x, b0y, b0z, b0w}, [%3];\n\t"
            "ld.global.nc.v4.f32 {b1x, b1y, b1z, b1w}, [%4];\n\t"
            "ld.global.nc.v4.f32 {h0x, h0y, h0z, h0w}, [%5];\n\t"
            "ld.global.nc.v4.f32 {h1x, h1y, h1z, h1w}, [%6];\n\t"
            "add.f32 w0, b0x, d0; add.f32 w1, b1x, d1; mul.f32 ox, w0, h0x; fma.rn.f32 ox, w1, h1x, ox;\n\t"
            "add.f32 w0, b0y, d0; add.f32 w1, b1y, d1; mul.f32 oy, w0, h0y; fma.rn.f32 oy, w1, h1y, oy;\n\t"
            "add.f32 w0, b0z, d0; add.f32 w1, b1z, d1; mul.f32 oz, w0, h0z; fma.rn.f32 oz, w1, h1z, oz;\n\t"
            "add.f32 w0, b0w, d0; add.f32 w1, b1w, d1; mul.f32 ow, w0, h0w; fma.rn.f32 ow, w1, h1w, ow;\n\t"
            "st.global.v4.f32 [%0], {ox, oy, oz, ow};\n\t"
            "}"
            :: "l"(p_o), "l"(p_d0), "l"(p_d1), "l"(p_b0), "l"(p_b1), "l"(p_h0), "l"(p_h1)
            : "memory"
        );
    } else {
        asm volatile(
            "{\n\t"
            ".reg .f32 d0, bx, by, bz, bw, hx, hy, hz, hw, ox, oy, oz, ow;\n\t"
            "ld.global.nc.f32 d0, [%1];\n\t"
            "ld.global.nc.v4.f32 {bx, by, bz, bw}, [%2];\n\t"
            "ld.global.nc.v4.f32 {hx, hy, hz, hw}, [%3];\n\t"
            "add.f32 bx, bx, d0; mul.f32 ox, bx, hx;\n\t"
            "add.f32 by, by, d0; mul.f32 oy, by, hy;\n\t"
            "add.f32 bz, bz, d0; mul.f32 oz, bz, hz;\n\t"
            "add.f32 bw, bw, d0; mul.f32 ow, bw, hw;\n\t"
            "st.global.v4.f32 [%0], {ox, oy, oz, ow};\n\t"
            "}"
            :: "l"(p_o), "l"(p_d0), "l"(p_b0), "l"(p_h0)
            : "memory"
        );
    }
}

static __global__ void dflash2_conv_f32_vec4_ptx(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base_side,
        float       * __restrict__ dst,
        const int   h4,
        const uint3 block_size_fd,
        const uint3 group_size4_fd,
        const int   kernel_size,
        const int   n_groups,
        const int   n_taps,
        const int   side) {
    const int c4 = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c4 >= h4) {
        return;
    }
    const int tok         = (int) blockIdx.y;
    const int t           = (int) fast_div_modulo((uint32_t) tok, block_size_fd).y;
    const int active_taps = min(n_taps, t + 1);
    const int g           = (int) fastdiv((uint32_t) c4, group_size4_fd);

    const float4 * hidden4 = (const float4 *) hidden;
    const float4 * base4   = (const float4 *) base_side;
    float4       * dst4    = (float4 *) dst;

    const float * dyn_tok = dynamic + ((size_t) (tok * 2 + side) * kernel_size) * n_groups + g;

    float ox = 0.0f, oy = 0.0f, oz = 0.0f, ow = 0.0f;
    for (int tap = 0; tap < active_taps; ++tap) {
        const float  * pd = dyn_tok + (size_t) tap * n_groups;
        const float4 * pb = base4   + (size_t) tap * h4 + c4;
        const float4 * ph = hidden4 + (size_t) (tok - tap) * h4 + c4;
        asm volatile(
            "{\n\t"
            ".reg .f32 d, bx, by, bz, bw, hx, hy, hz, hw;\n\t"
            "ld.global.nc.f32 d, [%4];\n\t"
            "ld.global.nc.v4.f32 {bx, by, bz, bw}, [%5];\n\t"
            "ld.global.nc.v4.f32 {hx, hy, hz, hw}, [%6];\n\t"
            "add.f32 bx, bx, d; fma.rn.f32 %0, bx, hx, %0;\n\t"
            "add.f32 by, by, d; fma.rn.f32 %1, by, hy, %1;\n\t"
            "add.f32 bz, bz, d; fma.rn.f32 %2, bz, hz, %2;\n\t"
            "add.f32 bw, bw, d; fma.rn.f32 %3, bw, hw, %3;\n\t"
            "}"
            : "+f"(ox), "+f"(oy), "+f"(oz), "+f"(ow)
            : "l"(pd), "l"(pb), "l"(ph)
        );
    }
    float4 * p_o = dst4 + (size_t) tok * h4 + c4;
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p_o), "f"(ox), "f"(oy), "f"(oz), "f"(ow) : "memory");
}

static __global__ void dflash2_conv_f32_scalar(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base_side,
        float       * __restrict__ dst,
        const int hidden_size,
        const int block_size,
        const int kernel_size,
        const int group_size,
        const int n_groups,
        const int n_taps,
        const int side) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c >= hidden_size) {
        return;
    }
    const int tok         = (int) blockIdx.y;
    const int t           = tok % block_size;
    const int active_taps = min(n_taps, t + 1);
    const int g           = c / group_size;

    const float * dyn_tok = dynamic + ((size_t) (tok * 2 + side) * kernel_size) * n_groups + g;

    float acc = 0.0f;
    for (int tap = 0; tap < active_taps; ++tap) {
        const float w = base_side[(size_t) tap * hidden_size + c] + dyn_tok[(size_t) tap * n_groups];
        acc = fmaf(w, hidden[(size_t) (tok - tap) * hidden_size + c], acc);
    }
    dst[(size_t) tok * hidden_size + c] = acc;
}

bool ggml_cuda_internal_dflash2_conv_supported(const ggml_tensor * op) {
    const ggml_tensor * hidden  = op->src[0];
    const ggml_tensor * dynamic = op->src[1];
    const ggml_tensor * base    = op->src[2];
    if (hidden == nullptr || dynamic == nullptr || base == nullptr) {
        return false;
    }
    if (hidden->type != GGML_TYPE_F32 || dynamic->type != GGML_TYPE_F32 ||
            base->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(hidden) || !ggml_is_contiguous(dynamic) ||
            !ggml_is_contiguous(base) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int32_t * op_p      = (const int32_t *) (&op->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int64_t block_size  = op_p[0];
    const int64_t kernel_size = op_p[1];
    const int64_t group_size  = op_p[2];
    const int64_t side        = op_p[3];

    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    if (block_size <= 0 || kernel_size <= 0 || group_size <= 0 || (side != 0 && side != 1)) {
        return false;
    }
    if (hidden_size <= 0 || n_tokens <= 0 || hidden_size % group_size != 0 || n_tokens % block_size != 0) {
        return false;
    }
    const int64_t n_groups = hidden_size / group_size;
    return op->ne[0] == hidden_size && op->ne[1] == n_tokens &&
           dynamic->ne[0] == 2 * kernel_size * n_groups && dynamic->ne[1] == n_tokens &&
           base->ne[0] == hidden_size && base->ne[1] == kernel_size && base->ne[2] == 2;
}

void ggml_cuda_internal_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int32_t * op_p    = (const int32_t *) (&dst->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int block_size    = op_p[0];
    const int kernel_size   = op_p[1];
    const int group_size    = op_p[2];
    const int side          = op_p[3];
    const int hidden_size   = (int) hidden->ne[0];
    const int n_tokens      = (int) hidden->ne[1];
    const int n_groups      = hidden_size / group_size;
    const int n_taps        = std::min(kernel_size, block_size);
    const size_t s_base2    = base->nb[2] / sizeof(float);

    const float * hidden_p    = (const float *) hidden->data;
    const float * dyn_p       = (const float *) dynamic->data;
    const float * base_side_p = (const float *) base->data + (size_t) side * s_base2;
    float       * dst_p       = (float *) dst->data;

    const bool can_vec4 = (hidden_size % 4 == 0) && (group_size % 4 == 0) &&
                          ((((uintptr_t) hidden_p | (uintptr_t) base_side_p | (uintptr_t) dst_p) & 15) == 0);
    if (can_vec4) {
        constexpr int BS = 128;
        const int h4 = hidden_size / 4;
        const dim3 grid((h4 + BS - 1) / BS, n_tokens);
        const uint3 block_size_fd  = init_fastdiv_values((uint32_t) block_size);
        const uint3 group_size4_fd = init_fastdiv_values((uint32_t) (group_size / 4));
        if (kernel_size == 2 && n_taps == 2) {
            dflash2_conv_f32_vec4_k2_ptx<<<grid, BS, 0, ctx.stream()>>>(
                hidden_p, dyn_p, base_side_p, dst_p,
                h4, block_size_fd, group_size4_fd, n_groups, side);
        } else {
            dflash2_conv_f32_vec4_ptx<<<grid, BS, 0, ctx.stream()>>>(
                hidden_p, dyn_p, base_side_p, dst_p,
                h4, block_size_fd, group_size4_fd, kernel_size, n_groups, n_taps, side);
        }
    } else {
        constexpr int BS = 128;
        const dim3 grid((hidden_size + BS - 1) / BS, n_tokens);
        dflash2_conv_f32_scalar<<<grid, BS, 0, ctx.stream()>>>(
            hidden_p, dyn_p, base_side_p, dst_p,
            hidden_size, block_size, kernel_size, group_size, n_groups, n_taps, side);
    }
}

// ============================================================================
// DFlash2 fused selector lattice ("ggml_internal_dflash2_selector")
// Two-phase optimization history (RTX 4070 sm_89, bench_dflash2, top_k=16, rank=256, n_pos=8, Q8_0):
//   Unfused graph (23 kernels + 8 D2D copies): ~37 us / selector
//   Phase 1 (high-level scalar-LDS CUDA C++, commented below):
//     dflash2_selector: 10.376 us / selector
//
// template <ggml_type table_type>
// static __global__ void dflash2_selector_kernel_cpp(...) {
//     // Scalar SMEM load with rank_stride = rank + 1 and 256 scalar LDS.32 iterations per pair:
//     //   for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
//     //       float sum = of_ids[i];
//     //       for (int r = 0; r < rank; ++r) sum = fmaf(pn[r], pp[r], sum);
//     //   }
// }
//
//   Phase 2 (active below): PTX inline assembly (sm_89) with 16B-aligned SMEM stride (rank + 4,
//     0 bank conflicts for LDS.128), zero runtime divisions in rank-256 fast path,
//     ld.shared.v4.f32 + dual-accumulator fma.rn.f32 unrolled x4, and Q8_0 warp-broadcast scale load:
//     dflash2_selector: 4.663 us / selector (-55.1% vs Phase 1, 7.9x vs unfused)
// ============================================================================

template <ggml_type table_type>
static __device__ __forceinline__ float dflash2_sel_load_elem(const char * row_ptr, const int r) {
    if constexpr (table_type == GGML_TYPE_F32) {
        return ((const float *) row_ptr)[r];
    } else if constexpr (table_type == GGML_TYPE_F16) {
        return __half2float(((const half *) row_ptr)[r]);
    } else if constexpr (table_type == GGML_TYPE_BF16) {
        return __bfloat162float(((const nv_bfloat16 *) row_ptr)[r]);
    } else if constexpr (table_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * blk = (const block_q8_0 *) row_ptr + (r >> 5);
        return __half2float(blk->d) * (float) blk->qs[r & 31];
    } else {
        return 0.0f;
    }
}

// Fast PTX sm_89 dot product of two 16B-aligned shared-memory float vectors of length rank (multiple of 4).
static __device__ __forceinline__ float dflash2_sel_dot_smem_v4_ptx(
        const float * s_a, const float * s_b, const int rank, const float init) {
    const uint32_t addr_a0 = (uint32_t) __cvta_generic_to_shared(s_a);
    const uint32_t addr_b0 = (uint32_t) __cvta_generic_to_shared(s_b);
    float acc0 = init;
    float acc1 = 0.0f;
    for (int r = 0; r < rank; r += 4) {
        const uint32_t aa = addr_a0 + (uint32_t) (r * 4);
        const uint32_t ab = addr_b0 + (uint32_t) (r * 4);
        asm volatile(
            "{\n\t"
            ".reg .f32 a0, a1, a2, a3, b0, b1, b2, b3;\n\t"
            "ld.shared.v4.f32 {a0, a1, a2, a3}, [%2];\n\t"
            "ld.shared.v4.f32 {b0, b1, b2, b3}, [%3];\n\t"
            "fma.rn.f32 %0, a0, b0, %0;\n\t"
            "fma.rn.f32 %1, a1, b1, %1;\n\t"
            "fma.rn.f32 %0, a2, b2, %0;\n\t"
            "fma.rn.f32 %1, a3, b3, %1;\n\t"
            "}"
            : "+f"(acc0), "+f"(acc1)
            : "r"(aa), "r"(ab)
        );
    }
    return acc0 + acc1;
}

static __device__ __forceinline__ int dflash2_remap_id(
        const int id, const int vocab_prefix, const int vocab_tail_delta) {
    return (vocab_prefix > 0 && id >= vocab_prefix) ? (id + vocab_tail_delta) : id;
}

template <ggml_type table_type>
static __global__ void dflash2_selector_kernel_ptx(
        const int32_t * __restrict__ tokens,
        const int32_t * __restrict__ candidates,
        const float   * __restrict__ logits,
        const float   * __restrict__ gate,
        const char    * __restrict__ e_previous,
        const char    * __restrict__ e_next,
        float         * __restrict__ dst,
        const size_t  prev_nb1,
        const size_t  next_nb1,
        const int     tokens_per_block,
        const int     n_positions,
        const int     top_k,
        const int     rank,
        const int     n_embd,
        const int     vocab_prefix,
        const int     vocab_tail_delta) {
    const int ir       = (int) blockIdx.x;
    const int tid      = (int) threadIdx.x;
    const int first    = (ir / n_positions) * tokens_per_block;
    const int position = ir % n_positions;
    const int t        = first + position;

    float * out = dst + (size_t) ir * n_embd;

    if (position == 0) {
        if ((n_embd & 3) == 0 && (((uintptr_t) out) & 15) == 0) {
            float4 * out4 = (float4 *) out;
            const int n4  = n_embd >> 2;
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int c = tid; c < n4; c += (int) blockDim.x) {
                out4[c] = z;
            }
        } else {
            for (int c = tid; c < n_embd; c += (int) blockDim.x) {
                out[c] = 0.0f;
            }
        }
        return;
    }

    const int32_t * ids      = candidates + (size_t) t * top_k;
    const int32_t * ids_prev = candidates + (size_t) (t - 1) * top_k;
    const float   * of_ids   = logits     + (size_t) t * top_k;
    const float   * of_token = gate       + (size_t) t * rank;

    const int n_prev      = position > 1 ? top_k : 1;
    // Pad by +4 floats (16B aligned) so LDS.128 across i=0..15 hits all 32 distinct banks with 0 conflicts.
    const int rank_stride = (rank & 3) == 0 ? (rank + 4) : (rank + 1);

    extern __shared__ float dflash2_sel_smem[];
    float * s_next = dflash2_sel_smem;
    float * s_prev = s_next + (size_t) top_k * rank_stride;

    if (rank == 256) {
        // Division-free fast path: 1 thread per rank coordinate tid in [0..255].
        const float g_val = of_token[tid];
        for (int i = 0; i < top_k; ++i) {
            const int id = dflash2_remap_id(ids[i], vocab_prefix, vocab_tail_delta);
            s_next[(size_t) i * rank_stride + tid] =
                dflash2_sel_load_elem<table_type>(e_next + (size_t) id * next_nb1, tid);
        }
        for (int j = 0; j < n_prev; ++j) {
            const int id = position > 1 ? dflash2_remap_id(ids_prev[j], vocab_prefix, vocab_tail_delta) : tokens[first];
            s_prev[(size_t) j * rank_stride + tid] =
                dflash2_sel_load_elem<table_type>(e_previous + (size_t) id * prev_nb1, tid) * g_val;
        }
    } else {
        const int total_next = top_k * rank;
        for (int idx = tid; idx < total_next; idx += (int) blockDim.x) {
            const int i  = idx / rank;
            const int r  = idx - i * rank;
            const int id = dflash2_remap_id(ids[i], vocab_prefix, vocab_tail_delta);
            s_next[(size_t) i * rank_stride + r] =
                dflash2_sel_load_elem<table_type>(e_next + (size_t) id * next_nb1, r);
        }
        const int total_prev = n_prev * rank;
        for (int idx = tid; idx < total_prev; idx += (int) blockDim.x) {
            const int j  = idx / rank;
            const int r  = idx - j * rank;
            const int id = position > 1 ? dflash2_remap_id(ids_prev[j], vocab_prefix, vocab_tail_delta) : tokens[first];
            s_prev[(size_t) j * rank_stride + r] =
                dflash2_sel_load_elem<table_type>(e_previous + (size_t) id * prev_nb1, r) * of_token[r];
        }
    }

    if (tid < top_k) {
        out[tid] = (float) dflash2_remap_id(ids[tid], vocab_prefix, vocab_tail_delta);
    }
    const int row_used = top_k * (top_k + 1);
    for (int c = row_used + tid; c < n_embd; c += (int) blockDim.x) {
        out[c] = 0.0f;
    }

    __syncthreads();

    const int total_pairs = n_prev * top_k;
    if ((rank & 3) == 0) {
        for (int idx = tid; idx < total_pairs; idx += (int) blockDim.x) {
            const int j = top_k == 16 ? (idx >> 4) : (idx / top_k);
            const int i = top_k == 16 ? (idx & 15) : (idx - j * top_k);
            const float * pn = s_next + (size_t) i * rank_stride;
            const float * pp = s_prev + (size_t) j * rank_stride;
            const float sum  = dflash2_sel_dot_smem_v4_ptx(pn, pp, rank, of_ids[i]);
            if (position > 1) {
                out[top_k * (j + 1) + i] = sum;
            } else {
                for (int jj = 0; jj < top_k; ++jj) {
                    out[top_k * (jj + 1) + i] = sum;
                }
            }
        }
    } else {
        for (int idx = tid; idx < total_pairs; idx += (int) blockDim.x) {
            const int j = idx / top_k;
            const int i = idx - j * top_k;
            const float * pn = s_next + (size_t) i * rank_stride;
            const float * pp = s_prev + (size_t) j * rank_stride;
            float sum = of_ids[i];
            for (int r = 0; r < rank; ++r) {
                sum = fmaf(pn[r], pp[r], sum);
            }
            if (position > 1) {
                out[top_k * (j + 1) + i] = sum;
            } else {
                for (int jj = 0; jj < top_k; ++jj) {
                    out[top_k * (jj + 1) + i] = sum;
                }
            }
        }
    }
}

static size_t ggml_cuda_internal_dflash2_selector_smem(const ggml_tensor * op) {
    const int64_t top_k       = op->src[1]->ne[0];
    const int64_t rank        = op->src[3]->ne[0];
    const int64_t rank_stride = (rank & 3) == 0 ? (rank + 4) : (rank + 1);
    return (size_t) (2 * top_k * rank_stride) * sizeof(float);
}

bool ggml_cuda_internal_dflash2_selector_supported(const ggml_tensor * op) {
    const ggml_tensor * tokens     = op->src[0];
    const ggml_tensor * candidates = op->src[1];
    const ggml_tensor * logits     = op->src[2];
    const ggml_tensor * gate       = op->src[3];
    const ggml_tensor * e_previous = op->src[4];
    const ggml_tensor * e_next     = op->src[5];
    if (!tokens || !candidates || !logits || !gate || !e_previous || !e_next) {
        return false;
    }
    if (tokens->type != GGML_TYPE_I32 || candidates->type != GGML_TYPE_I32 ||
            logits->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (e_previous->type != e_next->type) {
        return false;
    }
    const ggml_type tt = e_previous->type;
    if (tt != GGML_TYPE_F32 && tt != GGML_TYPE_F16 && tt != GGML_TYPE_BF16 && tt != GGML_TYPE_Q8_0) {
        return false;
    }
    if (!ggml_is_contiguous(tokens) || !ggml_is_contiguous(candidates) ||
            !ggml_is_contiguous(logits) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t tokens_per_block = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS);
    const int64_t n_tokens         = ggml_nelements(tokens);
    const int64_t top_k            = candidates->ne[0];
    const int64_t rank             = gate->ne[0];
    if (tokens_per_block <= 0 || n_tokens <= 0 || n_tokens % tokens_per_block != 0 || top_k <= 0 || rank <= 0) {
        return false;
    }
    const int64_t n_blocks = n_tokens / tokens_per_block;
    if (op->ne[1] <= 0 || op->ne[1] % n_blocks != 0 || op->ne[0] < top_k * (top_k + 1)) {
        return false;
    }
    if (candidates->ne[1] != n_tokens || logits->ne[0] != top_k || logits->ne[1] != n_tokens ||
            gate->ne[1] != n_tokens || e_previous->ne[0] != rank || e_next->ne[0] != rank) {
        return false;
    }
    if (tt == GGML_TYPE_Q8_0 && rank % QK8_0 != 0) {
        return false;
    }
    return ggml_cuda_internal_dflash2_selector_smem(op) <= 48 * 1024;
}

void ggml_cuda_internal_dflash2_selector(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * tokens     = dst->src[0];
    const ggml_tensor * candidates = dst->src[1];
    const ggml_tensor * logits     = dst->src[2];
    const ggml_tensor * gate       = dst->src[3];
    const ggml_tensor * e_previous = dst->src[4];
    const ggml_tensor * e_next     = dst->src[5];

    const int tokens_per_block = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int vocab_prefix     = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int vocab_tail_delta = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const int n_blocks         = (int) (ggml_nelements(tokens) / tokens_per_block);
    const int n_positions      = (int) (dst->ne[1] / n_blocks);
    const int top_k            = (int) candidates->ne[0];
    const int rank             = (int) gate->ne[0];
    const int n_embd           = (int) dst->ne[0];
    const int n_rows           = (int) dst->ne[1];
    const size_t smem_bytes    = ggml_cuda_internal_dflash2_selector_smem(dst);

    constexpr int BS = 256;
    const auto launch = [&](auto tag) {
        constexpr ggml_type TT = decltype(tag)::value;
        dflash2_selector_kernel_ptx<TT><<<n_rows, BS, smem_bytes, ctx.stream()>>>(
            (const int32_t *) tokens->data,
            (const int32_t *) candidates->data,
            (const float *)   logits->data,
            (const float *)   gate->data,
            (const char *)    e_previous->data,
            (const char *)    e_next->data,
            (float *)         dst->data,
            e_previous->nb[1],
            e_next->nb[1],
            tokens_per_block, n_positions, top_k, rank, n_embd,
            vocab_prefix, vocab_tail_delta);
    };

    switch (e_previous->type) {
        case GGML_TYPE_F32:  launch(std::integral_constant<ggml_type, GGML_TYPE_F32>{});  break;
        case GGML_TYPE_F16:  launch(std::integral_constant<ggml_type, GGML_TYPE_F16>{});  break;
        case GGML_TYPE_BF16: launch(std::integral_constant<ggml_type, GGML_TYPE_BF16>{}); break;
        case GGML_TYPE_Q8_0: launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); break;
        default: GGML_ABORT("unsupported dflash2_selector table type");
    }
}
