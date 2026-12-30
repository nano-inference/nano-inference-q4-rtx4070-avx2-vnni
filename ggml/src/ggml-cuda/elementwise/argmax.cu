#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

// ============================================================================
// Multi-block PTX sm_89 vectorized argmax for large ncols (DEF-049)
// Two-phase optimization history (RTX 4070 sm_89, bench_argmax_ptx, 8 x 248320 = 7.58 MiB):
//   Baseline (argmax_f32, 1 block/row = 8 blocks on 46 SMs, scalar loads):
//     L2 warm: 43.09 us | Cold VRAM: 71.76 us (nsys server: 69.43 us/round)
//   Phase 1 (high-level CUDA C++, split-col multi-block float4 + stage-2 warp reduce, commented below):
//     bpr=12 (96 blocks): L2 warm 9.36 us (4.61x) | Cold VRAM 20.80 us (3.45x)
//     bpr=24 (192 blocks): L2 warm 9.48 us (4.55x) | Cold VRAM 20.85 us (3.44x)
//
// // Phase 1 C++ stage 1 (replaced by Phase 2 PTX sm_89 below):
// // struct argmax_partial_cpp { float val; int32_t idx; };
// // static __global__ void argmax_f32_p1_stage1_cpp(const float * x, argmax_partial_cpp * part, int32_t ncols, int32_t bpr) {
// //     // float4 __ldg scan per chunk -> warp/block (maxval, min-index) reduction -> part[row * bpr + rb]
// // }
//
//   Phase 2 (active below): PTX sm_89 assembly (ld.global.nc.v4.f32 streaming loads + fast 4-wide max check +
//     shr.s32/lop3.b32 0x1E packed ordered u64 (ord_val << 32 | ~idx) + shfl.sync.bfly.b32 u64 reduction):
//     bpr=12 (96 blocks, 0 spills): L2 warm 9.16 us (4.70x vs base, 1.02x vs P1) | Cold VRAM 20.39 us (3.52x vs base, 1.02x vs P1)
//     bpr=24 (192 blocks, 0 spills): L2 warm 9.03 us (4.77x vs base, 1.05x vs P1) | Cold VRAM 20.37 us (3.52x vs base, 1.02x vs P1)
// ============================================================================
#if defined(__CUDA_ARCH__)
static __device__ __forceinline__ float4 argmax_ldg_f4_ptx(const float * ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint64_t argmax_pack_ptx(float val, int32_t idx) {
    const uint32_t bits = __float_as_uint(val);
    uint32_t mask, ord;
    asm("shr.s32 %0, %1, 31;" : "=r"(mask) : "r"(bits));
    asm("lop3.b32 %0, %1, %2, 0x80000000, 0x1E;" : "=r"(ord) : "r"(bits), "r"(mask));
    return ((uint64_t) ord << 32) | (uint32_t) (~idx);
}

static __device__ __forceinline__ uint64_t argmax_shfl_bfly_u64_ptx(uint64_t v, int off) {
    const uint32_t lo = (uint32_t) v;
    const uint32_t hi = (uint32_t) (v >> 32);
    uint32_t rlo, rhi;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(rlo) : "r"(lo), "r"(off));
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(rhi) : "r"(hi), "r"(off));
    return ((uint64_t) rhi << 32) | rlo;
}
#endif

static __global__ __launch_bounds__(256, 6) void argmax_f32_split_stage1_ptx(
        const float * __restrict__ x, uint64_t * __restrict__ part,
        const int32_t ncols, const int64_t s01, const int32_t bpr) {
#if defined(__CUDA_ARCH__)
    const int64_t row = blockIdx.x / bpr;
    const int32_t rb  = blockIdx.x % bpr;
    const int32_t tid = threadIdx.x;
    const float * rowx = x + row * s01;

    const int32_t cols_per_blk = ((ncols + bpr - 1) / bpr + 3) & ~3;
    const int32_t c0 = min(rb * cols_per_blk, ncols);
    const int32_t c1 = min(c0 + cols_per_blk, ncols);

    float maxval = -INFINITY;
    int32_t argmax = -1;
    if (c0 < c1) {
        const int32_t c1_v4 = c1 & ~3;
        if ((c0 & 3) == 0 && ((((uintptr_t) (rowx + c0)) & 15u) == 0)) {
            for (int32_t c = c0 + tid * 4; c < c1_v4; c += 256 * 4) {
                const float4 v = argmax_ldg_f4_ptx(rowx + c);
                const float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
                if (__builtin_expect(m4 > maxval || (argmax < 0 && m4 == maxval), 0)) {
                    if (v.x > maxval || (argmax < 0 && v.x == maxval)) { maxval = v.x; argmax = c + 0; }
                    if (v.y > maxval || (argmax < 0 && v.y == maxval)) { maxval = v.y; argmax = c + 1; }
                    if (v.z > maxval || (argmax < 0 && v.z == maxval)) { maxval = v.z; argmax = c + 2; }
                    if (v.w > maxval || (argmax < 0 && v.w == maxval)) { maxval = v.w; argmax = c + 3; }
                }
            }
            for (int32_t c = c1_v4 + tid; c < c1; c += 256) {
                const float v = rowx[c];
                if (v > maxval || (argmax < 0 && v == maxval)) { maxval = v; argmax = c; }
            }
        } else {
            for (int32_t c = c0 + tid; c < c1; c += 256) {
                const float v = rowx[c];
                if (v > maxval || (argmax < 0 && v == maxval)) { maxval = v; argmax = c; }
            }
        }
    }

    uint64_t best = (argmax >= 0) ? argmax_pack_ptx(maxval, argmax) : 0ULL;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = argmax_shfl_bfly_u64_ptx(best, off);
        best = (o > best) ? o : best;
    }

    __shared__ uint64_t s_best[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_best[warp] = best;
    }
    __syncthreads();

    if (warp == 0) {
        best = (lane < 8) ? s_best[lane] : 0ULL;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t o = argmax_shfl_bfly_u64_ptx(best, off);
            best = (o > best) ? o : best;
        }
        if (lane == 0) {
            part[row * bpr + rb] = best;
        }
    }
#else
    GGML_UNUSED_VARS(x, part, ncols, s01, bpr);
    NO_DEVICE_CODE;
#endif
}

static __global__ void argmax_f32_split_stage2_ptx(
        const uint64_t * __restrict__ part, int32_t * __restrict__ dst, const int32_t bpr) {
#if defined(__CUDA_ARCH__)
    const int64_t row = blockIdx.x;
    const int     lane = threadIdx.x;
    uint64_t best = 0ULL;
    for (int32_t b = lane; b < bpr; b += 32) {
        const uint64_t v = part[row * bpr + b];
        best = (v > best) ? v : best;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = argmax_shfl_bfly_u64_ptx(best, off);
        best = (o > best) ? o : best;
    }
    if (lane == 0) {
        dst[row] = (best != 0ULL) ? (int32_t) (~((uint32_t) best)) : 0;
    }
#else
    GGML_UNUSED_VARS(part, dst, bpr);
    NO_DEVICE_CODE;
#endif
}

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax < 0 ? 0 : argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t s00 = src0->nb[0] / sizeof(float);
    const int64_t s01 = src0->nb[1] / sizeof(float);
    const auto & dev  = ggml_cuda_info().devices[ggml_cuda_get_device()];

    if (s00 == 1 && ne00 >= 8192 && nrows > 0 && nrows <= 64) {
        const int32_t target_blocks = std::max(dev.nsm * 4, 192);
        const int32_t max_bpr       = std::max<int32_t>(1, std::min<int32_t>(32, (int32_t) (ne00 / 2048)));
        const int32_t bpr           = std::min<int32_t>(max_bpr, std::max<int32_t>(2, (int32_t) ((target_blocks + nrows - 1) / nrows)));
        if (bpr > 1) {
            ggml_cuda_pool_alloc<uint64_t> part_alloc(ctx.pool(), (size_t) nrows * bpr);
            uint64_t * part = part_alloc.get();
            argmax_f32_split_stage1_ptx<<<(unsigned int) (nrows * bpr), 256, 0, stream>>>(
                src0_d, part, (int32_t) ne00, s01, bpr);
            argmax_f32_split_stage2_ptx<<<(unsigned int) nrows, 32, 0, stream>>>(
                part, dst_d, bpr);
            return;
        }
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, s00, s01);
}
