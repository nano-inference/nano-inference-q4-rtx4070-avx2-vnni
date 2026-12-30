#include "ple-sync.cuh"
#include "cache-ops.cuh"
#include "common-launch.cuh"

// -----------------------------------------------------------------------------
// Async PLE sync + PCIe staging copy / IQ4_NL->F32 fused dequant ("ggml_internal_ple_sync_copy", DEF-052)
//
// Phase 1 baseline (C++ CUDA wait + scalar IQ4_NL dequantize directly from host mapped memory):
//   static __global__ void ple_sync_dequant_iq4_nl_ref(float * dst, const uint8_t * host_base, uint32_t n_blocks) {
//       const volatile int32_t * hdr = (const volatile int32_t *) host_base;
//       __shared__ int32_t s_target;
//       if (threadIdx.x == 0) {
//           int32_t target = hdr[0];
//           while (hdr[1] != target) { __nanosleep(64); }
//           __threadfence_system();
//           s_target = target;
//       }
//       __syncthreads();
//       const block_iq4_nl * blks = (const block_iq4_nl *)(host_base + 64u + ((s_target & 1) ? 16384u : 0u));
//       for (uint32_t b = threadIdx.x; b < n_blocks; b += blockDim.x) {
//           const float d = __half2float(blks[b].d);
//           float * y = dst + b * 32u;
//           for (int j = 0; j < 16; ++j) {
//               const uint8_t q = blks[b].qs[j];
//               y[j]      = d * (float) kvalues_iq4nl[q & 0x0f];
//               y[j + 16] = d * (float) kvalues_iq4nl[q >> 4];
//           }
//       }
//   }
//
// Phase 2 PTX sm_89: FIFO gpu_done counter (hdr[2]) + ld.global.cv.s32 wait + fence.sc.sys,
// coherent 128-bit PCIe burst read (ld.global.cv.v4.u32) into SMEM, slot release (st.global.wt.s32),
// and parallel PTX cvt.f32.f16 + vectorized st.global.v4.f32 IQ4_NL->F32 dequantize
// directly into device VRAM (eliminating both the synchronous io_uring wait and
// the CPU get_rows graph split).
// -----------------------------------------------------------------------------
static __global__ void ple_sync_dequant_iq4_nl_ptx(
        float * __restrict__ dst,
        uint8_t * __restrict__ host_base,
        const uint32_t n_blocks) {
    __shared__ int32_t s_target;
    __shared__ alignas(16) uint8_t s_raw[16384];
    __shared__ float s_lut[16];

    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = (float) kvalues_iq4nl[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        int32_t * hdr = (int32_t *) host_base;
        const int32_t * bell_p = hdr + 1;
        int32_t * gpu_done_p   = hdr + 2;
        int32_t prev_done;
        asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(prev_done) : "l"(gpu_done_p));
        const int32_t target = prev_done + 1;
        for (;;) {
            int32_t done;
            asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(done) : "l"(bell_p));
            if ((int32_t) (done - target) >= 0) {
                break;
            }
            __nanosleep(64);
        }
        asm volatile("fence.sc.sys;" ::: "memory");
        s_target = target;
    }
    __syncthreads();

    const uint8_t * src = host_base + 64u + ((s_target & 1) ? 16384u : 0u);
    const uint32_t n_bytes = n_blocks * (uint32_t) sizeof(block_iq4_nl);
    const uint32_t n_vec16 = (n_bytes + 15u) >> 4;
    for (uint32_t idx = threadIdx.x; idx < n_vec16; idx += blockDim.x) {
        uint32_t v0, v1, v2, v3;
        const uint8_t * sp = src + (idx << 4);
        asm volatile(
            "ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
            : "l"(sp));
        uint32_t * dp = (uint32_t *) (s_raw + (idx << 4));
        dp[0] = v0;
        dp[1] = v1;
        dp[2] = v2;
        dp[3] = v3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t * gpu_done_p = ((int32_t *) host_base) + 2;
        asm volatile("fence.sc.sys;" ::: "memory");
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(gpu_done_p), "r"(s_target) : "memory");
    }

    for (uint32_t b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const uint8_t * bp = s_raw + b * (uint32_t) sizeof(block_iq4_nl);
        const uint16_t d_bits = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        float d;
        asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(d_bits));
        const uint8_t * qs = bp + 2;
        float * y_lo = dst + (b << 5);
        float * y_hi = y_lo + 16;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t q0 = qs[g * 4 + 0];
            const uint8_t q1 = qs[g * 4 + 1];
            const uint8_t q2 = qs[g * 4 + 2];
            const uint8_t q3 = qs[g * 4 + 3];
            const float lo0 = d * s_lut[q0 & 0x0f];
            const float lo1 = d * s_lut[q1 & 0x0f];
            const float lo2 = d * s_lut[q2 & 0x0f];
            const float lo3 = d * s_lut[q3 & 0x0f];
            const float hi0 = d * s_lut[q0 >> 4];
            const float hi1 = d * s_lut[q1 >> 4];
            const float hi2 = d * s_lut[q2 >> 4];
            const float hi3 = d * s_lut[q3 >> 4];
            asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(y_lo + g * 4), "f"(lo0), "f"(lo1), "f"(lo2), "f"(lo3) : "memory");
            asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(y_hi + g * 4), "f"(hi0), "f"(hi1), "f"(hi2), "f"(hi3) : "memory");
        }
    }
}

bool ggml_cuda_internal_ple_sync_copy_supported(const ggml_tensor * op) {
    if (op->src[0] == nullptr || !ggml_is_contiguous(op) || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int32_t src_type = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    if (src_type != (int32_t) GGML_TYPE_IQ4_NL) {
        return false;
    }
    const int64_t n_elem = ggml_nelements(op);
    if (n_elem <= 0 || (n_elem % QK4_NL) != 0) {
        return false;
    }
    const size_t src_bytes = (size_t) (n_elem / QK4_NL) * sizeof(block_iq4_nl);
    if (src_bytes == 0 || src_bytes > 16384) {
        return false;
    }
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host));
}

void ggml_cuda_internal_ple_sync_copy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    uint8_t * host = (uint8_t *) const_cast<void *>(ggml_cuda_internal_address(dst, 0));
    GGML_ASSERT(host != nullptr);
    const uint32_t n_blocks = (uint32_t) (ggml_nelements(dst) / QK4_NL);
    ple_sync_dequant_iq4_nl_ptx<<<1, 256, 0, ctx.stream()>>>((float *) dst->data, host, n_blocks);
    CUDA_CHECK(cudaGetLastError());
}
