#pragma once

#include "common-context.cuh"
#include "internal-ops.cuh"

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops, the last one for the host calls

static_assert(CUDA_CACHE_FILL_STREAMS + 2 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

// Phase 2 PTX sm_89 helpers shared by cache_assign and host_call_store (DEF-051).
static __device__ __forceinline__ uint32_t cache_ptx_ballot(const bool pred) {
    uint32_t mask;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }"
                 : "=r"(mask) : "r"((uint32_t) pred));
    return mask;
}

static __device__ __forceinline__ uint32_t cache_ptx_popc(const uint32_t x) {
    uint32_t r;
    asm("popc.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

static __device__ __forceinline__ int32_t cache_ptx_ld_nc_s32(const int32_t * p) {
    int32_t v;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static inline bool ggml_cuda_internal_cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_internal_host_mapped(const void * ptr);
void * ggml_cuda_internal_address(const ggml_tensor * op, const int i);

void ggml_cuda_internal_cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src);
cudaStream_t ggml_cuda_internal_cache_side_stream(ggml_cuda_internal_async & as, const int i);
void ggml_cuda_internal_cache_join_fills(ggml_backend_cuda_context & ctx);
bool ggml_cuda_internal_cache_is_fill(const ggml_tensor * node);
bool ggml_cuda_internal_cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node);

bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op);
void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op);
void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op);
void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
