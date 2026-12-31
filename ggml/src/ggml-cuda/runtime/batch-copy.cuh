#pragma once

#include "ggml-backend.h"

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

struct ggml_backend_cuda_context;

struct ggml_cuda_d2d_copy_desc {
    const void * src;
    void *       dst;
    size_t       size;
};

bool ggml_cuda_batch_copy_d2d_begin(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_d2d_copy_desc * copies, size_t count, bool use_prefetch_mark = false);
void ggml_cuda_batch_copy_d2d_join(ggml_backend_cuda_context * cuda_ctx);
bool ggml_cuda_batch_copy_d2d_store(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_d2d_copy_desc * copies, size_t count, bool join_main);
void ggml_cuda_d2d_store_join(ggml_backend_cuda_context * cuda_ctx);

bool ggml_cuda_prefetch_mark(ggml_backend_cuda_context * cuda_ctx);
bool ggml_cuda_h2d_begin(ggml_backend_cuda_context * cuda_ctx);
void ggml_cuda_h2d_copy(ggml_backend_cuda_context * cuda_ctx, ggml_tensor * dst, const void * src_host, size_t offset, size_t size);
void ggml_cuda_h2d_end(ggml_backend_cuda_context * cuda_ctx);
void ggml_cuda_h2d_join(ggml_backend_cuda_context * cuda_ctx);

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);
