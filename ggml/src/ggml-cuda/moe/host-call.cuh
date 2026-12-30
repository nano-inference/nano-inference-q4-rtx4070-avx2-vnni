#pragma once

#include "common-context.cuh"

bool ggml_cuda_internal_host_call_supported(const ggml_tensor * op);
void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_host_add_supported(const ggml_tensor * op);
void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
