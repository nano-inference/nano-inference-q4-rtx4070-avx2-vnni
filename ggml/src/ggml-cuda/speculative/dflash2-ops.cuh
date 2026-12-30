#pragma once

#include "common-context.cuh"

bool ggml_cuda_internal_dflash2_conv_supported(const ggml_tensor * op);
void ggml_cuda_internal_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_internal_dflash2_selector_supported(const ggml_tensor * op);
void ggml_cuda_internal_dflash2_selector(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
