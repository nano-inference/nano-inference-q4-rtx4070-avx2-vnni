// Force-included by the GPU backend; marks device compilation passes.
#pragma once

#if defined(__CUDA_ARCH__)
#    define GGML_IS_DEVICE_COMPILE
#endif
