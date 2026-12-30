#pragma once

// GGML CPU internal header (Linux x86-64 AVX2 + FMA + F16C)

#include "ggml.h"
#include "ggml-impl.h"

#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params {
    // ith = thread index, nth = number of threads
    int ith, nth;

    // work buffer for all threads
    size_t wsize;
    void * wdata;

    struct ggml_threadpool * threadpool;

    // use reference implementation
    bool use_ref;
};

void ggml_barrier(struct ggml_threadpool * tp);

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value);
int  ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value);

// the internal ops of the CPU backend (see ggml_custom_4d)
bool ggml_cpu_internal_op_supported(const char * id);

#ifdef __cplusplus
}
#endif
