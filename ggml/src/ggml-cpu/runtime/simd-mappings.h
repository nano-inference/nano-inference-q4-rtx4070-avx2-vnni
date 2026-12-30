#pragma once

#include "ggml-cpu-impl.h"

// x86-64 AVX2 + FMA + F16C SIMD mappings

#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__F16C__) || !defined(__AVXVNNI__)
#error "Nano Inference CPU kernels require x86-64 AVX2 + FMA + F16C + AVX-VNNI (build with GGML_NATIVE=ON on the target)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// precomputed f32 table for f16 (256 KB), initialized in ggml_cpu_init()
extern float ggml_table_f32_f16[1 << 16];

// FP16 -> FP32 uses the LUT (faster than F16C scalar cvtsh_ss on Intel AVX2);
// FP32 -> FP16 uses F16C hardware conversion.
inline static float ggml_lookup_fp16_to_fp32(ggml_fp16_t f) {
    uint16_t s;
    memcpy(&s, &f, sizeof(uint16_t));
    return ggml_table_f32_f16[s];
}

#define GGML_CPU_FP16_TO_FP32(x) ggml_lookup_fp16_to_fp32(x)
#define GGML_CPU_FP32_TO_FP16(x) _cvtss_sh(x, 0)

#define GGML_SIMD

// F32 AVX2 + FMA
#define GGML_F32_STEP 32
#define GGML_F32_EPR  8

#define GGML_F32x8               __m256
#define GGML_F32x8_ZERO          _mm256_setzero_ps()
#define GGML_F32x8_SET1(x)       _mm256_set1_ps(x)
#define GGML_F32x8_LOAD          _mm256_loadu_ps
#define GGML_F32x8_STORE         _mm256_storeu_ps
#define GGML_F32x8_FMA(a, b, c)  _mm256_fmadd_ps(b, c, a)
#define GGML_F32x8_ADD           _mm256_add_ps
#define GGML_F32x8_MUL           _mm256_mul_ps
#define GGML_F32x8_REDUCE(res, x)                                 \
do {                                                              \
    int offset = GGML_F32_ARR >> 1;                               \
    for (int i = 0; i < offset; ++i) {                            \
        x[i] = _mm256_add_ps(x[i], x[offset+i]);                  \
    }                                                             \
    offset >>= 1;                                                 \
    for (int i = 0; i < offset; ++i) {                            \
        x[i] = _mm256_add_ps(x[i], x[offset+i]);                  \
    }                                                             \
    offset >>= 1;                                                 \
    for (int i = 0; i < offset; ++i) {                            \
        x[i] = _mm256_add_ps(x[i], x[offset+i]);                  \
    }                                                             \
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(x[0]),    \
                                 _mm256_extractf128_ps(x[0], 1)); \
    const __m128 t1 = _mm_hadd_ps(t0, t0);                        \
    res = (ggml_float) _mm_cvtss_f32(_mm_hadd_ps(t1, t1));        \
} while (0)

#define GGML_F32_VEC        GGML_F32x8
#define GGML_F32_VEC_ZERO   GGML_F32x8_ZERO
#define GGML_F32_VEC_SET1   GGML_F32x8_SET1
#define GGML_F32_VEC_LOAD   GGML_F32x8_LOAD
#define GGML_F32_VEC_STORE  GGML_F32x8_STORE
#define GGML_F32_VEC_FMA    GGML_F32x8_FMA
#define GGML_F32_VEC_ADD    GGML_F32x8_ADD
#define GGML_F32_VEC_MUL    GGML_F32x8_MUL
#define GGML_F32_VEC_REDUCE GGML_F32x8_REDUCE

// F16 AVX2 + FMA + F16C (widened to F32 in-register)
#define GGML_F16_STEP 32
#define GGML_F16_EPR  8

#define GGML_F32Cx8              __m256
#define GGML_F32Cx8_ZERO         _mm256_setzero_ps()
#define GGML_F32Cx8_SET1(x)      _mm256_set1_ps(x)
#define GGML_F32Cx8_LOAD(x)      _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x)))
#define GGML_F32Cx8_STORE(x, y)  _mm_storeu_si128((__m128i *)(x), _mm256_cvtps_ph(y, 0))
#define GGML_F32Cx8_FMA          GGML_F32x8_FMA
#define GGML_F32Cx8_ADD          _mm256_add_ps
#define GGML_F32Cx8_MUL          _mm256_mul_ps
#define GGML_F32Cx8_REDUCE       GGML_F32x8_REDUCE

#define GGML_F16_VEC                GGML_F32Cx8
#define GGML_F16_VEC_ZERO           GGML_F32Cx8_ZERO
#define GGML_F16_VEC_SET1           GGML_F32Cx8_SET1
#define GGML_F16_VEC_LOAD(p, i)     GGML_F32Cx8_LOAD(p)
#define GGML_F16_VEC_STORE(p, r, i) GGML_F32Cx8_STORE(p, r[i])
#define GGML_F16_VEC_FMA            GGML_F32Cx8_FMA
#define GGML_F16_VEC_ADD            GGML_F32Cx8_ADD
#define GGML_F16_VEC_MUL            GGML_F32Cx8_MUL
#define GGML_F16_VEC_REDUCE         GGML_F32Cx8_REDUCE

#define GGML_F32_ARR (GGML_F32_STEP/GGML_F32_EPR)
#define GGML_F16_ARR (GGML_F16_STEP/GGML_F16_EPR)

#define GGML_F16_DOT_STEP           GGML_F16_STEP
#define GGML_F16_DOT_EPR            GGML_F16_EPR
#define GGML_F16_DOT_ARR            GGML_F16_ARR
#define GGML_F16_DOT_VEC            GGML_F16_VEC
#define GGML_F16_DOT_VEC_ZERO       GGML_F16_VEC_ZERO
#define GGML_F16_DOT_VEC_LOAD       GGML_F16_VEC_LOAD
#define GGML_F16_DOT_VEC_FMA        GGML_F16_VEC_FMA
#define GGML_F16_DOT_VEC_REDUCE     GGML_F16_VEC_REDUCE

#ifdef __cplusplus
}
#endif
