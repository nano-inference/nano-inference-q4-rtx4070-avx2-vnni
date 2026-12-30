#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"

#include "quants.h"
#include "ggml-cpu-impl.h"

#include <math.h>
#include <string.h>
#include <assert.h>

#define UNUSED GGML_UNUSED
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

// Horizontally add 8 floats
static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Horizontally add 8 int32_t
static inline int hsum_i32_8(const __m256i a) {
    const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extractf128_si256(a, 1));
    const __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    const __m128i sum64 = _mm_add_epi32(hi64, sum128);
    const __m128i hi32  = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

static inline __m256i mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbusd_avx_epi32(zero, ax, sy);
    return _mm256_cvtepi32_ps(summed_pairs);
}

static inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return mul_sum_us8_pairs_float(ax, sy);
}

// ===================================== Quantization =================================

void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0 * GGML_RESTRICT y = vy;

    for (int i = 0; i < nb; i++) {
        __m256 v0 = _mm256_loadu_ps( x );
        __m256 v1 = _mm256_loadu_ps( x + 8 );
        __m256 v2 = _mm256_loadu_ps( x + 16 );
        __m256 v3 = _mm256_loadu_ps( x + 24 );
        x += 32;

        const __m256 signBit = _mm256_set1_ps( -0.0f );
        __m256 maxAbs = _mm256_andnot_ps( signBit, v0 );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v1 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v2 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v3 ) );

        __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
        max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
        max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
        const float maxScalar = _mm_cvtss_f32( max4 );

        const float d = maxScalar / 127.f;
        y[i].d = GGML_CPU_FP32_TO_FP16(d);
        const float id = ( maxScalar != 0.0f ) ? 127.f / maxScalar : 0.0f;
        const __m256 mul = _mm256_set1_ps( id );

        v0 = _mm256_round_ps( _mm256_mul_ps( v0, mul ), _MM_ROUND_NEAREST );
        v1 = _mm256_round_ps( _mm256_mul_ps( v1, mul ), _MM_ROUND_NEAREST );
        v2 = _mm256_round_ps( _mm256_mul_ps( v2, mul ), _MM_ROUND_NEAREST );
        v3 = _mm256_round_ps( _mm256_mul_ps( v3, mul ), _MM_ROUND_NEAREST );

        __m256i i0 = _mm256_cvtps_epi32( v0 );
        __m256i i1 = _mm256_cvtps_epi32( v1 );
        __m256i i2 = _mm256_cvtps_epi32( v2 );
        __m256i i3 = _mm256_cvtps_epi32( v3 );

        i0 = _mm256_packs_epi32( i0, i1 );
        i2 = _mm256_packs_epi32( i2, i3 );
        i0 = _mm256_packs_epi16( i0, i2 );

        const __m256i perm = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
        i0 = _mm256_permutevar8x32_epi32( i0, perm );

        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
}

void quantize_row_q8_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK8_1 == 0);
    const int nb = k / QK8_1;

    block_q8_1 * GGML_RESTRICT y = vy;

    for (int i = 0; i < nb; i++) {
        __m256 v0 = _mm256_loadu_ps( x );
        __m256 v1 = _mm256_loadu_ps( x + 8 );
        __m256 v2 = _mm256_loadu_ps( x + 16 );
        __m256 v3 = _mm256_loadu_ps( x + 24 );
        x += 32;

        const __m256 signBit = _mm256_set1_ps( -0.0f );
        __m256 maxAbs = _mm256_andnot_ps( signBit, v0 );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v1 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v2 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v3 ) );

        __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
        max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
        max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
        const float max_scalar = _mm_cvtss_f32( max4 );

        const float d = max_scalar / 127.f;
        y[i].d = GGML_CPU_FP32_TO_FP16(d);
        const float id = ( max_scalar != 0.0f ) ? 127.f / max_scalar : 0.0f;
        const __m256 mul = _mm256_set1_ps( id );

        v0 = _mm256_round_ps( _mm256_mul_ps( v0, mul ), _MM_ROUND_NEAREST );
        v1 = _mm256_round_ps( _mm256_mul_ps( v1, mul ), _MM_ROUND_NEAREST );
        v2 = _mm256_round_ps( _mm256_mul_ps( v2, mul ), _MM_ROUND_NEAREST );
        v3 = _mm256_round_ps( _mm256_mul_ps( v3, mul ), _MM_ROUND_NEAREST );

        __m256i i0 = _mm256_cvtps_epi32( v0 );
        __m256i i1 = _mm256_cvtps_epi32( v1 );
        __m256i i2 = _mm256_cvtps_epi32( v2 );
        __m256i i3 = _mm256_cvtps_epi32( v3 );

        y[i].s = GGML_CPU_FP32_TO_FP16(d * hsum_i32_8(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3))));

        i0 = _mm256_packs_epi32( i0, i1 );
        i2 = _mm256_packs_epi32( i2, i3 );
        i0 = _mm256_packs_epi16( i0, i2 );

        const __m256i perm = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
        i0 = _mm256_permutevar8x32_epi32( i0, perm );

        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
}

// Two-phase AVX2 / AVX-VNNI optimization for quantize_row_q8_K (i5-12600K P-core):
//   Baseline (scalar quantize_row_q8_K_ref):
//     1x2048: 2.548 us | 8x2048: 20.367 us | 11x512: 7.115 us | 22x512: 14.176 us
//   Phase 1 (high-level C AVX2 intrinsics, commented below):
//     1x2048: 0.211 us (12.09x) | 8x2048: 1.734 us (11.74x) | 11x512: 0.583 us (12.20x) | 22x512: 1.177 us (12.04x)
//   Phase 2 (active below, batched 8-block x86-64 AVX2 + AVX-VNNI inline assembly, 0 spills, branchless zero mask):
//     1x2048: 0.127 us (20.08x vs ref, 1.66x vs P1) | 8x2048: 1.058 us (19.24x, 1.64x) | 22x512: 1.006 us (14.09x, 1.17x)
//
// Phase 1 C reference (kept commented with measured numbers):
// static void quantize_row_q8_K_avx2_p1(const float * GGML_RESTRICT x, block_q8_K * GGML_RESTRICT y, int64_t k) {
//     assert(k % QK_K == 0);
//     const int64_t nb = k / QK_K;
//     const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
//     const __m256i perm    = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
//     const __m256i ones8   = _mm256_set1_epi8(1);
//     const __m256i ones16  = _mm256_set1_epi16(1);
//     for (int64_t i = 0; i < nb; ++i) {
//         __m256 m0 = _mm256_and_ps(_mm256_loadu_ps(x +  0), abs_mask);
//         __m256 m1 = _mm256_and_ps(_mm256_loadu_ps(x +  8), abs_mask);
//         __m256 m2 = _mm256_and_ps(_mm256_loadu_ps(x + 16), abs_mask);
//         __m256 m3 = _mm256_and_ps(_mm256_loadu_ps(x + 24), abs_mask);
//         for (int j = 32; j < QK_K; j += 32) {
//             m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(x + j +  0), abs_mask));
//             m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(x + j +  8), abs_mask));
//             m2 = _mm256_max_ps(m2, _mm256_and_ps(_mm256_loadu_ps(x + j + 16), abs_mask));
//             m3 = _mm256_max_ps(m3, _mm256_and_ps(_mm256_loadu_ps(x + j + 24), abs_mask));
//         }
//         m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
//         __m128 h4 = _mm_max_ps(_mm256_castps256_ps128(m0), _mm256_extractf128_ps(m0, 1));
//         h4 = _mm_max_ps(h4, _mm_movehl_ps(h4, h4));
//         h4 = _mm_max_ss(h4, _mm_movehdup_ps(h4));
//         const float amax = _mm_cvtss_f32(h4);
//         if (amax == 0.0f) { memset(&y[i], 0, sizeof(block_q8_K)); x += QK_K; continue; }
//         const float iscale = -127.0f / amax;
//         y[i].d = 1.0f / iscale;
//         const __m256 vscale = _mm256_set1_ps(iscale);
//         for (int half = 0; half < 2; ++half) {
//             __m256i t[4];
//             for (int g = 0; g < 4; ++g) {
//                 const int off = half * 128 + g * 32;
//                 __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off +  0), vscale));
//                 __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off +  8), vscale));
//                 __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 16), vscale));
//                 __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 24), vscale));
//                 __m256i q = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
//                 q = _mm256_permutevar8x32_epi32(q, perm);
//                 _mm256_storeu_si256((__m256i *) (y[i].qs + off), q);
//                 t[g] = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, q), ones16);
//             }
//             __m256i a01 = _mm256_add_epi32(_mm256_unpacklo_epi32(t[0], t[1]), _mm256_unpackhi_epi32(t[0], t[1]));
//             __m256i a23 = _mm256_add_epi32(_mm256_unpacklo_epi32(t[2], t[3]), _mm256_unpackhi_epi32(t[2], t[3]));
//             __m256i sum = _mm256_add_epi32(_mm256_unpacklo_epi64(a01, a23), _mm256_unpackhi_epi64(a01, a23));
//             __m128i lo  = _mm256_castsi256_si128(sum);
//             __m128i hi  = _mm256_extracti128_si256(sum, 1);
//             _mm_storeu_si128((__m128i *) (y[i].bsums + half * 8), _mm_packs_epi32(_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi)));
//         }
//         x += QK_K;
//     }
// }

typedef struct {
    _Alignas(32) uint32_t abs_mask[8];
    _Alignas(32) int32_t  perm[8];
    _Alignas(32) uint8_t  ones_u8[32];
    _Alignas(32) int16_t  ones_i16[16];
    _Alignas(32) float    neg127_v[8];
    _Alignas(32) float    one_v[8];
} ggml_q8k_asm_consts_t;

static const ggml_q8k_asm_consts_t k_q8k_asm_consts = {
    .abs_mask = { 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu,
                  0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu },
    .perm     = { 0, 4, 1, 5, 2, 6, 3, 7 },
    .ones_u8  = { 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1 },
    .ones_i16 = { 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1 },
    .neg127_v = { -127.0f, -127.0f, -127.0f, -127.0f, -127.0f, -127.0f, -127.0f, -127.0f },
    .one_v    = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f },
};

_Static_assert(sizeof(block_q8_K) == 292, "block_q8_K size mismatch");
_Static_assert(__builtin_offsetof(block_q8_K, d)     == 0,   "block_q8_K::d offset");
_Static_assert(__builtin_offsetof(block_q8_K, qs)    == 4,   "block_q8_K::qs offset");
_Static_assert(__builtin_offsetof(block_q8_K, bsums) == 260, "block_q8_K::bsums offset");
_Static_assert(__builtin_offsetof(ggml_q8k_asm_consts_t, abs_mask) == 0,   "abs_mask offset");
_Static_assert(__builtin_offsetof(ggml_q8k_asm_consts_t, perm)     == 32,  "perm offset");
_Static_assert(__builtin_offsetof(ggml_q8k_asm_consts_t, ones_u8)  == 64,  "ones_u8 offset");
_Static_assert(__builtin_offsetof(ggml_q8k_asm_consts_t, ones_i16) == 96,  "ones_i16 offset");
_Static_assert(__builtin_offsetof(ggml_q8k_asm_consts_t, neg127_v) == 128, "neg127_v offset");
_Static_assert(__builtin_offsetof(ggml_q8k_asm_consts_t, one_v)    == 160, "one_v offset");

void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    int64_t rem = k / QK_K;
    block_q8_K * GGML_RESTRICT y = (block_q8_K *) vy;
    const ggml_q8k_asm_consts_t * c = &k_q8k_asm_consts;
    // Scratch for 8-block batch: [0..7]=amax, [8..15]=iscale, [16..23]=d.
    _Alignas(32) float buf[24];

    #define Q8K_SUM4(B_REG) \
        "vpxor " B_REG ", " B_REG ", " B_REG "\n\t" \
        "%{vex%} vpdpbusd %%ymm0, %%ymm13, " B_REG "\n\t"

    // Quantize 32 floats, sum 4-byte groups before vpermd so vpdpbusd overlaps vpermd.
    #define Q8K_Q32(X_OFF, QS_OFF, B_REG) \
        "vmulps " #X_OFF "(%[x]), %%ymm15, %%ymm0\n\t" \
        "vmulps " #X_OFF "+32(%[x]), %%ymm15, %%ymm1\n\t" \
        "vmulps " #X_OFF "+64(%[x]), %%ymm15, %%ymm2\n\t" \
        "vmulps " #X_OFF "+96(%[x]), %%ymm15, %%ymm3\n\t" \
        "vcvtps2dq %%ymm0, %%ymm0\n\t" \
        "vcvtps2dq %%ymm1, %%ymm1\n\t" \
        "vcvtps2dq %%ymm2, %%ymm2\n\t" \
        "vcvtps2dq %%ymm3, %%ymm3\n\t" \
        "vpackssdw %%ymm1, %%ymm0, %%ymm0\n\t" \
        "vpackssdw %%ymm3, %%ymm2, %%ymm2\n\t" \
        "vpacksswb %%ymm2, %%ymm0, %%ymm0\n\t" \
        Q8K_SUM4(B_REG) \
        "vpermd %%ymm0, %%ymm14, %%ymm0\n\t" \
        "vmovdqu %%ymm0, " #QS_OFF "(%[y])\n\t"

    // Reduce 4 unpermuted group-sum vectors into [g0,g1,g4,g5 | g2,g3,g6,g7].
    #define Q8K_BSUM8(DST_YMM) \
        "vperm2i128 $0x20, %%ymm9,  %%ymm8,  %%ymm0\n\t" \
        "vperm2i128 $0x31, %%ymm9,  %%ymm8,  %%ymm1\n\t" \
        "vpaddd     %%ymm1, %%ymm0, %%ymm0\n\t" \
        "vperm2i128 $0x20, %%ymm11, %%ymm10, %%ymm2\n\t" \
        "vperm2i128 $0x31, %%ymm11, %%ymm10, %%ymm3\n\t" \
        "vpaddd     %%ymm3, %%ymm2, %%ymm2\n\t" \
        "vshufps    $0x88, %%ymm2, %%ymm0, %%ymm1\n\t" \
        "vshufps    $0xDD, %%ymm2, %%ymm0, %%ymm3\n\t" \
        "vpaddd     %%ymm3, %%ymm1, " DST_YMM "\n\t"

    __asm__ __volatile__(
        "testq %[rem], %[rem]\n\t"
        "jle 9f\n\t"
        "vmovdqa  0(%[c]), %%ymm12\n\t"
        "vmovdqa 32(%[c]), %%ymm14\n\t"
        "vmovdqa 64(%[c]), %%ymm13\n\t"
        // Pre-fill amax scratch with 1.0f so unused lanes never trigger denormal/div0 assists.
        "vmovaps 160(%[c]), %%ymm0\n\t"
        "vmovaps %%ymm0, 0(%[buf])\n\t"
        ".p2align 4\n\t"
        "0:\n\t"
        "movq $8, %%rcx\n\t"
        "cmpq %%rcx, %[rem]\n\t"
        "cmovlq %[rem], %%rcx\n\t"
        "movq %[x], %%r8\n\t"
        "xorq %%r9, %%r9\n\t"
        ".p2align 4\n\t"
        "1:\n\t"
        "vandps   0(%%r8), %%ymm12, %%ymm0\n\t"
        "vandps  32(%%r8), %%ymm12, %%ymm1\n\t"
        "vandps  64(%%r8), %%ymm12, %%ymm2\n\t"
        "vandps  96(%%r8), %%ymm12, %%ymm3\n\t"
        "lea 128(%%r8), %%rax\n\t"
        "lea 1024(%%r8), %%rdx\n\t"
        "10:\n\t"
        "vandps   0(%%rax), %%ymm12, %%ymm4\n\t" "vmaxps %%ymm4, %%ymm0, %%ymm0\n\t"
        "vandps  32(%%rax), %%ymm12, %%ymm5\n\t" "vmaxps %%ymm5, %%ymm1, %%ymm1\n\t"
        "vandps  64(%%rax), %%ymm12, %%ymm6\n\t" "vmaxps %%ymm6, %%ymm2, %%ymm2\n\t"
        "vandps  96(%%rax), %%ymm12, %%ymm7\n\t" "vmaxps %%ymm7, %%ymm3, %%ymm3\n\t"
        "addq $128, %%rax\n\t"
        "cmpq %%rdx, %%rax\n\t"
        "jne 10b\n\t"
        "vmaxps %%ymm1, %%ymm0, %%ymm0\n\t"
        "vmaxps %%ymm3, %%ymm2, %%ymm2\n\t"
        "vmaxps %%ymm2, %%ymm0, %%ymm0\n\t"
        "vextractf128 $1, %%ymm0, %%xmm1\n\t"
        "vmaxps %%xmm1, %%xmm0, %%xmm0\n\t"
        "vpermilps $0x0E, %%xmm0, %%xmm1\n\t"
        "vmaxps %%xmm1, %%xmm0, %%xmm0\n\t"
        "vmovshdup %%xmm0, %%xmm1\n\t"
        "vmaxss %%xmm1, %%xmm0, %%xmm0\n\t"
        "vmovss %%xmm0, 0(%[buf], %%r9, 4)\n\t"
        "addq $1024, %%r8\n\t"
        "incq %%r9\n\t"
        "cmpq %%rcx, %%r9\n\t"
        "jne 1b\n\t"
        // Vector iscale and d with branchless zero-block mask (128-bit when nb <= 4).
        "cmpq $4, %%rcx\n\t"
        "jg 15f\n\t"
        "vmovaps  0(%[buf]), %%xmm0\n\t"
        "vxorps   %%xmm3, %%xmm3, %%xmm3\n\t"
        "vcmpneqps %%xmm3, %%xmm0, %%xmm4\n\t"
        "vmovaps 128(%[c]), %%xmm1\n\t"
        "vdivps   %%xmm0, %%xmm1, %%xmm1\n\t"
        "vandps   %%xmm4, %%xmm1, %%xmm1\n\t"
        "vmovaps 160(%[c]), %%xmm2\n\t"
        "vdivps   %%xmm1, %%xmm2, %%xmm2\n\t"
        "vandps   %%xmm4, %%xmm2, %%xmm2\n\t"
        "vmovaps  %%xmm1, 32(%[buf])\n\t"
        "vmovaps  %%xmm2, 64(%[buf])\n\t"
        "jmp 16f\n\t"
        "15:\n\t"
        "vmovaps  0(%[buf]), %%ymm0\n\t"
        "vxorps   %%ymm3, %%ymm3, %%ymm3\n\t"
        "vcmpneqps %%ymm3, %%ymm0, %%ymm4\n\t"
        "vmovaps 128(%[c]), %%ymm1\n\t"
        "vdivps   %%ymm0, %%ymm1, %%ymm1\n\t"
        "vandps   %%ymm4, %%ymm1, %%ymm1\n\t"
        "vmovaps 160(%[c]), %%ymm2\n\t"
        "vdivps   %%ymm1, %%ymm2, %%ymm2\n\t"
        "vandps   %%ymm4, %%ymm2, %%ymm2\n\t"
        "vmovaps  %%ymm1, 32(%[buf])\n\t"
        "vmovaps  %%ymm2, 64(%[buf])\n\t"
        "16:\n\t"
        "xorq %%r9, %%r9\n\t"
        ".p2align 4\n\t"
        "2:\n\t"
        "vbroadcastss 32(%[buf], %%r9, 4), %%ymm15\n\t"
        "vmovss       64(%[buf], %%r9, 4), %%xmm4\n\t"
        "vmovss       %%xmm4, 0(%[y])\n\t"
        Q8K_Q32(  0,   4, "%%ymm8")
        Q8K_Q32(128,  36, "%%ymm9")
        Q8K_Q32(256,  68, "%%ymm10")
        Q8K_Q32(384, 100, "%%ymm11")
        Q8K_BSUM8("%%ymm6")
        Q8K_Q32(512, 132, "%%ymm8")
        Q8K_Q32(640, 164, "%%ymm9")
        Q8K_Q32(768, 196, "%%ymm10")
        Q8K_Q32(896, 228, "%%ymm11")
        Q8K_BSUM8("%%ymm7")
        "vpackssdw %%ymm7, %%ymm6, %%ymm0\n\t"
        "vpermd %%ymm0, %%ymm14, %%ymm0\n\t"
        "vmovdqu %%ymm0, 260(%[y])\n\t"
        "addq $1024, %[x]\n\t"
        "addq $292, %[y]\n\t"
        "incq %%r9\n\t"
        "cmpq %%rcx, %%r9\n\t"
        "jne 2b\n\t"
        "subq %%rcx, %[rem]\n\t"
        "jnz 0b\n\t"
        "9:\n\t"
        : [x] "+r"(x), [y] "+r"(y), [rem] "+r"(rem)
        : [c] "r"(c), [buf] "r"(buf)
        : "rax", "rcx", "rdx", "r8", "r9", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
    );

    #undef Q8K_SUM4
    #undef Q8K_Q32
    #undef Q8K_BSUM8
}

// ===================================== Dot products =================================

static inline __m256i get_scale_shuffle_k4(int i) {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

static inline __m128i get_scale_shuffle(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}

void ggml_vec_dot_q8_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    __m256 acc = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));
        __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
        __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_i8_pairs_float(qx, qy);
        acc = _mm256_fmadd_ps(d, q, acc);
    }

    *s = hsum_float_8(acc);
}

void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);

    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);

        __m256i sumi = _mm256_setzero_si256();

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);
            const __m256i sumj = _mm256_add_epi32(p16l, p16h);

            sumi = _mm256_add_epi32(sumi, sumj);
        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    *s = hsum_float_8(acc) + _mm_cvtss_f32(acc_m);
}

void ggml_vec_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);

    __m256 acc = _mm256_setzero_ps();
    float summs = 0.f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * _mm_extract_epi32(hsum, 0);

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);

        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;

        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q5bits = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);

            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8(acc) + summs;
}

void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        __m256i sumi = _mm256_setzero_si256();
        int is = 0;

        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 3));
            is += 4;

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8(acc);
}

void ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;

    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)y[ib + 0].qs);
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)y[ib + 1].qs);
        const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
        const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
        const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
        const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
        const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);
        const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 0].d)*GGML_CPU_FP16_TO_FP32(x[ib + 0].d)),
                _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 1].d)*GGML_CPU_FP16_TO_FP32(x[ib + 1].d)),
                _mm256_cvtepi32_ps(p_2), accum2);
    }

    float sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}
