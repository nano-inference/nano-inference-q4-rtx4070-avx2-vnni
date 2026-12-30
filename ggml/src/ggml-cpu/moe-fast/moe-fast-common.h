#pragma once

// x86-64 AVX2 / AVX-VNNI multi-token and dual-row K-quant dot products for ggml_cpu_moe_fast.
//
// Two-phase optimization history (i5-12600K, cpumoe3, 10 threads):
//   Baseline (scalar per-pair vec_dot in quants.c):
//     15 exp, 19 pairs: q4_K 0.474 ms (56.0 GB/s), q5_K 0.597 ms (54.3 GB/s), q6_K 0.686 ms (56.4 GB/s)
//     15 exp, 40 pairs: q4_K 0.648 ms (41.0 GB/s), q5_K 0.905 ms (35.8 GB/s), q6_K 0.847 ms (45.7 GB/s)
//      6 exp,  8 pairs: q4_K 0.211 ms (50.3 GB/s), q5_K 0.250 ms (52.0 GB/s), q6_K 0.284 ms (54.6 GB/s)
//
//   Phase 1 (high-level C++ AVX2 + AVX-VNNI intrinsics, commented below; GCC emitted 104 YMM + 87 XMM spills):
//     15 exp, 19 pairs: q4_K 0.470 ms (56.5 GB/s), q5_K 0.564 ms (57.5 GB/s), q6_K 0.684 ms (56.6 GB/s)
//     15 exp, 40 pairs: q4_K 0.524 ms (50.7 GB/s), q5_K 0.687 ms (47.2 GB/s), q6_K 0.698 ms (55.4 GB/s)
//      6 exp,  8 pairs: q4_K 0.191 ms (55.7 GB/s), q5_K 0.233 ms (55.8 GB/s), q6_K 0.279 ms (55.5 GB/s)
//
//   Phase 2 (active below): hand-scheduled x86-64 inline assembly (AVX2 + AVX-VNNI + F16C),
//     0 inner-loop YMM/XMM spills, single weight load per 32 bytes, .rodata constexpr constants,
//     direct memory-operand shuffles/broadcasts, and hoisted type dispatch:
//     15 exp, 19 pairs: q4_K 0.449 ms (59.2 GB/s), q5_K 0.550 ms (59.0 GB/s), q6_K 0.666 ms (58.1 GB/s)
//     15 exp, 40 pairs: q4_K 0.490 ms (54.2 GB/s), q5_K 0.586 ms (55.4 GB/s), q6_K 0.676 ms (57.2 GB/s)
//      6 exp,  8 pairs: q4_K 0.190 ms (56.0 GB/s), q5_K 0.229 ms (56.6 GB/s), q6_K 0.276 ms (56.2 GB/s)

#include "ggml-common.h"
#include "ggml-impl.h"

#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Verify struct layouts assumed by the x86-64 assembly offsets below.
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");
static_assert(offsetof(block_q4_K, scales) == 4,  "block_q4_K::scales offset mismatch");
static_assert(offsetof(block_q4_K, qs)     == 16, "block_q4_K::qs offset mismatch");

static_assert(sizeof(block_q5_K) == 176, "block_q5_K size mismatch");
static_assert(offsetof(block_q5_K, scales) == 4,  "block_q5_K::scales offset mismatch");
static_assert(offsetof(block_q5_K, qh)     == 16, "block_q5_K::qh offset mismatch");
static_assert(offsetof(block_q5_K, qs)     == 48, "block_q5_K::qs offset mismatch");

static_assert(sizeof(block_q6_K) == 210, "block_q6_K size mismatch");
static_assert(offsetof(block_q6_K, ql)     == 0,   "block_q6_K::ql offset mismatch");
static_assert(offsetof(block_q6_K, qh)     == 128, "block_q6_K::qh offset mismatch");
static_assert(offsetof(block_q6_K, scales) == 192, "block_q6_K::scales offset mismatch");
static_assert(offsetof(block_q6_K, d)      == 208, "block_q6_K::d offset mismatch");

static_assert(sizeof(block_q8_K) == 292, "block_q8_K size mismatch");
static_assert(offsetof(block_q8_K, d)     == 0,   "block_q8_K::d offset mismatch");
static_assert(offsetof(block_q8_K, qs)    == 4,   "block_q8_K::qs offset mismatch");
static_assert(offsetof(block_q8_K, bsums) == 260, "block_q8_K::bsums offset mismatch");

static inline float moe_fast_f16_to_f32(ggml_half h) {
    return _cvtsh_ss(h);
}

static inline void moe_fast_load_dm(const void * dm_ptr, float & d_out, float & dmin_out) {
    uint32_t raw;
    memcpy(&raw, dm_ptr, sizeof(raw));
    const __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128((int) raw));
    d_out    = _mm_cvtss_f32(f);
    dmin_out = _mm_cvtss_f32(_mm_movehdup_ps(f));
}

static inline __m256i moe_fast_dpwssd(__m256i acc, __m256i a, __m256i b) {
    return _mm256_dpwssd_epi32(acc, a, b);
}

static inline float moe_fast_hsum_f32_8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline float moe_fast_hsum_f32_4(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline int32_t moe_fast_hsum_i32_4(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

static inline void moe_fast_unpack_k4_scales(const uint8_t * scales_raw, uint32_t utmp[4]) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    memcpy(utmp, scales_raw, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
}

static inline __m128i moe_fast_q6_scale_shuf(int i) {
    alignas(16) static constexpr uint8_t k_shuf[8][16] = {
        {  0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1 },
        {  2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3 },
        {  4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5 },
        {  6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7 },
        {  8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9 },
        { 10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11 },
        { 12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13 },
        { 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15 },
    };
    return _mm_load_si128((const __m128i *) k_shuf[i]);
}

// ============================================================================
// Phase 1 C++ reference (commented out after Phase 2 x86-64 assembly rewrite;
// measured on i5-12600K cpumoe3:
//   15/19: q4_K 0.470 ms (56.5 GB/s), q5_K 0.564 ms (57.5 GB/s), q6_K 0.684 ms (56.6 GB/s)
//   15/40: q4_K 0.524 ms (50.7 GB/s), q5_K 0.687 ms (47.2 GB/s), q6_K 0.698 ms (55.4 GB/s)
//    6/ 8: q4_K 0.191 ms (55.7 GB/s), q5_K 0.233 ms (55.8 GB/s), q6_K 0.279 ms (55.5 GB/s))
//
// template <int NT>
// static inline void moe_fast_dot_q4_K_q8_K_n_cpp(int nb, const block_q4_K * x, const block_q8_K * const * ys, float * out) {
//     const __m256i m4 = _mm256_set1_epi8(0x0F);
//     __m256 acc[NT]; __m128 acc_m[NT];
//     for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
//     for (int i = 0; i < nb; ++i) {
//         float dx, dmin_raw; moe_fast_load_dm(&x[i], dx, dmin_raw); const float dmin = -dmin_raw;
//         uint32_t utmp[4]; moe_fast_unpack_k4_scales(x[i].scales, utmp);
//         const uint8_t * sc_bytes = (const uint8_t *) utmp;
//         const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
//         __m256i sumi[NT];
//         for (int t = 0; t < NT; ++t) {
//             const __m256i q8sums = _mm256_loadu_si256((const __m256i *) ys[t][i].bsums);
//             const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
//             acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(ys[t][i].d * dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), acc_m[t]);
//             sumi[t] = _mm256_setzero_si256();
//         }
//         for (int j = 0; j < QK_K/64; ++j) {
//             const __m256i sl = _mm256_set1_epi16((int16_t) sc_bytes[2*j+0]), sh = _mm256_set1_epi16((int16_t) sc_bytes[2*j+1]);
//             const __m256i b = _mm256_loadu_si256((const __m256i *) (x[i].qs + j*32));
//             const __m256i ql = _mm256_and_si256(b, m4), qh = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
//             for (int t = 0; t < NT; ++t) {
//                 sumi[t] = moe_fast_dpwssd(sumi[t], sl, _mm256_maddubs_epi16(ql, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64))));
//                 sumi[t] = moe_fast_dpwssd(sumi[t], sh, _mm256_maddubs_epi16(qh, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64 + 32))));
//             }
//         }
//         for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ys[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
//     }
//     for (int t = 0; t < NT; ++t) out[t] = moe_fast_hsum_f32_8(acc[t]) + moe_fast_hsum_f32_4(acc_m[t]);
// }
// (Same structure for Phase 1 q5_K_n_cpp, q6_K_n_cpp, and dot2_q{4,5,6}_K_cpp.)
// ============================================================================

// Aligned constant tables shared by the x86-64 inline assembly kernels.
struct moe_fast_x86_consts {
    alignas(32) uint8_t m0f[32];
    alignas(32) uint8_t m10[32];
    alignas(32) uint8_t m03[32];
    alignas(32) uint8_t m0c[32];
    alignas(32) uint8_t m30[32];
    alignas(32) uint8_t mc0[32];
    alignas(32) uint32_t neg_mask[8];
    alignas(32) uint8_t k4_shuf[8][32];
    alignas(16) uint8_t q6_shuf[8][16];
};

static constexpr moe_fast_x86_consts moe_fast_make_consts() {
    moe_fast_x86_consts v{};
    for (int i = 0; i < 32; ++i) {
        v.m0f[i] = 0x0F;
        v.m10[i] = 0x10;
        v.m03[i] = 0x03;
        v.m0c[i] = 0x0C;
        v.m30[i] = 0x30;
        v.mc0[i] = 0xC0;
    }
    for (int i = 0; i < 8; ++i) {
        v.neg_mask[i] = 0x80000000u;
    }
    for (int s = 0; s < 8; ++s) {
        for (int b = 0; b < 32; b += 2) {
            v.k4_shuf[s][b + 0] = (uint8_t) (2*s + 0);
            v.k4_shuf[s][b + 1] = (uint8_t) (2*s + 1);
        }
        for (int b = 0; b < 8; ++b) {
            v.q6_shuf[s][b + 0] = (uint8_t) (2*s + 0);
            v.q6_shuf[s][b + 8] = (uint8_t) (2*s + 1);
        }
    }
    return v;
}

alignas(32) static constexpr moe_fast_x86_consts k_moe_fast_consts = moe_fast_make_consts();

static inline const moe_fast_x86_consts & moe_fast_consts() {
    return k_moe_fast_consts;
}

// Offsets inside moe_fast_x86_consts for assembly memory operands.
static_assert(offsetof(moe_fast_x86_consts, m0f)      == 0,   "m0f offset");
static_assert(offsetof(moe_fast_x86_consts, m10)      == 32,  "m10 offset");
static_assert(offsetof(moe_fast_x86_consts, m03)      == 64,  "m03 offset");
static_assert(offsetof(moe_fast_x86_consts, m0c)      == 96,  "m0c offset");
static_assert(offsetof(moe_fast_x86_consts, m30)      == 128, "m30 offset");
static_assert(offsetof(moe_fast_x86_consts, mc0)      == 160, "mc0 offset");
static_assert(offsetof(moe_fast_x86_consts, neg_mask) == 192, "neg_mask offset");
static_assert(offsetof(moe_fast_x86_consts, k4_shuf)  == 224, "k4_shuf offset");
static_assert(offsetof(moe_fast_x86_consts, q6_shuf)  == 480, "q6_shuf offset");

