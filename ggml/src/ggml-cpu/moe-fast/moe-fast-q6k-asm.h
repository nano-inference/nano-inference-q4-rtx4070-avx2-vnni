#pragma once
#include "moe-fast-common.h"

// ---- Q6_K x86-64 AVX2 + AVX-VNNI assembly (zero inner-loop spills) ----
// Register map (NT=4):
//   ymm0..ymm3 : sumi[0..3] (initialized to -q8sclsub)
//   ymm4..ymm7 : q6_0, q6_1, q6_2, q6_3 (all 4 unpacked simultaneously per half-superblock!)
//   xmm8       : scales[16] (int8_t)
//   ymm9..ymm12: acc[0..3] (F32, pinned across all superblocks)
//   ymm13      : sc_k (sign-extended int16_t scales for current quarter)
//   ymm14,ymm15: p16 scratch (dual-token interleaved ILP!)
template <int NT, bool SelfPf = true>
static inline void moe_fast_dot_q6_K_q8_K_n(
        int nb, const block_q6_K * __restrict__ x,
        const block_q8_K * const * __restrict__ ys,
        float * __restrict__ out) {
    static_assert(NT >= 1 && NT <= 4, "NT must be 1..4");
    const moe_fast_x86_consts * c = &moe_fast_consts();
    const block_q8_K * y0 = ys[0];
    const block_q8_K * y1 = NT > 1 ? ys[1] : ys[0];
    const block_q8_K * y2 = NT > 2 ? ys[2] : ys[0];
    const block_q8_K * y3 = NT > 3 ? ys[3] : ys[0];

    alignas(32) float acc_out[4][8];
    int64_t cnt = nb;
    const block_q6_K * xp = x;

    // Unpack 128 6-bit weights from ql (64B) + qh (32B) into ymm4, ymm5, ymm6, ymm7 using memory-operand masks.
    #define MOE_Q6_UNPACK_HALF(QL0, QL1, QH) \
        "vmovdqu " #QL0 "(%[x]), %%ymm4\n\t" \
        "vmovdqu " #QL1 "(%[x]), %%ymm5\n\t" \
        "vmovdqu " #QH  "(%[x]), %%ymm15\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm6\n\t" \
        "vpsrlw $4, %%ymm5, %%ymm7\n\t" \
        "vpand 0(%[c]), %%ymm4, %%ymm4\n\t" \
        "vpand 0(%[c]), %%ymm5, %%ymm5\n\t" \
        "vpand 0(%[c]), %%ymm6, %%ymm6\n\t" \
        "vpand 0(%[c]), %%ymm7, %%ymm7\n\t" \
        "vpand 64(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpsllw $4, %%ymm13, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm4, %%ymm4\n\t" \
        "vpand 96(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsllw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm5, %%ymm5\n\t" \
        "vpand 128(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm6, %%ymm6\n\t" \
        "vpand 160(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsrlw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm7, %%ymm7\n\t"

    #define MOE_Q6_SCALE(SHUF_OFF) \
        "vpshufb " #SHUF_OFF "(%[c]), %%xmm8, %%xmm13\n\t" \
        "vpmovsxbw %%xmm13, %%ymm13\n\t"

    #define MOE_Q6_APPLY1(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t"

    #define MOE_Q6_APPLY2(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y1]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm1\n\t"

    #define MOE_Q6_APPLY3(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y1]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm1\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y2]), %%" #QREG ", %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm2\n\t"

    #define MOE_Q6_APPLY4(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y1]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm1\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y2]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y3]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm2\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm3\n\t"

    #define MOE_Q6_SUB(YREG, DST) \
        "vpmaddwd 260(%[" #YREG "]), %%ymm13, %%" #DST "\n\t" \
        "vpslld $5, %%" #DST ", %%" #DST "\n\t" \
        "vpsubd %%" #DST ", %%ymm14, %%" #DST "\n\t"

    #define MOE_Q6_RUN_NT1(PF_INSN) \
        __asm__ __volatile__( \
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t" \
            "1:\n\t" \
            PF_INSN \
            "vmovdqu 192(%[x]), %%xmm8\n\t" \
            "vpmovsxbw %%xmm8, %%ymm13\n\t" \
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t" \
            MOE_Q6_SUB(y0, ymm0) \
            MOE_Q6_UNPACK_HALF(0, 32, 128) \
            MOE_Q6_APPLY1(ymm4,   4, 480) \
            MOE_Q6_APPLY1(ymm5,  36, 496) \
            MOE_Q6_APPLY1(ymm6,  68, 512) \
            MOE_Q6_APPLY1(ymm7, 100, 528) \
            MOE_Q6_UNPACK_HALF(64, 96, 160) \
            MOE_Q6_APPLY1(ymm4, 132, 544) \
            MOE_Q6_APPLY1(ymm5, 164, 560) \
            MOE_Q6_APPLY1(ymm6, 196, 576) \
            MOE_Q6_APPLY1(ymm7, 228, 592) \
            "movzwl 208(%[x]), %%eax\n\t" \
            "vmovd %%eax, %%xmm5\n\t" \
            "vcvtph2ps %%xmm5, %%xmm5\n\t" \
            "vbroadcastss %%xmm5, %%ymm5\n\t" \
            "vbroadcastss 0(%[y0]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm0, %%ymm0\n\t" \
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t" \
            "addq $210, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9, 0(%[acc])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [cnt] "+r"(cnt) \
            : [c] "r"(c), [acc] "r"(acc_out) \
            : "rax", "cc", "memory", \
              "ymm0", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", \
              "ymm13", "ymm14", "ymm15" \
        )

    #define MOE_Q6_RUN_NT2(PF_INSN) \
        __asm__ __volatile__( \
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t" \
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
            "1:\n\t" \
            PF_INSN \
            "vmovdqu 192(%[x]), %%xmm8\n\t" \
            "vpmovsxbw %%xmm8, %%ymm13\n\t" \
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t" \
            MOE_Q6_SUB(y0, ymm0) \
            MOE_Q6_SUB(y1, ymm1) \
            MOE_Q6_UNPACK_HALF(0, 32, 128) \
            MOE_Q6_APPLY2(ymm4,   4, 480) \
            MOE_Q6_APPLY2(ymm5,  36, 496) \
            MOE_Q6_APPLY2(ymm6,  68, 512) \
            MOE_Q6_APPLY2(ymm7, 100, 528) \
            MOE_Q6_UNPACK_HALF(64, 96, 160) \
            MOE_Q6_APPLY2(ymm4, 132, 544) \
            MOE_Q6_APPLY2(ymm5, 164, 560) \
            MOE_Q6_APPLY2(ymm6, 196, 576) \
            MOE_Q6_APPLY2(ymm7, 228, 592) \
            "movzwl 208(%[x]), %%eax\n\t" \
            "vmovd %%eax, %%xmm5\n\t" \
            "vcvtph2ps %%xmm5, %%xmm5\n\t" \
            "vbroadcastss %%xmm5, %%ymm5\n\t" \
            "vbroadcastss 0(%[y0]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm0, %%ymm0\n\t" \
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t" \
            "vbroadcastss 0(%[y1]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm1, %%ymm1\n\t" \
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t" \
            "addq $210, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "addq $292, %[y1]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9,   0(%[acc])\n\t" \
            "vmovaps %%ymm10, 32(%[acc])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [cnt] "+r"(cnt) \
            : [c] "r"(c), [acc] "r"(acc_out) \
            : "rax", "cc", "memory", \
              "ymm0", "ymm1", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", \
              "ymm9", "ymm10", "ymm13", "ymm14", "ymm15" \
        )

    #define MOE_Q6_RUN_NT3(PF_INSN) \
        __asm__ __volatile__( \
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t" \
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t" \
            "1:\n\t" \
            PF_INSN \
            "vmovdqu 192(%[x]), %%xmm8\n\t" \
            "vpmovsxbw %%xmm8, %%ymm13\n\t" \
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t" \
            MOE_Q6_SUB(y0, ymm0) \
            MOE_Q6_SUB(y1, ymm1) \
            MOE_Q6_SUB(y2, ymm2) \
            MOE_Q6_UNPACK_HALF(0, 32, 128) \
            MOE_Q6_APPLY3(ymm4,   4, 480) \
            MOE_Q6_APPLY3(ymm5,  36, 496) \
            MOE_Q6_APPLY3(ymm6,  68, 512) \
            MOE_Q6_APPLY3(ymm7, 100, 528) \
            MOE_Q6_UNPACK_HALF(64, 96, 160) \
            MOE_Q6_APPLY3(ymm4, 132, 544) \
            MOE_Q6_APPLY3(ymm5, 164, 560) \
            MOE_Q6_APPLY3(ymm6, 196, 576) \
            MOE_Q6_APPLY3(ymm7, 228, 592) \
            "movzwl 208(%[x]), %%eax\n\t" \
            "vmovd %%eax, %%xmm5\n\t" \
            "vcvtph2ps %%xmm5, %%xmm5\n\t" \
            "vbroadcastss %%xmm5, %%ymm5\n\t" \
            "vbroadcastss 0(%[y0]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm0, %%ymm0\n\t" \
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t" \
            "vbroadcastss 0(%[y1]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm1, %%ymm1\n\t" \
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t" \
            "vbroadcastss 0(%[y2]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm2, %%ymm2\n\t" \
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t" \
            "addq $210, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "addq $292, %[y1]\n\t" \
            "addq $292, %[y2]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9,   0(%[acc])\n\t" \
            "vmovaps %%ymm10, 32(%[acc])\n\t" \
            "vmovaps %%ymm11, 64(%[acc])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [cnt] "+r"(cnt) \
            : [c] "r"(c), [acc] "r"(acc_out) \
            : "rax", "cc", "memory", \
              "ymm0", "ymm1", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", \
              "ymm9", "ymm10", "ymm11", "ymm13", "ymm14", "ymm15" \
        )

    #define MOE_Q6_RUN_NT4(PF_INSN) \
        __asm__ __volatile__( \
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t" \
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t" \
            "vxorps %%ymm12, %%ymm12, %%ymm12\n\t" \
            "1:\n\t" \
            PF_INSN \
            "vmovdqu 192(%[x]), %%xmm8\n\t" \
            "vpmovsxbw %%xmm8, %%ymm13\n\t" \
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t" \
            MOE_Q6_SUB(y0, ymm0) \
            MOE_Q6_SUB(y1, ymm1) \
            MOE_Q6_SUB(y2, ymm2) \
            MOE_Q6_SUB(y3, ymm3) \
            MOE_Q6_UNPACK_HALF(0, 32, 128) \
            MOE_Q6_APPLY4(ymm4,   4, 480) \
            MOE_Q6_APPLY4(ymm5,  36, 496) \
            MOE_Q6_APPLY4(ymm6,  68, 512) \
            MOE_Q6_APPLY4(ymm7, 100, 528) \
            MOE_Q6_UNPACK_HALF(64, 96, 160) \
            MOE_Q6_APPLY4(ymm4, 132, 544) \
            MOE_Q6_APPLY4(ymm5, 164, 560) \
            MOE_Q6_APPLY4(ymm6, 196, 576) \
            MOE_Q6_APPLY4(ymm7, 228, 592) \
            "movzwl 208(%[x]), %%eax\n\t" \
            "vmovd %%eax, %%xmm5\n\t" \
            "vcvtph2ps %%xmm5, %%xmm5\n\t" \
            "vbroadcastss %%xmm5, %%ymm5\n\t" \
            "vbroadcastss 0(%[y0]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm0, %%ymm0\n\t" \
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t" \
            "vbroadcastss 0(%[y1]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm1, %%ymm1\n\t" \
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t" \
            "vbroadcastss 0(%[y2]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm2, %%ymm2\n\t" \
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t" \
            "vbroadcastss 0(%[y3]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm3, %%ymm3\n\t" \
            "vfmadd231ps %%ymm4, %%ymm3, %%ymm12\n\t" \
            "addq $210, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "addq $292, %[y1]\n\t" \
            "addq $292, %[y2]\n\t" \
            "addq $292, %[y3]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9,   0(%[acc])\n\t" \
            "vmovaps %%ymm10, 32(%[acc])\n\t" \
            "vmovaps %%ymm11, 64(%[acc])\n\t" \
            "vmovaps %%ymm12, 96(%[acc])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [y3] "+r"(y3), [cnt] "+r"(cnt) \
            : [c] "r"(c), [acc] "r"(acc_out) \
            : "rax", "cc", "memory", \
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", \
              "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" \
        )

    if constexpr (NT == 1) {
        if constexpr (SelfPf) { MOE_Q6_RUN_NT1("prefetcht0 420(%[x])\n\t"); } else { MOE_Q6_RUN_NT1(""); }
    } else if constexpr (NT == 2) {
        if constexpr (SelfPf) { MOE_Q6_RUN_NT2("prefetcht0 420(%[x])\n\t"); } else { MOE_Q6_RUN_NT2(""); }
    } else if constexpr (NT == 3) {
        if constexpr (SelfPf) { MOE_Q6_RUN_NT3("prefetcht0 420(%[x])\n\t"); } else { MOE_Q6_RUN_NT3(""); }
    } else {
        if constexpr (SelfPf) { MOE_Q6_RUN_NT4("prefetcht0 420(%[x])\n\t"); } else { MOE_Q6_RUN_NT4(""); }
    }

    #undef MOE_Q6_UNPACK_HALF
    #undef MOE_Q6_SCALE
    #undef MOE_Q6_APPLY1
    #undef MOE_Q6_APPLY2
    #undef MOE_Q6_APPLY3
    #undef MOE_Q6_APPLY4
    #undef MOE_Q6_SUB
    #undef MOE_Q6_RUN_NT1
    #undef MOE_Q6_RUN_NT2
    #undef MOE_Q6_RUN_NT3
    #undef MOE_Q6_RUN_NT4

    for (int t = 0; t < NT; ++t) {
        out[t] = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[t]));
    }
}

// ---- Q6_K dual-row (na == 1) x86-64 AVX2 + AVX-VNNI assembly ----
// Shares all 4 Q8_K loads (ymm2, ymm3, ymm11, ymm12) across x0 and x1 with zero spills.
static inline void moe_fast_dot2_q6_K_q8_K(
        int nb,
        const block_q6_K * __restrict__ x0,
        const block_q6_K * __restrict__ x1,
        const block_q8_K * __restrict__ y,
        float * __restrict__ out0,
        float * __restrict__ out1) {
    const moe_fast_x86_consts * c = &moe_fast_consts();
    alignas(32) float acc_out[2][8];
    int64_t cnt = nb;
    const block_q6_K * xp0 = x0;
    const block_q6_K * xp1 = x1;
    const block_q8_K * yp  = y;

    // Process one half-superblock (128 elements) for row XREG into ACCREG using Q8 loads already in ymm2, ymm3, ymm11, ymm12.
    #define MOE_Q6_DUAL_ROW(XREG, SCREG, ACCREG, QL0, QL1, QH, SH0, SH1, SH2, SH3) \
        "vmovdqu " #QL0 "(%[" #XREG "]), %%ymm4\n\t" \
        "vmovdqu " #QL1 "(%[" #XREG "]), %%ymm5\n\t" \
        "vmovdqu " #QH  "(%[" #XREG "]), %%ymm15\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm6\n\t" \
        "vpsrlw $4, %%ymm5, %%ymm7\n\t" \
        "vpand 0(%[c]), %%ymm4, %%ymm4\n\t" \
        "vpand 0(%[c]), %%ymm5, %%ymm5\n\t" \
        "vpand 0(%[c]), %%ymm6, %%ymm6\n\t" \
        "vpand 0(%[c]), %%ymm7, %%ymm7\n\t" \
        "vpand 64(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpsllw $4, %%ymm13, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm4, %%ymm4\n\t" \
        "vpand 96(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsllw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm5, %%ymm5\n\t" \
        "vpand 128(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm6, %%ymm6\n\t" \
        "vpand 160(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsrlw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm7, %%ymm7\n\t" \
        "vpmaddubsw %%ymm2,  %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3,  %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm11, %%ymm6, %%ymm6\n\t" \
        "vpmaddubsw %%ymm12, %%ymm7, %%ymm7\n\t" \
        "vpshufb " #SH0 "(%[c]), %%" #SCREG ", %%xmm13\n\t" "vpmovsxbw %%xmm13, %%ymm13\n\t" \
        "vpshufb " #SH1 "(%[c]), %%" #SCREG ", %%xmm14\n\t" "vpmovsxbw %%xmm14, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm13, %%" #ACCREG "\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm14, %%" #ACCREG "\n\t" \
        "vpshufb " #SH2 "(%[c]), %%" #SCREG ", %%xmm13\n\t" "vpmovsxbw %%xmm13, %%ymm13\n\t" \
        "vpshufb " #SH3 "(%[c]), %%" #SCREG ", %%xmm14\n\t" "vpmovsxbw %%xmm14, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm6, %%ymm13, %%" #ACCREG "\n\t" \
        "%{vex%} vpdpwssd %%ymm7, %%ymm14, %%" #ACCREG "\n\t"

    __asm__ __volatile__(
        "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "1:\n\t"
        "prefetcht0 420(%[x0])\n\t"
        "prefetcht0 420(%[x1])\n\t"
        "vmovdqu 260(%[y]), %%ymm15\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vmovdqu 192(%[x0]), %%xmm8\n\t"
        "vpmovsxbw %%xmm8, %%ymm13\n\t"
        "vpmaddwd %%ymm15, %%ymm13, %%ymm0\n\t"
        "vpslld $5, %%ymm0, %%ymm0\n\t"
        "vpsubd %%ymm0, %%ymm14, %%ymm0\n\t"
        // x1 scales stay at 192(%[x1]) until second row, save in ymm1 via bsums first
        "vmovdqu 192(%[x1]), %%xmm13\n\t"
        "vpmovsxbw %%xmm13, %%ymm13\n\t"
        "vpmaddwd %%ymm15, %%ymm13, %%ymm1\n\t"
        "vpslld $5, %%ymm1, %%ymm1\n\t"
        "vpsubd %%ymm1, %%ymm14, %%ymm1\n\t"
        // half 0: load 128B of Q8_K once into ymm2, ymm3, ymm11, ymm12
        "vmovdqu   4(%[y]), %%ymm2\n\t"
        "vmovdqu  36(%[y]), %%ymm3\n\t"
        "vmovdqu  68(%[y]), %%ymm11\n\t"
        "vmovdqu 100(%[y]), %%ymm12\n\t"
        MOE_Q6_DUAL_ROW(x0, xmm8, ymm0, 0, 32, 128, 480, 496, 512, 528)
        "vmovdqu 192(%[x1]), %%xmm8\n\t"
        MOE_Q6_DUAL_ROW(x1, xmm8, ymm1, 0, 32, 128, 480, 496, 512, 528)
        // half 1: load next 128B of Q8_K once into ymm2, ymm3, ymm11, ymm12
        "vmovdqu 132(%[y]), %%ymm2\n\t"
        "vmovdqu 164(%[y]), %%ymm3\n\t"
        "vmovdqu 196(%[y]), %%ymm11\n\t"
        "vmovdqu 228(%[y]), %%ymm12\n\t"
        MOE_Q6_DUAL_ROW(x1, xmm8, ymm1, 64, 96, 160, 544, 560, 576, 592)
        "vmovdqu 192(%[x0]), %%xmm8\n\t"
        MOE_Q6_DUAL_ROW(x0, xmm8, ymm0, 64, 96, 160, 544, 560, 576, 592)
        // scale & accumulate
        "vbroadcastss 0(%[y]), %%ymm5\n\t"
        "movzwl 208(%[x0]), %%eax\n\t"
        "vmovd %%eax, %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm0, %%ymm0\n\t" "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
        "movzwl 208(%[x1]), %%eax\n\t"
        "vmovd %%eax, %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm1, %%ymm1\n\t" "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
        "addq $210, %[x0]\n\t"
        "addq $210, %[x1]\n\t"
        "addq $292, %[y]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vmovaps %%ymm9,   0(%[acc])\n\t"
        "vmovaps %%ymm10, 32(%[acc])\n\t"
        : [x0] "+r"(xp0), [x1] "+r"(xp1), [y] "+r"(yp), [cnt] "+r"(cnt)
        : [c] "r"(c), [acc] "r"(acc_out)
        : "rax", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
          "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
    );

    #undef MOE_Q6_DUAL_ROW

    *out0 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[0]));
    *out1 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[1]));
}

