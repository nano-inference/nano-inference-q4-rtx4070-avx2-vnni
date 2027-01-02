#pragma once
#include "moe-fast-common.h"

// ---- Q5_K x86-64 AVX2 + AVX-VNNI assembly (zero inner-loop spills) ----
// Register map (NT=4):
//   ymm0..ymm3 : sumi[0..3]
//   ymm4, ymm5 : q5_0, q5_1 (loaded ONCE from qs, high bits from hbits)
//   ymm6       : hbits (32B loaded ONCE per superblock)
//   ymm7, ymm14: scale_0, scale_1 (vpbroadcastw from aligned sc16[8])
//   ymm8       : m0f (0x0F)
//   ymm9..ymm12: acc[0..3] (F32, pinned across all superblocks)
//   ymm13      : m10 (0x10)
//   ymm15      : p16 scratch
template <int NT, bool SelfPf = true>
static inline void moe_fast_dot_q5_K_q8_K_n(
        int nb, const block_q5_K * __restrict__ x,
        const block_q8_K * const * __restrict__ ys,
        float * __restrict__ out) {
    static_assert(NT >= 1 && NT <= 4, "NT must be 1..4");
    const moe_fast_x86_consts * c = &moe_fast_consts();
    const block_q8_K * y0 = ys[0];
    const block_q8_K * y1 = NT > 1 ? ys[1] : ys[0];
    const block_q8_K * y2 = NT > 2 ? ys[2] : ys[0];
    const block_q8_K * y3 = NT > 3 ? ys[3] : ys[0];

    struct alignas(32) q5_buf_t {
        float acc[4][8];
        float summs[4];
        uint16_t sc16[8];
    } buf;
    static_assert(offsetof(q5_buf_t, acc)   == 0,   "acc offset");
    static_assert(offsetof(q5_buf_t, summs) == 128, "summs offset");
    static_assert(offsetof(q5_buf_t, sc16)  == 144, "sc16 offset");
    buf.summs[0] = 0.0f; buf.summs[1] = 0.0f; buf.summs[2] = 0.0f; buf.summs[3] = 0.0f;
    int64_t cnt = nb;
    const block_q5_K * xp = x;

    // Unpack 64 5-bit weights (single load of 32B qs), load scale_0 & scale_1 via vpbroadcastw, run token 0.
    #define MOE_Q5_UNPACK_AND_T0(QS_OFF, Q8_LO, Q8_HI, SC0_OFF, SC1_OFF, HI0_OP, HI1_OP) \
        "vmovdqu " #QS_OFF "(%[x]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        HI0_OP \
        "vpand %%ymm13, %%ymm7, %%ymm7\n\t" \
        "vpor  %%ymm7, %%ymm4, %%ymm4\n\t" \
        HI1_OP \
        "vpand %%ymm13, %%ymm14, %%ymm14\n\t" \
        "vpor  %%ymm14, %%ymm5, %%ymm5\n\t" \
        "vpbroadcastw " #SC0_OFF "(%[buf]), %%ymm7\n\t" \
        "vpbroadcastw " #SC1_OFF "(%[buf]), %%ymm14\n\t" \
        "vpmaddubsw " #Q8_LO "(%[y0]), %%ymm4, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm7, %%ymm0\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y0]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm0\n\t"

    #define MOE_Q5_T(YREG, ACCREG, Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[" #YREG "]), %%ymm4, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm7, %%" #ACCREG "\n\t" \
        "vpmaddubsw " #Q8_HI "(%[" #YREG "]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%" #ACCREG "\n\t"

    #define MOE_Q5_MIN_T(YREG, SUM_OFF) \
        "vmovdqu 260(%[" #YREG "]), %%xmm0\n\t" \
        "vphaddw 276(%[" #YREG "]), %%xmm0, %%xmm0\n\t" \
        "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t" \
        "vpshufd $0x4e, %%xmm0, %%xmm4\n\t" \
        "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t" \
        "vpshufd $0xb1, %%xmm0, %%xmm4\n\t" \
        "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t" \
        "vcvtdq2ps %%xmm0, %%xmm0\n\t" \
        "vmulss 0(%[" #YREG "]), %%xmm15, %%xmm4\n\t" \
        "vfmadd213ss " #SUM_OFF "(%[buf]), %%xmm4, %%xmm0\n\t" \
        "vmovss %%xmm0, " #SUM_OFF "(%[buf])\n\t"

    #define MOE_Q5_PREAMBLE(PF_INSN) \
        PF_INSN \
        "movl 4(%[x]), %%eax\n\t" \
        "movl %%eax, %%ecx\n\t" \
        "andl $0x3f3f3f3f, %%ecx\n\t" \
        "shrl $2, %%eax\n\t" \
        "andl $0x30303030, %%eax\n\t" \
        "movl 12(%[x]), %%edx\n\t" \
        "andl $0x0f0f0f0f, %%edx\n\t" \
        "orl  %%edx, %%eax\n\t" \
        "vmovd %%ecx, %%xmm6\n\t" \
        "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t" \
        "vpmovzxbw %%xmm6, %%xmm6\n\t" \
        "vmovdqa %%xmm6, 144(%[buf])\n\t" \
        "movl 8(%[x]), %%eax\n\t" \
        "movl %%eax, %%ecx\n\t" \
        "andl $0x3f3f3f3f, %%ecx\n\t" \
        "shrl $2, %%eax\n\t" \
        "andl $0x30303030, %%eax\n\t" \
        "movl 12(%[x]), %%edx\n\t" \
        "shrl $4, %%edx\n\t" \
        "andl $0x0f0f0f0f, %%edx\n\t" \
        "orl  %%eax, %%edx\n\t" \
        "vmovd %%ecx, %%xmm14\n\t" \
        "vpinsrd $1, %%edx, %%xmm14, %%xmm14\n\t" \
        "vpmovzxbw %%xmm14, %%xmm14\n\t" \
        "vmovd 0(%[x]), %%xmm5\n\t" \
        "vcvtph2ps %%xmm5, %%xmm5\n\t" \
        "vpshufd $0x55, %%xmm5, %%xmm15\n\t" \
        "vxorps 192(%[c]), %%xmm15, %%xmm15\n\t"

    #define MOE_Q5_RUN_NT1(PF_INSN) \
        __asm__ __volatile__( \
            "vmovdqa  0(%[c]), %%ymm8\n\t" \
            "vmovdqa 32(%[c]), %%ymm13\n\t" \
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t" \
            "1:\n\t" \
            MOE_Q5_PREAMBLE(PF_INSN) \
            MOE_Q5_MIN_T(y0, 128) \
            "vmovdqu 16(%[x]), %%ymm6\n\t" \
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t" \
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t") \
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t") \
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t") \
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t") \
            "vmovd 0(%[x]), %%xmm5\n\t" \
            "vcvtph2ps %%xmm5, %%xmm5\n\t" \
            "vbroadcastss %%xmm5, %%ymm5\n\t" \
            "vbroadcastss 0(%[y0]), %%ymm4\n\t" \
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t" \
            "vcvtdq2ps %%ymm0, %%ymm0\n\t" \
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t" \
            "addq $176, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9, 0(%[buf])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [cnt] "+r"(cnt) \
            : [c] "r"(c), [buf] "r"(&buf) \
            : "rax", "rcx", "rdx", "cc", "memory", \
              "ymm0", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", \
              "ymm13", "ymm14", "ymm15" \
        )

    #define MOE_Q5_RUN_NT2(PF_INSN) \
        __asm__ __volatile__( \
            "vmovdqa  0(%[c]), %%ymm8\n\t" \
            "vmovdqa 32(%[c]), %%ymm13\n\t" \
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t" \
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
            "1:\n\t" \
            MOE_Q5_PREAMBLE(PF_INSN) \
            MOE_Q5_MIN_T(y0, 128) \
            MOE_Q5_MIN_T(y1, 132) \
            "vmovdqu 16(%[x]), %%ymm6\n\t" \
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t" \
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t" \
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,   4,  36) \
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,  68, 100) \
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 132, 164) \
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 196, 228) \
            "vmovd 0(%[x]), %%xmm5\n\t" \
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
            "addq $176, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "addq $292, %[y1]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9,   0(%[buf])\n\t" \
            "vmovaps %%ymm10, 32(%[buf])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [cnt] "+r"(cnt) \
            : [c] "r"(c), [buf] "r"(&buf) \
            : "rax", "rcx", "rdx", "cc", "memory", \
              "ymm0", "ymm1", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", \
              "ymm9", "ymm10", "ymm13", "ymm14", "ymm15" \
        )

    #define MOE_Q5_RUN_NT3(PF_INSN) \
        __asm__ __volatile__( \
            "vmovdqa  0(%[c]), %%ymm8\n\t" \
            "vmovdqa 32(%[c]), %%ymm13\n\t" \
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t" \
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t" \
            "1:\n\t" \
            MOE_Q5_PREAMBLE(PF_INSN) \
            MOE_Q5_MIN_T(y0, 128) \
            MOE_Q5_MIN_T(y1, 132) \
            MOE_Q5_MIN_T(y2, 136) \
            "vmovdqu 16(%[x]), %%ymm6\n\t" \
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t" \
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t" \
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t" \
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,   4,  36) MOE_Q5_T(y2, ymm2,   4,  36) \
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,  68, 100) MOE_Q5_T(y2, ymm2,  68, 100) \
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 132, 164) MOE_Q5_T(y2, ymm2, 132, 164) \
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 196, 228) MOE_Q5_T(y2, ymm2, 196, 228) \
            "vmovd 0(%[x]), %%xmm5\n\t" \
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
            "addq $176, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "addq $292, %[y1]\n\t" \
            "addq $292, %[y2]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9,   0(%[buf])\n\t" \
            "vmovaps %%ymm10, 32(%[buf])\n\t" \
            "vmovaps %%ymm11, 64(%[buf])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [cnt] "+r"(cnt) \
            : [c] "r"(c), [buf] "r"(&buf) \
            : "rax", "rcx", "rdx", "cc", "memory", \
              "ymm0", "ymm1", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", \
              "ymm9", "ymm10", "ymm11", "ymm13", "ymm14", "ymm15" \
        )

    #define MOE_Q5_RUN_NT4(PF_INSN) \
        __asm__ __volatile__( \
            "vmovdqa  0(%[c]), %%ymm8\n\t" \
            "vmovdqa 32(%[c]), %%ymm13\n\t" \
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t" \
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t" \
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t" \
            "vxorps %%ymm12, %%ymm12, %%ymm12\n\t" \
            "1:\n\t" \
            MOE_Q5_PREAMBLE(PF_INSN) \
            MOE_Q5_MIN_T(y0, 128) \
            MOE_Q5_MIN_T(y1, 132) \
            MOE_Q5_MIN_T(y2, 136) \
            MOE_Q5_MIN_T(y3, 140) \
            "vmovdqu 16(%[x]), %%ymm6\n\t" \
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t" \
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t" \
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t" \
            "vpxor %%ymm3, %%ymm3, %%ymm3\n\t" \
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,   4,  36) MOE_Q5_T(y2, ymm2,   4,  36) MOE_Q5_T(y3, ymm3,   4,  36) \
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,  68, 100) MOE_Q5_T(y2, ymm2,  68, 100) MOE_Q5_T(y3, ymm3,  68, 100) \
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 132, 164) MOE_Q5_T(y2, ymm2, 132, 164) MOE_Q5_T(y3, ymm3, 132, 164) \
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 196, 228) MOE_Q5_T(y2, ymm2, 196, 228) MOE_Q5_T(y3, ymm3, 196, 228) \
            "vmovd 0(%[x]), %%xmm5\n\t" \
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
            "addq $176, %[x]\n\t" \
            "addq $292, %[y0]\n\t" \
            "addq $292, %[y1]\n\t" \
            "addq $292, %[y2]\n\t" \
            "addq $292, %[y3]\n\t" \
            "decq %[cnt]\n\t" \
            "jnz 1b\n\t" \
            "vmovaps %%ymm9,   0(%[buf])\n\t" \
            "vmovaps %%ymm10, 32(%[buf])\n\t" \
            "vmovaps %%ymm11, 64(%[buf])\n\t" \
            "vmovaps %%ymm12, 96(%[buf])\n\t" \
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [y3] "+r"(y3), [cnt] "+r"(cnt) \
            : [c] "r"(c), [buf] "r"(&buf) \
            : "rax", "rcx", "rdx", "cc", "memory", \
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", \
              "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15" \
        )

    if constexpr (NT == 1) {
        if constexpr (SelfPf) { MOE_Q5_RUN_NT1("prefetcht1 704(%[x])\n\tprefetcht1 768(%[x])\n\tprefetcht1 832(%[x])\n\t"); } else { MOE_Q5_RUN_NT1(""); }
    } else if constexpr (NT == 2) {
        if constexpr (SelfPf) { MOE_Q5_RUN_NT2("prefetcht1 704(%[x])\n\tprefetcht1 768(%[x])\n\tprefetcht1 832(%[x])\n\t"); } else { MOE_Q5_RUN_NT2(""); }
    } else if constexpr (NT == 3) {
        if constexpr (SelfPf) { MOE_Q5_RUN_NT3("prefetcht1 704(%[x])\n\tprefetcht1 768(%[x])\n\tprefetcht1 832(%[x])\n\t"); } else { MOE_Q5_RUN_NT3(""); }
    } else {
        if constexpr (SelfPf) { MOE_Q5_RUN_NT4("prefetcht1 704(%[x])\n\tprefetcht1 768(%[x])\n\tprefetcht1 832(%[x])\n\t"); } else { MOE_Q5_RUN_NT4(""); }
    }

    #undef MOE_Q5_UNPACK_AND_T0
    #undef MOE_Q5_T
    #undef MOE_Q5_MIN_T
    #undef MOE_Q5_PREAMBLE
    #undef MOE_Q5_RUN_NT1
    #undef MOE_Q5_RUN_NT2
    #undef MOE_Q5_RUN_NT3
    #undef MOE_Q5_RUN_NT4

    for (int t = 0; t < NT; ++t) {
        out[t] = moe_fast_hsum_f32_8(_mm256_load_ps(buf.acc[t])) + buf.summs[t];
    }
}

// ---- Q5_K dual-row (na == 1) x86-64 AVX2 + AVX-VNNI assembly ----
// Shares Q8_K loads (ymm2, ymm3) across two weight rows; zero YMM spills.
static inline void moe_fast_dot2_q5_K_q8_K(
        int nb,
        const block_q5_K * __restrict__ x0,
        const block_q5_K * __restrict__ x1,
        const block_q8_K * __restrict__ y,
        float * __restrict__ out0,
        float * __restrict__ out1) {
    const moe_fast_x86_consts * c = &moe_fast_consts();
    struct alignas(32) q5_dual_buf_t {
        float acc[2][8];
        float summs[2];
        uint16_t pad[4];
        uint16_t sc0[8];
        uint16_t sc1[8];
    } buf;
    static_assert(offsetof(q5_dual_buf_t, acc)   == 0,  "acc offset");
    static_assert(offsetof(q5_dual_buf_t, summs) == 64, "summs offset");
    static_assert(offsetof(q5_dual_buf_t, sc0)   == 80, "sc0 offset");
    static_assert(offsetof(q5_dual_buf_t, sc1)   == 96, "sc1 offset");
    buf.summs[0] = 0.0f; buf.summs[1] = 0.0f;
    int64_t cnt = nb;
    const block_q5_K * xp0 = x0;
    const block_q5_K * xp1 = x1;
    const block_q8_K * yp  = y;

    #define MOE_Q5_DUAL_STEP(QS_OFF, Q8_LO, Q8_HI, SC0_OFF, SC1_OFF, SC0B_OFF, SC1B_OFF, HI0_A, HI1_A, HI0_B, HI1_B) \
        "vmovdqu " #Q8_LO "(%[y]), %%ymm2\n\t" \
        "vmovdqu " #Q8_HI "(%[y]), %%ymm3\n\t" \
        "vmovdqu " #QS_OFF "(%[x0]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        HI0_A "vpand %%ymm13, %%ymm14, %%ymm14\n\t" "vpor %%ymm14, %%ymm4, %%ymm4\n\t" \
        HI1_A "vpand %%ymm13, %%ymm15, %%ymm15\n\t" "vpor %%ymm15, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpbroadcastw " #SC0_OFF "(%[buf]), %%ymm14\n\t" \
        "vpbroadcastw " #SC1_OFF "(%[buf]), %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm14, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm15, %%ymm0\n\t" \
        "vmovdqu " #QS_OFF "(%[x1]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        HI0_B "vpand %%ymm13, %%ymm14, %%ymm14\n\t" "vpor %%ymm14, %%ymm4, %%ymm4\n\t" \
        HI1_B "vpand %%ymm13, %%ymm15, %%ymm15\n\t" "vpor %%ymm15, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpbroadcastw " #SC0B_OFF "(%[buf]), %%ymm14\n\t" \
        "vpbroadcastw " #SC1B_OFF "(%[buf]), %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm14, %%ymm1\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm15, %%ymm1\n\t"

    __asm__ __volatile__(
        "vmovdqa  0(%[c]), %%ymm8\n\t"
        "vmovdqa 32(%[c]), %%ymm13\n\t"
        "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "1:\n\t"
        "prefetcht1 704(%[x0])\n\t"
        "prefetcht1 768(%[x0])\n\t"
        "prefetcht1 832(%[x0])\n\t"
        "prefetcht1 704(%[x1])\n\t"
        "prefetcht1 768(%[x1])\n\t"
        "prefetcht1 832(%[x1])\n\t"
        "vmovdqu 260(%[y]), %%xmm12\n\t"
        "vphaddw 276(%[y]), %%xmm12, %%xmm12\n\t"
        // x0 scales + min
        "movl 4(%[x0]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x0]), %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%edx, %%eax\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%eax, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t" "vmovdqa %%xmm14, 80(%[buf])\n\t"
        "movl 8(%[x0]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x0]), %%edx\n\t" "shrl $4, %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%eax, %%edx\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%edx, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vpmaddwd %%xmm12, %%xmm14, %%xmm0\n\t"
        "vpshufd $0x4e, %%xmm0, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t"
        "vpshufd $0xb1, %%xmm0, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t"
        "vcvtdq2ps %%xmm0, %%xmm0\n\t"
        "vmovd 0(%[x0]), %%xmm15\n\t" "vcvtph2ps %%xmm15, %%xmm15\n\t"
        "vpshufd $0x55, %%xmm15, %%xmm4\n\t" "vxorps 192(%[c]), %%xmm4, %%xmm4\n\t"
        "vmulss 0(%[y]), %%xmm4, %%xmm4\n\t"
        "vfmadd213ss 64(%[buf]), %%xmm4, %%xmm0\n\t" "vmovss %%xmm0, 64(%[buf])\n\t"
        // x1 scales + min
        "movl 4(%[x1]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x1]), %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%edx, %%eax\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%eax, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t" "vmovdqa %%xmm14, 96(%[buf])\n\t"
        "movl 8(%[x1]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x1]), %%edx\n\t" "shrl $4, %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%eax, %%edx\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%edx, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vpmaddwd %%xmm12, %%xmm14, %%xmm1\n\t"
        "vpshufd $0x4e, %%xmm1, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm1, %%xmm1\n\t"
        "vpshufd $0xb1, %%xmm1, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm1, %%xmm1\n\t"
        "vcvtdq2ps %%xmm1, %%xmm1\n\t"
        "vmovd 0(%[x1]), %%xmm15\n\t" "vcvtph2ps %%xmm15, %%xmm15\n\t"
        "vpshufd $0x55, %%xmm15, %%xmm4\n\t" "vxorps 192(%[c]), %%xmm4, %%xmm4\n\t"
        "vmulss 0(%[y]), %%xmm4, %%xmm4\n\t"
        "vfmadd213ss 68(%[buf]), %%xmm4, %%xmm1\n\t" "vmovss %%xmm1, 68(%[buf])\n\t"
        // load hbits for x0 (ymm6) and x1 (ymm7)
        "vmovdqu 16(%[x0]), %%ymm6\n\t"
        "vmovdqu 16(%[x1]), %%ymm7\n\t"
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        MOE_Q5_DUAL_STEP( 48,   4,  36, 80, 82,  96,  98, "vpsllw $4, %%ymm6, %%ymm14\n\t", "vpsllw $3, %%ymm6, %%ymm15\n\t", "vpsllw $4, %%ymm7, %%ymm14\n\t", "vpsllw $3, %%ymm7, %%ymm15\n\t")
        MOE_Q5_DUAL_STEP( 80,  68, 100, 84, 86, 100, 102, "vpsllw $2, %%ymm6, %%ymm14\n\t", "vpsllw $1, %%ymm6, %%ymm15\n\t", "vpsllw $2, %%ymm7, %%ymm14\n\t", "vpsllw $1, %%ymm7, %%ymm15\n\t")
        MOE_Q5_DUAL_STEP(112, 132, 164, 88, 90, 104, 106, "vmovdqa %%ymm6, %%ymm14\n\t",    "vpsrlw $1, %%ymm6, %%ymm15\n\t", "vmovdqa %%ymm7, %%ymm14\n\t",    "vpsrlw $1, %%ymm7, %%ymm15\n\t")
        MOE_Q5_DUAL_STEP(144, 196, 228, 92, 94, 108, 110, "vpsrlw $2, %%ymm6, %%ymm14\n\t", "vpsrlw $3, %%ymm6, %%ymm15\n\t", "vpsrlw $2, %%ymm7, %%ymm14\n\t", "vpsrlw $3, %%ymm7, %%ymm15\n\t")
        "vbroadcastss 0(%[y]), %%ymm5\n\t"
        "vmovd 0(%[x0]), %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm0, %%ymm0\n\t" "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
        "vmovd 0(%[x1]), %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm1, %%ymm1\n\t" "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
        "addq $176, %[x0]\n\t"
        "addq $176, %[x1]\n\t"
        "addq $292, %[y]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vmovaps %%ymm9,   0(%[buf])\n\t"
        "vmovaps %%ymm10, 32(%[buf])\n\t"
        : [x0] "+r"(xp0), [x1] "+r"(xp1), [y] "+r"(yp), [cnt] "+r"(cnt)
        : [c] "r"(c), [buf] "r"(&buf)
        : "rax", "rcx", "rdx", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
          "ymm9", "ymm10", "ymm12", "ymm13", "ymm14", "ymm15"
    );

    #undef MOE_Q5_DUAL_STEP

    *out0 = moe_fast_hsum_f32_8(_mm256_load_ps(buf.acc[0])) + buf.summs[0];
    *out1 = moe_fast_hsum_f32_8(_mm256_load_ps(buf.acc[1])) + buf.summs[1];
}

