#pragma once
#include "moe-fast-common.h"

// ---- Q4_K x86-64 AVX2 + AVX-VNNI assembly (zero inner-loop spills) ----
// Accumulates one superblock of Q4_K against NT in {1,2,3,4} Q8_K tokens.
// Register map (NT=4):
//   ymm0..ymm3 : sumi[0..3]
//   ymm4, ymm5 : q4_lo, q4_hi (loaded once per 32B)
//   ymm6       : duplicated 8x uint16_t scales
//   ymm7, ymm14: broadcast scale_l, scale_h
//   ymm8       : m0f (0x0F)
//   ymm9..ymm12: acc[0..3] (F32, pinned across all superblocks)
//   ymm13,ymm15: p16_l, p16_h scratch (dual-port VNNI ILP)
template <int NT>
static inline void moe_fast_dot_q4_K_q8_K_n(
        int nb, const block_q4_K * __restrict__ x,
        const block_q8_K * const * __restrict__ ys,
        float * __restrict__ out) {
    static_assert(NT >= 1 && NT <= 4, "NT must be 1..4");
    const moe_fast_x86_consts * c = &moe_fast_consts();
    const block_q8_K * y0 = ys[0];
    const block_q8_K * y1 = NT > 1 ? ys[1] : ys[0];
    const block_q8_K * y2 = NT > 2 ? ys[2] : ys[0];
    const block_q8_K * y3 = NT > 3 ? ys[3] : ys[0];

    alignas(32) float acc_out[4][8];
    alignas(16) float accm_out[4][4];
    for (int t = 0; t < NT; ++t) {
        accm_out[t][0] = accm_out[t][1] = accm_out[t][2] = accm_out[t][3] = 0.0f;
    }

    // Inline assembly runs the entire nb-superblock loop with acc[0..3] pinned in ymm9..ymm12.
    const int64_t nblocks = nb;
    int64_t cnt = nblocks;
    const block_q4_K * xp = x;

    // Emit one Q4_K 64-element group j in {0,1,2,3} for NT tokens.
    #define MOE_Q4_STEP(J, QS_OFF, Q8_LO, Q8_HI, SH_LO, SH_HI) \
        "vmovdqu " #QS_OFF "(%[x]), %%ymm4\n\t" \
        "vpshufb " #SH_LO "(%[c]), %%ymm6, %%ymm7\n\t" \
        "vpshufb " #SH_HI "(%[c]), %%ymm6, %%ymm14\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw " #Q8_LO "(%[y0]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y0]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm0\n\t"

    #define MOE_Q4_T1(Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[y1]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y1]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm1\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm1\n\t"

    #define MOE_Q4_T2(Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[y2]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y2]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm2\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm2\n\t"

    #define MOE_Q4_T3(Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[y3]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y3]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm3\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm3\n\t"

    // Unpack 12 bytes at 4(%[x]) into:
    //   ymm6  = duplicated 8x uint16_t scales
    //   xmm14 = 8x uint16_t mins
    // Clobbers eax, edx, ecx, r10d (allocated via temp inputs/outputs).
    uint32_t t0, t1, t2;

    if constexpr (NT == 1) {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            "vxorps %%xmm10, %%xmm10, %%xmm10\n\t"
            "1:\n\t"
            "prefetcht1 576(%[x])\n\t"
            "prefetcht1 640(%[x])\n\t"
            "prefetcht1 704(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"             // xmm5 = [dx, dmin_raw, ...]
            // unpack scales/mins
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"                    // eax = utmp[1]
            "andl $0x3f3f3f3f, %[t0]\n\t"              // t0  = utmp[0]
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t" // ymm6 = [sc, sc]
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"                    // t2  = utmp[3]
            "andl $0x3f3f3f3f, %[t1]\n\t"              // t1  = utmp[2]
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"           // xmm14 = mins16
            // acc_m[0] += (-dmin_raw * y0.d) * (mins16 . hadd(bsums))
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"   // xmm13 = -dmin_raw (all 4 lanes)
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm13\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd231ps %%xmm13, %%xmm0, %%xmm10\n\t"
            // inner 4 x 64
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448)
            // acc[0] += (dx * y0.d) * float(sumi0)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm5\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm5, %%ymm0, %%ymm9\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9, 0(%[acc])\n\t"
            "vmovaps %%xmm10, 0(%[accm])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10",
              "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 2) {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
            "vxorps %%xmm12, %%xmm12, %%xmm12\n\t"
            "1:\n\t"
            "prefetcht1 576(%[x])\n\t"
            "prefetcht1 640(%[x])\n\t"
            "prefetcht1 704(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"
            "andl $0x3f3f3f3f, %[t0]\n\t"
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"
            "andl $0x3f3f3f3f, %[t1]\n\t"
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
            // acc_m[0..1]
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd231ps %%xmm15, %%xmm0, %%xmm11\n\t"
            "vbroadcastss 0(%[y1]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y1]), %%xmm1\n\t"
            "vphaddw 276(%[y1]), %%xmm1, %%xmm1\n\t"
            "vpmaddwd %%xmm1, %%xmm14, %%xmm1\n\t"
            "vcvtdq2ps %%xmm1, %%xmm1\n\t"
            "vfmadd231ps %%xmm15, %%xmm1, %%xmm12\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256) MOE_Q4_T1(  4,  36)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320) MOE_Q4_T1( 68, 100)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384) MOE_Q4_T1(132, 164)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448) MOE_Q4_T1(196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,  0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%xmm11, 0(%[accm])\n\t"
            "vmovaps %%xmm12, 16(%[accm])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
              "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 3) {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "1:\n\t"
            "prefetcht1 576(%[x])\n\t"
            "prefetcht1 640(%[x])\n\t"
            "prefetcht1 704(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"
            "andl $0x3f3f3f3f, %[t0]\n\t"
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"
            "andl $0x3f3f3f3f, %[t1]\n\t"
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
            // acc_m[0..2] in memory
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd213ps 0(%[accm]), %%xmm15, %%xmm0\n\t"
            "vmovaps %%xmm0, 0(%[accm])\n\t"
            "vbroadcastss 0(%[y1]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y1]), %%xmm1\n\t"
            "vphaddw 276(%[y1]), %%xmm1, %%xmm1\n\t"
            "vpmaddwd %%xmm1, %%xmm14, %%xmm1\n\t"
            "vcvtdq2ps %%xmm1, %%xmm1\n\t"
            "vfmadd213ps 16(%[accm]), %%xmm15, %%xmm1\n\t"
            "vmovaps %%xmm1, 16(%[accm])\n\t"
            "vbroadcastss 0(%[y2]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y2]), %%xmm2\n\t"
            "vphaddw 276(%[y2]), %%xmm2, %%xmm2\n\t"
            "vpmaddwd %%xmm2, %%xmm14, %%xmm2\n\t"
            "vcvtdq2ps %%xmm2, %%xmm2\n\t"
            "vfmadd213ps 32(%[accm]), %%xmm15, %%xmm2\n\t"
            "vmovaps %%xmm2, 32(%[accm])\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256) MOE_Q4_T1(  4,  36) MOE_Q4_T2(  4,  36)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320) MOE_Q4_T1( 68, 100) MOE_Q4_T2( 68, 100)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384) MOE_Q4_T1(132, 164) MOE_Q4_T2(132, 164)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448) MOE_Q4_T1(196, 228) MOE_Q4_T2(196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%ymm11, 64(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm13", "ymm14", "ymm15"
        );
    } else {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
            "1:\n\t"
            "prefetcht1 576(%[x])\n\t"
            "prefetcht1 640(%[x])\n\t"
            "prefetcht1 704(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"
            "andl $0x3f3f3f3f, %[t0]\n\t"
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"
            "andl $0x3f3f3f3f, %[t1]\n\t"
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
            // acc_m[0..3] in aligned stack array
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd213ps 0(%[accm]), %%xmm15, %%xmm0\n\t"
            "vmovaps %%xmm0, 0(%[accm])\n\t"
            "vbroadcastss 0(%[y1]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y1]), %%xmm1\n\t"
            "vphaddw 276(%[y1]), %%xmm1, %%xmm1\n\t"
            "vpmaddwd %%xmm1, %%xmm14, %%xmm1\n\t"
            "vcvtdq2ps %%xmm1, %%xmm1\n\t"
            "vfmadd213ps 16(%[accm]), %%xmm15, %%xmm1\n\t"
            "vmovaps %%xmm1, 16(%[accm])\n\t"
            "vbroadcastss 0(%[y2]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y2]), %%xmm2\n\t"
            "vphaddw 276(%[y2]), %%xmm2, %%xmm2\n\t"
            "vpmaddwd %%xmm2, %%xmm14, %%xmm2\n\t"
            "vcvtdq2ps %%xmm2, %%xmm2\n\t"
            "vfmadd213ps 32(%[accm]), %%xmm15, %%xmm2\n\t"
            "vmovaps %%xmm2, 32(%[accm])\n\t"
            "vbroadcastss 0(%[y3]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y3]), %%xmm3\n\t"
            "vphaddw 276(%[y3]), %%xmm3, %%xmm3\n\t"
            "vpmaddwd %%xmm3, %%xmm14, %%xmm3\n\t"
            "vcvtdq2ps %%xmm3, %%xmm3\n\t"
            "vfmadd213ps 48(%[accm]), %%xmm15, %%xmm3\n\t"
            "vmovaps %%xmm3, 48(%[accm])\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
            "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256) MOE_Q4_T1(  4,  36) MOE_Q4_T2(  4,  36) MOE_Q4_T3(  4,  36)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320) MOE_Q4_T1( 68, 100) MOE_Q4_T2( 68, 100) MOE_Q4_T3( 68, 100)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384) MOE_Q4_T1(132, 164) MOE_Q4_T2(132, 164) MOE_Q4_T3(132, 164)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448) MOE_Q4_T1(196, 228) MOE_Q4_T2(196, 228) MOE_Q4_T3(196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "vbroadcastss 0(%[y3]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm3, %%ymm3\n\t"
            "vfmadd231ps %%ymm4, %%ymm3, %%ymm12\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "addq $292, %[y3]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%ymm11, 64(%[acc])\n\t"
            "vmovaps %%ymm12, 96(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [y3] "+r"(y3), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    }

    #undef MOE_Q4_STEP
    #undef MOE_Q4_T1
    #undef MOE_Q4_T2
    #undef MOE_Q4_T3

    for (int t = 0; t < NT; ++t) {
        out[t] = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[t])) + moe_fast_hsum_f32_4(_mm_load_ps(accm_out[t]));
    }
}

// ---- Q4_K dual-row (na == 1) x86-64 AVX2 + AVX-VNNI assembly ----
// Pins acc0/acc1 in ymm9/ymm10, accm0/accm1 in xmm11/xmm12, scales0/1 in ymm6/ymm7.
static inline void moe_fast_dot2_q4_K_q8_K(
        int nb,
        const block_q4_K * __restrict__ x0,
        const block_q4_K * __restrict__ x1,
        const block_q8_K * __restrict__ y,
        float * __restrict__ out0,
        float * __restrict__ out1) {
    const moe_fast_x86_consts * c = &moe_fast_consts();
    alignas(32) float acc_out[2][8];
    alignas(16) float accm_out[2][4];
    int64_t cnt = nb;
    const block_q4_K * xp0 = x0;
    const block_q4_K * xp1 = x1;
    const block_q8_K * yp  = y;
    uint32_t t0, t1, t2;

    #define MOE_Q4_DUAL_STEP(QS_OFF, Q8_LO, Q8_HI, SH_LO, SH_HI) \
        "vmovdqu " #Q8_LO "(%[y]), %%ymm2\n\t" \
        "vmovdqu " #Q8_HI "(%[y]), %%ymm3\n\t" \
        "vmovdqu " #QS_OFF "(%[x0]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpshufb " #SH_LO "(%[c]), %%ymm6, %%ymm13\n\t" \
        "vpshufb " #SH_HI "(%[c]), %%ymm6, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm14, %%ymm0\n\t" \
        "vmovdqu " #QS_OFF "(%[x1]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpshufb " #SH_LO "(%[c]), %%ymm7, %%ymm13\n\t" \
        "vpshufb " #SH_HI "(%[c]), %%ymm7, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm13, %%ymm1\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm14, %%ymm1\n\t"

    __asm__ __volatile__(
        "vmovdqa 0(%[c]), %%ymm8\n\t"
        "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
        "vxorps %%xmm12, %%xmm12, %%xmm12\n\t"
        "1:\n\t"
        "prefetcht1 576(%[x0])\n\t"
        "prefetcht1 640(%[x0])\n\t"
        "prefetcht1 704(%[x0])\n\t"
        "prefetcht1 576(%[x1])\n\t"
        "prefetcht1 640(%[x1])\n\t"
        "prefetcht1 704(%[x1])\n\t"
        // q8s = hadd(y.bsums) in xmm15
        "vmovdqu 260(%[y]), %%xmm15\n\t"
        "vphaddw 276(%[y]), %%xmm15, %%xmm15\n\t"
        // unpack x0 scales -> ymm6, mins -> xmm14
        "movl 4(%[x0]), %[t0]\n\t"
        "movl 8(%[x0]), %[t1]\n\t"
        "movl 12(%[x0]), %[t2]\n\t"
        "movl %[t0], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "movl %[t2], %%edx\n\t"
        "andl $0x0f0f0f0f, %%edx\n\t"
        "orl  %%edx, %%eax\n\t"
        "andl $0x3f3f3f3f, %[t0]\n\t"
        "vmovd %[t0], %%xmm6\n\t"
        "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
        "vpmovzxbw %%xmm6, %%xmm6\n\t"
        "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
        "movl %[t1], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "shrl $4, %[t2]\n\t"
        "andl $0x0f0f0f0f, %[t2]\n\t"
        "orl  %%eax, %[t2]\n\t"
        "andl $0x3f3f3f3f, %[t1]\n\t"
        "vmovd %[t1], %%xmm14\n\t"
        "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vmovd 0(%[x0]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vpshufd $0x55, %%xmm4, %%xmm13\n\t"
        "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
        "vbroadcastss 0(%[y]), %%xmm5\n\t"
        "vmulps %%xmm5, %%xmm13, %%xmm13\n\t"
        "vpmaddwd %%xmm15, %%xmm14, %%xmm0\n\t"
        "vcvtdq2ps %%xmm0, %%xmm0\n\t"
        "vfmadd231ps %%xmm13, %%xmm0, %%xmm11\n\t"
        // unpack x1 scales -> ymm7, mins -> xmm14
        "movl 4(%[x1]), %[t0]\n\t"
        "movl 8(%[x1]), %[t1]\n\t"
        "movl 12(%[x1]), %[t2]\n\t"
        "movl %[t0], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "movl %[t2], %%edx\n\t"
        "andl $0x0f0f0f0f, %%edx\n\t"
        "orl  %%edx, %%eax\n\t"
        "andl $0x3f3f3f3f, %[t0]\n\t"
        "vmovd %[t0], %%xmm7\n\t"
        "vpinsrd $1, %%eax, %%xmm7, %%xmm7\n\t"
        "vpmovzxbw %%xmm7, %%xmm7\n\t"
        "vinserti128 $1, %%xmm7, %%ymm7, %%ymm7\n\t"
        "movl %[t1], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "shrl $4, %[t2]\n\t"
        "andl $0x0f0f0f0f, %[t2]\n\t"
        "orl  %%eax, %[t2]\n\t"
        "andl $0x3f3f3f3f, %[t1]\n\t"
        "vmovd %[t1], %%xmm14\n\t"
        "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vmovd 0(%[x1]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vpshufd $0x55, %%xmm4, %%xmm13\n\t"
        "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
        "vmulps %%xmm5, %%xmm13, %%xmm13\n\t"
        "vpmaddwd %%xmm15, %%xmm14, %%xmm1\n\t"
        "vcvtdq2ps %%xmm1, %%xmm1\n\t"
        "vfmadd231ps %%xmm13, %%xmm1, %%xmm12\n\t"
        // inner 4 x 64
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        MOE_Q4_DUAL_STEP( 16,   4,  36, 224, 256)
        MOE_Q4_DUAL_STEP( 48,  68, 100, 288, 320)
        MOE_Q4_DUAL_STEP( 80, 132, 164, 352, 384)
        MOE_Q4_DUAL_STEP(112, 196, 228, 416, 448)
        // scale and accumulate into ymm9, ymm10
        "vbroadcastss 0(%[y]), %%ymm5\n\t"
        "vmovd 0(%[x0]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t"
        "vcvtdq2ps %%ymm0, %%ymm0\n\t"
        "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
        "vmovd 0(%[x1]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t"
        "vcvtdq2ps %%ymm1, %%ymm1\n\t"
        "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
        "addq $144, %[x0]\n\t"
        "addq $144, %[x1]\n\t"
        "addq $292, %[y]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vmovaps %%ymm9,   0(%[acc])\n\t"
        "vmovaps %%ymm10, 32(%[acc])\n\t"
        "vmovaps %%xmm11,  0(%[accm])\n\t"
        "vmovaps %%xmm12, 16(%[accm])\n\t"
        : [x0] "+r"(xp0), [x1] "+r"(xp1), [y] "+r"(yp), [cnt] "+r"(cnt),
          [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
        : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
        : "rax", "rdx", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
          "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
    );

    #undef MOE_Q4_DUAL_STEP

    *out0 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[0])) + moe_fast_hsum_f32_4(_mm_load_ps(accm_out[0]));
    *out1 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[1])) + moe_fast_hsum_f32_4(_mm_load_ps(accm_out[1]));
}

