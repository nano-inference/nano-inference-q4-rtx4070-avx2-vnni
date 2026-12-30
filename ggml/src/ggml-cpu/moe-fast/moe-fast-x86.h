#pragma once

// x86-64 AVX2 / AVX-VNNI fast MoE GEMV and weighted reduction kernels.
// Split by responsibility with zero call overhead (all hot paths stay inline):
//   - moe-fast-common.h     : shared SIMD helpers, AVX-VNNI constant tables, Phase 1 C++ reference
//   - moe-fast-q4k-asm.h    : Q4_K x Q8_K AVX-VNNI inline assembly (single & dual row)
//   - moe-fast-q5k-asm.h    : Q5_K x Q8_K AVX-VNNI inline assembly (single & dual row)
//   - moe-fast-q6k-asm.h    : Q6_K x Q8_K AVX-VNNI inline assembly (single & dual row)
//   - moe-fast-reduce-asm.h : K-quant row dispatcher + AVX2 weighted reduction assembly

#include "moe-fast-common.h"
#include "moe-fast-q4k-asm.h"
#include "moe-fast-q5k-asm.h"
#include "moe-fast-q6k-asm.h"
#include "moe-fast-reduce-asm.h"
