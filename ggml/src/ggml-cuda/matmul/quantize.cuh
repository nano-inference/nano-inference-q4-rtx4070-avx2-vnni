#pragma once

#include "common.cuh"
#include "quantize-types.cuh"

#include <cstdint>

// The ds layout of the block_q8_1_mmq rows that MMQ reads for weights of type type_x.
mmq_q8_1_ds_layout mmq_get_q8_1_ds_layout(ggml_type type_x);

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

// x holds the src1 values, type_src1 is GGML_TYPE_F32 or GGML_TYPE_BF16

void quantize_row_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ in the layout of the MMA fragments. Per channel, 256 values and group of MMQ_FEW_NCOLS columns:
//   qs: int4[4][32], [j][lane] holds the B fragments of sub-blocks 2j and 2j+1 of lane (g, t): the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of column g.
//   ds: int4[4][4], [t][j] holds d (D4, float) or (d, sum) (DS4, half2) of the columns 2t and 2t+1 for sub-block 2j, then 2j+1.
// The column groups of a unit are adjacent, columns beyond ne1 are zero.
static constexpr int MMQ_FEW_NCOLS     = 8; // src1 columns per column group
static constexpr int MMQ_FEW_Q8_1_INT4 = 4*WARP_SIZE + 4*4; // int4 per 256 values and column group

void quantize_mmq_few_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// MUL_MAT_ID: a pair is an expert and one column group of up to MMQ_FEW_NCOLS of its (token, slot) entries. The src1 of pair p is channel p above, its columns past the entries are not written.
// A pair is MMQ_FEW_PAIR_INTS ints: expert, number of entries (0 for an unused pair), then the entries token*n_expert_used + slot.
static constexpr int MMQ_FEW_PAIR_INTS = 2 + MMQ_FEW_NCOLS;

// Up to MMQ_FEW_ID_HASH_MAX_ENTRIES entries the quantize kernel counts the entries per expert in a hash table, a slot holds (expert + 1) << MMQ_FEW_ID_KEY_SHIFT | count.
static constexpr int          MMQ_FEW_ID_HASH_MAX_ENTRIES = 1024;
static constexpr int          MMQ_FEW_ID_KEY_SHIFT        = 12;
static constexpr unsigned int MMQ_FEW_ID_COUNT_MASK       = (1u << MMQ_FEW_ID_KEY_SHIFT) - 1u;
static_assert(MMQ_FEW_ID_HASH_MAX_ENTRIES <= (int) MMQ_FEW_ID_COUNT_MASK, "the entries of an expert must fit in MMQ_FEW_ID_KEY_SHIFT bits");

static inline bool quantize_mmq_few_id_use_hash(const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens) {
    return n_tokens > 0 && n_expert_used <= MMQ_FEW_ID_HASH_MAX_ENTRIES / n_tokens &&
        n_experts < (int64_t(1) << (32 - MMQ_FEW_ID_KEY_SHIFT));
}

// The dst rows of the skipped slots (id -1) are zeroed here: dst has the type type_dst, its strides are in units of its values.
void quantize_mmq_few_id_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s11, int64_t s12,
        int64_t ne11, int64_t n_experts, int64_t n_expert_used, int64_t n_tokens, int64_t si1, int64_t npairs_max,
        void * dst, int64_t nrows_dst, int64_t stride_channel_dst, int64_t stride_col_dst, ggml_type type_dst, cudaStream_t stream);

void quantize_scatter_mmq_q8_1_cuda(const void *    x,
                                    ggml_type       type_src1,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    cudaStream_t    stream);
