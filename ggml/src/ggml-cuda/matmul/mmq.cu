#include "common.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <climits>
#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const size_t smpbo,
        int * nthreads_best = nullptr, const int64_t nrows_x = 0, const int64_t nchannels = 1, const int nsm = 0, const bool is_fusion = false) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }

    // On Ada, a dense matrix with few tiles (ntiles * 2 < nsm) leaves SMs idle or needs much Stream-K work at a large J.
    // Unfused: J=128 becomes 64. Fused gate+up+GLU: J goes down to 32 until one fused wave fills the GPU.
    if (nrows_x > 0 && nsm > 0 && J_best > 0) {
        if (is_fusion) {
            while (J_best >= 64) {
                const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(type, J_best, fallback);
                const int64_t nrows_tile = cfg.I / 2;
                const int64_t nti = (nrows_x + nrows_tile - 1) / nrows_tile;
                const int64_t ntj = (ncols + cfg.J - 1) / cfg.J;
                const int64_t nslots = cfg.occupancy > 1 ? (int64_t) nsm * cfg.occupancy : (int64_t) nsm;
                if (nti * ntj * nchannels * 2 >= nslots) {
                    break;
                }
                const int next_j = J_best / 2;
                const ggml_cuda_mmq_config cfg_next = ggml_cuda_mmq_get_config(type, next_j, fallback);
                if (cfg_next.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(cfg_next) > smpbo) {
                    break;
                }
                J_best = next_j;
                if (nthreads_best) {
                    *nthreads_best = cfg_next.nthreads;
                }
            }
        } else if (J_best == 128) {
            const ggml_cuda_mmq_config cfg128 = ggml_cuda_mmq_get_config(type, 128, fallback);
            const int64_t nti = (nrows_x + cfg128.I - 1) / cfg128.I;
            const int64_t ntiles_128 = nti * ntiles_J_best * nchannels;
            if (ntiles_128 * 2 < nsm) {
                const ggml_cuda_mmq_config cfg64 = ggml_cuda_mmq_get_config(type, 64, fallback);
                if (cfg64.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(cfg64) <= smpbo) {
                    J_best = 64;
                    if (nthreads_best) {
                        *nthreads_best = cfg64.nthreads;
                    }
                }
            }
        }
    }
    return J_best;
}

static ggml_cuda_mmq_q_out ggml_cuda_mmq_q_out_acquire(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * ids, const ggml_tensor * dst,
        const int64_t ncols, const int J_best, const bool fallback,
        const ggml_cuda_mm_fusion_args_host & fusion) {
    ggml_cuda_mmq_q_out q_out = {};
    const int ds_layout = fusion.q_out_ds_layout;
    if (ds_layout < 0 || fallback || dst->type != GGML_TYPE_F32 || dst->ne[3] != 1 || (!ids && dst->ne[2] != 1) ||
            dst->ne[0] % MATRIX_ROW_PADDING != 0 || !ggml_is_contiguous(dst)) {
        return q_out;
    }
    const int I_dst = ggml_cuda_mmq_get_config(src0->type, J_best, fallback).I / 2;
    const int nquad = I_dst / 4;
    if (I_dst < 32 || I_dst > 128 || I_dst % 32 != 0 || 32 % nquad != 0 || (J_best * nquad) % 32 != 0) {
        return q_out;
    }
    const size_t padding = GGML_PAD(128 * sizeof(block_q8_1_mmq), 4096);
    const size_t nbytes  = (size_t) ncols * (size_t) (dst->ne[0] / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + padding;

    void * ptr = ctx.q8_1_cache.acquire_slot_producer(ggml_cuda_q8_1_cache::SLOT_MMQ_GLU_OUT, ctx.device, dst,
        ggml_cuda_q8_1_cache::make_glu_key(dst, ids, ncols, ds_layout), nbytes, ids);
    if (ptr == nullptr) {
        return q_out;
    }
    q_out.q         = ptr;
    q_out.ds_layout = ds_layout;
    q_out.ncols     = (int) ncols;
    q_out.write_dst = fusion.q_out_skip_for == nullptr;
    if (!q_out.write_dst) {
        GGML_ASSERT(ctx.mmq_glu_pending == nullptr);
        ctx.mmq_glu_pending = fusion.q_out_skip_for;
    }
    return q_out;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        GGML_ASSERT(gate != nullptr);
        GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
        fusion_device.gate      = gate->data;
        fusion_device.glu_op    = fusion->glu_op;
        fusion_device.glu_limit = fusion->glu_limit;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
        }

        const int nsm = ggml_cuda_info().devices[id].nsm;
        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, smpbo, &nthreads_best,
            ids ? 0 : ne01, ids ? 1 : (ne12 * ne13), nsm, !ids && gate != nullptr);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
        void * src1_q8_1_ptr = nullptr;

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            const mmq_q8_1_ds_layout ds_layout = mmq_get_q8_1_ds_layout(src0->type);
            bool cache_hit = false;

            if (ne12 == 1 && ne13 == 1 && ne10 == ne10_padded && src1->type == GGML_TYPE_F32) {
                void * glu_ptr = ctx.q8_1_cache.lookup_slot(ggml_cuda_q8_1_cache::SLOT_MMQ_GLU_OUT, ctx.device,
                    ggml_cuda_q8_1_cache::make_glu_key(src1, nullptr, ne11, ds_layout), nbytes_src1_q8_1);
                if (glu_ptr != nullptr) {
                    src1_q8_1_ptr = glu_ptr;
                    cache_hit = true;
                    if (ctx.mmq_glu_pending == dst) {
                        ctx.mmq_glu_pending = nullptr;
                    }
                }
            }

            if (!cache_hit) {
                const int slot_idx = ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4 ? ggml_cuda_q8_1_cache::SLOT_MMQ_DS4 : ggml_cuda_q8_1_cache::SLOT_MMQ_D4;

                ggml_cuda_q8_1_cache::key_t cache_key = ggml_cuda_q8_1_cache::make_key(src1);
                cache_key.ne10_padded = ne10_padded;

                src1_q8_1_ptr = ctx.q8_1_cache.lookup_or_acquire(
                    slot_idx, ctx.device, src1, cache_key, nbytes_src1_q8_1, cache_hit);
                if (src1_q8_1_ptr == nullptr) {
                    src1_q8_1_pool.alloc(nbytes_src1_q8_1);
                    src1_q8_1_ptr = src1_q8_1_pool.get();
                }
                if (!cache_hit) {
                    quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12, s13, ne10_padded,
                                           ne11, ne12, ne13, stream);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }

        const int64_t s12 = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const ggml_cuda_mmq_q_out q_out = gate && ne2 == 1 ?
            ggml_cuda_mmq_q_out_acquire(ctx, src0, nullptr, dst, ne1, J_best, fallback, *fusion) :
            ggml_cuda_mmq_q_out{};

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_ptr, nullptr, nullptr, dst_d, dst->type,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device, q_out};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ + src1_q8_1_padding;
    void * src1_q8_1_ptr = nullptr;
    if (!dedup_bcast && ne10 == ne10_padded && src1->type == GGML_TYPE_F32) {
        const mmq_q8_1_ds_layout ds_layout = mmq_get_q8_1_ds_layout(src0->type);
        src1_q8_1_ptr = ctx.q8_1_cache.lookup_slot(ggml_cuda_q8_1_cache::SLOT_MMQ_GLU_OUT, ctx.device,
            ggml_cuda_q8_1_cache::make_glu_key(src1, ids, ne_get_rows, ds_layout), nbytes_src1_q8_1);
        if (src1_q8_1_ptr != nullptr && ctx.mmq_glu_pending == dst) {
            ctx.mmq_glu_pending = nullptr;
        }
    }

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_ptr == nullptr) {
        src1_q8_1.alloc(nbytes_src1_q8_1);
        src1_q8_1_ptr = src1_q8_1.get();
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    if (src1_q8_1.get() != nullptr) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_ptr, src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_ptr, src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t s12 = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    const ggml_cuda_mmq_q_out q_out = gate ?
        ggml_cuda_mmq_q_out_acquire(ctx, src0, ids, dst, ne_get_rows, J_best, fallback, *fusion) :
        ggml_cuda_mmq_q_out{};

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_ptr, ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, q_out};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type) {

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    return true;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, smpbo, nullptr, nrows_x, nchannels, nsm, true);
    if (J_best == 0) {
        return false;
    }
    const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(type, J_best, fallback);
    const int64_t nrows_tile = cfg.I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    // On Ada a fused wave counts all occupancy slots: even when it is not full, it is faster than 2 Stream-K matmuls with fixups and a GLU.
    const int64_t nslots = cfg.occupancy > 1 ? (int64_t) nsm * cfg.occupancy : (int64_t) nsm;
    const int64_t tiles_nwaves             = (ntiles + nslots - 1) / nslots;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nslots*tiles_nwaves);
    if (tiles_nwaves == 1 && tiles_efficiency_percent >= 65) {
        return true;
    }
    return tiles_efficiency_percent >= 90;
}
