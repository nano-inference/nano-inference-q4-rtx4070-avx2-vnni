#include "nano-memory-hybrid.h"

#include "nano-batch.h"
#include "nano-context.h"
#include "nano-impl.h"
#include "nano-io.h"
#include "nano-model.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>

//
// nano_memory_hybrid
//

nano_memory_hybrid::nano_memory_hybrid(
        const nano_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           nano_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap) :
    hparams(model.hparams),
    hparams_idx(model.hparams),
    mem_attn(new nano_kv_cache(
        model,
        no_alloc,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,
        unified,
        kv_size,
        n_seq_max,
        n_swa,
        swa_type,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr,
        "",
        false,
        attn_mmap_dir,
        filter_attn_mmap
    )),
    mem_recr(new nano_memory_recurrent(
        model,
        no_alloc,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        rs_replay,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr
    )),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as nano_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows (glm5-next: key | gate, qwen4exp: key), the pooled keys have a table of their own
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = NANO_ROPE_TYPE_NONE;

        // fool nano_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        NANO_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new nano_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()),
    kpool_keys_bufs(no_alloc) {
    mem_idx_stale.fill(POS_CLEAN);

    if (mem_idx) {
        mem_idx->set_n_pad_from(*mem_attn);
    }

    if (mem_idx && get_kpool() > 0) {
        kpool_keys_init();
    }
}

void nano_memory_hybrid::kpool_keys_init() {
    const auto layer_ids = mem_idx->get_layer_ids();

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
    for (const uint32_t il : layer_ids) {
        const ggml_tensor * k = mem_idx->get_k_storage(il);
        ggml_backend_buffer_type_t k_buft = ggml_backend_buffer_get_type(k->buffer);
        // the pooled keys are scanned every step, so keep them in device memory even when the raw keys are host-mapped
        if (auto * dev = ggml_backend_buft_get_device(k_buft)) {
            k_buft = ggml_backend_dev_buffer_type(dev);
        }

        auto & ctx = ctxs[k_buft];
        if (!ctx) {
            ctx.reset(ggml_init({ layer_ids.size()*ggml_tensor_overhead(), nullptr, true }));
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for the pooled indexer keys");
            }
        }

        ggml_tensor * keys = ggml_new_tensor_3d(ctx.get(), k->type, hparams_idx.indexer_head_size, kpool_n_slots(), mem_idx->get_n_stream());
        ggml_format_name(keys, "cache_idx_pool_l%d", (int) il);
        kpool_keys[il] = keys;
    }

    for (auto & [buft, ctx] : ctxs) {
        ggml_backend_buffer_t buf = kpool_keys_bufs.emplace(std::move(ctx), buft, "pooled indexer keys");
        NANO_LOG_INFO("%s: %10s pooled key buffer size = %8.2f MiB (%u slots, %u streams)\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0, kpool_n_slots(), mem_idx->get_n_stream());
    }
}

nano_memory_context_ptr nano_memory_hybrid::init_batch(nano_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<nano_ubatch> ubatches;

        while (true) {
            nano_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (mem_attn->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = mem_recr->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            NANO_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<nano_memory_hybrid_context>(NANO_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = mem_attn->prepare(ubatches);
        if (heads_attn.empty()) {
            NANO_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<nano_memory_hybrid_context>(NANO_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        nano_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<nano_memory_hybrid_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<nano_memory_hybrid_context>(NANO_MEMORY_STATUS_FAILED_PREPARE);
}

nano_memory_context_ptr nano_memory_hybrid::init_full() {
    return std::make_unique<nano_memory_hybrid_context>(this);
}

nano_memory_context_ptr nano_memory_hybrid::init_update(nano_context * lctx, bool optimize) {
    return std::make_unique<nano_memory_hybrid_context>(this, lctx, optimize);
}

bool nano_memory_hybrid::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void nano_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        if (data) {
            for (auto & [_, buf] : kpool_keys_bufs) {
                ggml_backend_buffer_clear(buf.get(), 0);
            }
        }
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void nano_memory_hybrid::mem_idx_stale_set(nano_seq_id seq_id, nano_pos p0) {
    p0 = std::max<nano_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (nano_seq_id) NANO_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
nano_pos nano_memory_hybrid::mem_idx_stale_pos(nano_seq_id seq_id, nano_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool nano_memory_hybrid::seq_rm(nano_seq_id seq_id, nano_pos p0, nano_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const nano_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return mem_attn->seq_rm(seq_id, p0, p1);
}

void nano_memory_hybrid::seq_cp(nano_seq_id seq_id_src, nano_seq_id seq_id_dst, nano_pos p0, nano_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // the destination rebuilds its layout: with shared cells it gets the slots of the source, and pools the same keys into them
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void nano_memory_hybrid::seq_keep(nano_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void nano_memory_hybrid::seq_add(nano_seq_id seq_id, nano_pos p0, nano_pos p1, nano_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const nano_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void nano_memory_hybrid::seq_div(nano_seq_id seq_id, nano_pos p0, nano_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

nano_pos nano_memory_hybrid::seq_pos_min(nano_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

nano_pos nano_memory_hybrid::seq_pos_max(nano_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

uint32_t nano_memory_hybrid::n_layers_in_file() const {
    return mem_attn->n_layers_in_file();
}

std::map<ggml_backend_buffer_type_t, size_t> nano_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }

    if (mem_idx) {
        for (const auto & [buft, size] : mem_idx->memory_breakdown()) {
            mb[buft] += size;
        }
        for (const auto & [buft, size] : kpool_keys_bufs.memory_breakdown()) {
            mb[buft] += size;
        }
    }

    return mb;
}

void nano_memory_hybrid::state_write(nano_io_write_i & io, nano_seq_id seq_id, nano_state_seq_flags flags) const {
    mem_attn->state_write(io, seq_id, flags);
    mem_recr->state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void nano_memory_hybrid::state_read(nano_io_read_i & io, nano_seq_id seq_id, nano_state_seq_flags flags) {
    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    nano_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        mem_attn->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        mem_recr->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }
    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void nano_memory_hybrid::state_drop(nano_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    mem_attn->state_clear(seq_id);
    mem_recr->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

nano_kv_cache * nano_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

nano_memory_recurrent * nano_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

nano_kv_cache * nano_memory_hybrid::get_mem_idx() const {
    return mem_idx.get();
}

//
// kpool_layout
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> nano_memory_hybrid_ns(const nano_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, and the slot that holds the key of the pool, for the whole cache.
struct nano_memory_hybrid::kpool_layout {
    struct seq {
        nano_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<nano_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools; // First member of each pool, an index into cells.

        // cells[j].second and the slot of each pool, contiguous so the graph inputs copy them in bulk
        std::vector<int32_t> cell_ids;
        std::vector<int32_t> slot_ids;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // Leading pools whose keys are in their slots, a layout change lowers it and a computed ubatch raises it.
        size_t n_pooled = 0;

        // Leading pools b with slot b and the cells b*kpool ... b*kpool + kpool - 1.
        size_t n_direct = 0;
    };

    // The slots of a stream. Sequences that share the cells of a pool share its slot and its key.
    struct slot_map {
        uint32_t kpool;

        std::vector<int32_t>  of_cell; // the slot of a pool that ends in the cell, or -1
        std::vector<int32_t>  cells;   // [kpool, n_slots], the pool of each slot
        std::vector<uint32_t> n_ref;   // sequences that use the slot, 0 for a free one
        std::vector<uint8_t>  listed;  // see new_pools

        uint32_t n_free;
        uint32_t first_free = 0; // no slot before it is free

        slot_map(uint32_t kpool, uint32_t n_cells, uint32_t n_slots) :
            kpool(kpool), of_cell(n_cells, -1), cells(kpool*n_slots), n_ref(n_slots, 0), listed(n_slots, 0), n_free(n_slots) {}

        int32_t acquire(const int32_t * pool) {
            int32_t & shared = of_cell[pool[kpool - 1]];
            int32_t   slot   = shared;
            // pools of two sequences can end in the same cell but start with other ones
            if (slot < 0 || !std::equal(pool, pool + kpool, cells.begin() + slot*kpool)) {
                GGML_ASSERT(n_free > 0);
                while (n_ref[first_free] > 0) {
                    ++first_free;
                }
                slot = (int32_t) first_free;
                std::copy_n(pool, kpool, cells.begin() + slot*kpool);
                --n_free;
                if (shared < 0) {
                    shared = slot;
                }
            }
            ++n_ref[slot];

            return slot;
        }

        void release(int32_t slot) {
            GGML_ASSERT(n_ref[slot] > 0);
            if (--n_ref[slot] == 0) {
                int32_t & shared = of_cell[cells[slot*kpool + kpool - 1]];
                if (shared == slot) {
                    shared = -1;
                }
                first_free = std::min(first_free, (uint32_t) slot);
                ++n_free;
            }
        }
    };

    std::array<seq, NANO_MAX_SEQ> seqs;
    std::vector<slot_map>          streams;

    // The pools without a key, as sequence and pool index, for the next ubatch to compute.
    // Sequences can share a slot, it is listed once: the graph stores the keys from several threads.
    std::vector<std::pair<nano_seq_id, uint32_t>> new_pools;

    uint32_t n_slots_free() const {
        uint32_t res = 0;
        for (const auto & slots : streams) {
            res += slots.n_free;
        }

        return res;
    }
};

namespace {

// Large steps, so that the graph keeps its shape for thousands of tokens: a new shape costs far more than the scan of the unused pools.
// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return n_pool < 512u ? 512u : GGML_PAD(n_pool + 1, 2048u);
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<nano_pos, uint32_t>> & cells, nano_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

nano_memory_hybrid::~nano_memory_hybrid() = default;

const nano_memory_hybrid::kpool_layout & nano_memory_hybrid::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

ggml_tensor * nano_memory_hybrid::get_kpool_keys(int32_t il) const {
    return kpool_keys.at(il);
}

uint32_t nano_memory_hybrid::kpool_n_slots() const {
    // sequences that share cells can group them from kpool different starts
    const uint32_t n_seq = mem_idx->get_n_stream() == 1 ? mem_idx->get_n_seq_max() : 1;

    return kpool_pad(mem_idx->get_size() / get_kpool() * std::min(get_kpool(), n_seq));
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const nano_memory_hybrid::kpool_layout & nano_memory_hybrid::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
        kpool_lay->streams.assign(n_stream_kv, kpool_layout::slot_map(kpool, mem_idx->get_size(), kpool_n_slots()));
    }

    auto & lay = *kpool_lay;

    // a non unified cache gives each sequence its own stream, with stream local cell indices
    const nano_seq_id n_seq = unified ? NANO_MAX_SEQ : (nano_seq_id) n_stream_kv;

    for (nano_seq_id s = 0; s < n_seq; ++s) {
        auto & sq = lay.seqs[s];

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const nano_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        // the cells and pools before these counts are unchanged
        size_t n_cells_same = sq.cells.size();
        size_t n_pools_same = sq.pools.size();
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                n_cells_same = sq.cells.size();
                n_pools_same = sq.pools.size();
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            n_cells_same = 0;
            n_pools_same = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const nano_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (nano_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (nano_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        sq.cell_ids.resize(n_cells_same);
        for (size_t i = n_cells_same; i < sq.cells.size(); ++i) {
            sq.cell_ids.push_back((int32_t) sq.cells[i].second);
        }

        auto & slots = lay.streams[sq.strm];
        for (size_t i = n_pools_same; i < sq.slot_ids.size(); ++i) {
            slots.release(sq.slot_ids[i]);
        }
        sq.slot_ids.resize(n_pools_same);
        for (size_t i = n_pools_same; i < sq.pools.size(); ++i) {
            sq.slot_ids.push_back(slots.acquire(&sq.cell_ids[sq.pools[i]]));
        }

        sq.n_pooled = std::min(sq.n_pooled, n_pools_same);
        sq.n_direct = std::min(sq.n_direct, n_pools_same);
        for (; sq.n_direct < sq.pools.size() && sq.slot_ids[sq.n_direct] == (int32_t) sq.n_direct; ++sq.n_direct) {
            const int32_t * ids = &sq.cell_ids[sq.pools[sq.n_direct]];
            uint32_t k = 0;
            while (k < kpool && ids[k] == (int32_t) (sq.n_direct*kpool + k)) {
                ++k;
            }
            if (k < kpool) {
                break;
            }
        }
    }
    mem_idx_stale.fill(POS_CLEAN);

    lay.new_pools.clear();
    for (nano_seq_id s = 0; s < n_seq; ++s) {
        const auto & sq = lay.seqs[s];
        for (size_t i = sq.n_pooled; i < sq.pools.size(); ++i) {
            uint8_t & listed = lay.streams[sq.strm].listed[sq.slot_ids[i]];
            if (!listed) {
                listed = 1;
                lay.new_pools.emplace_back(s, (uint32_t) i);
            }
        }
    }
    for (const auto & [s, i] : lay.new_pools) {
        lay.streams[lay.seqs[s].strm].listed[lay.seqs[s].slot_ids[i]] = 0;
    }

    return lay;
}

void nano_memory_hybrid::kpool_layout_done() {
    for (auto & sq : kpool_lay->seqs) {
        sq.n_pooled = sq.pools.size();
    }
}

void nano_memory_hybrid::set_kv_rows(bool kv_rows) {
    if (mem_idx && get_kpool() > 0) {
        mem_attn->set_n_kv_full(kv_rows);
        mem_idx->set_n_kv_full(kv_rows);
    }
}

uint32_t nano_memory_hybrid::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 64);

    if (kpool_shared_n > 0) {
        return kpool_shared_n;
    }
    return (uint32_t) (n_pool_stream * mem_idx->get_n_stream());
}

bool nano_memory_hybrid::kpool_shared_update(const std::vector<nano_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, NANO_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (nano_seq_id s = 0; s < NANO_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    const uint32_t n_pool_max = kpool_n_max();
    if (n_pool <= n_pool_max) {
        return false;
    }

    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    const uint64_t n_pool_hard   = n_pool_stream * mem_idx->get_n_seq_max();
    // grow in 16384-pool increments (+ ~20 MiB vs full 4x jump) instead of multiplying straight by n_seq_max
    const uint64_t grown = std::min<uint64_t>(n_pool_hard, GGML_PAD(n_pool + 256, 16384));
    kpool_shared_n = (uint32_t) grown;
    kpool_stale    = true;

    NANO_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

//
// nano_memory_hybrid_context
//

nano_memory_hybrid_context::nano_memory_hybrid_context(nano_memory_status status) : status(status) {}

nano_memory_hybrid_context::nano_memory_hybrid_context(nano_memory_hybrid * mem) :
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new nano_kv_cache_context(mem->get_mem_idx())),
    status(nano_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
    if (kpool_track()) {
        // the worst case is a full cache whose keys all have to be pooled again
        kpool_st.n_pool = mem->kpool_n_max();
        kpool_st.n_new  = std::max(mem->kpool_n_max(), 1u);
        kpool_st.direct = mem->get_mem_idx()->get_n_seq_max() == 1;
        i_kpool = 0;
    }
}

nano_memory_hybrid_context::nano_memory_hybrid_context(
        nano_memory_hybrid * mem,
              nano_context * lctx,
                       bool   optimize) :
    mem(mem),
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    status(nano_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())),
    reserve_stale(mem->kpool_reserve_stale()) {}

nano_memory_hybrid_context::nano_memory_hybrid_context(
              nano_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
                  slot_info_vec_t   sinfos_idx,
        std::vector<nano_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    mem(mem),
    ns_ubatch(nano_memory_hybrid_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_attn(new nano_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), this->ubatches)),
    ctx_recr(new nano_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new nano_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), this->ubatches)),
    status(nano_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {}

bool nano_memory_hybrid_context::next() {
    assert(status == NANO_MEMORY_STATUS_SUCCESS);

    // Only a computed ubatch gets here, the pools of a failed one stay new.
    if (kpool_track()) {
        mem->kpool_layout_done();
    }

    ctx_attn->next();
    ctx_recr->next();

    if (ctx_idx) {
        ctx_idx->next();
    }

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool nano_memory_hybrid_context::apply() {
    assert(!nano_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    // Extend the pool layout with this ubatch's cells.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        kpool_st = kpool_build_state(get_ubatch());
        i_kpool  = i_next;
    }

    return res;
}

nano_memory_status nano_memory_hybrid_context::get_status() const {
    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (status == NANO_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return NANO_MEMORY_STATUS_SUCCESS;
    }

    return status;
}

const nano_ubatch & nano_memory_hybrid_context::get_ubatch() const {
    assert(status == NANO_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const nano_kv_cache_context * nano_memory_hybrid_context::get_attn() const {
    return static_cast<const nano_kv_cache_context *>(ctx_attn.get());
}

const nano_memory_recurrent_context * nano_memory_hybrid_context::get_recr() const {
    return static_cast<const nano_memory_recurrent_context *>(ctx_recr.get());
}

bool nano_memory_hybrid_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const nano_kv_cache_context * nano_memory_hybrid_context::get_idx() const {
    return static_cast<const nano_kv_cache_context *>(ctx_idx.get());
}

uint32_t nano_memory_hybrid_context::get_n_stream() const {
    GGML_ASSERT(i_next < ns_ubatch.size());

    return ns_ubatch[i_next];
}

nano_memory_hybrid_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, ggml_tensor * keys) :
    ctx(ctx),
    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // upstream PR #27773
    rows  (ggml_view_2d(ctx, k,    k->ne[0],    k->ne[1]*k->ne[2],       k->nb[1],    0)),
    pooled(ggml_view_2d(ctx, keys, keys->ne[0], keys->ne[1]*keys->ne[2], keys->nb[1], 0)) {}

ggml_tensor * nano_memory_hybrid_context::kpool_access::gather_rows(ggml_tensor * cells) const {
    return ggml_get_rows(ctx, rows, cells);
}

ggml_tensor * nano_memory_hybrid_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * slots) const {
    return ggml_set_rows(ctx, pooled, values, slots);
}

ggml_tensor * nano_memory_hybrid_context::kpool_access::get_pooled(int64_t n_pool, ggml_tensor * slots) const {
    if (slots == nullptr) {
        return ggml_view_3d(ctx, pooled, pooled->ne[0], 1, n_pool, pooled->nb[1], pooled->nb[1], 0);
    }

    return ggml_reshape_3d(ctx, ggml_get_rows(ctx, pooled, slots), pooled->ne[0], 1, n_pool);
}

nano_memory_hybrid_context::kpool_access nano_memory_hybrid_context::get_kpool_access(ggml_context * ctx, int32_t il) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), mem->get_kpool_keys(il));
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Pool cache lifecycle:
// 1. cpy_k writes each token's row (key | gate, or key) into the idx cache.
// 2. The layout update gives each pool that the ubatch completes a slot and lists it as new, during decode that's one pool every kpool tokens, zero otherwise.
// 3. The graph pools only the new pools and set_rows each result into its slot.
// 4. The indexer reads the keys of all pools, fresh ones just written, older ones from whatever batch last wrote them: in place when the pools are the first slots, else gathered in one get_rows via pool_slots.
// A seq_* edit regroups the pools from the edited position on, so these give back their slots and are new again: the next ubatch rebuilds them from the still-valid per-token rows.
// The keys of free slots are never cleared, a slot is only ever read through the current grouping.
nano_memory_hybrid_context::kpool_state nano_memory_hybrid_context::kpool_build_state(const nano_ubatch & ubatch) const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;

    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past it
    const uint32_t n_new = (uint32_t) lay.new_pools.size();
    const uint32_t bound = ubatch.n_tokens/mem->get_kpool() + ubatch.n_seqs_unq;
    st.n_new = std::max({n_new, 1u, std::min({bound, mem->kpool_n_max(), n_new + lay.n_slots_free()})});

    if (mem->get_mem_idx()->get_n_seq_max() == 1) {
        const auto & sq = lay.seqs[ubatch.seq_id_unq[0]];
        st.direct = sq.n_direct == sq.pools.size();
    }

    return st;
}

const nano_memory_hybrid_context::kpool_state & nano_memory_hybrid_context::kpool_cur() const {
    GGML_ASSERT(i_kpool == i_next && "k-pool state read before apply()");

    return kpool_st;
}

uint32_t nano_memory_hybrid_context::get_kpool() const {
    return mem ? mem->get_kpool() : 0;
}

uint32_t nano_memory_hybrid_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool);
}

uint32_t nano_memory_hybrid_context::get_n_kpool_new() const {
    return kpool_cur().n_new;
}

uint32_t nano_memory_hybrid_context::set_n_kpool_new_reserve(uint32_t n_new) {
    GGML_ASSERT(i_kpool == i_next);
    const uint32_t prev = kpool_st.n_new;
    kpool_st.n_new = std::max(n_new, 1u);
    return prev;
}

bool nano_memory_hybrid_context::get_kpool_direct() const {
    return kpool_cur().direct;
}

void nano_memory_hybrid_context::set_input_kpool(ggml_tensor * pool_slots, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_slots,
        const nano_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    for (const ggml_tensor * t : { pool_slots, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_slots, new_pool_pos }) {
        GGML_ASSERT(t == nullptr || ggml_backend_buffer_is_host(t->buffer));
    }

    const auto & lay = mem->kpool_layout_get();

    const bool    by_order = mem->get_kpool_by_order();
    const int64_t kpool    = mem->get_kpool();
    const int64_t kv_size  = mem->get_mem_idx()->get_size();
    const int64_t n_slots  = mem->kpool_n_slots();
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_pool   = get_n_kpool();
    const int64_t n_new    = get_n_kpool_new(); // the graph always pools at least one entry, padded to a stable bound

    GGML_ASSERT((pool_slots != nullptr && pool_idxs != nullptr) || get_kpool_direct());
    GGML_ASSERT(pool_slots == nullptr || pool_slots->ne[0] == n_pool);
    GGML_ASSERT(pool_idxs  == nullptr || (pool_idxs->ne[0] == kpool && pool_idxs->ne[1] == n_pool));
    GGML_ASSERT(pool_mask->ne[0] == (pool_mask->type == GGML_TYPE_I32 ? 2 : n_pool) && pool_mask->ne[1] == n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == kpool - 1 && tail_idxs->ne[1] == n_tokens);
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == kpool*n_new && new_pool_slots->ne[0] == n_new);
    GGML_ASSERT(new_pool_pos == nullptr || new_pool_pos->ne[0] == 4*n_new);

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) get_idx()->get_n_kv();

    int32_t * pslot = pool_slots != nullptr ? (int32_t *) pool_slots->data : nullptr;
    int32_t * pidx  = pool_idxs  != nullptr ? (int32_t *) pool_idxs->data  : nullptr;

    // the pools of the ubatch's sequences, one sequence after the other
    std::array<int64_t, NANO_MAX_SEQ> pool_start{};
    int64_t ip = 0;
    for (uint32_t i = 0; i < ubatch->n_seqs_unq; ++i) {
        const auto & sq = lay.seqs[ubatch->seq_id_unq[i]];
        const int64_t n = sq.pools.size();
        pool_start[ubatch->seq_id_unq[i]] = ip;

        if (pslot != nullptr) {
            const int32_t slot0 = (int32_t) (sq.strm*n_slots);
            for (int64_t k = 0; k < n; ++k) {
                pslot[ip + k] = slot0 + sq.slot_ids[k];
            }
        }
        if (pidx != nullptr && by_order) {
            std::copy_n(sq.cell_ids.begin(), n*kpool, pidx + ip*kpool);
        } else if (pidx != nullptr) {
            for (int64_t k = 0; k < n; ++k) {
                std::copy_n(sq.cell_ids.begin() + sq.pools[k], kpool, pidx + (ip + k)*kpool);
            }
        }
        ip += n;
    }
    GGML_ASSERT(ip < n_pool);

    // no token sees a padded pool, so its slot only has to hold finite numbers
    if (pslot != nullptr) {
        std::fill(pslot + ip, pslot + n_pool, 0);
    }
    if (pidx != nullptr) {
        std::fill(pidx + ip*kpool, pidx + n_pool*kpool, sentinel);
    }

    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nslot = (int64_t *) new_pool_slots->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new, 0);
    }

    int64_t i_new = 0;
    for (const auto & [s, k] : lay.new_pools) {
        const auto & sq = lay.seqs[s];
        const uint32_t j = sq.pools[k];

        for (int64_t m = 0; m < kpool; ++m) {
            nidx[i_new*kpool + m] = (int32_t) (sq.strm*kv_size + sq.cell_ids[j + m]);
        }
        nslot[i_new] = sq.strm*n_slots + sq.slot_ids[k];
        if (npos != nullptr) {
            // a pooled key is rotated to the M-RoPE position of its first member
            const auto & e = mem->get_mem_idx()->get_cells(s).ext_get(sq.cells[j].second);
            npos[0*n_new + i_new] = sq.cells[j].first;
            npos[1*n_new + i_new] = e.y;
            npos[2*n_new + i_new] = e.x;
            npos[3*n_new + i_new] = sq.cells[j].first;
        }
        ++i_new;
    }

    // Padded entries pool a cell of this ubatch, a finite row that is written before any read, into the free slots.
    // Each entry takes its own slot, entries sharing one would write it from several threads in the scatter.
    {
        const auto & sq = lay.seqs[ubatch->seq_id[0][0]];
        const auto   it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        std::fill(nidx + i_new*kpool, nidx + n_new*kpool, (int32_t) (sq.strm*kv_size + it->second));
    }
    for (size_t strm = 0; strm < lay.streams.size(); ++strm) {
        const auto & slots = lay.streams[strm];
        for (int64_t slot = slots.first_free; slot < n_slots && i_new < n_new; ++slot) {
            if (slots.n_ref[slot] == 0) {
                nslot[i_new++] = strm*n_slots + slot;
            }
        }
    }
    GGML_ASSERT(i_new == n_new);

    float * gm    = nullptr;
    int64_t n_sel = 0;
    int64_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    const ggml_fp16_t keep = nano_cast<ggml_fp16_t>(0.0f);
    const ggml_fp16_t drop = nano_cast<ggml_fp16_t>(-INFINITY);

    for (int64_t i = 0; i < n_tokens; ++i) {
        const nano_seq_id s = ubatch->seq_id[i][0];
        const nano_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        int32_t * tail = (int32_t *) tail_idxs->data + i*(kpool - 1);
        std::fill(tail, tail + kpool - 1, sentinel);

        // a pool is visible when it belongs to the token's sequence and ends at or before it
        int64_t n_vis;
        if (by_order) {
            // a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down:
            // several cells can share a position
            const auto &  sinfo = sinfos_kpool[i_next];
            const int64_t n_tps = sinfo.size();
            const int64_t rank  = kpool_rank(sq.cells, p, sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank >= 0);

            n_vis = std::min<int64_t>(sq.pools.size(), (rank + 1)/kpool);
            for (int64_t k = 0; k < (rank + 1) % kpool; ++k) {
                tail[k] = sq.cell_ids[rank - k];
            }
        } else {
            n_vis = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](nano_pos pos, uint32_t j) { return pos < sq.cells[j + kpool - 1].first; }) - sq.pools.begin();
            for (int64_t k = 0; k < (p - sq.pos_min + 1) % kpool; ++k) {
                const auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair((nano_pos) (p - k), 0u));
                if (it != sq.cells.end() && it->first == p - k) {
                    tail[k] = (int32_t) it->second;
                }
            }
        }

        const int64_t p0 = pool_start[s];
        const int64_t p1 = p0 + n_vis;
        if (pool_mask->type == GGML_TYPE_I32) {
            int32_t * range = (int32_t *) pool_mask->data + 2*i;
            range[0] = (int32_t) p0;
            range[1] = (int32_t) p1;
        } else {
            GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
            ggml_fp16_t * row = (ggml_fp16_t *) pool_mask->data + i*n_pool;
            std::fill(row,      row + p0,     drop);
            std::fill(row + p0, row + p1,     keep);
            std::fill(row + p1, row + n_pool, drop);
        }

        if (gm != nullptr) {
            // Finite visible pools occupy the first min(n_vis, n_top) ranked slots.
            const int64_t n_live = std::min(n_vis, n_top);
            float * row = gm + i*n_sel;
            std::fill(row,                row + n_live*kpool, 0.0f);
            std::fill(row + n_live*kpool, row + n_top*kpool,  -INFINITY);
            for (int64_t k = 0; k < n_sel - n_top*kpool; ++k) {
                row[n_top*kpool + k] = tail[k] != sentinel ? 0.0f : -INFINITY;
            }
        }
    }
}
