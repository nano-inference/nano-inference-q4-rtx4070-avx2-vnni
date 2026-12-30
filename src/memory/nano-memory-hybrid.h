#pragma once

#include "nano-batch.h"
#include "nano-graph.h"
#include "nano-kv-cache.h"
#include "nano-memory.h"
#include "nano-memory-recurrent.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

//
// nano_memory_hybrid
//

// utilizes instances of nano_memory_recurrent and nano_kv_cache to
//   support models where each layer may be either attention-based or recurrent,
//   plus an optional third cache with one indexer key per token for block-sparse attention (qwen4exp QSA)
//   the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class nano_memory_hybrid : public nano_memory_i {
public:
    nano_memory_hybrid(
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
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx = nullptr,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    // Defined out of line because kpool_layout is incomplete here.
    ~nano_memory_hybrid();

    //
    // nano_memory_i
    //

    nano_memory_context_ptr init_batch(
            nano_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    nano_memory_context_ptr init_full() override;

    nano_memory_context_ptr init_update(nano_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1) override;
    void seq_cp  (nano_seq_id seq_id_src, nano_seq_id seq_id_dst, nano_pos p0, nano_pos p1) override;
    void seq_keep(nano_seq_id seq_id)                                                          override;
    void seq_add (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1, nano_pos shift) override;
    void seq_div (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1, int d) override;

    nano_pos seq_pos_min(nano_seq_id seq_id) const override;
    nano_pos seq_pos_max(nano_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    uint32_t n_layers_in_file() const override;

    void set_kv_rows(bool kv_rows) override;

    // state write/load

    void state_write(nano_io_write_i & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) const override;
    void state_read (nano_io_read_i  & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0)       override;

    //
    // nano_memory_hybrid specific API
    //

    nano_kv_cache * get_mem_attn() const;
    nano_memory_recurrent * get_mem_recr() const;
    nano_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // The graph of the last layout update has stored the keys of its new pools.
    void kpool_layout_done();

    // The pooled keys of a layer, [indexer_head_size, kpool_n_slots(), n_stream]. A complete pool takes a free slot of its stream and keeps it until an edit removes or regroups the pool.
    // They are not part of the saved state: a restored sequence is pooled again from its per-token rows.
    ggml_tensor * get_kpool_keys(int32_t il) const;

    // Slots of a stream, always more than it has pools.
    uint32_t kpool_n_slots() const;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t kpool_n_max() const;

    // Set when kpool_n_max() grew: the context must reserve its worst-case graph again.
    bool kpool_reserve_stale() const { return kpool_stale; }
    void kpool_reserve_done() { kpool_stale = false; }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(nano_seq_id seq_id);

    const nano_hparams & hparams;

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // nano_kv_cache keeps a reference to what it is given
    nano_hparams hparams_idx;

    const std::unique_ptr<nano_kv_cache> mem_attn;
    const std::unique_ptr<nano_memory_recurrent> mem_recr;
    const std::unique_ptr<nano_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    std::map<uint32_t, ggml_tensor *> kpool_keys; // by layer
    nano_memory_bufs                  kpool_keys_bufs;

    void kpool_keys_init();

    // A sequence edit can regroup the pools from some position on, the next layout update builds them again from there.
    // POS_CLEAN means none.
    static constexpr nano_pos POS_CLEAN = std::numeric_limits<nano_pos>::max();

    std::array<nano_pos, NANO_MAX_SEQ> mem_idx_stale;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(nano_seq_id seq_id, nano_pos p0);

    // the position an edit at p0 stales the sequence from
    nano_pos mem_idx_stale_pos(nano_seq_id seq_id, nano_pos p0) const;

    // true when the sequences pass the pool bound of unshared cells with these ubatches, kpool_n_max() grows then
    bool kpool_shared_update(const std::vector<nano_ubatch> & ubatches);

    uint32_t kpool_shared_n = 0; // non-zero when shared cells exceed unshared kpool_n_max()
    bool     kpool_stale    = false;
};

class nano_memory_hybrid_context : public nano_memory_context_i {
public:
    class kpool_access {
    public:
        // the per-token rows of the cells (glm5-next: key | gate, qwen4exp: key)
        ggml_tensor * gather_rows(ggml_tensor * cells) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * slots) const;
        // the keys of n_pool pools, [n_embd, 1, n_pool]: the ones in slots, or the first ones of the table without slots (see get_kpool_direct)
        ggml_tensor * get_pooled(int64_t n_pool, ggml_tensor * slots) const;

    private:
        friend class nano_memory_hybrid_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, ggml_tensor * keys);

        ggml_context * ctx;
        ggml_tensor  * rows;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = nano_kv_cache::slot_info_vec_t;

    // init failure
    explicit nano_memory_hybrid_context(nano_memory_status status);

    // init full
    explicit nano_memory_hybrid_context(nano_memory_hybrid * mem);

    // init update
    nano_memory_hybrid_context(
        nano_memory_hybrid * mem,
              nano_context * lctx,
                       bool   optimize);

    // init success
    nano_memory_hybrid_context(
              nano_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
                  slot_info_vec_t   sinfos_idx,
        std::vector<nano_ubatch>   ubatches);

    ~nano_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    nano_memory_status  get_status() const override;
    const nano_ubatch & get_ubatch() const override;

    //
    // nano_memory_hybrid_context specific API
    //

    const nano_kv_cache_context * get_attn() const;
    const nano_memory_recurrent_context * get_recr() const;

    // nullptr with no indexer
    const nano_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_kpool      () const;
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    // Override n_new temporarily while probing a small-ubatch compute buffer size (returns the previous value).
    uint32_t set_n_kpool_new_reserve(uint32_t n_new);
    // Pool b has slot b and the cells b*kpool ... b*kpool + kpool - 1. True for the only sequence of a cache, as long as no edit leaves a gap.
    bool         get_kpool_direct() const;
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il) const;
    // pool_slots (I32 [n_pool]), pool_idxs (I32 [kpool, n_pool]): slot and cells of each pool, both can be null if get_kpool_direct()
    // pool_mask: F16 [n_pool, n_tokens] with 0 for a visible pool and -inf for the others, or I32 [2, n_tokens] with the range of the visible ones
    // tail_idxs (I32 [kpool - 1, n_tokens]): cells of each token's incomplete pool
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_idxs (I32 [kpool*n_new]), new_pool_slots (I64 [n_new]): cells and slot of each new pool
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_slots, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_slots,
                         const nano_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<nano_ubatch> ubatches;

    nano_memory_hybrid * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    const nano_memory_context_ptr ctx_attn;
    const nano_memory_context_ptr ctx_recr;
    // null unless the model has an indexer
    const nano_memory_context_ptr ctx_idx;

    const nano_memory_status status;

    // update context only: the pool bound grew, see nano_memory_hybrid::kpool_reserve_stale
    const bool reserve_stale = false;

    // What the graph of a ubatch needs to know of the pools. The layout itself belongs to the memory.
    struct kpool_state {
        uint32_t n_pool = 0; // of the ubatch's sequences, the only ones the indexer scores
        uint32_t n_new  = 1; // see get_n_kpool_new
        bool     direct = false;
    };
    kpool_state kpool_build_state(const nano_ubatch & ubatch) const;
    const kpool_state & kpool_cur() const;

    kpool_state kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;
};
