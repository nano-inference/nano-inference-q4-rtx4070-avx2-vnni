#pragma once

#include "nano-batch.h"
#include "nano-graph.h"
#include "nano-kv-cells.h"
#include "nano-memory.h"

#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

struct nano_cparams;
struct nano_hparams;
struct nano_model;
struct nano_context;

//
// nano_kv_cache
//

class nano_kv_cache : public nano_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<nano_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `nano_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct nano_memory_params`
    nano_kv_cache(
            const nano_model & model,
                         bool   no_alloc,
          const nano_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               nano_swa_type   swa_type,
               nano_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
        // keep the K/V of the filtered layers (all if filter_mmap is null) in a file in this dir, mapped to host memory
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~nano_kv_cache() = default;

    // the K/V of layer il are in the file-backed host buffer
    bool layer_in_file(int32_t il) const { return kv_file_layers.count(il) > 0; }

    // t (or the tensor it views) is in a --kv-offload-dir file, also in a no-alloc load
    static bool tensor_in_file(const ggml_tensor * t);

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

    // state write/load

    void state_write(nano_io_write_i & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) const override;
    void state_read (nano_io_read_i  & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) override;

    //
    // nano_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    bool is_v_trans() const { return v_trans; }

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const nano_kv_cells & get_cells(nano_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(nano_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            nano_io_read_i & io,
               nano_seq_id   seq_id,
      nano_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(nano_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // all graphs see the whole cache, so they keep their shape while it fills
    void set_n_kv_full(bool full);

    // for two caches that must always show the same number of cells
    void set_n_pad_from(const nano_kv_cache & other);

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const nano_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const nano_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<nano_ubatch> & ubatches);

    bool update(nano_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const nano_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const nano_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const nano_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const nano_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const nano_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const nano_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const nano_ubatch * ubatch, bool causal_attn) const;
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const nano_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const nano_ubatch & ubatch, uint32_t n, std::vector<nano_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(nano_seq_id seq_id, nano_pos p0, nano_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    const nano_model & model;
    const nano_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // a graph sees the used cells in steps of this many cells, or the whole cache
    uint32_t n_pad     = 256;
    bool     n_kv_full = false;

    // env: NANO_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    nano_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: NANO_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const nano_swa_type swa_type = NANO_SWA_TYPE_NONE;

    // K/V of the sparse attention layers in a file mapped to host memory (--kv-offload-dir)
    struct kv_file_map {
        void * addr = nullptr;
        size_t size = 0;
        int    fd   = -1;
        ~kv_file_map();
    };
    std::unique_ptr<kv_file_map> kv_file;
    std::set<int32_t>            kv_file_layers;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    nano_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    nano_kv_cache * other;

    std::shared_ptr<nano_kv_cells_vec> v_cells_impl;

    nano_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const nano_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  nano_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(nano_io_write_i & io, const cell_ranges_t & cr, nano_seq_id seq_id = -1) const;
    void state_write_data(nano_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(nano_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, nano_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(nano_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(nano_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class nano_kv_cache_context : public nano_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = nano_kv_cache::slot_info_vec_t;
    using stream_copy_info = nano_kv_cache::stream_copy_info;

    // used for errors
    nano_kv_cache_context(nano_memory_status status);

    // used to create a full-cache context
    nano_kv_cache_context(
            nano_kv_cache * kv);

    // used to create an update context
    nano_kv_cache_context(
            nano_kv_cache * kv,
            nano_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    nano_kv_cache_context(
            nano_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<nano_ubatch> ubatches);

    virtual ~nano_kv_cache_context();

    //
    // nano_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    nano_memory_status  get_status() const override;
    const nano_ubatch & get_ubatch() const override;

    //
    // nano_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const nano_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const nano_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const nano_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const nano_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const nano_ubatch * ubatch, bool causal_attn) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const nano_ubatch * ubatch, uint32_t kpool) const;
    void get_prev_tokens(const nano_ubatch & ubatch, uint32_t n, std::vector<nano_token> & res) const;

    bool is_v_trans() const { return kv->is_v_trans(); }

private:
    nano_memory_status status;

    nano_kv_cache * kv;
    nano_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<nano_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see nano_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
