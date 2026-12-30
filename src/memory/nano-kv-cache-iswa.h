#pragma once

#include "nano-kv-cache.h"

#include <vector>

//
// nano_kv_cache_iswa
//

// utilizes two instances of nano_kv_cache
//   the first instance is for the non-SWA layers of the model and the second instance is for the SWA layers

class nano_kv_cache_iswa : public nano_memory_i {
public:
    nano_kv_cache_iswa(
            const nano_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
               nano_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    nano_kv_cache_iswa(
            const nano_model & model,
                         bool   no_alloc,
          const nano_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
               nano_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    ~nano_kv_cache_iswa() = default;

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

    // state write/load

    void state_write(nano_io_write_i & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) const override;
    void state_read (nano_io_read_i  & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) override;

    //
    // nano_kv_cache_iswa specific API
    //

    nano_kv_cache * get_base() const;
    nano_kv_cache * get_swa () const;

private:
    const bool unified;

    std::unique_ptr<nano_kv_cache> kv_base;
    std::unique_ptr<nano_kv_cache> kv_swa;
};

class nano_kv_cache_iswa_context : public nano_memory_context_i {
public:
    using slot_info_vec_t = nano_kv_cache::slot_info_vec_t;

    // used for errors
    nano_kv_cache_iswa_context(nano_memory_status status);

    // used to create a full-cache context
    nano_kv_cache_iswa_context(
            nano_kv_cache_iswa * kv);

    // used to create an update context
    nano_kv_cache_iswa_context(
            nano_kv_cache_iswa * kv,
            nano_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    nano_kv_cache_iswa_context(
            nano_kv_cache_iswa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_swa,
            std::vector<nano_ubatch> ubatches);

    virtual ~nano_kv_cache_iswa_context();

    //
    // nano_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    nano_memory_status  get_status() const override;
    const nano_ubatch & get_ubatch() const override;

    //
    // nano_kv_cache_iswa_context specific API
    //

    const nano_kv_cache_context * get_base() const;
    const nano_kv_cache_context * get_swa()  const;

private:
    //nano_kv_cache_iswa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<nano_ubatch> ubatches;

    const nano_memory_context_ptr ctx_base;
    const nano_memory_context_ptr ctx_swa;

    const nano_memory_status status;
};
