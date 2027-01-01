#pragma once

#include "nano.h"
#include "nano-cparams.h"
#include "nano-graph.h"
#include "nano-impl.h"
#include "nano-memory.h"
#include "nano-moe-cache.h"

#include "ggml-cpp.h"

#include <array>
#include <map>
#include <vector>

struct nano_model;
class nano_batch_allocr;
class nano_moe_cache;

class nano_io_read_i;
class nano_io_write_i;

// "memory" as in abstract memory for the context
struct nano_memory_i;
struct nano_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct nano_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using nano_memory_buffers = std::map<ggml_backend_buffer_type_t, nano_memory_buffer>;

struct nano_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    nano_context(
            const nano_model & model,
                  nano_context_params params);

    ~nano_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const nano_model   & get_model()   const;
    const nano_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    nano_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    float * get_logits();
    float * get_logits_ith(int32_t i);

    // also the logits that only a backend sampler has read, see nano_set_logits_on_demand()
    const float * get_all_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(nano_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    bool          get_embeddings_layer_inp_dev_rows(int32_t row0, int32_t n_rows, float * dst);
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    nano_token * get_sampled_tokens() const;
    nano_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const nano_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);
    bool set_logits_on_demand(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    void set_causal_attn(bool value);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const nano_ubatch & ubatch,
                    llm_graph_type   gtype,
            nano_memory_context_i * mctx,
                       ggml_status & ret);

    int decode(const nano_batch_ext & batch_inp);

    //
    // state save/load
    //

    size_t state_seq_get_size(nano_seq_id seq_id, nano_state_seq_flags flags);

    size_t state_seq_get_data(nano_seq_id seq_id,       uint8_t * dst, size_t size, nano_state_seq_flags flags);
    size_t state_seq_set_data(nano_seq_id seq_id, const uint8_t * src, size_t size, nano_state_seq_flags flags);

    //
    // perf
    //

    nano_perf_context_data perf_get_data() const;
    void perf_reset();

    nano_memory_breakdown memory_breakdown() const;

    nano_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see nano_ubatch_get_spans()
    void output_embd_spans(const nano_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const nano_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(nano_seq_id seq_id, nano_sampler * sampler);
    void set_backend_sampling_skip_logits(bool skip);

private:
    llm_graph_result * get_gf_res_prev();
    ggml_backend_sched_t get_active_sched() const { return sched_active ? sched_active : sched.get(); }

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const nano_ubatch & ubatch,
            const nano_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb(ggml_backend_sched_t sched) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const nano_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    nano_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);
    static bool sched_prefetch_experts(enum ggml_backend_sched_prefetch_phase phase, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const nano_memory_context_i * mctx, uint32_t n_seqs);

    // build the graph of a dummy ubatch of the specified size, without passing it to the scheduler
    ggml_cgraph * graph_build_reserve(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const nano_memory_context_i * mctx);

    // use the requested activation type (BF16) if the model, its devices and every op of the reserve graphs support it, else F32
    void resolve_act_type(const nano_memory_context_i * mctx, uint32_t n_seqs);

    size_t state_seq_write_data(nano_io_write_i & io, nano_seq_id seq_id, nano_state_seq_flags flags);
    size_t state_seq_read_data (nano_io_read_i  & io, nano_seq_id seq_id, nano_state_seq_flags flags);

    //
    // members
    //

    const nano_model & model;

    nano_cparams cparams;
    bool kv_rows_active = false;

    nano_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    nano_memory_ptr memory;
    nano_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    nano_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // the input of the output layer (2-dimensional array: [n_outputs][n_embd]), see nano_set_logits_on_demand()
    buffer_view<float> logits_inp = {nullptr, 0};

    // whether an output has all its logits in the buffer above
    std::vector<uint8_t> logits_done;

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == NANO_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<nano_seq_id, nano_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<nano_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<nano_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // skip D2H copy of t_sampled_logits when t_sampled_probs is already copied and caller needs no logits
        bool skip_sampled_logits = false;

        // optimization
        std::vector<nano_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != NANO_POOLING_TYPE_NONE
    std::map<nano_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see nano_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<nano_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as nano_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    nano_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<nano_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // the last result of resolve_act_type(), it is logged again only when it changes
    std::string act_type_msg;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        struct h2d_range {
            size_t offset;
            size_t size;
        };

        const ggml_tensor *    ids = nullptr;
        std::vector<int32_t>   ids_data;
        std::vector<bool>      used;
        std::vector<int32_t>   selected; // ids without gaps
        std::vector<h2d_range> h2d_ranges;
        bool                   prefetched_all_experts = false;
        bool                   prefetched_d2d         = false;
        bool                   prefetched_h2d         = false;
        void *                 prefetched_bank_ptr    = nullptr;
        ggml_backend_t         prefetched_backend     = nullptr;
        std::vector<std::pair<ggml_tensor *, void *>> aliased_ptrs;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
            h2d_ranges.clear();
            prefetched_all_experts = false;
            prefetched_d2d         = false;
            prefetched_h2d         = false;
            prefetched_bank_ptr    = nullptr;
            prefetched_backend     = nullptr;
            for (auto it = aliased_ptrs.rbegin(); it != aliased_ptrs.rend(); ++it) {
                it->first->data = it->second;
            }
            aliased_ptrs.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_t cached_tp_backend_cpu = nullptr;
    decltype(ggml_backend_cpu_set_threadpool) * set_threadpool_fn = nullptr;
    decltype(ggml_threadpool_pause) *           pause_fn          = nullptr;
    std::vector<ggml_backend_ptr> backends;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // The graphs of small batches. Each one has its own scheduler, so it can run again without a new build after other graphs were built.
    struct decode_graph {
        llm_graph_result_ptr   res;
        ggml_backend_sched_ptr sched;
        bool                   active             = false;
        int64_t                last_used          = 0;
        bool                   all_inputs_host    = false;
        ggml_backend_t         single_gpu_backend = nullptr;
    };
    static constexpr uint32_t MAX_DECODE_GRAPH_TOKENS = 8;
    static constexpr size_t   MAX_DECODE_GRAPHS       = 12;
    std::vector<decode_graph> decode_graphs;
    int64_t                   n_decode_graph_uses = 0;

    // the graph that fits, or else a place for a new one
    decode_graph & get_decode_graph(const llm_graph_params & gparams);

    void reset_decode_graphs();

    ggml_backend_sched * sched_active     = nullptr;
    ggml_backend_t       sched_active_gpu = nullptr;
    bool                 sched_dirty      = true;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // the output layer alone, for the logits of one output, see nano_set_logits_on_demand()
    struct output_layer_info {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_backend_t          backend = nullptr;
        ggml_cgraph *           gf      = nullptr;
        ggml_tensor *           inp     = nullptr; // [n_embd]
        ggml_tensor *           logits  = nullptr; // [n_vocab]
    };
    output_layer_info output_layer;

    bool output_layer_init();

    // keep copies of the per-sequence memory on the device
    std::map<nano_seq_id, nano_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
