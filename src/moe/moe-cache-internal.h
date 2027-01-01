#pragma once

#include "moe-cache-lru.h"

struct nano_moe_cache::impl {
    // the group that a device caches in its compute buffer
    struct borrowed {
        int32_t ig = -1; // -1 if none

        // where the banks were when last filled, no buffer if they must be filled again
        ggml_backend_buffer_t      buf      = nullptr;
        const void *               data     = nullptr;
        size_t                     buf_size = 0;
        std::vector<const void *>  bank_data;

        // size of the experts that the banks hold, without allocations: of those that a load would hold (see borrow)
        size_t n_bytes = 0;
    };

    struct d2d_copy_desc {
        const void * src;
        void *       dst;
        size_t       size;
    };
    using d2d_begin_t        = bool (*)(ggml_backend_t, const d2d_copy_desc *, size_t);
    using d2d_begin_marked_t = bool (*)(ggml_backend_t, const d2d_copy_desc *, size_t);
    using d2d_join_t         = void (*)(ggml_backend_t);
    using d2d_store_t        = bool (*)(ggml_backend_t, const d2d_copy_desc *, size_t, bool);
    using d2d_store_join_t   = void (*)(ggml_backend_t);
    using prefetch_mark_t    = bool (*)(ggml_backend_t);
    using h2d_begin_t        = bool (*)(ggml_backend_t);
    using h2d_copy_t         = void (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t);
    using h2d_end_t          = void (*)(ggml_backend_t);
    using h2d_join_t         = void (*)(ggml_backend_t);

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget
        d2d_begin_t        d2d_begin        = nullptr;
        d2d_begin_marked_t d2d_begin_marked = nullptr;
        d2d_join_t         d2d_join         = nullptr;
        d2d_store_t        d2d_store        = nullptr;
        d2d_store_join_t   d2d_store_join   = nullptr;
        prefetch_mark_t    prefetch_mark    = nullptr;
        h2d_begin_t        h2d_begin        = nullptr;
        h2d_copy_t         h2d_copy         = nullptr;
        h2d_end_t          h2d_end          = nullptr;
        h2d_join_t         h2d_join         = nullptr;

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        borrowed borrow;
        int64_t  n_fill = 0; // times the borrowed banks were filled
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, NANO_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<nano_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        bool host = true; // all of its experts are in host memory, else they are read with ggml_backend_tensor_get

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            ggml_tensor * carry    = nullptr; // I32 [n_layer] layer::cpu_acc, if the device leaves misses to the host part
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t phys_il = -1;               // canonical physical layer index (deduplicates looped virtual layers)
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if n_zero > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if n_zero > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, NANO_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t id;           // device
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        nano_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // the layers that share their experts (e.g. the loop passes of inkling2_loop) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // the lookups within the graph with a CPU part leave all their misses to the host, also the ones that they copy to the cache,
    // so that no node waits for a copy: the copies end next to the nodes after them, before the next ubatch
    // the device copies the misses that it leaves to the host, the selected experts and
    // the input of the layer to host memory and calls serve() (see ggml_internal_host_call), which computes these misses from the host experts
    // while the device computes the other experts. The device adds the result after both (see ggml_internal_host_add)
    struct host_part {
        // the CPU part of a layer for a number of tokens: the expert chain of the split path, from and to the host memory
        struct part {
            impl * cache = nullptr;
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf; // memory of its nodes, if they do not fit in the scratch memory
            ggml_cgraph * graph = nullptr;
            int64_t n_ids    = 0;
            int64_t n_result = 0;

            // Optional direct SwiGLU fast path (bypasses ggml_graph_plan/OpenMP overhead in serve())
            const ggml_tensor * fast_w_gate   = nullptr;
            const ggml_tensor * fast_w_up     = nullptr;
            const ggml_tensor * fast_w_down   = nullptr;
            const float       * fast_input    = nullptr;
            const float       * fast_weights  = nullptr;
            float             * fast_out      = nullptr;
            int32_t             fast_n_used   = 0;
            int32_t             fast_n_tokens = 0;
            bool                reduced       = false;
        };

        bool    ok         = false;
        bool    reduced_ok = false;
        int32_t id         = -1; // device

        ggml_backend_buffer_ptr buf;     // host memory of the device: the count, the arguments of the call, the result
        ggml_backend_buffer_ptr buf_cpu; // the same memory, for the tensors of the parts
        uint8_t * base       = nullptr;  // nullptr if the graphs are only measured
        size_t    size       = 0;
        size_t    off_result = 0;

        // serve() runs on the thread that computes the graph or waits for it, with a CPU backend of its own
        // (if that thread does not come in time, on a thread of the device backend)
        ggml_backend_ptr  backend;
        ggml_threadpool_t threadpool   = nullptr;
        int32_t           n_threads    = 0; // of the CPU backend
        int32_t           n_threads_tp = 0; // of the threadpool
        std::atomic<int32_t> n_threads_next{1}; // of the context, for the next graph
        decltype(ggml_threadpool_new)             * threadpool_new  = nullptr;
        decltype(ggml_threadpool_free)            * threadpool_free = nullptr;
        decltype(ggml_backend_cpu_set_threadpool) * set_threadpool  = nullptr;
        ggml_backend_set_n_threads_t                set_n_threads   = nullptr;

        using moe_fast_init_t         = void * (*)(int);
        using moe_fast_free_t         = void   (*)(void *);
        using moe_fast_run_t          = bool   (*)(void *, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                                   const float *, const int32_t *, int, int, float *);
        using moe_fast_run_weighted_t = bool   (*)(void *, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                                   const float *, const int32_t *, const float *, int, int, float *);
        moe_fast_init_t         moe_fast_init         = nullptr;
        moe_fast_free_t         moe_fast_free         = nullptr;
        moe_fast_run_t          moe_fast_run          = nullptr;
        moe_fast_run_weighted_t moe_fast_run_weighted = nullptr;
        void                  * moe_fast              = nullptr;

        std::vector<std::unique_ptr<part>>   parts;   // [n_layer*max_in_graph]
        std::vector<ggml_backend_buffer_ptr> scratch; // [max_in_graph] memory of the nodes of the parts, one part is computed at a time

        std::atomic<size_t> n_cpu{0}; // misses computed since the last download
        std::atomic<bool>   failed{false};
    } hp;

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;
    std::vector<uint8_t> staging; // see read_upload

    // NANO_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // the banks of the borrowed groups in a graph, see build_borrow
    struct borrow_input : public llm_graph_input_i {
        struct device_banks {
            std::vector<ggml_tensor *> banks; // empty if the graph does not keep them
            std::vector<nano_moe_cache_scales> scale_banks;
        };

        borrow_input(impl * cache, bool small, bool decoder) : cache(cache), small(small), decoder(decoder), devs(cache->devices.size()) {}

        // before the inputs of the lookups (see input), so that they upload the state of the banks filled again
        void set_input(const nano_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            cache->borrow_prepare(*this);
        }

        // a graph built with or without banks can only be reused when the next ubatch makes the same choice
        bool can_reuse(const llm_graph_params & params) override {
            return small == cache->borrow_keeps_banks(params.cparams, params.ubatch, params.mctx, decoder);
        }

        impl * cache;
        bool small;
        bool decoder;
        std::vector<device_banks> devs;
    };

    bool warmup_done = false; // set once, so re-reserves do not refill the cache

    uint32_t borrow_n_tokens = 0; // the graphs of ubatches up to this size keep the banks
    // the banks of the graph being built: build_borrow sets it at the start of each graph, read it only until that graph is reset
    const borrow_input * borrow_build = nullptr;
    bool borrow_warned = false; // the banks moved between small ubatches

    int32_t n_layer_main = 0; // without the nextn layers


    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const nano_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            // the side of a group with a host part depends on the threads of the context (see lookup_in_graph)
            if (cache->groups[ig].dev.carry != nullptr) {
                cache->hp.n_threads_next.store(host_threads(params.cparams, params.ubatch.n_tokens));
                return host_threads_spare(params.cparams, params.ubatch.n_tokens) == spare;
            }
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
        bool spare = false; // host_threads_spare when the graph was built
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    // a borrowed group only in the graphs that keep its banks
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots && (!is_borrowed(ig) || build_has_banks(grp.id)) &&
            (grp.dev.carry == nullptr || host_threads_spare(g.cparams, n_tokens));
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // the scheduler only reads host experts, the others always use the cache, even with 0 tokens (no outputs in the last layer)
        const bool host = groups[l.ig].host;
        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        if (offloads(n_tokens)) {
            return nullptr;
        }
        return layers[il].cpu_map;
    }

    // device dev offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    static bool offloads(ggml_backend_dev_t dev, int64_t n_expert_used, int64_t n_tokens) {
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        return ggml_backend_dev_offload_op(dev, &probe);
    }

    // a device offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    bool offloads(int64_t n_tokens) const {
        return std::any_of(devices.begin(), devices.end(), [&](const device & d) {
            return offloads(ggml_backend_get_device(d.backend), n_expert_used, n_tokens);
        });
    }

    // group ig is cached in the compute buffer of its device
    bool is_borrowed(int32_t ig) const {
        return ig >= 0 && devices[groups[ig].id].borrow.ig == ig;
    }

    // the graph being built keeps the banks of the group borrowed by device id
    bool build_has_banks(int32_t id) const {
        return borrow_build != nullptr && !borrow_build->devs[id].banks.empty();
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? get_experts(*pb) : nullptr;
    }

    ggml_tensor * get_experts(const binding & b) const {
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig)) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].banks[b.ip] : nullptr;
        }
        return b.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, nano_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        if (pb == nullptr) {
            return nullptr;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig) && groups[ig].scale_rows[b.ip][kind] > 0) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].scale_banks[b.ip][kind] : nullptr;
        }
        return b.scales[kind];
    }

    // a large ubatch puts its most used experts in the cache: it uploads them anyway, so they are copied within the device
    // each expert tensor of the layer has its own copy, the slots are valid after the last one
    struct {
        int32_t il = -1;
        std::vector<moe_cache_lru::fill> fills;
        std::vector<bool> filling; // [n_expert]
        std::vector<bool> stored;  // [n_expert_tensors]
    } learned;

    struct slot_copy {
        int64_t i_src;
        int64_t i_dst;
        int64_t n;
    };
    std::vector<slot_copy> queued_copies;
    std::vector<d2d_copy_desc> d2d_descs;

    impl(const nano_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends,
         const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~impl();

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace & copy / learning (moe-cache-copy.cpp)
    void write_trace_header(double split_sum);
    void write_trace(int32_t il, int32_t n_used);
    void learn(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & ids, int32_t n_used);
    void store_learned(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool join_main = true);
    void drop_learned();
    size_t copy_slots(ggml_backend_t backend, ggml_tensor * src, int64_t i_src, ggml_tensor * dst, int64_t i_dst, int64_t n);
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);
    void * contiguous_bank_ptr(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, int64_t n_expert) const;
    bool is_zero_copy_bank(ggml_backend_t backend, const ggml_tensor * w, int64_t n_expert, ggml_tensor * dst = nullptr) const;
    void flush_copies(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst);
    bool flush_copies_begin(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool use_prefetch_mark = false);
    void flush_copies_end(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool async_started);
    bool has_dio_reader(const ggml_tensor * w) const;
    bool prefetch_mark(ggml_backend_t backend);
    bool h2d_begin(ggml_backend_t backend);
    void h2d_copy(ggml_backend_t backend, ggml_tensor * dst, const void * src_host, size_t offset, size_t size);
    void h2d_end(ggml_backend_t backend);
    void h2d_join(ggml_backend_t backend);
    void d2d_store_join(ggml_backend_t backend);
    void join_all_async();
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);
    void read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size);

    // host-part CPU split & device cache state (moe-cache-host.cpp)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool share = false) const;
    ggml_tensor * build_host_call(ggml_context * ctx, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, ggml_tensor * weights, const host_part::part * p) const;
    ggml_tensor * build_host_add(ggml_context * ctx, ggml_tensor * dst, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, ggml_tensor * weights) const;
    bool init_host_part(bool no_alloc);
    static int32_t host_threads(const nano_cparams & cparams, int64_t n_tokens);
    static bool host_threads_spare(const nano_cparams & cparams, int64_t n_tokens);
    const host_part::part * get_host_part(ggml_context * ctx0, int32_t il, ggml_tensor * input, ggml_tensor * selected,
            ggml_tensor * weights, nano_moe_cache_build_experts_t build, void * user_data);
    static void serve_fn(void * user);
    void serve(const host_part::part & p);
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const;
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const;
    static ggml_context_ptr init_ctx(size_t n_tensors);
    void init_dev(int32_t ig, bool no_alloc);
    bool supports_in_graph(const group & g) const;
    void upload(group & g);
    void download(group & g);

    // compute-buffer borrowing, warmup & stats (moe-cache-borrow.cpp)
    std::vector<ggml_backend_t> borrow_backends() const;
    static void set_unit_input_scales(const group & g);
    void reset_layers(group & g, const std::vector<int32_t> & ils);
    void reset_group(group & g);
    void borrow_create(int32_t id, size_t size, bool plan_only);
    void borrow(ggml_backend_t backend, size_t size, bool plan_only);
    size_t borrow_size(ggml_backend_dev_t dev) const;
    bool borrow_active() const;
    bool borrow_keeps_banks(const nano_cparams & cparams, const nano_ubatch & ubatch, const nano_memory_context_i * mctx, bool decoder) const;
    void build_borrow(const llm_graph_context & g, bool decoder);
    void borrow_prepare(const borrow_input & inp);
    size_t warmup_group(int32_t ig);
    void warmup();
    void log_stats() const;
};
