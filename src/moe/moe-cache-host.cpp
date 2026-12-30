#include "moe-cache-internal.h"

// the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
// the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
// the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
// share: once the cache is full, the device leaves the CPU share of the misses to the host as moe_cache_lru::plan does: they get zero slots,
//        are in neither of the two planes of slots, and one more plane has these experts, -1 for the others
//        the copied misses are left to the host too: that plane has them, and they are -1 in the plane of the copied experts
ggml_tensor * nano_moe_cache::impl::build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool share) const {
    ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay, g.dev.carry };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), share ? 5 : 4, 1, 1, args, share ? 8 : 7, nullptr, 1,
        const_cast<char *>("ggml_internal_cache_assign"));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
    res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
    res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
    if (share) {
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) cpu_share_q;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
    }
    return res;
}

// the device copies the misses left to the host, the selected experts, the input (and optional router weights) to host memory, then calls serve() for p
// the result is the number of experts of host_ids, a node that takes it follows the return of serve()
ggml_tensor * nano_moe_cache::impl::build_host_call(ggml_context * ctx, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, ggml_tensor * weights, const host_part::part * p) const {
    static_assert(GGML_INTERNAL_OP_PARAMS + 8 <= GGML_MAX_OP_PARAMS / sizeof(int32_t), "op_params too small");
    ggml_tensor * args[] = { host_ids, selected, input, weights };
    const int n_args = weights != nullptr ? 4 : 3;
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, n_args, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
    const int64_t addr[3] = { (intptr_t) hp.base, hp.base != nullptr ? (intptr_t) &serve_fn : 0, (intptr_t) p };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
    if (p != nullptr && p->fast_w_down != nullptr && input != nullptr && host_ids != nullptr &&
            p->fast_n_tokens > 1 && p->fast_n_tokens <= 8 && p->fast_n_used > 0 &&
            p->fast_n_tokens * p->fast_n_used == (int32_t) ggml_nelements(host_ids) &&
            p->fast_n_tokens * p->fast_n_used <= 64 &&
            ggml_nbytes(input) % (size_t) p->fast_n_tokens == 0) {
        res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = p->fast_n_tokens;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = p->fast_n_used;
    } else {
        res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = 0;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = 0;
    }
    return res;
}

// experts (or reduced moe_out) plus the rows that serve() left in the host memory, in place
// the other arguments of the call are passed along, so that they are not overwritten before serve() has them
ggml_tensor * nano_moe_cache::impl::build_host_add(ggml_context * ctx, ggml_tensor * dst, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, ggml_tensor * weights) const {
    ggml_tensor * args[] = { ticket, host_ids, selected, input, weights };
    const int n_args = weights != nullptr ? 5 : 4;
    ggml_tensor * res = ggml_custom_inplace(ctx, dst, args, n_args, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
    const int64_t addr = hp.base != nullptr ? (intptr_t) (hp.base + hp.off_result) : 0;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
    return res;
}

// the host memory and the CPU backend of the host part, if the cached layers are on one device that calls serve(): one call at a time
bool nano_moe_cache::impl::init_host_part(bool no_alloc) {
    int32_t id = -1;
    for (const group & g : groups) {
        if (g.n_slots == 0) {
            continue;
        }
        if (id >= 0 && g.id != id) {
            return false;
        }
        id = g.id;
    }
    if (id < 0) {
        return false;
    }
    ggml_backend_t backend = devices[id].backend;
    ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
    if (buft_host == nullptr || cpu_reg == nullptr) {
        return false;
    }
    hp.threadpool_new  = (decltype(ggml_threadpool_new) *)             ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
    hp.threadpool_free = (decltype(ggml_threadpool_free) *)            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
    hp.set_threadpool  = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");
    hp.set_n_threads   = (ggml_backend_set_n_threads_t)                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
    hp.moe_fast_init         = (host_part::moe_fast_init_t)         ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_moe_fast_init");
    hp.moe_fast_free         = (host_part::moe_fast_free_t)         ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_moe_fast_free");
    hp.moe_fast_run          = (host_part::moe_fast_run_t)          ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_moe_fast_run");
    hp.moe_fast_run_weighted = (host_part::moe_fast_run_weighted_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_moe_fast_run_weighted");
    if (hp.threadpool_new == nullptr || hp.threadpool_free == nullptr || hp.set_threadpool == nullptr || hp.set_n_threads == nullptr) {
        return false;
    }

    int64_t n_in  = 0;
    int64_t n_out = 0;
    for (const layer & l : layers) {
        if (l.ig >= 0) {
            n_in  = std::max(n_in,  l.experts.front()->ne[0]);
            n_out = std::max(n_out, l.experts.back()->ne[1]);
        }
    }

    // the count, then from byte 64 on the misses left to the host, the selected experts, the input, optional router weights, then the result
    const size_t size_ids     = GGML_PAD(n_expert_used*max_in_graph*sizeof(int32_t), 64);
    const size_t size_weights = GGML_PAD(n_expert_used*max_in_graph*sizeof(float),   64);
    hp.off_result = 64 + 2*size_ids + GGML_PAD(n_in*max_in_graph*sizeof(float), 64) + size_weights;
    hp.size       = hp.off_result + GGML_PAD(n_out*n_expert_used*max_in_graph*sizeof(float), 64);

    if (!no_alloc) {
        hp.buf.reset(ggml_backend_buft_alloc_buffer(buft_host, hp.size));
        hp.backend.reset(ggml_backend_dev_init(cpu_dev, nullptr));
        if (!hp.buf || !hp.backend) {
            hp.buf.reset();
            hp.backend.reset();
            return false;
        }
        hp.base = (uint8_t *) ggml_backend_buffer_get_base(hp.buf.get());
        memset(hp.base, 0, hp.size);
        hp.buf_cpu.reset(ggml_backend_cpu_buffer_from_ptr(hp.base, hp.size));
    }

    // the device must run the two ops with this host memory
    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * ids     = ctx ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1) : nullptr;
    ggml_tensor * input   = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, 1) : nullptr;
    ggml_tensor * weights = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, n_expert_used, 1) : nullptr;
    ggml_tensor * experts = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_out, n_expert_used, 1) : nullptr;
    ggml_tensor * moe_out = ctx ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_out, 1) : nullptr;
    ggml_tensor * call    = ctx ? build_host_call(ctx.get(), ids, ids, input, nullptr, nullptr) : nullptr;
    if (!ctx || !ggml_backend_supports_op(backend, call) || !ggml_backend_supports_op(backend, build_host_add(ctx.get(), experts, call, ids, ids, input, nullptr))) {
        hp.buf_cpu.reset();
        hp.buf.reset();
        hp.backend.reset();
        hp.base = nullptr;
        return false;
    }
    ggml_tensor * call_red = build_host_call(ctx.get(), ids, ids, input, weights, nullptr);
    ggml_tensor * add_red  = build_host_add(ctx.get(), moe_out, call_red, ids, ids, input, weights);
    hp.reduced_ok = ggml_backend_supports_op(backend, call_red) && ggml_backend_supports_op(backend, add_red);

    hp.parts.resize(layers.size()*max_in_graph);
    hp.scratch.resize(max_in_graph);
    hp.id = id;
    hp.ok = true;
    return true;
}

// the threads of the context for a graph of n_tokens tokens, as nano_context::graph_compute picks them
int32_t nano_moe_cache::impl::host_threads(const nano_cparams & cparams, int64_t n_tokens) {
    return std::max(1, n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads);
}

// true if these threads leave CPUs to the device backend, which spins on one of its threads while it waits for serve():
// with all the CPUs in use by the threads of the context, that thread would slow them down a lot
bool nano_moe_cache::impl::host_threads_spare(const nano_cparams & cparams, int64_t n_tokens) {
    // a system call, and can_reuse asks for each layer
    static const int32_t n_cpus = std::thread::hardware_concurrency();

    return host_threads(cparams, n_tokens) + 2 <= n_cpus;
}

// the CPU part of layer il for the tokens of selected: the chain that build gives for the experts of the host, copied once
// its inputs are the arguments of the call in the host memory, and its result is where the device reads it
// nullptr if the chain reads a tensor that is not in host memory
auto nano_moe_cache::impl::get_host_part(ggml_context * ctx0, int32_t il, ggml_tensor * input, ggml_tensor * selected,
        ggml_tensor * weights, nano_moe_cache_build_experts_t build, void * user_data) -> const host_part::part * {
    const int64_t n_tokens = selected->ne[1];
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_in_graph);
    auto & res = hp.parts[il*max_in_graph + n_tokens - 1];
    if (res) {
        GGML_ASSERT(res->reduced == (weights != nullptr));
        return res->graph != nullptr ? res.get() : nullptr;
    }
    res = std::make_unique<host_part::part>();
    res->reduced = weights != nullptr;

    // placeholders for the arguments, in the order of build_host_call
    ggml_tensor * t_ids     = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
    ggml_tensor * t_sel     = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
    ggml_tensor * t_input   = ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, input->ne);
    ggml_tensor * t_weights = weights != nullptr ? ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, weights->ne) : nullptr;
    ggml_tensor * t_res     = build(t_input, t_sel, t_ids, false, user_data);

    // the nodes of the chain
    std::unordered_set<const ggml_tensor *> seen;
    std::vector<const ggml_tensor *> stack = { t_res };
    while (!stack.empty()) {
        const ggml_tensor * t = stack.back();
        stack.pop_back();
        if (t == nullptr || !seen.insert(t).second) {
            continue;
        }
        stack.push_back(t->view_src);
        stack.insert(stack.end(), std::begin(t->src), std::end(t->src));
    }
    const size_t n_nodes = seen.size() + 4 + (weights != nullptr ? (size_t) (2*selected->ne[0] + 4) : 0);

    ggml_init_params params = {
        /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr(ggml_init(params));
    ggml_context * ctx = ctx_ptr.get();
    if (ctx == nullptr) {
        return nullptr;
    }

    std::unordered_map<const ggml_tensor *, ggml_tensor *> map;
    size_t offset = 64;
    std::vector<ggml_tensor *> arg_list = { t_ids, t_sel, t_input };
    if (t_weights != nullptr) {
        arg_list.push_back(t_weights);
    }
    for (ggml_tensor * t : arg_list) {
        ggml_tensor * arg = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
        if (offset + ggml_nbytes(arg) > hp.off_result || ggml_backend_tensor_alloc(hp.buf_cpu.get(), arg, hp.base + offset) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }
        offset += GGML_PAD(ggml_nbytes(arg), 64);
        map[t] = arg;
    }

    ggml_tensor * out_exp = nano_moe_cache_copy_graph(ctx, t_res, map);
    if (out_exp == nullptr || out_exp->type != GGML_TYPE_F32 || out_exp->view_src != nullptr || !ggml_is_contiguous(out_exp) ||
            ggml_nrows(out_exp) != ggml_nelements(selected)) {
        return nullptr;
    }

    ggml_tensor * out = out_exp;
    if (t_weights != nullptr) {
        const int64_t n_embd = out_exp->ne[0];
        const int64_t n_used = selected->ne[0];
        if (out_exp->ne[1] != n_used || out_exp->ne[2] != n_tokens || n_used < 2) {
            return nullptr;
        }
        ggml_tensor * weighted = ggml_mul(ctx, out_exp, map[t_weights]);
        std::vector<ggml_tensor *> views(n_used);
        for (int64_t i = 0; i < n_used; ++i) {
            views[i] = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], i * weighted->nb[1]);
        }
        ggml_tensor * sum = views[0];
        for (int64_t i = 1; i < n_used; ++i) {
            sum = ggml_add(ctx, sum, views[i]);
        }
        out = sum;
    }

    if (out == nullptr || out->type != GGML_TYPE_F32 || out->view_src != nullptr || !ggml_is_contiguous(out) ||
            ggml_nrows(out) != (t_weights != nullptr ? n_tokens : ggml_nelements(selected)) ||
            hp.off_result + ggml_nbytes(out) > hp.size || ggml_backend_tensor_alloc(hp.buf_cpu.get(), out, hp.base + hp.off_result) != GGML_STATUS_SUCCESS) {
        return nullptr;
    }

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    ggml_build_forward_expand(graph, out);

    // the other nodes share the scratch memory of the parts for this number of tokens
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t size = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * t = ggml_graph_node(graph, i);
        if (t->data == nullptr && t->view_src == nullptr) {
            size += GGML_PAD(ggml_nbytes(t), alignment);
        }
    }
    ggml_backend_buffer_t buf = hp.scratch[n_tokens - 1].get();
    if (size > 0 && (buf == nullptr || ggml_backend_buffer_get_size(buf) < size)) {
        ggml_backend_buffer_ptr & own = buf == nullptr ? hp.scratch[n_tokens - 1] : res->buf;
        own.reset(ggml_backend_buft_alloc_buffer(buft, size));
        buf = own.get();
        if (buf == nullptr) {
            return nullptr;
        }
    }
    size_t used = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        if (t->data != nullptr) {
            continue;
        }
        if (t->view_src != nullptr) {
            if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
        } else {
            if (ggml_backend_tensor_alloc(buf, t, (uint8_t *) ggml_backend_buffer_get_base(buf) + used) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            used += GGML_PAD(ggml_nbytes(t), alignment);
        }
    }

    res->cache    = this;
    res->ctx      = std::move(ctx_ptr);
    res->n_ids    = ggml_nelements(selected);
    res->n_result = ggml_nelements(out);
    res->graph    = graph;

    // Detect standard SwiGLU MoE chain (gate + up -> SWIGLU_SPLIT -> down) for fused CPU execution.
    const ggml_tensor * arg_ids   = map[t_ids];
    const ggml_tensor * arg_input = map[t_input];
    if (out_exp->op == GGML_OP_MUL_MAT_ID && out_exp->src[2] == arg_ids && out_exp->src[3] == nullptr &&
            out_exp->src[1] != nullptr && out_exp->src[1]->op == GGML_OP_GLU &&
            ggml_get_glu_op(out_exp->src[1]) == GGML_GLU_OP_SWIGLU &&
            out_exp->src[1]->op_params[1] == 0 &&
            out_exp->src[1]->src[0] != nullptr && out_exp->src[1]->src[1] != nullptr) {
        const ggml_tensor * gate = out_exp->src[1]->src[0];
        const ggml_tensor * up   = out_exp->src[1]->src[1];
        if (gate->op == GGML_OP_MUL_MAT_ID && gate->src[1] == arg_input && gate->src[2] == arg_ids && gate->src[3] == nullptr &&
                up->op == GGML_OP_MUL_MAT_ID && up->src[1] == arg_input && up->src[2] == arg_ids && up->src[3] == nullptr &&
                arg_input->type == GGML_TYPE_F32 && arg_input->ne[1] == 1 && ggml_is_contiguous(arg_input) &&
                ggml_is_contiguous(out) && out->type == GGML_TYPE_F32) {
            res->fast_w_gate   = gate->src[0];
            res->fast_w_up     = up->src[0];
            res->fast_w_down   = out_exp->src[0];
            res->fast_input    = (const float *) arg_input->data;
            res->fast_weights  = t_weights != nullptr ? (const float *) map[t_weights]->data : nullptr;
            res->fast_out      = (float *) out->data;
            res->fast_n_used   = (int32_t) selected->ne[0];
            res->fast_n_tokens = (int32_t) n_tokens;
        }
    }
    return res.get();
}

// called by the device backend for a build_host_call
void nano_moe_cache::impl::serve_fn(void * user) {
    const host_part::part * p = (const host_part::part *) user;
    p->cache->serve(*p);
}

void nano_moe_cache::impl::serve(const host_part::part & p) {
    int32_t count;
    memcpy(&count, hp.base, sizeof(count));
    if (count == 0) {
        return;
    }

    // the misses, each counts once
    const int32_t * host_ids = (const int32_t *) (hp.base + 64);
    size_t n_miss = 0;
    for (int64_t i = 0; i < p.n_ids; ++i) {
        n_miss += host_ids[i] >= 0 && std::find(host_ids, host_ids + i, host_ids[i]) == host_ids + i;
    }
    hp.n_cpu.fetch_add(n_miss);

    const int32_t n_threads = hp.n_threads_next.load();
    if (p.fast_w_down != nullptr && hp.moe_fast_init != nullptr) {
        if (hp.moe_fast == nullptr) {
            hp.moe_fast = hp.moe_fast_init(n_threads);
        }
        if (hp.moe_fast != nullptr) {
            if (p.fast_weights != nullptr && hp.moe_fast_run_weighted != nullptr) {
                if (hp.moe_fast_run_weighted(
                        hp.moe_fast, n_threads,
                        p.fast_w_gate, p.fast_w_up, p.fast_w_down,
                        p.fast_input, host_ids, p.fast_weights, p.fast_n_used, p.fast_n_tokens, p.fast_out)) {
                    return;
                }
            } else if (p.fast_weights == nullptr && hp.moe_fast_run != nullptr) {
                if (hp.moe_fast_run(
                        hp.moe_fast, n_threads,
                        p.fast_w_gate, p.fast_w_up, p.fast_w_down,
                        p.fast_input, host_ids, p.fast_n_used, p.fast_n_tokens, p.fast_out)) {
                    return;
                }
            }
        }
    }

    if (n_threads != hp.n_threads) {
        if (n_threads > hp.n_threads_tp) {
            ggml_threadpool_t old = hp.threadpool;
            ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
            hp.threadpool   = hp.threadpool_new(&tpp);
            hp.n_threads_tp = n_threads;
            hp.set_threadpool(hp.backend.get(), hp.threadpool);
            if (old != nullptr) {
                hp.threadpool_free(old);
            }
        }
        hp.set_n_threads(hp.backend.get(), n_threads);
        hp.n_threads = n_threads;
    }

    if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {
        // the device adds the result in any case
        if (!hp.failed.exchange(true)) {
            NANO_LOG_ERROR("%s: failed to compute the CPU share of the MoE cache, the results are invalid\n", __func__);
        }
        float * result = (float *) (hp.base + hp.off_result);
        std::fill(result, result + p.n_result, NAN);
    }
}

// the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
ggml_tensor * nano_moe_cache::impl::build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
    ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
    ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
    res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
    res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
    return res;
}

// the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
// the result is assign, in place: a matmul that takes its slots from the result follows the copy
ggml_tensor * nano_moe_cache::impl::build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
    ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
    const int64_t addr = (intptr_t) w->data;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
    return res;
}

ggml_context_ptr nano_moe_cache::impl::init_ctx(size_t n_tensors) {
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr res(ggml_init(params));
    if (!res) {
        throw std::runtime_error("failed to create the MoE cache context");
    }
    return res;
}

// the state of group ig on the device, if the device can look up and fill the group within the graph
void nano_moe_cache::impl::init_dev(int32_t ig, bool no_alloc) {
    group & g = groups[ig];
    const int64_t n_expert = g.ref[0]->ne[2];
    const int64_t n_layer  = layers.size();
    const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
    ggml_context * ctx = (g.dev.ctx = init_ctx(7)).get();
    g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
    g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
    g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
    g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
    g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
    g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
    for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
            { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
        ggml_format_name(t, "moe_cache.%d.%s", ig, name);
    }
    if (hp.ok) {
        g.dev.carry = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_layer);
        ggml_format_name(g.dev.carry, "moe_cache.%d.carry", ig);
    }
    if (!supports_in_graph(g)) {
        g.dev = {};
        return;
    }
    device & d = devices[g.id];
    g.dev.buf = nano_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
    g.dev.ok  = true;
    if (no_alloc) {
        d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
    } else {
        ggml_backend_buffer_clear(g.dev.buf.get(), 0);
        d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
        const std::vector<float> tables = moe_cache_lru::device_tables();
        ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
    }
    ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // the largest ubatch that lookup_in_graph accepts: a borrowed group needs its banks, and each selected expert needs a slot
    int64_t n_max = is_borrowed(ig) ? std::min<int64_t>(max_in_graph, borrow_n_tokens) : max_in_graph;
    if (g.n_slots < n_expert) {
        n_max = std::min<int64_t>(n_max, g.n_slots/n_expert_used);
    }
    NANO_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph%s\n", __func__, g.layers.size(), (int) n_max,
        g.dev.carry == nullptr ? "" : ", the CPU computes all the misses while the graph runs and the copies run behind it, if the threads leave 2 CPUs free");
}

// true if the device of group g computes the lookup and reads the host experts of all its layers
bool nano_moe_cache::impl::supports_in_graph(const group & g) const {
    size_t n_tensors = 5;
    for (int32_t il : g.layers) {
        n_tensors += layers[il].experts.size();
    }
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }
    ggml_backend_t backend = devices[g.id].backend;

    // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
    ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
    if (buft_host == nullptr) {
        return false;
    }

    ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
    ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
    if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
        return false;
    }
    if (g.dev.carry != nullptr && !ggml_backend_supports_op(backend, build_assign(ctx.get(), g, g.layers.front(), ids, true))) {
        return false;
    }
    for (int32_t il : g.layers) {
        for (ggml_tensor * w : layers[il].experts) {
            // experts either sit in a pinned host buffer, or in mmap'd memory pinned here at load
            if ((ggml_backend_buffer_get_type(w->buffer) != buft_host && !pins.has(w)) ||
                    !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, assign))) {
                return false;
            }
        }
    }
    return true;
}

// copy the state of the cache of group g from the host to the device, if the host changed it
void nano_moe_cache::impl::upload(group & g) {
    drop_learned();
    if (g.dev.host_newer) {
        ggml_backend_synchronize(devices[g.id].backend);

        const moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = lru.slot_map[il][e];
                map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
            }
        }

        // in the order of the lru tensor, its log is empty
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
        int32_t * p = lists.data();
        p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
        p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
        p = std::copy(lru.next.begin(),    lru.next.end(),    p);
        p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
        p = std::copy(std::begin(lru.head), std::end(lru.head), p);
        p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
        *p = lru.n_filled;

        ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        if (g.dev.carry != nullptr) {
            std::vector<int32_t> carry(layers.size(), 0);
            for (int32_t il : g.layers) {
                carry[il] = (int32_t) layers[il].cpu_acc;
            }
            ggml_backend_tensor_set(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
        }

        g.dev.host_newer = false;
    }
    g.dev.dev_newer = true;
}

// copy the state of the cache of group g from the device to the host, if the device changed it
void nano_moe_cache::impl::download(group & g) {
    if (!g.dev.dev_newer) {
        return;
    }
    ggml_backend_synchronize(devices[g.id].backend);

    moe_cache_lru & lru = g.lru;

    std::vector<int32_t> map(ggml_nelements(g.dev.map));
    std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
    int64_t counts[2];
    ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
    ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
    ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
    ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
    ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
    ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

    for (int32_t il : g.layers) {
        for (int32_t e = 0; e < lru.n_expert; ++e) {
            const int32_t s = map[lru.make_key(il, e)];
            lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
        }
    }
    const int32_t * p = lists.data();
    for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
        std::copy(p, p + g.n_slots, v->begin());
        p += g.n_slots;
    }
    for (int32_t i = 0; i < g.n_slots; ++i) {
        lru.list_of[i] = (int8_t) *p++;
    }
    for (int32_t * v : { lru.head, lru.tail }) {
        std::copy(p, p + moe_cache_lru::n_class, v);
        p += moe_cache_lru::n_class;
    }
    lru.n_filled = *p;

    if (g.dev.carry != nullptr) {
        std::vector<int32_t> carry(layers.size());
        ggml_backend_tensor_get(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
        for (int32_t il : g.layers) {
            layers[il].cpu_acc = (uint32_t) carry[il];
        }
    }

    // the lookups within the graph are of small ubatches
    size_t expert_bytes = 0;
    for (const ggml_tensor * t : g.ref) {
        expert_bytes += t->nb[2];
    }
    stats_small.hits   += counts[0] - g.dev.counts[0];
    stats_small.misses += counts[1] - g.dev.counts[1];
    stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;

    // the device counts the misses that it copied, the host part the others
    const size_t n_cpu = hp.n_cpu.exchange(0);
    stats_small.misses += n_cpu;
    stats_small.cpu    += n_cpu;

    g.dev.counts[0] = counts[0];
    g.dev.counts[1] = counts[1];
    g.dev.dev_newer = false;
}
