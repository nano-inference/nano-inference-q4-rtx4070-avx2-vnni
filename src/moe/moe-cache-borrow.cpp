#include "moe-cache-internal.h"

// the devices that cache host experts, if their compute buffer has no size limit
// with a limit, all chunks are reallocated when one grows, and some backends give all buffers the same address, so borrow_prepare would not see that the banks are lost
std::vector<ggml_backend_t> nano_moe_cache::impl::borrow_backends() const {
    std::vector<ggml_backend_t> res;
    for (size_t id = 0; id < devices.size(); ++id) {
        if (std::none_of(groups.begin(), groups.end(), [&](const group & g) { return g.id == (int32_t) id && g.host && g.n_slots > 0; })) {
            continue;
        }
        if (ggml_backend_buft_get_max_size(devices[id].buft) != SIZE_MAX) {
            NANO_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: it has a size limit\n", __func__, ggml_backend_buft_name(devices[id].buft));
            continue;
        }
        res.push_back(devices[id].backend);
    }
    return res;
}

// zero and unfilled slots keep a unit input scale: activations are divided by it
void nano_moe_cache::impl::set_unit_input_scales(const group & g) {
    for (const auto & banks : g.scale_banks) {
        if (ggml_tensor * bank = banks[NANO_MOE_CACHE_SCALE_INPUT]) {
            const std::vector<float> ones(ggml_nelements(bank), 1.0f);
            ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
        }
    }
}

// point the slot maps of layers ils to the empty slot of group g, and clear their CPU maps
void nano_moe_cache::impl::reset_layers(group & g, const std::vector<int32_t> & ils) {
    for (int32_t il : ils) {
        layer & l = layers[il];
        int32_t * slots = (int32_t *) l.slot_map->data;
        std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
        g.lru.slot_map[il] = slots;
        if (l.cpu_map != nullptr) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
        }
        l.cpu_experts.clear();
        l.cpu_acc = 0;
    }
}

// empty the slots of group g
void nano_moe_cache::impl::reset_group(group & g) {
    g.lru.reset_slots(g.n_slots);
    reset_layers(g, g.layers);
}

// move the last layers of the largest group of device id to a new group in size bytes of its compute buffer
// as many layers move as keep the share of cached experts of both groups about the same
// plan_only: only the size of the experts that would move is set
void nano_moe_cache::impl::borrow_create(int32_t id, size_t size, bool plan_only) {
    const char * name = ggml_backend_buft_name(devices[id].buft);
    // layers that share their experts (inkling2_loop, metis16) cannot be split
    auto shared = [&](const group & g) {
        return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) {
            return std::any_of(layers[il].experts.begin(), layers[il].experts.end(), [&](const ggml_tensor * w) { return find_binding(w, il)->il != il; });
        });
    };
    // experts outside host memory need the regular cache for every ubatch
    int32_t igs = -1;
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        const group & g = groups[ig];
        if (g.id == id && g.host && g.n_slots > 0 && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
            igs = (int32_t) ig;
        }
    }
    if (igs < 0) {
        NANO_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no group of the cache can be split\n", __func__, name);
        return;
    }
    group & gs = groups[igs];

    // the main graph does not use the nextn layers
    const int32_t n_layers = (int32_t) std::count_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) { return il < n_layer_main; });
    const int32_t n_expert = (int32_t) gs.ref[0]->ne[2];

    // slot_bytes leaves out the alignment and padding of the banks, the sizing margin covers them
    size_t slot_bytes = 0;
    for (size_t ip = 0; ip < gs.ref.size(); ++ip) {
        slot_bytes += gs.ref[ip]->nb[2] + (gs.scale_rows[ip][0] + gs.scale_rows[ip][1])*sizeof(float);
    }
    const int32_t n_keep = (gs.n_slots + n_expert - 1)/n_expert; // enough layers for the slots of the source
    if (n_layers - n_keep < 1) {
        NANO_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no layer to move (%d slots for %d layers)\n", __func__, name, gs.n_slots, n_layers);
        return;
    }
    const int32_t n_fit  = (int32_t) std::clamp<int64_t>((int64_t) (size/slot_bytes) - n_zero - 1, 0, (int64_t) n_layers*n_expert);
    const int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));
    // with fewer slots, the small ubatches that the source serves would run the moved layers from the host experts
    const int32_t n_min  = (int32_t) std::max<int64_t>(n_expert_used, std::min<int64_t>({ (int64_t) borrow_n_tokens*n_expert_used, n_expert, gs.n_slots }));
    if (n_fit < n_min || n_move < 1) {
        // n_move >= 1 needs n_fit >= n_slots/(2*n_layers - 1)
        const int64_t n_need = std::max<int64_t>(n_min, ((int64_t) gs.n_slots + 2*n_layers - 2)/(2*n_layers - 1));
        NANO_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: %.2f MiB are free during generation and one layer needs %.2f MiB\n", __func__, name,
                size/1024.0/1024.0, (n_need + n_zero + 1)*slot_bytes/1024.0/1024.0);
        return;
    }
    const int32_t n_slots = std::min(n_fit, n_move*n_expert);
    devices[id].borrow.n_bytes = n_slots*slot_bytes;
    if (plan_only) {
        return;
    }

    group gb;
    gb.id         = id;
    gb.ref        = gs.ref;
    gb.scale_rows = gs.scale_rows;
    gb.n_slots    = n_slots;
    // the large ubatches run the final layer only for their outputs, so the last layers cost them the least
    for (auto it = gs.layers.rbegin(); it != gs.layers.rend() && (int32_t) gb.layers.size() < n_move; ++it) {
        if (*it < n_layer_main) {
            gb.layers.insert(gb.layers.begin(), *it);
        }
    }
    gs.layers.erase(std::remove_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) {
        return std::find(gb.layers.begin(), gb.layers.end(), il) != gb.layers.end();
    }), gs.layers.end());
    // nothing is cached yet, else an eviction in the source could write the slot map of a moved layer (see plan)
    GGML_ASSERT(gs.lru.n_filled == 0 && !gs.dev.dev_newer);
    gb.lru.init(layers.size(), n_expert, gb.n_slots);

    const int32_t ib = (int32_t) groups.size();
    groups.push_back(std::move(gb));
    // the moved layers keep their bindings, get_experts gives them the banks of each graph
    for (int32_t il : groups[ib].layers) {
        layers[il].ig = ib;
    }
    // looped layers follow the layer that owns their experts
    for (size_t il = 0; il < layers.size(); ++il) {
        const int32_t pil = layers[il].phys_il;
        if (pil >= 0 && pil != (int32_t) il && layers[pil].ig == ib) {
            layers[il].ig = ib;
        }
    }
    reset_layers(groups[ib], groups[ib].layers);
    devices[id].borrow.ig = ib;
    NANO_LOG_INFO("%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n", __func__,
        name, groups[ib].layers.size(), ggml_type_name(groups[ib].ref.back()->type), groups[ib].n_slots, borrow_n_tokens);
    // like the source, the moved layers are looked up within the graph, with their own state on the device
    // the device memory estimate (-fit) does not borrow, so without room for that state they are looked up on the host
    if (groups[igs].dev.ok) {
        try {
            init_dev(ib, false);
        } catch (const std::exception & e) {
            NANO_LOG_WARN("%s: %s: %s, the moved layers are looked up on the host\n", __func__, name, e.what());
            groups[ib].dev = {};
        }
    }
}

// once per context, before any graph is computed: the context does not create its scheduler again (see nano_context::sched_new)
void nano_moe_cache::impl::borrow(ggml_backend_t backend, size_t size, bool plan_only) {
    const auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it == devices.end()) {
        return;
    }
    const int32_t id = (int32_t) (it - devices.begin());
    GGML_ASSERT(devices[id].borrow.ig < 0);
    borrow_create(id, size, plan_only);
}

size_t nano_moe_cache::impl::borrow_size(ggml_backend_dev_t dev) const {
    size_t res = 0;
    for (const device & d : devices) {
        if (dev == nullptr || ggml_backend_get_device(d.backend) == dev) {
            res += d.borrow.n_bytes;
        }
    }
    return res;
}

bool nano_moe_cache::impl::borrow_active() const {
    return std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.borrow.ig >= 0; });
}

bool nano_moe_cache::impl::borrow_keeps_banks(const nano_cparams & cparams, const nano_ubatch & ubatch, const nano_memory_context_i * mctx, bool decoder) const {
    GGML_UNUSED(cparams);
    if (!decoder || ubatch.n_tokens == 0 || ubatch.n_tokens > borrow_n_tokens) {
        return false;
    }
    // a full-cache k-pool regroup (after seq_rm/seq_add/seq_cp) needs the full compute buffer without borrowed banks
    if (const auto * mctx_hyb = dynamic_cast<const nano_memory_hybrid_context *>(mctx)) {
        const uint32_t kpool = mctx_hyb->get_kpool();
        if (kpool > 0) {
            const uint32_t n_seqs = std::max<uint32_t>(1u, ubatch.n_seqs_unq);
            const uint32_t bound  = ubatch.n_tokens/kpool + n_seqs;
            if (mctx_hyb->get_n_kpool_new() > std::max(bound, 1u)) {
                return false;
            }
        }
    }
    return true;
}

// the banks are the first leafs of the graphs of small ubatches, so the graph allocator puts them at the start of the compute buffer
// as outputs they are not overwritten within a graph, so they keep the experts from one small graph to the next
void nano_moe_cache::impl::build_borrow(const llm_graph_context & g, bool decoder) {
    borrow_build = nullptr;
    if (!borrow_active()) {
        return;
    }
    const bool small = borrow_keeps_banks(g.cparams, g.ubatch, g.mctx, decoder);
    auto inp = std::make_unique<borrow_input>(this, small, decoder);
    for (size_t id = 0; id < devices.size() && small; ++id) {
        const int32_t ig = devices[id].borrow.ig;
        if (ig < 0) {
            continue;
        }
        const group & gb = groups[ig];
        ggml_backend_t backend = devices[id].backend;
        auto add = [&](ggml_tensor * t) {
            ggml_set_output(t);
            ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
            ggml_build_forward_expand(g.gf, t);
            return t;
        };
        const int64_t n_total = gb.n_slots + n_zero + 1;
        for (size_t ip = 0; ip < gb.ref.size(); ++ip) {
            const ggml_tensor * t = gb.ref[ip];
            ggml_tensor * bank = ggml_new_tensor_3d(g.ctx0, t->type, t->ne[0], t->ne[1], n_total);
            GGML_ASSERT(bank->nb[2] == t->nb[2]);
            ggml_format_name(bank, "moe_cache.%d.%s", ig, t->name);
            inp->devs[id].banks.push_back(add(bank));
            nano_moe_cache_scales scale_banks = {};
            for (int k = 0; k < NANO_MOE_CACHE_SCALE_COUNT; ++k) {
                const int64_t rows = gb.scale_rows[ip][k];
                if (rows > 0) {
                    scale_banks[k] = rows == 1 ? ggml_new_tensor_1d(g.ctx0, GGML_TYPE_F32, n_total) : ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, rows, n_total);
                    ggml_format_name(scale_banks[k], "moe_cache.%d.%s.%s", ig, t->name, k == NANO_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    add(scale_banks[k]);
                }
            }
            inp->devs[id].scale_banks.push_back(scale_banks);
        }
    }
    borrow_build = static_cast<const borrow_input *>(g.res->add_input(std::move(inp)));
}

// before each compute: a graph without the banks of a device overwrites them, a graph with them may have to fill them again
void nano_moe_cache::impl::borrow_prepare(const borrow_input & inp) {
    borrow_build = nullptr;
    for (size_t id = 0; id < devices.size(); ++id) {
        borrowed & b = devices[id].borrow;
        if (b.ig < 0) {
            continue;
        }
        const auto & db = inp.devs[id];
        if (db.banks.empty()) {
            b.buf = nullptr;
            continue;
        }
        group & g = groups[b.ig];
        const ggml_tensor * first = db.banks[0];
        GGML_ASSERT(first->buffer != nullptr && first->data != nullptr && first->ne[2] == g.n_slots + n_zero + 1);

        // copy() uploads the misses to the banks of this graph
        g.banks       = db.banks;
        g.scale_banks = db.scale_banks;
        std::vector<const void *> cur_data;
        cur_data.reserve(db.banks.size() * (1 + NANO_MOE_CACHE_SCALE_COUNT));
        for (size_t ip = 0; ip < db.banks.size(); ++ip) {
            cur_data.push_back(db.banks[ip]->data);
            for (ggml_tensor * sb : db.scale_banks[ip]) {
                cur_data.push_back(sb ? sb->data : nullptr);
            }
        }
        if (first->buffer == b.buf && first->data == b.data &&
                ggml_backend_buffer_get_size(first->buffer) == b.buf_size &&
                cur_data == b.bank_data) {
            continue;
        }
        // no large graph ran since the last small one, yet the banks moved or the buffer was reallocated
        const bool moved = b.buf != nullptr;

        // the previous graph may still be writing there
        ggml_backend_synchronize(devices[id].backend);

        // the zero slots must read zero, and CUDA MMQ reads past the end of an expert
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            ggml_backend_tensor_memset(g.banks[ip], 0, 0, ggml_nbytes(g.banks[ip]));
            for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                if (scale_bank != nullptr) {
                    ggml_backend_tensor_memset(scale_bank, 0, 0, ggml_nbytes(scale_bank));
                }
            }
        }
        set_unit_input_scales(g);
        // the use statistics of the experts stay (see reset_slots), so get those of the device first
        download(g);
        reset_group(g);
        // the next lookup within the graph uploads the empty slots (see upload)
        g.dev.host_newer = true;

        b.buf       = first->buffer;
        b.data      = first->data;
        b.buf_size  = ggml_backend_buffer_get_size(first->buffer);
        b.bank_data = std::move(cur_data);
        devices[id].n_fill++;

        const size_t offset = (const char *) first->data - (const char *) ggml_backend_buffer_get_base(first->buffer);
        NANO_LOG_DEBUG("%s: %s: filling the banks of %zu layers at offset %zu\n", __func__, ggml_backend_buft_name(devices[id].buft), g.layers.size(), offset);
        if (moved && !borrow_warned) {
            NANO_LOG_WARN("%s: %s: the MoE cache banks moved in the compute buffer between small ubatches (now at offset %zu), they may be filled again at every step\n",
                __func__, ggml_backend_buft_name(devices[id].buft), offset);
            borrow_warned = true;
        }
    }
}

// host-side only, with the upload paths of copy(), recording the LRU directly
size_t nano_moe_cache::impl::warmup_group(int32_t ig) {
    group & g = groups[ig];
    const int32_t id = g.id;
    ggml_backend_t backend = devices[id].backend;
    const int32_t n_expert = g.ref[0]->ne[2];
    size_t group_bytes = 0;
    int32_t slot = 0;
    for (int32_t il : g.layers) {
        if (slot >= g.n_slots) {
            break;
        }
        layer & l = layers[il];
        const int32_t count = std::min<int32_t>(n_expert, g.n_slots - slot);
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader = reader && !pins.has(w);
            if (!g.host) {
                read_upload(w, 0, bank, (size_t) slot*expert_size, (size_t) count*expert_size);
            } else if (use_reader) {
                uploads.push_back({ bank, (size_t) slot*expert_size, (const uint8_t *) w->data, (size_t) count*expert_size });
                reader->upload(backend, uploads);
                uploads.clear();
            } else {
                ggml_backend_tensor_set_async(backend, bank, w->data, (size_t) slot*expert_size, (size_t) count*expert_size);
            }
            group_bytes += (size_t) count*expert_size;
            for (int k = 0; k < NANO_MOE_CACHE_SCALE_COUNT; ++k) {
                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                    const int64_t rows = g.scale_rows[ip][k];
                    const size_t scale_size = rows*sizeof(float);
                    ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data(), (size_t) slot*scale_size, (size_t) count*scale_size);
                    group_bytes += (size_t) count*scale_size;
                }
            }
        }
        // one use per expert: crf = 1, class 0, without advancing the clocks
        for (int32_t e = 0; e < count; ++e) {
            const int32_t s = slot + e;
            const int32_t key = g.lru.make_key(il, e);
            g.lru.use(il, key);
            g.lru.key_of[s] = key;
            g.lru.slot_map[il][e] = s;
            g.lru.move(s, g.lru.class_of(key));
            g.lru.n_filled++;
        }
        slot += count;
    }
    ggml_backend_synchronize(backend);
    g.dev.host_newer = true;
    return group_bytes;
}

void nano_moe_cache::impl::warmup() {
    if (warmup_done) {
        return;
    }
    warmup_done = true;
    const char * env_warmup = getenv("NANO_MOE_CACHE_WARMUP");
    if (env_warmup != nullptr && *env_warmup != '\0' && atoi(env_warmup) == 0) {
        NANO_LOG_INFO("%s: disabled by NANO_MOE_CACHE_WARMUP=0\n", __func__);
        return;
    }
    if (groups.empty()) {
        return;
    }
    const int64_t t_all = ggml_time_us();
    size_t total_bytes = 0;
    int32_t n_slots_total = 0;
    int32_t n_slots_populated = 0;
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        group & g = groups[ig];
        if (g.n_slots == 0) {
            NANO_LOG_INFO("%s: group %zu %s skipped: no slots\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
            continue;
        }
        n_slots_total += g.n_slots;
        if (is_borrowed((int32_t) ig)) {
            NANO_LOG_INFO("%s: group %zu %s skipped: borrowed, its banks exist only in small-ubatch graphs\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
            continue;
        }
        if (g.lru.n_filled > 0) {
            NANO_LOG_INFO("%s: group %zu %s skipped: already filled (%d/%d slots)\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft), g.lru.n_filled, g.n_slots);
            continue;
        }
        total_bytes += warmup_group((int32_t) ig);
        n_slots_populated += g.lru.n_filled;
    }
    if (n_slots_total > 0) {
        NANO_LOG_INFO("%s: populated %d/%d MoE cache slots, %.2f GiB in %.2f s\n",
            __func__, n_slots_populated, n_slots_total, total_bytes/1024.0/1024.0/1024.0, (ggml_time_us() - t_all)/1000000.0);
    }
}

void nano_moe_cache::impl::log_stats() const {
    auto log = [](const char * name, const stats & st) {
        const size_t n = st.hits + st.misses;
        if (n == 0) {
            return;
        }
        NANO_LOG_INFO("nano_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
            name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
    };
    log("ubatch <= 8", stats_small);
    log("ubatch  > 8", stats_large);
    if (stats_copy.hits > 0) {
        NANO_LOG_INFO("nano_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
    }
    if (reader) {
        NANO_LOG_INFO("nano_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
    }
    for (const device & d : devices) {
        if (d.borrow.ig >= 0) {
            NANO_LOG_INFO("nano_moe_cache: %s compute buffer: %zu layers, %d slots, filled %lld times\n", ggml_backend_buft_name(d.buft),
                groups[d.borrow.ig].layers.size(), groups[d.borrow.ig].n_slots, (long long) d.n_fill);
        }
    }
}
