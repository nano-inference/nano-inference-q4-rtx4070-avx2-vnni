#include "moe-cache-internal.h"

// trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
// per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
//            u32 n_tensors, the bytes of one expert of each tensor (u64)
// then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
void nano_moe_cache::impl::write_trace_header(double split_sum) {
    auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
    auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
    auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
    fwrite("MCT1", 1, 4, trace);
    u32(layers.size());
    u32(n_expert_used);
    u32(groups.size());
    for (const group & g : groups) {
        const device & d = devices[g.id];
        u32(g.id);
        u32(g.ref[0]->ne[2]);
        u32(g.layers.size());
        for (int32_t il : g.layers) {
            u32(il);
        }
        f64(d.split);
        f64(split_sum);
        u64(g.host_bytes);
        u64(d.host_bytes);
        u64(ggml_backend_buft_get_alignment(d.buft));
        u32(g.ref.size());
        for (const ggml_tensor * t : g.ref) {
            u64(t->nb[2]);
        }
    }
}

void nano_moe_cache::impl::write_trace(int32_t il, int32_t n_used) {
    const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
    fwrite(rec, sizeof(int32_t), 3, trace);
    fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
}

void nano_moe_cache::impl::learn(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & ids, int32_t n_used) {
    drop_learned();
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    const binding * b = it_dev == devices.end() ? nullptr : find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
    if (b == nullptr) {
        return;
    }
    const int32_t il = layers[b->il].phys_il >= 0 ? layers[b->il].phys_il : b->il;
    group & g = groups[layers[b->il].ig];
    // scales are not copied to dst
    const bool has_scales = std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] + rows[1] > 0; });
    if (!g.host || is_borrowed(layers[b->il].ig) || has_scales || g.n_slots < g.lru.n_expert || g.lru.slot_map[il] == nullptr) {
        return;
    }
    download(g);
    g.lru.learn(il, ids, n_used, learned.fills);
    g.dev.host_newer = true;
    if (learned.fills.empty()) {
        return;
    }
    std::sort(learned.fills.begin(), learned.fills.end(), [](const auto & x, const auto & y) { return x.expert < y.expert; });
    learned.il = il;
    learned.stored.assign(g.ref.size(), false);
    learned.filling.assign(g.lru.n_expert, false);
    for (const auto & f : learned.fills) {
        learned.filling[f.expert] = true;
    }
}

// dst has the experts of w that the ubatch uses
void nano_moe_cache::impl::store_learned(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool join_main) {
    if (learned.il < 0) {
        return;
    }
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    const binding * b = it_dev == devices.end() ? nullptr : find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
    if (b == nullptr || (layers[b->il].phys_il >= 0 ? layers[b->il].phys_il : b->il) != learned.il) {
        return;
    }
    ggml_tensor * bank = groups[layers[b->il].ig].banks[b->ip];
    const auto & fills = learned.fills;
    bool batched = false;
    if (it_dev->d2d_store != nullptr && bank != nullptr && bank->data != nullptr && dst != nullptr && dst->data != nullptr && bank->nb[2] == dst->nb[2]) {
        const size_t expert_size = bank->nb[2];
        const uint8_t * dst_base  = static_cast<const uint8_t *>(dst->data);
        uint8_t       * bank_base = static_cast<uint8_t *>(bank->data);
        d2d_descs.clear();
        for (size_t i = 0, n; i < fills.size(); i += n) {
            for (n = 1; i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n; ) {
                n++;
            }
            d2d_descs.push_back({ dst_base + (size_t) fills[i].expert * expert_size, bank_base + (size_t) fills[i].slot * expert_size, n * expert_size });
        }
        if (!d2d_descs.empty() && d2d_descs.size() <= 512) {
            batched = it_dev->d2d_store(backend, d2d_descs.data(), d2d_descs.size(), join_main);
        } else if (d2d_descs.empty()) {
            batched = true;
        }
    }
    if (!batched) {
        for (size_t i = 0, n; i < fills.size(); i += n) {
            for (n = 1; i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n; ) {
                n++;
            }
            copy_slots(backend, dst, fills[i].expert, bank, fills[i].slot, n);
        }
    }
    learned.stored[b->ip] = true;
    if (std::find(learned.stored.begin(), learned.stored.end(), false) == learned.stored.end()) {
        learned.il = -1;
    }
}

// a graph that stopped early, or that did not upload every tensor of the layer, leaves slots without their expert
void nano_moe_cache::impl::drop_learned() {
    queued_copies.clear();
    if (learned.il >= 0) {
        group & g = groups[layers[learned.il].ig];
        for (const auto & f : learned.fills) {
            g.lru.drop(learned.il, f);
        }
        g.dev.host_newer = true;
        learned.il = -1;
    }
}

// copy n experts within the device, returns their size
size_t nano_moe_cache::impl::copy_slots(ggml_backend_t backend, ggml_tensor * src, int64_t i_src, ggml_tensor * dst, int64_t i_dst, int64_t n) {
    ggml_reset(ctx_views.get());
    ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), src, src->ne[0], src->ne[1], n, src->nb[1], src->nb[2], i_src*src->nb[2]);
    ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst, dst->ne[0], dst->ne[1], n, dst->nb[1], dst->nb[2], i_dst*dst->nb[2]);
    ggml_backend_view_init(src_view);
    ggml_backend_view_init(dst_view);
    ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
    return ggml_nbytes(src_view);
}


int64_t nano_moe_cache::impl::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    GGML_UNUSED(dst);
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev == devices.end()) {
        return 0;
    }
    const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
    if (pb == nullptr) {
        return 0;
    }
    const binding & b = *pb;
    const group & g = groups[layers[b.il].ig];
    // the large ubatches overwrite the borrowed banks
    if (is_borrowed(layers[b.il].ig)) {
        return 0;
    }
    // a graph that looks up this group on the device: the host does not know the cache
    if (g.dev.dev_newer) {
        return 0;
    }

    const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
    const int32_t * slots = g.lru.slot_map[pil];
    auto cached = [&](int64_t i) {
        return slots[i] < g.n_slots && !(learned.il == pil && learned.filling[i]);
    };
    if (slots == nullptr || !cached(e)) {
        return 0;
    }
    int64_t n = 1;
    while (e + n <= last && cached(e + n) && slots[e + n] == slots[e] + n) {
        n++;
    }

    // queue D2D copies so H2D uploads run without interleaving on the stream
    queued_copies.push_back({ slots[e], e, n });
    return n;
}

void * nano_moe_cache::impl::contiguous_bank_ptr(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, int64_t n_expert) const {
    if (n_expert <= 0 || w == nullptr || dst == nullptr || dst->data == nullptr || dst->view_src != nullptr) {
        return nullptr;
    }
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev == devices.end()) {
        return nullptr;
    }
    const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
    if (pb == nullptr) {
        return nullptr;
    }
    const binding & b = *pb;
    const group & g = groups[layers[b.il].ig];
    if (is_borrowed(layers[b.il].ig) || g.dev.dev_newer || g.lru.n_filled < g.lru.n_slots) {
        return nullptr;
    }
    const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
    if (learned.il == pil && !learned.filling.empty()) {
        return nullptr;
    }
    const ggml_tensor * bank = g.banks[b.ip];
    if (bank == nullptr || bank->data == nullptr || bank->view_src != nullptr || bank->buffer == nullptr || dst->buffer == nullptr) {
        return nullptr;
    }
    if (bank->type != dst->type || bank->ne[0] != dst->ne[0] || bank->ne[1] != dst->ne[1] ||
            bank->nb[0] != dst->nb[0] || bank->nb[1] != dst->nb[1] || bank->nb[2] != dst->nb[2]) {
        return nullptr;
    }
    if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(bank->buffer)) !=
            ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst->buffer))) {
        return nullptr;
    }
    const int32_t * slots = g.lru.slot_map[pil];
    if (slots == nullptr) {
        return nullptr;
    }
    const int32_t s0 = slots[0];
    if (s0 < 0 || s0 >= g.n_slots || (int64_t) s0 + n_expert > g.n_slots) {
        return nullptr;
    }
    for (int64_t e = 1; e < n_expert; ++e) {
        if (slots[e] != s0 + (int32_t) e) {
            return nullptr;
        }
    }
    return static_cast<uint8_t *>(bank->data) + (size_t) s0 * bank->nb[2];
}

bool nano_moe_cache::impl::is_zero_copy_bank(ggml_backend_t backend, const ggml_tensor * w, int64_t n_expert, ggml_tensor * dst) const {
    if (n_expert <= 0 || w == nullptr) {
        return false;
    }
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev == devices.end()) {
        return false;
    }
    const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
    if (pb == nullptr) {
        return false;
    }
    const binding & b = *pb;
    const group & g = groups[layers[b.il].ig];
    if (is_borrowed(layers[b.il].ig) || g.dev.dev_newer || g.lru.n_filled < g.lru.n_slots) {
        return false;
    }
    const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
    if (learned.il == pil && !learned.filling.empty()) {
        return false;
    }
    const ggml_tensor * bank = g.banks[b.ip];
    if (bank == nullptr || bank->data == nullptr || bank->view_src != nullptr || bank->buffer == nullptr) {
        return false;
    }
    if (dst != nullptr) {
        if (dst->view_src != nullptr ||
                bank->type != dst->type || bank->ne[0] != dst->ne[0] || bank->ne[1] != dst->ne[1] ||
                bank->nb[0] != dst->nb[0] || bank->nb[1] != dst->nb[1] || bank->nb[2] != dst->nb[2]) {
            return false;
        }
    }
    const int32_t * slots = g.lru.slot_map[pil];
    if (slots == nullptr) {
        return false;
    }
    const int32_t s0 = slots[0];
    if (s0 < 0 || s0 >= g.n_slots || (int64_t) s0 + n_expert > g.n_slots) {
        return false;
    }
    for (int64_t e = 1; e < n_expert; ++e) {
        if (slots[e] != s0 + (int32_t) e) {
            return false;
        }
    }
    if (dst != nullptr) {
        dst->buffer = bank->buffer;
        dst->data   = static_cast<uint8_t *>(bank->data) + (size_t) s0 * bank->nb[2];
    }
    return true;
}

void nano_moe_cache::impl::flush_copies(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst) {
    if (queued_copies.empty()) {
        return;
    }
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    const binding * pb = it_dev == devices.end() ? nullptr : find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
    if (pb != nullptr) {
        ggml_tensor * bank = groups[layers[pb->il].ig].banks[pb->ip];
        for (const slot_copy & c : queued_copies) {
            stats_copy.hits  += c.n;
            stats_copy.bytes += copy_slots(backend, bank, c.i_src, dst, c.i_dst, c.n);
        }
    }
    queued_copies.clear();
}

bool nano_moe_cache::impl::flush_copies_begin(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool use_prefetch_mark) {
    if (queued_copies.empty()) {
        return false;
    }
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev == devices.end() || it_dev->d2d_join == nullptr) {
        return false;
    }
    auto begin_fn = use_prefetch_mark ? it_dev->d2d_begin_marked : it_dev->d2d_begin;
    if (begin_fn == nullptr) {
        return false;
    }
    const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
    if (pb == nullptr) {
        return false;
    }
    ggml_tensor * bank = groups[layers[pb->il].ig].banks[pb->ip];
    if (bank == nullptr || bank->data == nullptr || dst == nullptr || dst->data == nullptr || bank->nb[2] != dst->nb[2]) {
        return false;
    }
    const size_t expert_size = bank->nb[2];
    const uint8_t * bank_base = static_cast<const uint8_t *>(bank->data);
    uint8_t       * dst_base  = static_cast<uint8_t *>(dst->data);
    d2d_descs.clear();
    d2d_descs.reserve(queued_copies.size());
    size_t hits  = 0;
    size_t bytes = 0;
    for (const slot_copy & c : queued_copies) {
        const size_t nbytes = (size_t) c.n * expert_size;
        d2d_descs.push_back({ bank_base + (size_t) c.i_src * expert_size, dst_base + (size_t) c.i_dst * expert_size, nbytes });
        hits  += c.n;
        bytes += nbytes;
    }
    if (!begin_fn(backend, d2d_descs.data(), d2d_descs.size())) {
        if (use_prefetch_mark) {
            queued_copies.clear();
        }
        return false;
    }
    stats_copy.hits  += hits;
    stats_copy.bytes += bytes;
    queued_copies.clear();
    return true;
}

void nano_moe_cache::impl::flush_copies_end(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool async_started) {
    if (async_started) {
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it_dev != devices.end() && it_dev->d2d_join != nullptr) {
            it_dev->d2d_join(backend);
        }
        return;
    }
    flush_copies(backend, w, dst);
}

bool nano_moe_cache::impl::has_dio_reader(const ggml_tensor * w) const {
    return reader && !pins.has(w);
}

bool nano_moe_cache::impl::prefetch_mark(ggml_backend_t backend) {
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev == devices.end() || it_dev->prefetch_mark == nullptr || it_dev->h2d_begin == nullptr || it_dev->h2d_copy == nullptr || it_dev->h2d_end == nullptr || it_dev->h2d_join == nullptr) {
        return false;
    }
    return it_dev->prefetch_mark(backend);
}

bool nano_moe_cache::impl::h2d_begin(ggml_backend_t backend) {
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev == devices.end() || it_dev->h2d_begin == nullptr) {
        return false;
    }
    return it_dev->h2d_begin(backend);
}

void nano_moe_cache::impl::h2d_copy(ggml_backend_t backend, ggml_tensor * dst, const void * src_host, size_t offset, size_t size) {
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev != devices.end() && it_dev->h2d_copy != nullptr) {
        it_dev->h2d_copy(backend, dst, src_host, offset, size);
    }
}

void nano_moe_cache::impl::h2d_end(ggml_backend_t backend) {
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev != devices.end() && it_dev->h2d_end != nullptr) {
        it_dev->h2d_end(backend);
    }
}

void nano_moe_cache::impl::h2d_join(ggml_backend_t backend) {
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev != devices.end() && it_dev->h2d_join != nullptr) {
        it_dev->h2d_join(backend);
    }
}

void nano_moe_cache::impl::d2d_store_join(ggml_backend_t backend) {
    const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
    if (it_dev != devices.end() && it_dev->d2d_store_join != nullptr) {
        it_dev->d2d_store_join(backend);
    }
}

void nano_moe_cache::impl::join_all_async() {
    for (const device & d : devices) {
        if (d.h2d_join != nullptr) {
            d.h2d_join(d.backend);
        }
        if (d.d2d_join != nullptr) {
            d.d2d_join(d.backend);
        }
        if (d.d2d_store_join != nullptr) {
            d.d2d_store_join(d.backend);
        }
    }
}

bool nano_moe_cache::impl::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    const auto it = layer_of.find(src);
    if (it == layer_of.end()) {
        return false;
    }
    const int32_t il      = it->second.first;
    const int32_t pil     = layers[il].phys_il >= 0 ? layers[il].phys_il : il;
    const bool    has_cpu = it->second.second;
    layer & l = layers[il];
    group & g = groups[l.ig];

    drop_learned();

    GGML_ASSERT(backend == devices[g.id].backend);
    GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);

    // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
    GGML_ASSERT(!g.dev.dev_newer);
    g.dev.host_newer = true;

    // the get_rows that looks up the slots of the selected experts
    const int n_nodes = ggml_graph_n_nodes(graph);
    const ggml_tensor * lookup = nullptr;
    for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
            lookup = node;
        }
    }
    GGML_ASSERT(lookup != nullptr);

    // the selected experts must be computed in an earlier split
    // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
    // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
    const ggml_tensor * sel = lookup->src[1];
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == sel || node == sel->view_src) {
            GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
        }
    }
    GGML_ASSERT(ggml_is_contiguous(sel));

    // a copy of the 1D ids has no source to read the shape from
    const int32_t n_used = l.n_used;
    GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
    const int64_t n_tokens = ggml_nelements(sel)/n_used;

    ids.resize(ggml_nelements(sel));
    ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
    ggml_backend_synchronize(backend);

    if (trace != nullptr) {
        write_trace(il, n_used);
    }

    // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
    const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
    auto n_cpu = [&](size_t n_miss) {
        const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
        l.cpu_acc = acc & 0xffff;
        return (size_t) (acc >> 16);
    };
    size_t n_hit = 0;
    if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
        GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
    }
    if (has_cpu) {
        int32_t * cpu_map = (int32_t *) l.cpu_map->data;
        for (int32_t e : l.cpu_experts) {
            cpu_map[e] = -1;
        }
        l.cpu_experts.clear();
        for (const auto & f : cpu) {
            cpu_map[f.expert] = f.expert;
            l.cpu_experts.push_back(f.expert);
        }
    }

    // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
    size_t bytes = 0;
    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
        const ggml_tensor * w    = l.experts[ip];
        ggml_tensor       * bank = g.banks[ip];
        const size_t expert_size = w->nb[2];
        const bool use_reader    = reader && !pins.has(w);
        for (size_t i = 0; i < fills.size();) {
            size_t n = 1;
            while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                n++;
            }
            if (!g.host) {
                read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
            } else {
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                if (use_reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                }
            }
            bytes += n*expert_size;
            for (int k = 0; k < NANO_MOE_CACHE_SCALE_COUNT; ++k) {
                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                    const int64_t rows = g.scale_rows[ip][k];
                    const size_t scale_size = rows*sizeof(float);
                    ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                    bytes += n*scale_size;
                }
            }
            i += n;
        }
    }

    if (!uploads.empty()) {
        reader->upload(backend, uploads);
        uploads.clear();
    }

    stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
    st.hits   += n_hit;
    st.misses += fills.size() + cpu.size();
    st.cpu    += cpu.size();
    st.bytes  += bytes;

    // the next copy synchronizes the backend before it changes the slot map again
    ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

    return true;
}

// experts not in host memory are read into a staging buffer, the upload is synchronous so that the buffer can be reused
// in chunks, so that the buffer stays small (on wasm32 the heap does not shrink)
void nano_moe_cache::impl::read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size) {
    static constexpr size_t chunk = 4ull*1024*1024;
    staging.resize(std::min(size, chunk));
    for (size_t done = 0; done < size; done += chunk) {
        const size_t n = std::min(size - done, chunk);
        ggml_backend_tensor_get(w, staging.data(), w_offs + done, n);
        ggml_backend_tensor_set(dst, staging.data(), offs + done, n);
    }
}

