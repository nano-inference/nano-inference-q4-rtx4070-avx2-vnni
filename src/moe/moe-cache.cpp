#include "moe-cache-internal.h"
#include "nano-ext.h"

nano_moe_cache::impl::impl(const nano_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
        n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
        n_layer_main((int32_t) model.hparams.n_layer()) {
    for (size_t i = 0; i < backends.size(); ++i) {
        const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
        if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            auto & d = devices.emplace_back();
            d.backend = backends[i];
            d.buft    = bufts[i];
            if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[i]))) {
                d.d2d_begin        = (d2d_begin_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_batch_copy_d2d_begin");
                d.d2d_begin_marked = (d2d_begin_marked_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_batch_copy_d2d_begin_marked");
                d.d2d_join         = (d2d_join_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_batch_copy_d2d_join");
                d.d2d_store        = (d2d_store_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_batch_copy_d2d_store");
                d.d2d_store_join   = (d2d_store_join_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_d2d_store_join");
                d.prefetch_mark    = (prefetch_mark_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_prefetch_mark");
                d.h2d_begin        = (h2d_begin_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_begin");
                d.h2d_copy         = (h2d_copy_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_copy");
                d.h2d_end          = (h2d_end_t)          ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_end");
                d.h2d_join         = (h2d_join_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_join");
            }
        }
    }
    if (devices.empty()) {
        throw std::runtime_error("MoE cache requires a GPU backend");
    }
    if (model.hparams.n_expert == 0 || n_expert_used == 0) {
        throw std::runtime_error("MoE cache requires a MoE model");
    }

    // the largest ubatch that no device offloads from the host experts
    borrow_n_tokens = (uint32_t) max_batch;
    while (borrow_n_tokens > 0 && offloads(borrow_n_tokens)) {
        borrow_n_tokens--;
    }
    // sparse k-pool attention only uses the in-place Q8_0 vector path up to max_in_graph tokens;
    // larger ubatches allocate a large F16 K/V scratch in the compute buffer
    if (model.hparams.indexer_kpool > 0) {
        borrow_n_tokens = std::min<uint32_t>(borrow_n_tokens, (uint32_t) max_in_graph);
    }

    // Deduplicate physical expert weight tensors across looped virtual layers (e.g. inkling2_loop)
    struct physical_owner {
        int32_t il;
        int32_t id;
        std::vector<ggml_tensor *> experts;
        std::vector<nano_moe_cache_scales> scales;
    };
    std::unordered_map<const ggml_tensor *, std::vector<physical_owner>> phys_owners;

    // only cache layers that keep all of their experts in CPU memory, on the device the layer is assigned to
    for (size_t il = 0; il < model.layers.size(); ++il) {
        std::vector<nano_moe_cache_scales> scales;
        auto experts = nano_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
        if (experts.empty() || !std::all_of(experts.begin(), experts.end(), nano_moe_cache_is_cpu_weight)) {
            continue;
        }

        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
            return ggml_backend_get_device(d.backend) == model.dev_layer(il);
        });
        if (it_dev == devices.end()) {
            continue;
        }
        const int32_t id = (int32_t) (it_dev - devices.begin());

        std::vector<std::array<int64_t, NANO_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
        size_t n_scalar = 0;
        for (size_t ip = 0; ip < experts.size(); ++ip) {
            for (int k = 0; k < NANO_MOE_CACHE_SCALE_COUNT; ++k) {
                const ggml_tensor * scale = scales[ip][k];
                if (scale != nullptr) {
                    GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale));
                    if (ggml_nelements(scale) > 1) {
                        GGML_ASSERT((scale->ne[0] == experts[ip]->ne[2] && scale->ne[1] == 1) ||
                                    (scale->ne[0] == experts[ip]->ne[1] && scale->ne[1] == experts[ip]->ne[2]));
                        scale_rows[ip][k] = ggml_nelements(scale) / experts[ip]->ne[2];
                    } else {
                        n_scalar++;
                    }
                }
            }
        }

        auto & owners = phys_owners[experts[0]];
        const auto it_owner = std::find_if(owners.begin(), owners.end(), [&](const physical_owner & owner) {
            return owner.id == id && owner.experts == experts && owner.scales == scales;
        });
        if (it_owner != owners.end()) {
            layers[il].phys_il = it_owner->il;
            continue;
        }

        auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
            return g.id == id && nano_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
        });
        if (it == groups.end()) {
            groups.emplace_back();
            it = groups.end() - 1;
            it->id = id;
            it->ref = experts;
            it->scale_rows = scale_rows;
        }

        layers[il].phys_il = (int32_t) il;
        owners.push_back({ (int32_t) il, id, experts, scales });
        it->layers.push_back(il);
        it->n_scalar += n_scalar;
        it->host = it->host && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); });
        for (size_t ip = 0; ip < experts.size(); ++ip) {
            const size_t bytes = ggml_nbytes(experts[ip]) +
                (scale_rows[ip][0] + scale_rows[ip][1]) * experts[ip]->ne[2] * sizeof(float);
            it->host_bytes += bytes;
            devices[id].host_bytes += bytes;
        }
    }
    if (groups.empty()) {
        NANO_LOG_WARN("%s: no layer has all of its experts in CPU memory, MoE cache is disabled\n", __func__);
        return;
    }

    // the CPU share reads the data of the host experts, n_zero is the same for all groups
    const bool all_host = std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; });
    if (!all_host) {
        NANO_LOG_WARN("%s: some experts are not in host memory, the CPU computes no misses\n", __func__);
        this->cpu_share = 0.0f;
    }

    // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
    // one extra slot at the end, CUDA MMQ can read past the last expert
    n_zero = all_host ? std::min<int32_t>(n_expert_used, 64) : 0;
    auto alloc_size = [&](const group & g, int32_t n_slots) {
        const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
        size_t res = 0;
        for (size_t ip = 0; ip < g.ref.size(); ++ip) {
            res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
            for (int64_t rows : g.scale_rows[ip]) {
                if (rows > 0) {
                    res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                }
            }
        }
        res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
        return res;
    };

    // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
    const float * tensor_split = model.tensor_split();
    const bool split_by_free = tensor_split == nullptr ||
        std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
    double split_sum = 0.0;
    for (device & d : devices) {
        if (d.host_bytes == 0) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        if (split_by_free) {
            size_t free;
            size_t total;
            ggml_backend_dev_memory(dev, &free, &total);
            d.split = (double) free;
        } else {
            const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const nano_device & ld) { return ld.dev == dev; });
            GGML_ASSERT(it != model.devices.end());
            d.split = (double) tensor_split[it - model.devices.begin()];
        }
        split_sum += d.split;
    }
    if (split_sum == 0.0) {
        // the devices do not report their free memory
        for (device & d : devices) {
            d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
            split_sum += d.split;
        }
    }

    // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
    cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
    if (const char * path = getenv("NANO_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
        trace = fopen(path, "wb");
        if (trace == nullptr) {
            throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
        }
        write_trace_header(split_sum);
    }
    // small ubatches look up and fill the cache within the graph (see build_lookup),
    // but the trace needs the selected experts on the host
    // NANO_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
    const char * env_in_graph = getenv("NANO_MOE_CACHE_IN_GRAPH");
    bool in_graph = trace == nullptr && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

    std::vector<size_t> n_tensors(devices.size(), 0);
    size_t n_tensors_host = 0;
    for (group & g : groups) {
        const device & d = devices[g.id];
        const int32_t n_expert  = g.ref[0]->ne[2];
        const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
        const int32_t max_slots = g.layers.size()*n_expert;
        while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
            g.n_slots++;
        }
        if (g.n_slots < n_expert_used) {
            if (!g.host) {
                throw std::runtime_error("MoE cache budget is too small for the experts that are not in host memory");
            }
            NANO_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
            g.n_slots = 0;
            continue;
        }
        g.lru.init(model.layers.size(), n_expert, g.n_slots);
        size_t n_scales = 0;
        for (const auto & rows : g.scale_rows) {
            n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
        }
        n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
        n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
    }
    if (n_tensors_host == 0) {
        throw std::runtime_error("MoE cache is too small to hold the experts of one token");
    }

    for (size_t id = 0; id < devices.size(); ++id) {
        if (n_tensors[id] > 0) {
            devices[id].ctx = init_ctx(n_tensors[id]);
        }
    }
    ctx_host  = init_ctx(n_tensors_host);
    ctx_views = init_ctx(2);

    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

    ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
    const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

    for (size_t ig = 0; ig < groups.size(); ++ig) {
        group & g = groups[ig];
        if (g.n_slots == 0) {
            continue;
        }
        ggml_context * ctx = devices[g.id].ctx.get();
        for (size_t ip = 0; ip < g.ref.size(); ++ip) {
            const ggml_tensor * t = g.ref[ip];
            ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
            GGML_ASSERT(bank->nb[2] == t->nb[2]);
            ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
            g.banks.push_back(bank);
            nano_moe_cache_scales scale_banks = {};
            for (int k = 0; k < NANO_MOE_CACHE_SCALE_COUNT; ++k) {
                if (g.scale_rows[ip][k] > 0) {
                    scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                    ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == NANO_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                }
            }
            g.scale_banks.push_back(scale_banks);
        }
        for (int32_t il : g.layers) {
            layer & l = layers[il];
            l.ig      = (int32_t) ig;
            std::vector<nano_moe_cache_scales> scales;
            l.experts = nano_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            l.scales.resize(l.experts.size());
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                ggml_tensor * bank   = g.banks[ip];
                ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                nano_moe_cache_scales bound = scales[ip];
                for (int k = 0; k < NANO_MOE_CACHE_SCALE_COUNT; ++k) {
                    ggml_tensor * scale      = scales[ip][k];
                    ggml_tensor * scale_bank = g.scale_banks[ip][k];
                    if (scale_bank == nullptr) {
                        if (scale != nullptr) {
                            bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                            ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                            scalar_scales.emplace_back(bound[k], scale);
                        }
                        continue;
                    }
                    if (!no_alloc) {
                        l.scales[ip][k].resize(ggml_nelements(scale));
                        ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                    }
                    const int64_t rows = g.scale_rows[ip][k];
                    bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                        ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                    ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                }
                set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
            }
            l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
            ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
            layer_of[l.slot_map] = { il, false };
            buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
            if (n_zero > 0) {
                l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                layer_of[l.slot_map_cpu] = { il, true };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
            }
        }
        devices[g.id].buf_size += alloc_size(g, g.n_slots);
    }

    // with no_alloc, dummy buffers are attached so the memory use can still be measured, see nano_context::memory_breakdown
    for (device & d : devices) {
        if (!d.ctx) {
            continue;
        }
        d.buf = nano_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
        if (!no_alloc) {
            ggml_backend_buffer_clear(d.buf.get(), 0);
            d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
        }
    }
    buf_host = nano_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
    if (!no_alloc) {
        ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
        buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

        for (const group & g : groups) {
            set_unit_input_scales(g);
        }

        for (const auto & [dst, src] : scalar_scales) {
            float v;
            ggml_backend_tensor_get(src, &v, 0, sizeof(v));
            ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
        }

        for (group & g : groups) {
            for (int32_t il : g.layers) {
                if (layers[il].slot_map != nullptr) {
                    int32_t * slots = (int32_t *) layers[il].slot_map->data;
                    std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                    g.lru.slot_map[il] = slots;
                }
            }
        }
    }

    // the device leaves misses to the host part
    if (in_graph && n_zero > 0) {
        in_graph = init_host_part(no_alloc);
    }

    // Alias virtual loop layers to their canonical physical layer's slot maps
    // (also with no_alloc, so --fit measures looped layers as cached)
    for (size_t il = 0; il < layers.size(); ++il) {
        const int32_t pil = layers[il].phys_il;
        if (pil >= 0 && pil != (int32_t) il && layers[pil].ig >= 0) {
            layers[il].ig            = layers[pil].ig;
            layers[il].slot_map      = layers[pil].slot_map;
            layers[il].slot_map_cpu  = layers[pil].slot_map_cpu;
            layers[il].cpu_map       = layers[pil].cpu_map;
        }
    }

    if (!no_alloc) {
        const auto mappings = model.get_mappings();

        // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
        std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
        for (const group & g : groups) {
            if (g.n_slots == 0 || !g.host) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
            auto & experts = reg_experts[reg];
            for (int32_t il : g.layers) {
                experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
            }
        }
        const size_t mem_before = nano_moe_cache_mem_available();
        size_t newly_pinned = 0;
        for (const auto & [reg, experts] : reg_experts) {
            newly_pinned += pins.pin(model, reg, experts, mappings);
        }

        // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
        // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
        // NANO_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
        size_t mapped = 0;
        for (const layer & l : layers) {
            for (const ggml_tensor * t : l.experts) {
                if (pins.has(t) || !ggml_backend_buffer_is_host(t->buffer)) {
                    continue;
                }
                const uint8_t * data = (const uint8_t *) t->data;
                for (const auto & m : mappings) {
                    if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                        mapped += ggml_nbytes(t);
                        break;
                    }
                }
            }
        }
        if (mapped > 0) {
            const char * env_direct_io = getenv("NANO_MOE_CACHE_DIRECT_IO");
            const size_t mem_after     = nano_moe_cache_mem_available();
            size_t mem_avail = mem_after;
            if (mem_after > 0) {
                // account for any deferred page-locking on cudaHostRegister
                const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                mem_avail = mem_after > deferred ? mem_after - deferred : 0;
            }
            bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
            if (env_direct_io != nullptr && *env_direct_io != '\0') {
                direct_io = atoi(env_direct_io) != 0;
            }
            NANO_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                env_direct_io != nullptr && *env_direct_io != '\0' ? " (NANO_MOE_CACHE_DIRECT_IO)" : "");
            if (direct_io) {
                std::vector<ggml_backend_t> cache_backends;
                for (const device & d : devices) {
                    if (d.host_bytes > 0) {
                        cache_backends.push_back(d.backend);
                    }
                }
                reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                if (reader->stages.empty()) {
                    reader.reset();
                }
            }
        }
    }

    // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        const group & g = groups[ig];
        // the fill within the graph reads the data of the host experts
        if (!in_graph || !g.host || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
            continue;
        }
        init_dev((int32_t) ig, no_alloc);
    }

    // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
    for (device & d : devices) {
        if (d.buf) {
            ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
    }
    ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (size_t id = 0; id < devices.size(); ++id) {
        const device & d = devices[id];
        if (d.host_bytes == 0) {
            continue;
        }
        NANO_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
            ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
        for (const group & g : groups) {
            if (g.id == (int32_t) id) {
                NANO_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                    g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                    (double) g.n_slots/(g.layers.size()*n_expert_used));
            }
        }
    }

}


nano_moe_cache::impl::~impl() {
    // the device is done after the downloads, also with the calls of serve()
    for (group & g : groups) {
        download(g);
    }
    hp.backend.reset();
    if (hp.moe_fast != nullptr && hp.moe_fast_free != nullptr) {
        hp.moe_fast_free(hp.moe_fast);
        hp.moe_fast = nullptr;
    }
    if (hp.threadpool != nullptr) {
        hp.threadpool_free(hp.threadpool);
    }
    log_stats();
    if (trace != nullptr) {
        fclose(trace);
    }
}


nano_moe_cache::nano_moe_cache(const nano_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

nano_moe_cache::~nano_moe_cache() = default;

bool nano_moe_cache::required(const nano_model & model) {
    for (const auto & layer : model.layers) {
        const auto experts = nano_moe_cache_layer_experts(layer);
        if (std::any_of(experts.begin(), experts.end(), nano_moe_cache_needs_cache)) {
            return true;
        }
    }
    return false;
}

ggml_tensor * nano_moe_cache::get_experts(const ggml_tensor * w, int32_t il) const {
    return pimpl->get_experts(w, il);
}

std::vector<ggml_tensor *> nano_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            if (ggml_tensor * cached = pimpl->get_experts(b)) {
                res.push_back(cached);
            }
        }
    }
    return res;
}

void nano_moe_cache::set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const {
    const auto * b = pimpl->find_binding(w, il);
    if (b == nullptr || !pimpl->is_borrowed(pimpl->layers[b->il].ig)) {
        return;
    }
    ggml_backend_t backend = pimpl->backend(b->il);
    GGML_ASSERT(ggml_backend_supports_op(backend, mm));
    ggml_backend_sched_set_tensor_backend(g.sched, mm, backend);
}

nano_moe_cache_lookup nano_moe_cache::build_lookup(const llm_graph_context & g, const nano_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    bool needs_cache = false;
    for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        needs_cache = needs_cache || nano_moe_cache_needs_cache(w);
    }
    auto skip = [&]() -> nano_moe_cache_lookup {
        if (needs_cache) {
            throw std::runtime_error(format("layer %d: experts not in host memory need the MoE cache: a ubatch of at most %d tokens, a cache that holds its experts and a device that runs the lookup",
                il, (int) impl::max_batch));
        }
        return {};
    };

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        auto input = std::make_unique<impl::input>(pimpl.get(), ig, in_graph);
        input->spare = impl::host_threads_spare(g.cparams, g.ubatch.n_tokens);
        g.res->add_input(std::move(input));
    }

    // part of the misses may be computed from the host experts
    ggml_tensor * cpu_map  = pimpl->get_cpu_map(il, selected_experts->ne[1]);
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return skip();
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il);
        if (experts == nullptr) {
            return skip();
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, NANO_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, NANO_MOE_CACHE_SCALE_INPUT,  il) : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        ggml_tensor * mm  = ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s);
        g.set_prec_mm_id(mm, w);
        if (!ggml_backend_supports_op(pimpl->backend(il), mm)) {
            return skip();
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection
        const bool two_pass = !layer.biases;

        // the host computes all the misses of the layers that can have a CPU part, and no pass reads the slots of the copied ones
        const bool share = two_pass && cpu_map != nullptr && pimpl->groups[ig].dev.carry != nullptr;
        if (share) {
            pimpl->hp.n_threads_next.store(impl::host_threads(g.cparams, g.ubatch.n_tokens));
        }

        // looped layers share the cache entries of the layer that owns their experts
        const int32_t key_il = pimpl->layers[il].phys_il >= 0 ? pimpl->layers[il].phys_il : il;
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, share);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);
        if (share) {
            // the copies read the lookup after the nodes that take it, until the end of the graph: its memory must not be reused
            ggml_set_output(assign);
        }

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w, il), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], key_il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        nano_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        // the other way: the host computes only its share, and a second pass of the device waits for the copies and computes the rest
        // same speed at 190k tokens of context (30.86 ms per round, 30.99 with all the misses on the host, the noise is 0.6 %)
        // it also needs the planes 3 and 4 of cache_assign without the copied misses on the host, see ggml-cuda/internal-ops.cu
        // if (two_pass) {
        if (two_pass && !share) {
            res.slots_miss = plane(filled, 3);
        }
        if (share) {
            res.host_ids = plane(assign, 4);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return skip();
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // Keep the gate and up matmuls adjacent for fusion. The in-graph fill already visits both weight views.
    if (layer.gate_exps && layer.up_exps) {
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps, il));
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps,   il));
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * nano_moe_cache::build_experts(const llm_graph_context & g, const nano_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, nano_moe_cache_build_experts_t build, void * user_data,
        ggml_tensor * overlap, ggml_tensor * weights, nano_moe_cache_reduce_t reduce) const {
    GGML_ASSERT(lookup.slots != nullptr);

    const bool want_reduced = weights != nullptr && reduce != nullptr;
    const bool use_reduced  = want_reduced && lookup.host_ids != nullptr && lookup.slots_miss == nullptr &&
        lookup.cpu_ids == nullptr && weights->type == GGML_TYPE_F32 && pimpl->hp.reduced_ok;

    // the misses that a lookup within the graph leaves to the host: the call comes before the experts of the device,
    // so that the host computes its experts while the device computes the others
    ggml_tensor * ticket    = nullptr;
    ggml_tensor * input     = nullptr;
    ggml_tensor * sel       = nullptr;
    ggml_tensor * weights_c = nullptr;
    if (lookup.host_ids != nullptr) {
        input = ggml_is_contiguous(cur) ? cur : ggml_cont(g.ctx0, cur);
        sel   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(g.ctx0, selected_experts);
        if (use_reduced) {
            weights_c = ggml_is_contiguous(weights) ? weights : ggml_cont(g.ctx0, weights);
        }

        // no part for a graph that is only measured
        const auto * part = pimpl->hp.base != nullptr ? pimpl->get_host_part(g.ctx0, lookup.il, input, sel, weights_c, build, user_data) : nullptr;
        if (part != nullptr || pimpl->hp.base == nullptr) {
            ticket = pimpl->build_host_call(g.ctx0, lookup.host_ids, sel, input, weights_c, part);
            ggml_backend_sched_set_tensor_backend(g.sched, ticket, pimpl->backend(lookup.il));
            g.cb(ticket, "ffn_moe_host_call", lookup.il);
            ggml_build_forward_expand(g.gf, ticket);
        }
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (use_reduced && ticket != nullptr) {
        // reduce cached experts on device while host computes and reduces its misses, then add <= n_tokens rows over PCIe
        ggml_tensor * moe_out = reduce(experts, weights, user_data);
        ggml_build_forward_expand(g.gf, moe_out);
        if (overlap != nullptr) {
            ggml_build_forward_expand(g.gf, overlap);
        }
        moe_out = pimpl->build_host_add(g.ctx0, moe_out, ticket, lookup.host_ids, sel, input, weights_c);
        ggml_backend_sched_set_tensor_backend(g.sched, moe_out, pimpl->backend(lookup.il));
        g.cb(moe_out, "ffn_moe_down_merged", lookup.il);
        return moe_out;
    }

    if (lookup.slots_miss != nullptr || ticket != nullptr) {
        // the cached experts and the overlap first: the device computes them while it copies the misses or the host computes its experts
        ggml_build_forward_expand(g.gf, experts);
        if (overlap != nullptr) {
            ggml_build_forward_expand(g.gf, overlap);
        }
    }
    if (lookup.slots_miss != nullptr) {
        // each pass gives zero for the experts of the other pass
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (ticket != nullptr) {
        experts = pimpl->build_host_add(g.ctx0, experts, ticket, lookup.host_ids, sel, input, nullptr);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    } else if (lookup.host_ids != nullptr) {
        // the experts of the host read a tensor that is not in host memory: they are computed in the graph, as with a slot map
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.host_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return want_reduced ? reduce(experts, weights, user_data) : experts;
}

ggml_tensor * nano_moe_cache::get_scales(const ggml_tensor * w, nano_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool nano_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t nano_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void * nano_moe_cache::contiguous_bank_ptr(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, int64_t n_expert) const {
    return pimpl->contiguous_bank_ptr(backend, w, dst, n_expert);
}

bool nano_moe_cache::is_zero_copy_bank(ggml_backend_t backend, const ggml_tensor * w, int64_t n_expert, ggml_tensor * dst) const {
    return pimpl->is_zero_copy_bank(backend, w, n_expert, dst);
}

void nano_moe_cache::flush_copies(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst) {
    pimpl->flush_copies(backend, w, dst);
}

bool nano_moe_cache::flush_copies_begin(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst) {
    return pimpl->flush_copies_begin(backend, w, dst, false);
}

bool nano_moe_cache::flush_copies_begin_marked(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst) {
    return pimpl->flush_copies_begin(backend, w, dst, true);
}

void nano_moe_cache::flush_copies_end(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool async_started) {
    pimpl->flush_copies_end(backend, w, dst, async_started);
}

bool nano_moe_cache::has_dio_reader(const ggml_tensor * w) const {
    return pimpl->has_dio_reader(w);
}

bool nano_moe_cache::prefetch_mark(ggml_backend_t backend) {
    return pimpl->prefetch_mark(backend);
}

bool nano_moe_cache::h2d_begin(ggml_backend_t backend) {
    return pimpl->h2d_begin(backend);
}

void nano_moe_cache::h2d_copy(ggml_backend_t backend, ggml_tensor * dst, const void * src_host, size_t offset, size_t size) {
    pimpl->h2d_copy(backend, dst, src_host, offset, size);
}

void nano_moe_cache::h2d_end(ggml_backend_t backend) {
    pimpl->h2d_end(backend);
}

void nano_moe_cache::h2d_join(ggml_backend_t backend) {
    pimpl->h2d_join(backend);
}

void nano_moe_cache::d2d_store_join(ggml_backend_t backend) {
    pimpl->d2d_store_join(backend);
}

void nano_moe_cache::join_all_async() {
    pimpl->join_all_async();
}

void nano_moe_cache::learn(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & ids, int32_t n_used) {
    pimpl->learn(backend, w, ids, n_used);
}

void nano_moe_cache::store_learned(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, bool join_main) {
    pimpl->store_learned(backend, w, dst, join_main);
}

bool nano_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void nano_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

void nano_moe_cache::warmup() {
    pimpl->warmup();
}

uint32_t nano_moe_cache::borrow_n_tokens() const {
    return pimpl->borrow_n_tokens;
}

uint32_t nano_moe_cache::borrow_n_tokens(const nano_model & model, ggml_backend_dev_t dev) {
    if (model.hparams.n_expert == 0 || ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) != SIZE_MAX) {
        return 0;
    }
    uint32_t n_tokens = (uint32_t) impl::max_batch;
    while (n_tokens > 0 && impl::offloads(dev, model.hparams.n_expert_used_max(), n_tokens)) {
        n_tokens--;
    }
    if (model.hparams.indexer_kpool > 0) {
        n_tokens = std::min<uint32_t>(n_tokens, (uint32_t) impl::max_in_graph);
    }
    return n_tokens;
}

std::vector<ggml_backend_t> nano_moe_cache::borrow_backends() const {
    return pimpl->borrow_backends();
}

void nano_moe_cache::borrow(ggml_backend_t backend, size_t size, bool plan_only) {
    pimpl->borrow(backend, size, plan_only);
}

size_t nano_moe_cache::borrow_size(ggml_backend_dev_t dev) const {
    return pimpl->borrow_size(dev);
}

bool nano_moe_cache::borrow_active() const {
    return pimpl->borrow_active();
}

void nano_moe_cache::borrow_invalidate() {
    for (auto & d : pimpl->devices) {
        d.borrow.buf = nullptr;
    }
}

void nano_moe_cache::build_borrow(const llm_graph_context & g, bool decoder) const {
    pimpl->build_borrow(g, decoder);
}

nano_test_moe_cache_borrow_info nano_moe_cache::borrow_info(ggml_backend_dev_t dev) const {
    nano_test_moe_cache_borrow_info res = {};
    res.n_tokens = pimpl->borrow_n_tokens;
    for (const auto & d : pimpl->devices) {
        if (ggml_backend_get_device(d.backend) != dev) {
            continue;
        }
        if (d.borrow.ig >= 0) {
            res.n_layers = (int32_t) pimpl->groups[d.borrow.ig].layers.size();
        }
        res.n_fill = d.n_fill;
    }
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> nano_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->hp.buf) {
        res[ggml_backend_buffer_get_type(pimpl->hp.buf.get())] += pimpl->hp.size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

size_t nano_get_memory_available() {
    return nano_moe_cache_mem_available();
}

