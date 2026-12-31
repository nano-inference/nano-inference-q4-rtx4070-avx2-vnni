#include "server-context-impl.h"

void server_context_impl::destroy() {
    spec.reset();
    spec_init.reset();

    ctx_dft   = nullptr;
    model_dft = nullptr;

    nano_init.reset();

    ctx_tgt = nullptr;
    model_tgt = nullptr;
}

// load the model and initialize nano_context
bool server_context_impl::load_model(common_params & params) {
    params_base = params;
    const auto output_limits = server_output_limits(params_base);
    params_base.n_outputs_max = output_limits.total;
    params_base.n_outputs_max_per_seq = output_limits.per_seq;

    const bool has_draft = params.speculative.has_dft();
    const bool has_spec  = has_draft;

    SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
    SRV_TRC("local path '%s'\n", params.model.path.c_str());

    // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
    // it is created with the target context as its ctx_other below (common_speculative_init_from_params)

    nano_init = common_init_from_params(params_base);

    model_tgt = nano_init->model();
    ctx_tgt   = nano_init->context();

    if (model_tgt == nullptr) {
        SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
        return false;
    }

    if (ctx_tgt == nullptr) {
        SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
        return false;
    }

    logits_on_demand = nano_set_logits_on_demand(ctx_tgt, true);

    vocab = nano_model_get_vocab(model_tgt);

    n_ctx = nano_n_ctx(ctx_tgt);

    add_bos_token = nano_vocab_get_add_bos(vocab);

    if (has_spec) {

        {
            common_params params_dft = common_base_params_to_speculative(params_base);

            spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
            model_dft = spec_init->model();
            ctx_dft   = spec_init->context();

            if (has_draft && model_dft == nullptr) {
                SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                return false;
            }

            if (ctx_dft == nullptr) {
                SRV_ERR("%s", "failed to create MTP context\n");
                return false;
            }

            params_base.speculative.draft.ctx_tgt = ctx_tgt;
            params_base.speculative.draft.ctx_dft = ctx_dft;
        }

    }

    if (!nano_memory_can_shift(nano_get_memory(ctx_tgt))) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
        }

        if (params_base.n_cache_reuse) {
            params_base.n_cache_reuse = 0;
            SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
        }
    }

    if (nano_model_n_swa(model_tgt) == 0) {
        if (params_base.swa_full) {
            params_base.swa_full = false;
            SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
        }
    }

    n_swa = params_base.swa_full ? 0 : nano_model_n_swa(model_tgt);

    // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
    n_swa_reuse = nano_model_is_recurrent(model_tgt) || nano_model_is_hybrid(model_tgt) ? 0 : n_swa;

    // Necessary similarity of prompt for slot selection
    slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

    const int n_ctx_train = nano_model_n_ctx_train(model_tgt);

    {
        const int n_ctx_seq = nano_n_ctx_seq(ctx_tgt);

        if (n_ctx_seq > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                    n_ctx_seq, n_ctx_train);
        }
    }

    slots.clear();

    ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
        SRV_WRN("%s", "speculative decoding not supported by this context\n");
    }

    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
        SRV_TRC("%s", "speculative decoding will use checkpoints\n");
    }

    // setup slots
    SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
            params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

    // initialize slots
    for (int i = 0; i < params_base.n_parallel; i++) {
        slots.emplace_back();
    }

    // try speculative decoding
    if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
        try {
            spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
        } catch (const std::exception & e) {
            SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
            if (params_base.speculative.has_synth()) {
                return false;
            }
        }
    }

    if (ctx_dft) {
        ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
    }

    if (spec) {
        SRV_TRC("%s", "speculative decoding context initialized\n");
    } else {
        spec_init.reset();
        ctx_dft   = nullptr;
        model_dft = nullptr;
    }

    if (!spec && params_base.speculative.has_synth()) {
        SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
        return false;
    }

    // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
    {
        // a part of a sequence can be copied only if all of its cells are kept
        const auto is_exact = [](common_context_seq_rm_type type) {
            return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
        };
        share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

        // TODO: test the memory with a bounded rollback (RS), then enable it
        const auto is_supported = [](common_context_seq_rm_type type) {
            return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        };

        const char * reason = nullptr;
        if (params_base.n_parallel < 2) {
            reason = "single slot";
        } else if (!params_base.kv_unified) {
            reason = "it needs --kv-unified";
        } else if (params_base.ctx_shift) {
            reason = "not compatible with --context-shift";
        } else if (params_base.n_cache_reuse > 0) {
            reason = "not compatible with --cache-reuse";
        } else if (n_swa > 0) {
            // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
            reason = "not supported with a sliding window, it needs --swa-full";
        } else if (!is_supported(ctx_tgt_seq_rm_type)) {
            reason = "not supported by the memory of this model";
        } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
            reason = "not supported by the memory of the draft model";
        } else if (!nano_uses_kv_rows(ctx_tgt)) {
            reason = "the model does not use KV rows";
        } else if (ctx_dft && !nano_uses_kv_rows(ctx_dft)) {
            reason = "the draft model does not use KV rows";
        }

        can_share_prompt = reason == nullptr;
        slot_sched.donor_exact = share_prompt_exact;

        if (can_share_prompt) {
            SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
        } else {
            SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
        }
    }

    for (int i = 0; i < params_base.n_parallel; i++) {
        server_slot & slot = slots[i];

        slot.id      = i;
        slot.ctx_tgt = ctx_tgt;
        slot.ctx_dft = ctx_dft;
        slot.mem.init(ctx_tgt, ctx_dft);
        slot.spec    = spec.get();
        slot.n_ctx   = n_ctx_slot();

        SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

        slot.callback_on_release = [this](int id_slot) {
            n_slot_release++;
            queue_tasks.pop_deferred_tasks(id_slot);
        };

        slot.reset();
    }

    {
        const char * NANO_TRACE = getenv("NANO_TRACE");
        trace = NANO_TRACE ? atoi(NANO_TRACE) : 0;

        if (trace) {
            SRV_WRN("NANO_TRACE = %d\n", trace);
        }
    }

    {
        const char * NANO_SERVER_SLOTS_DEBUG = getenv("NANO_SERVER_SLOTS_DEBUG");
        slots_debug = NANO_SERVER_SLOTS_DEBUG ? atoi(NANO_SERVER_SLOTS_DEBUG) : 0;

        if (slots_debug) {
            SRV_WRN("NANO_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
        }
    }

    {
        const char * NANO_SERVER_SLOTS_N_DIFF = getenv("NANO_SERVER_SLOTS_N_DIFF");
        slots_n_diff = NANO_SERVER_SLOTS_N_DIFF ? atoi(NANO_SERVER_SLOTS_N_DIFF) : 0;

        if (slots_n_diff) {
            SRV_WRN("NANO_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
        }
    }

    // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
    {
        const int32_t n_batch = nano_n_batch(ctx_tgt);
        batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel));
    }

    if (params_base.cache_ram_mib != 0) {
        if (params_base.cache_ram_mib < 0) {
            SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
        } else {
            SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
        }
        SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

        prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
    } else {
        SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
    }
    SRV_TRC("%s", "for more info see upstream PR #16391\n");

    if (params_base.n_ctx_checkpoints > 0) {
        SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
    } else {
        SRV_TRC("%s", "context checkpoints disabled\n");
    }

    model_name = server_get_model_name(params_base);

    model_aliases = params_base.model_alias;
    model_tags    = params_base.model_tags;

    // propagate new defaults back to caller
    params = params_base;

    return init();
}

// unlike load_model(), this is only called once during initialization
bool server_context_impl::init() {
    GGML_ASSERT(ctx_tgt   != nullptr);
    GGML_ASSERT(model_tgt != nullptr);

    // wiring up server queues
    queue_tasks.on_new_task([this](server_task && task) {
        process_single_task(std::move(task));
    });
    queue_tasks.on_update_slots([this]() {
        update_slots();
    });

    if (params_base.cache_idle_slots) {
        if (params_base.cache_ram_mib == 0) {
            SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
            params_base.cache_idle_slots = false;
        } else {
            if (params_base.kv_unified) {
                SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
            } else {
                // without a unified KV cache, clearing a slot frees no reusable room, so we only
                // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
            }
            SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
        }
    }

    // populate chat template params
    {
        common_chat_templates_ptr chat_templates;
        bool enable_thinking = false;

        try {
            chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

            SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

            // thinking is enabled if:
            // 1. It's not explicitly disabled via --reasoning off
            // 2. The chat template supports it
            const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
            SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
        } catch (const std::exception & e) {
            SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
            SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
            SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
            return false;
        }

        // IMPORTANT: chat_params is reused across sleeping / resuming states,
        //            never store nano_context/nano_model pointers in chat_params,
        //            as they may be invalidated after sleeping
        chat_params = {
            /* use_jinja             */ params_base.use_jinja,
            /* prefill_assistant     */ params_base.prefill_assistant,
            /* reasoning_format      */ params_base.reasoning_format,
            /* chat_template_kwargs  */ params_base.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* enable_thinking       */ enable_thinking,
            /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
            /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
            /* force_pure_content    */ params_base.force_pure_content_parser,
            /* json_schema           */ params_base.sampling.json_schema,
            /* prompt_hints          */ params_base.prompt_hints,
        };

        {
            auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
            auto it = params_base.default_template_kwargs.find("preserve_reasoning");
            bool supported = caps.at("supports_preserve_reasoning").get<bool>();
            bool specified = params_base.preserve_reasoning_specified;
            // note: the kwarg is enabled by default if not specified explicitly, so check the value
            bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
            if (supported) {
                SRV_TRC("preserve_reasoning kwarg: %s\n",
                        it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
            } else {
                SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
            }
            if (supported && !specified) {
                SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
            }
            if (supported && !enabled) {
                SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
            }
            if (!supported && specified && enabled) {
                SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
            }
        }
    }

    return true;
}

server_slot * server_context_impl::get_slot_by_id(int id_slot) {
    for (server_slot & slot : slots) {
        if (slot.id == id_slot) {
            return &slot;
        }
    }

    return nullptr;
}

std::vector<server_slot_info> server_context_impl::get_slot_infos() const {
    std::vector<server_slot_info> res;
    for (const server_slot & slot : slots) {
        server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

        info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
        info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
        info.preempt_epoch = slot.preempt_epoch;
        info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

        res.push_back(info);
    }
    return res;
}

// the tasks that can give or take the start of a prompt
bool server_context_impl::can_share_task(const server_task & task) {
    return task.type == SERVER_TASK_TYPE_COMPLETION
        && !task.is_parent()
        && !task.is_child()
        && task.params.cache_prompt;
}

// a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
server_slot_donor server_context_impl::find_donor(const server_slot & slot, const server_task & task) {
    if (!can_share_prompt || !can_share_task(task)) {
        return {};
    }

    auto infos = get_slot_infos();
    for (size_t i = 0; i < infos.size(); i++) {
        const server_slot & other = slots[i];
        infos[i].can_donate = other.is_processing()
            && other.task->type == task.type
            && can_share_task(*other.task);

        const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
        infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
    }

    const int32_t n_have = slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact);

    return slot_sched.select_donor(infos, task, slot.id, n_have);
}

// start the slots that wait for a donor, with the start of the prompt copied from it if possible
// call only when no token is pending in the batch: the copy takes the cells that exist now
void server_context_impl::start_waiting_slots() {
    for (auto & slot : slots) {
        slot.n_tokens_split = -1;
    }

    for (auto & slot : slots) {
        if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
            continue;
        }

        server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

        const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
        const bool is_pending = same_task &&
            (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

        const int32_t n_donor = same_task
            ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

        const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
        if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
            // the nearest split first, the donor goes on to the next one after the copy
            if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                donor.n_tokens_split = slot.n_tokens_donor;
            }
            continue;
        }

        const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

        if (n_donor > n_have) {
            SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
            SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

            donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
        } else {
            SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
        }

        slot.id_slot_donor  = -1;
        slot.id_task_donor  = -1;
        slot.n_tokens_donor = 0;

        slot.state = SLOT_STATE_STARTED;
    }
}

// save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
void server_context_impl::cache_idle_slots(int32_t id_slot_keep) {
    if (!params_base.cache_idle_slots) {
        return;
    }

    for (auto & slot : slots) {
        if (slot.id != id_slot_keep && !slot.is_processing()) {
            SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

            if (slot.prompt_save(*prompt_cache)) {
                SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                prompt_cache->update();
            }

            if (params_base.kv_unified) {
                // [TAG_IDLE_SLOT_CLEAR]
                slot.prompt_clear();
            }
        }
    }
}

// call only when the task is sure to launch on the slot
void server_context_impl::update_prompt_cache(server_slot & slot, const server_task & task) {
    SRV_TRC("%s", "updating prompt cache\n");

    const int64_t t_start = ggml_time_us();

    // take the best incoming match out first so Marconi eviction in prompt_save() cannot evict it
    int lcp_best = 0;
    auto taken = prompt_cache->take_better(slot.prompt, task.tokens, lcp_best);

    const bool outgoing_covered_by_taken = !taken.empty() &&
        slot.prompt.tokens.size() > 0 &&
        taken.front().prompt.tokens.get_common_prefix(slot.prompt.tokens) == (size_t) slot.prompt.tokens.size();

    if (!outgoing_covered_by_taken) {
        slot.prompt_save(*prompt_cache);
    }

    if (!taken.empty() && !slot.prompt_restore(*prompt_cache, taken, lcp_best)) {
        slot.prompt_clear();

        // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
        // the cache entry is kept on failure, so free those slots and retry once
        if (params_base.kv_unified && params_base.cache_idle_slots) {
            cache_idle_slots(slot.id);

            SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

            if (!slot.prompt_restore(*prompt_cache, taken, lcp_best)) {
                slot.prompt_clear();
            }
        }

        prompt_cache->return_taken(taken);
    }

    prompt_cache->update();

    SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
}

// return true if at least one slot has been cleared
// TODO: improve logic
//       - smarter decision which slot to clear (LRU or longest prompt?)
//       - move slot to level 2 cache instead of removing?
//       - instead of purging, try to store and resume later?
bool server_context_impl::try_clear_idle_slots() {
    bool res = false;

    if (!params_base.kv_unified) {
        return res;
    }

    for (auto & slot : slots) {
        if (slot.is_processing()) {
            continue;
        }

        if (slot.prompt.n_tokens() > 0) {
            SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

            slot.prompt_clear();

            res = true;

            // clear slots one by one
            break;
        }
    }

    return res;
}

bool server_context_impl::launch_slot_with_task(server_slot & slot, server_task && task) {
    slot.prompt.n_system = -1;
    slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
    for (const auto & span : task.params.message_spans.spans) {
        if (span.role == COMMON_CHAT_ROLE_USER) {
            slot.prompt.n_system = (int32_t) span.pos;
            break;
        }
    }

    if (!task.tokens.validate(ctx_tgt)) {
        send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
        return false;
    }

    SLT_DBG(slot, "launching slot : id_task = %d, n_prompt_tokens = %zu\n", slot.task->id, slot.task->tokens.size());

    // initialize samplers
    if (task.need_sampling()) {
        try {
            slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
        } catch (std::exception & e) {
            std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
            send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

        bool use_backend_sampling = task.params.sampling.backend_sampling;

        // TODO: getting pre sampling logits is not yet supported with backend sampling
        use_backend_sampling &= !need_pre_sample_logits;

        // TODO: tmp until backend sampling is fully implemented
        if (use_backend_sampling) {
            slot.set_n_best(0);
            nano_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
        } else {
            slot.set_n_best(common_sampler_n_best(slot.smpl.get(), logits_on_demand));
        }

        SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
        SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

        if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
            const uint32_t seed = task.params.sampling.seed == NANO_DEFAULT_SEED
                ? std::random_device{}()
                : task.params.sampling.seed;
            slot.spec_synth_rng.seed(seed);
        }
    } else {
        slot.smpl.reset();
        slot.set_n_best(0);
    }

    // the per-request limit takes priority over the global one
    slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

    slot.task = std::make_unique<const server_task>(std::move(task));

    slot.state = slot.task->is_child()
        ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
        : SLOT_STATE_STARTED;

    // reset server kill-switch counter
    n_empty_consecutive = 0;

    SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
    return true;
}

bool server_context_impl::process_token(completion_token_output & result, server_slot & slot) {
    // remember which tokens were sampled - used for repetition penalties during sampling
    const std::string token_str = result.text_to_send;
    slot.sampled = result.tok;

    slot.generated.append(token_str, result.tok);
    slot.has_next_token = true;

    // check if there is incomplete UTF-8 character at the end
    bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

    // search stop word and delete it
    if (!incomplete) {
        size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

        const std::string str_test = slot.generated.text.substr(pos);
        bool send_text = true;

        size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
        if (stop_pos != std::string::npos) {
            slot.generated.truncate(pos + stop_pos);
            pos = std::min(slot.n_sent_text, slot.generated.text.size());
        } else if (slot.has_next_token && !nano_vocab_is_eog(vocab, result.tok) ) {
            stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
            send_text = stop_pos == std::string::npos;
        }

        // check if there is any token to predict
        if (send_text) {
            // no send the stop word in the response
            result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
            slot.n_sent_text += result.text_to_send.size();
            // add the token to slot queue and cache
        } else {
            result.text_to_send = "";
        }

        slot.add_token(result);
        if (slot.task->params.stream) {
            send_partial_response(slot, result, false);
        }
    }

    if (incomplete) {
        slot.has_next_token = true;
    }

    // if context shifting is disabled, make sure that we don't run out of context
    if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
        slot.truncated      = true;
        slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
        slot.has_next_token = false;

        SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
    }

    // check the limits
    if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
        slot.stop           = STOP_TYPE_LIMIT_TOKEN;
        slot.has_next_token = false;

        SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
    }

    const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

    if (slot.has_new_line) {
        // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
        if (slot.task->params.n_indent > 0) {
            // check the current indentation
            // TODO: improve by not doing it more than once for each new line
            if (slot.last_nl_pos > 0) {
                size_t pos = slot.last_nl_pos;

                int n_indent = 0;
                while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                    n_indent++;
                    pos++;
                }

                if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                    // Still trim the line if the token or context limit stopped generation.
                    if (!hit_token_or_context_limit) {
                        slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                    slot.has_next_token = false;

                    // cut the last line
                    slot.generated.truncate(pos);
                }
            }

            // find the next new line
            {
                const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                if (pos != std::string::npos) {
                    slot.last_nl_pos = pos + 1;
                }
            }
        }
    }

    // check if there is a new line in the generated text
    if (result.text_to_send.find('\n') != std::string::npos) {
        slot.has_new_line = true;

        // if we have seen a new line, we stop after a certain time limit, but only upon another new line
        if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
            slot.stop           = STOP_TYPE_LIMIT_TIME;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
        }
    }

    if (nano_vocab_is_eog(vocab, result.tok)) {
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;

        SLT_DBG(slot, "%s", "stopped by EOS\n");
    }

    SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

    return slot.has_next_token; // continue
}

void server_context_impl::populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
    const size_t n_probs_request = slot.task->params.sampling.n_probs;

    if (post_sampling) {
        const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
        const size_t max_probs = cur_p->size;
        const size_t n_probs = std::min(max_probs, n_probs_request);

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            if (cur_p->data[i].id == result.tok) {
                result.prob = cur_p->data[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < n_probs; i++) {
            // Some samplers do return 0.0 probabilities, others don't.
            // Filter 0.0 probailities, to ensure the behavior is consistent.
            if (cur_p->data[i].p == 0.0) {
                break;
            }

            result.probs.push_back({
                cur_p->data[i].id,
                common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                cur_p->data[i].p
            });
        }
    } else {
        std::vector<nano_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
        const size_t max_probs = cur.size();
        const size_t n_probs = std::min(max_probs, n_probs_request);

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            // set probability for sampled token
            if (cur[i].id == result.tok) {
                result.prob = cur[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < n_probs; i++) {
            result.probs.push_back({
                cur[i].id,
                common_token_to_piece(ctx_tgt, cur[i].id, special),
                cur[i].p
            });
        }
    }
}

void server_context_impl::send_error(const server_task & task, const std::string & error, const enum error_type type) {
    send_error(task.id, error, type);
}

void server_context_impl::send_error(const server_slot & slot, const std::string & error, const enum error_type type) {
    send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
}

void server_context_impl::send_error(const int id_task, const std::string & error, const enum error_type type, const int32_t n_prompt_tokens, const int32_t n_ctx) {
    SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

    if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
    }

    auto res = std::make_unique<server_task_result_error>();
    res->id              = id_task;
    res->err_type        = type;
    res->err_msg         = error;
    res->n_prompt_tokens = n_prompt_tokens;
    res->n_ctx           = n_ctx;

    queue_results.send(std::move(res));
}

void server_context_impl::send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin) {
    auto res = std::make_unique<server_task_result_cmpl_partial>();

    res->id    = slot.task->id;
    res->index = slot.task->index;

    if (is_progress) {
        res->is_progress        = true;
        res->progress.total     = slot.task->n_tokens();
        res->progress.cache     = slot.stats.n_prompt_cached;
        res->progress.processed = slot.prompt.tokens.size();
        res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
    }
    if (is_begin) {
        res->is_begin = true;
    } else {
        res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
    }

    res->n_decoded             = slot.stats.n_gen;
    res->n_prompt_tokens       = slot.task->n_tokens();
    res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
    res->post_sampling_probs   = slot.task->params.post_sampling_probs;

    res->oaicompat_model   = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

    // populate res.probs_output
    if (slot.task->params.sampling.n_probs > 0) {
        res->prob_output = tkn; // copy the token probs
    }

    // populate timings if this is final response or timings_per_token is enabled
    if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
        res->stats = slot.stats;
    }

    queue_results.send(std::move(res));
}

void server_context_impl::send_final_response(server_slot & slot) {
    auto res = std::make_unique<server_task_result_cmpl_final>();

    res->id      = slot.task->id;
    res->id_slot = slot.id;

    res->index = slot.task->index;

    // in stream mode, content is already in last partial chunk
    if (slot.task->params.stream) {
        res->content = {};
    } else {
        res->content = std::move(slot.generated);
    }
    res->stats = slot.stats;

    res->n_decoded             = slot.stats.n_gen;
    res->n_prompt_tokens       = slot.task->n_tokens();
    res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
    res->stop                  = slot.stop;
    res->post_sampling_probs   = slot.task->params.post_sampling_probs;

    res->stream            = slot.task->params.stream;
    res->include_usage     = slot.task->params.include_usage;
    res->oaicompat_model   = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

    // populate res.probs_output
    if (slot.task->params.sampling.n_probs > 0) {
        if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
            const nano_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

            size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
            res->probs_output = std::vector<completion_token_output>(
                    slot.generated_token_probs.begin(),
                    slot.generated_token_probs.end() - safe_offset);
        } else {
            res->probs_output = std::vector<completion_token_output>(
                    slot.generated_token_probs.begin(),
                    slot.generated_token_probs.end());
        }
    }

    queue_results.send(std::move(res));
}

//
// Functions to process the task
//

std::vector<server_slot *> server_context_impl::get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
    std::vector<server_slot *> free_slots;
    for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
        free_slots.push_back(get_slot_by_id(id));
    }
    return free_slots;
}

// launch multiple slots for parent + child tasks
bool server_context_impl::launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
    GGML_ASSERT(!parent_slot.is_processing());
    GGML_ASSERT(parent_task.is_parent());
    GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

    int id_parent = parent_task.id;

    SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

    // to be called in case of failure to release all launched slots
    auto release_slots = [this, id_parent]() {
        for (auto & slot : slots) {
            if (slot.is_processing() && (
                    slot.task->id == id_parent ||
                    slot.task->id_parent == id_parent
            )) {
                slot.release();
            }
        }
    };

    // launch all child tasks first
    size_t idx = 0;
    GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
    for (auto * slot : child_slots) {
        // keep the state that the child task is about to overwrite
        if (prompt_cache && slot->prompt_save(*prompt_cache)) {
            prompt_cache->update();
        }

        int id_child = parent_task.child_tasks[idx].id;
        if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
            SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
            release_slots();
            return false;
        }
        idx++;
    }

    // finally, launch the parent task
    if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
        release_slots();
        return false;
    }

    return true;
}

// n_tokens_cur: the number of tokens added to the batch for the current slot
void server_context_impl::create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, nano_pos pos_min, nano_pos pos_max) {
    const int id_task = slot.task->id;

    // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
    // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
    {
        const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

        int64_t next = n_tokens_new;
        for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
            --it;
            const auto & cur = **it;

            const bool keep =
                cur.id_task == id_task ||
                it == slot.prompt.checkpoints.begin() ||
                cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                cur.n_tokens + params_base.checkpoint_min_step <= next;

            if (!keep) {
                SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            next = cur.n_tokens;
        }
    }

    while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
        // make room for the new checkpoint, if needed
        const auto & cur = *slot.prompt.checkpoints.front();

        SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

        slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
    }

    // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
    {
        const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
        for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
            if ((*it)->n_tokens == n_tokens_new) {
                SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                it = slot.prompt.checkpoints.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    auto & cur = *ckpt;

    cur.id_task = id_task;

    // [TAG_CHECKPOINTS_FIX_POS_MIN]
    // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
    //       this is not true for SWA models: upstream PR #24411
    cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

    cur.update_tgt(ctx_tgt, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    cur.update_dft(ctx_dft, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    // stash the draft's speculative state with the checkpoint
    common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

    slot.prompt.checkpoints.push_back(std::move(ckpt));

    SLT_TRC(slot,
            "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
            (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
            cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
}

void server_context_impl::process_single_task(server_task && task) {
    switch (task.type) {
        case SERVER_TASK_TYPE_COMPLETION:
            {
                const int id_task = task.id;

                const auto plan = slot_sched.select(get_slot_infos(), task, prompt_cache.get());

                server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                //
                // slot scheduling logic
                //

                if (slot == nullptr) {
                    // if no slot is available, we defer this task for processing later
                    SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                std::vector<server_slot *> child_slots;
                if (task.is_parent()) {
                    // try getting free slots for all child tasks
                    size_t n_child_tasks = task.child_tasks.size();
                    child_slots = get_free_slots(n_child_tasks, slot->id);
                    if (child_slots.size() < n_child_tasks) {
                        SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                }

                // the task is not deferred past this point
                if (plan.update_cache && prompt_cache) {
                    update_prompt_cache(*slot, task);
                }

                const auto donor = find_donor(*slot, task);

                if (task.is_parent()) {
                    if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                        SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                        break; // drop the task
                    }
                } else if (!launch_slot_with_task(*slot, std::move(task))) {
                    SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                    break; // drop the task
                }

                if (donor.id_slot != -1) {
                    const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                    SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                    SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                    slot->id_slot_donor  = donor.id_slot;
                    slot->id_task_donor  = slot_donor.task->id;
                    slot->n_tokens_donor = donor.n_tokens;

                    slot->state = SLOT_STATE_WAIT_OTHER;
                }

                cache_idle_slots();
            } break;
        case SERVER_TASK_TYPE_CANCEL:
            {
                // release slot linked with the task id
                for (auto & slot : slots) {
                    if (slot.task && slot.task->id == task.id_target) {
                        slot.release();
                        break;
                    }
                }
            } break;
        case SERVER_TASK_TYPE_NEXT_RESPONSE:
            {
                // do nothing
            } break;
    }
}


//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    impl->queue_tasks.start_loop();
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

server_context_meta server_context::get_meta() const {
    const char * ftype_name = nano_ftype_name(nano_model_ftype(impl->model_tgt));

    return server_context_meta {
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* slot_n_ctx              */ impl->n_ctx_slot(),

        /* chat_params             */ impl->chat_params,

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ nano_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ nano_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ nano_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ nano_model_n_embd(impl->model_tgt),
        /* model_n_params          */ nano_model_n_params(impl->model_tgt),
        /* model_size              */ nano_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

