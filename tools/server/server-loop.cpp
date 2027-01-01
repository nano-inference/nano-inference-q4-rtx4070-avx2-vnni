#include "server-context-impl.h"

void server_context_impl::iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
    for (int pass = 0; pass < 2; ++pass) {
        for (auto & slot : slots) {
            const bool is_child = slot.is_processing() && slot.task->is_child();
            if (is_child != (pass == 1)) {
                continue;
            }
            try {
                callback(slot);
            } catch (const std::exception & e) {
                SLT_ERR(slot, "got exception: %s\n", e.what());
                send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }
}

void server_context_impl::iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
    for (auto & slot : slots) {
        try {
            callback(*slot);
        } catch (const std::exception & e) {
            SLT_ERR(*slot, "got exception: %s\n", e.what());
            send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
            slot->release();
        }
    }
}

void server_context_impl::abort_all_slots(const std::string & reason) {
    for (auto & slot : slots) {
        if (slot.is_processing()) {
            send_error(slot, reason, ERROR_TYPE_SERVER);
            slot.release();

            // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
            slot.prompt_clear();
        }
    }
}

// @ngxson : for debugging only
int64_t t_pre_decode  = 0;
int64_t t_decode      = 0;
int64_t t_post_decode = 0;
int64_t t_sampl       = 0;
int64_t n_pre_decode  = 0;
int64_t n_decode      = 0;
int64_t n_post_decode = 0;
int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
struct scoped_timer {
    int64_t & t;
    int64_t & n;
    int64_t t_start;
    scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
        t_start = ggml_time_us();
    }
    ~scoped_timer() {
        t += ggml_time_us() - t_start;
        n++;
    }
};
#else
struct scoped_timer {
    scoped_timer(int64_t &, int64_t &) {}
    ~scoped_timer() {}
};
#endif

void server_context_impl::update_slots() {
#ifdef DEBUG_TIMINGS
    static int64_t t_prev = 0;
    int64_t t_start = ggml_time_us();
    if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
        t_prev = t_start;
        SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
        SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
        SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
        SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
        SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
    }
#endif

    // check if all slots are idle
    {
        bool all_idle = true;

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                all_idle = false;
                break;
            }
        }

        if (all_idle) {
            SRV_TRC("%s", "all slots are idle\n");

            return; // skip further processing

        } else {
            SRV_DBG("%s", "posting NEXT_RESPONSE\n");

            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        }
    }

    try {
        scoped_timer t(t_pre_decode, n_pre_decode);
        pre_decode();
    } catch (const std::exception & e) {
        SRV_ERR("pre_decode() failed: %s\n", e.what());
        abort_all_slots("pre_decode() failed: " + std::string(e.what()));

        // the batch is half-built and not rendered, skip now to avoid UB
        return;
    }

    GGML_ASSERT(batch.slot_batched || batch.size() == 0);

    int32_t off_next = 0;
    int32_t n_batch = nano_n_batch(ctx_tgt);
    for (int32_t off = 0; off < batch.size(); off = off_next) {
        const int32_t n_tokens = std::min(n_batch, batch.size() - off);
        try {
            scoped_timer t(t_decode, n_decode);
            // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

            batch.render(off, n_tokens);
            bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
            nano_synchronize(ctx_tgt);
#endif

            if (ok) {
                // move the head of the batch forward with the number of tokens we just processed
                off_next = off + n_tokens;

                // on successful decode, restore the original batch size
                n_batch = nano_n_batch(ctx_tgt);
            } else {
                // try again with the updated n_batch
                continue;
            }
        } catch (const std::exception & e) {
            SRV_ERR("decode() failed: %s\n", e.what());
            abort_all_slots("decode() failed: " + std::string(e.what()));
            break; // stop any further processing
        }

        try {
            scoped_timer t(t_post_decode, n_post_decode);
            post_decode(n_tokens, off);
        } catch (const std::exception & e) {
            SRV_ERR("post_decode() failed: %s\n", e.what());
            abort_all_slots("post_decode() failed: " + std::string(e.what()));
            break; // stop any further processing
        }
    }
}

void server_context_impl::pre_decode() {
    start_waiting_slots();
    // the recomputed tokens of a paused request are decoded by now, it goes on where it was
    iterate(slots, [&](server_slot & slot) {
        if (slot.state == SLOT_STATE_PREEMPTED && slot.prompt.n_tokens() == (int32_t) slot.preempt_tokens.size()) {
            SLT_INF(slot, "recomputed %d tokens, resuming the request\n", slot.prompt.n_tokens());
            slot.state = slot.preempt_state;
            slot.preempt_tokens.clear();
            slot.prompt.checkpoints = std::move(slot.preempt_checkpoints);

            if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                common_speculative_begin(spec.get(), slot.id, slot.get_spec_prompt());
            }

            // to prevent starvation, requests that waited while a request was paused can start again
            queue_tasks.pop_deferred_tasks(slot.id);
        }
    });

    // apply context-shift if needed
    // TODO: simplify and improve
    iterate(slots, [&](server_slot & slot) {
        if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            if (!params_base.ctx_shift) {
                // this check is redundant (for good)
                // we should never get here, because generation should already stopped in process_token()
                send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }

            if (slot.task->is_parent() || slot.task->is_child()) {
                send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }

            // Shift context
            int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

            if (add_bos_token) {
                n_keep += 1;
            }

            n_keep = std::min(slot.n_ctx - 4, n_keep);

            const int n_left    = slot.prompt.n_tokens() - n_keep;
            int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

            // ref: upstream PR #24786
            n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

            SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

            slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
            slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

            // add generated tokens to cache
            // ref: upstream PR #16818
            {
                nano_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                    new_tokens[i - n_discard] = new_tokens[i];
                }

                new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                slot.prompt.clear();
                slot.prompt.tokens.insert(new_tokens);
            }

            slot.truncated = true;
        }
    });

    // start populating the batch for this iteration
    batch.clear();

    // track if given slot can be batched with slots already in the batch
    auto & slot_batched = batch.slot_batched;

    std::vector<server_slot *> generating;
    std::vector<server_slot *> drafting;

    // determine which slots are generating and drafting
    iterate(slots, [&](server_slot & slot) {
        if (slot.state != SLOT_STATE_GENERATING) {
            return;
        }

        // check if we can batch this slot with the previous one
        if (!slot_batched) {
            slot_batched = &slot;
        } else if (!slot_batched->can_batch_with(slot)) {
            return;
        }

        generating.push_back(&slot);

        if (spec) {
            common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

            const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            const int n_draft_max = slot.get_n_draft_max();

            if (n_draft_max > 0) {
                GGML_ASSERT(slot.can_speculate());

                // stale candidates: a replay never reads them, a new draft refills them
                slot.spec_draft_q.clear();

                if (!slot.spec_draft.empty()) {
                    // we have a previous (partial) draft to reuse
                    if (use_ckpt_tgt) {
                        GGML_ASSERT(!slot.spec_ckpt.empty());
                    }
                } else {
                    GGML_ASSERT(slot.spec_i_batch.empty());

                    slot.spec_ckpt.update_pos(
                            slot.prompt.n_tokens(),
                            nano_memory_seq_pos_min(nano_get_memory(ctx_tgt), slot.id),
                            nano_memory_seq_pos_max(nano_get_memory(ctx_tgt), slot.id));

                    if (use_ckpt_dft) {
                        slot.spec_ckpt.update_dft(ctx_dft, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    }

                    const bool spec_reject = slot.use_spec_rejection();

                    common_speculative_get_draft_params(spec.get(), slot.id) = {
                        /* .drafting = */ true,
                        /* .n_max    = */ ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ? std::min(n_draft_max, (int) nano_n_rs_seq(ctx_tgt)) : n_draft_max,
                        /* .pos0     = */ slot.prompt.tokens.pos_next(),
                        /* .id_last  = */ slot.sampled,
                        /* .prompt   = */ &slot.get_spec_prompt(),
                        /* .result   = */ &slot.spec_draft,
                        /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                        /* .temp     = */ slot.task->params.sampling.temp,
                        /* .seed     = */ slot.task->params.sampling.seed,
                    };

                    drafting.push_back(&slot);
                }
            }
        }
    });

    // generate the actual drafts (if any)
    if (!drafting.empty()) {
        common_speculative_draft(spec.get());
    }

    // make checkpoints if needed
    iterate(drafting, [&](server_slot & slot) {
        auto & draft = slot.spec_draft;
        auto & ckpt  = slot.spec_ckpt;

        if (server_tape * tape = server_tape::get(); tape && tape->replays() && !tape->only_text) {
            tape->next();
            draft = tape->draft;
            slot.spec_draft_q.clear();
        }

        slot.stats.n_draft_tokens += draft.size();

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

        if (ctx_dft) {
            if (use_ckpt_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            }

            if (!nano_memory_seq_rm(nano_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                GGML_ABORT("failed to remove sequence %d\n", slot.id);
            }
        }

        if (!draft.empty()) {
            const bool use_ckpt_tgt = needs_spec_ckpt(draft.size());

            const bool use_ckpt_dft =
               (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > nano_n_rs_seq(ctx_dft));

            if (use_ckpt_tgt) {
                //const int64_t t_start = ggml_time_us();

                ckpt.update_tgt(ctx_tgt, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                //const int64_t t_total = ggml_time_us() - t_start;
                //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                        ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                        (float) ckpt.size() / 1024 / 1024,
                        (float) ckpt.data_dft.size() / 1024 / 1024);
            }

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
        }
    });

    // update the batch with the sampled/drafted tokens
    iterate(generating, [&](server_slot & slot) {
        slot.handle_last_sampled_token(batch);
    });

    // process in chunks of params.n_batch
    int32_t n_batch  = nano_n_batch(ctx_tgt);
    int32_t n_ubatch = nano_n_ubatch(ctx_tgt);

    // next, batch any pending prompts without exceeding n_batch
    if (params_base.cont_batching || batch.size() == 0) {
        bool add_ok = true; // false means the batch is full, skip remaining slots

        iterate(slots, [&](server_slot & slot) {
            if (!add_ok || batch.size() >= n_batch) {
                return; // batch is full, skip remaining slots
            }

            if (!slot.is_processing()) {
                return;
            }

            // check if we can batch this slot with the previous one
            if (slot_batched && !slot_batched->can_batch_with(slot)) {
                return;
            }

            // check if this is a child slot, or a slot that waits for a donor
            if (slot.state == SLOT_STATE_WAIT_OTHER) {
                if (slot.id_slot_donor == -1) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                }
                return;
            }

            // paused because the KV cache was full: recompute the tokens it had, then go on where it was
            if (slot.state == SLOT_STATE_PREEMPTED) {
                if (!slot_sched.can_resume(get_slot_infos(), slot.id, n_slot_release, (int32_t) nano_n_ctx(ctx_tgt))) {
                    return;
                }

                // the recomputed tokens are not counted as prompt tokens again, they must not change the prompt timings and metrics
                while (slot.prompt.n_tokens() < (int32_t) slot.preempt_tokens.size() && batch.size() < n_batch) {
                    const nano_token cur_tok = slot.preempt_tokens[slot.prompt.n_tokens()];
                    add_ok &= batch.add(slot.id, cur_tok, slot.prompt.tokens.pos_next(), false, /* is_prompt = */ false);
                    slot.prompt.tokens.push_back(cur_tok);
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
                return;
            }

            // this slot still has a prompt to be processed
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                const auto & input_tokens = slot.task->tokens;

                // used to determine the number of tokens added to the batch for the current slot
                const auto n_tokens_prev = batch.size();

                // TODO: maybe move branch to outside of this loop in the future
                if (slot.state == SLOT_STATE_STARTED) {
                    slot.stats.update_prompt_start();

                    slot.state = SLOT_STATE_PROCESSING_PROMPT;

                    SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                            slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                    // print prompt tokens (for debugging)
                    /*if (1) {
                        // first 16 tokens (avoid flooding logs)
                        for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                            SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                        }
                    } else {
                        // all
                        for (int i = 0; i < (int) input_tokens.size(); i++) {
                            SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                        }
                    }*/

                    // keep track how many tokens we can reuse from the previous state
                    int n_past = 0;

                    // empty prompt passed -> release the slot and send empty response
                    if (input_tokens.empty()) {
                        SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                        slot.print_timings();
                        send_final_response(slot);
                        slot.release();

                        return;
                    }

                    // TODO: support memory-less logits computation
                    if (slot.task->need_logits() && !nano_get_memory(ctx_tgt)) {
                        send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                        slot.release();
                        return;
                    }

                    if (slot.task->n_tokens() >= slot.n_ctx) {
                        send_error(slot,
                                   string_format("request (%d tokens) exceeds the available context size (%d "
                                                 "tokens), try increasing it",
                                                 slot.task->n_tokens(), slot.n_ctx),
                                   ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                        slot.release();
                        return;
                    }

                    if (slot.task->params.cache_prompt) {
                        // reuse any previously computed tokens that are common with the new prompt
                        n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                        const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                            // a shared cell cannot be shifted, it would move for the other slot too
                            const bool can_cache_reuse =
                                nano_memory_can_shift(nano_get_memory(ctx_tgt)) &&
                                !slot.shares_cells;

                            if (!can_cache_reuse && n_cache_reuse > 0) {
                                SLT_WRN(slot, "cache reuse is not supported%s - ignoring n_cache_reuse = %d\n",
                                        slot.shares_cells ? " for a prompt shared with another slot" : "", n_cache_reuse);
                            }

                            // reuse chunks from the cached prompt by shifting their KV cache in the new position
                            if (can_cache_reuse && n_cache_reuse > 0) {
                                size_t head_c = n_past; // cache
                                size_t head_p = n_past; // current prompt

                                SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                while (head_c < slot.prompt.tokens.size() &&
                                       head_p < input_tokens.size()) {

                                    size_t n_match = 0;
                                    while (head_c + n_match < slot.prompt.tokens.size() &&
                                           head_p + n_match < input_tokens.size()       &&
                                           slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                        n_match++;
                                    }

                                    if (n_match >= (size_t) n_cache_reuse) {
                                        SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                        //for (size_t i = head_p; i < head_p + n_match; i++) {
                                        //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                        //}

                                        const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                        slot.mem.seq_rm (slot.id, head_p, head_c);
                                        slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                        for (size_t i = 0; i < n_match; i++) {
                                            slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                            n_past++;
                                        }

                                        head_c += n_match;
                                        head_p += n_match;
                                    } else {
                                        head_c += 1;
                                    }
                                }

                                SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                            }
                        } else {
                            // if we don't cache the prompt, we have to remove all previous tokens
                            n_past = 0;
                        }

                        nano_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                        // number of cached tokens shared with the new prompt, before any checkpoint is restored
                        const int n_prefix = n_past;

                        // ref: upstream PR #24110
                        const bool has_new_tokens = (n_past < slot.task->n_tokens());

                        if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                            const auto pos_min = nano_memory_seq_pos_min(nano_get_memory(ctx_tgt), slot.id);
                            if (pos_min == -1) {
                                SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: upstream PR #13833");
                            }

                            // when the prompt prefix does not match, print the tokens around the mismatch
                            // this is useful for debugging prompt caching
                            if (slots_debug) {
                                const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                std::stringstream ss0;
                                std::stringstream ss1;

                                std::stringstream st0;
                                std::stringstream st1;

                                ss0 << "old: ... ";
                                ss1 << "new: ... ";

                                for (int i = np0; i < np1; i++) {
                                    if (i == n_past) {
                                        ss0 << " | ";
                                        ss1 << " | ";
                                    }

                                    {
                                        const auto token = slot.prompt.tokens[i];
                                        const auto piece = common_token_to_piece(ctx_tgt, token);
                                        ss0 << piece;
                                        st0 << std::setw(8) << token;
                                    }

                                    {
                                        const auto token = slot.task->tokens[i];
                                        const auto piece = common_token_to_piece(ctx_tgt, token);
                                        ss1 << piece;
                                        st1 << std::setw(8) << token;
                                    }
                                }

                                SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                SLT_WRN(slot, "%s\n", st0.str().c_str());
                                SLT_WRN(slot, "%s\n", st1.str().c_str());
                            }

                            auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                            if (reuse.ckpt) {
                                const auto & cur = *reuse.ckpt;

                                // restore the context checkpoint
                                if (!cur.load_tgt(ctx_tgt, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                    !cur.load_dft(ctx_dft, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                    if (cur.id_task != -1) {
                                        GGML_ABORT("failed to restore context checkpoint\n");
                                    }
                                    // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                    SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                    reuse = {};
                                } else {
                                    // restore the draft's speculative state
                                    common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                    SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                }
                            }

                            if (reuse.n_past == 0 && !reuse.ckpt) {
                                SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                        "upstream PR #13194");
                            }

                            pos_next = reuse.pos_next;
                            n_past   = reuse.n_past;
                        }

                        {
                            // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                const auto & cur = **it;
                                if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                    SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                    it = slot.prompt.checkpoints.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                        }

                    // [TAG_PROMPT_LOGITS]
                    if (n_past == slot.task->n_tokens() && n_past > 0) {
                        SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                        n_past--;
                        SLT_WRN(slot, "n_past was set to %d\n", n_past);
                    }

                    slot.stats.n_prompt_cached    = n_past;
                    slot.stats.n_prompt_processed = 0;

                    slot.prompt.tokens.keep_first(n_past);

                    // this is to signal the client that the request has started processing
                    if (slot.task->params.stream) {
                        if (slot.task->params.return_progress) {
                            // send initial 0% progress update if needed
                            send_partial_response(slot, {}, true);
                        } else {
                            // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                            send_partial_response(slot, {}, false, true);
                        }
                    }
                } // end of SLOT_STATE_STARTED

                // note: the prompt timing is advanced in post_decode(), so it does not cover
                //       the tokens added to the batch below
                slot.print_timings_pp();

                // truncate any tokens that are beyond n_past for this slot
                const nano_pos p0 = slot.prompt.tokens.pos_next();

                SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                slot.mem.seq_rm(slot.id, p0, -1);

                if (p0 == 0) {
                    slot.shares_cells = false;
                }

                bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                // make checkpoints only for completion tasks
                do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                // make a checkpoint of the parts of the memory that cannot be rolled back.
                // checkpoints are created only if:
                // - the model does not support partial sequence removal
                // - the model uses SWA (and we are not using `swa_full`)
                // - the model supports partial sequence removal but only up to a fixed bound
                do_checkpoint = do_checkpoint && (
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                        n_swa > 0);

                const auto & spans = slot.task->params.message_spans;
                const auto last_user_pos = spans.last_user_message_pos();

                // add prompt tokens for processing in the current batch
                while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                    // get next token to process
                    nano_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                    if (cur_tok == NANO_TOKEN_NULL) {
                        break; // end of text chunk
                    }

                    // a waiting slot copies the state from here in the next iteration
                    if (slot.prompt.n_tokens() == slot.n_tokens_split) {
                        break;
                    }

                    add_ok &= batch.add(slot.id,
                        cur_tok,
                        /* pos       = */ slot.prompt.tokens.pos_next(),
                        /* output    = */ false,
                        /* is_prompt = */ true);
                    slot.prompt.tokens.push_back(cur_tok);

                    // break at the last user message, or at user messages at least min step past the last checkpoint
                    if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                        const auto pos = slot.prompt.n_tokens();
                        const auto & checkpoints = slot.prompt.checkpoints;

                        if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                            break;
                        }
                    }

                    // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                    // create checkpoints that many tokens before the end of the prompt:
                    //  - 4 + n_ubatch
                    //  - 4
                    // ref: upstream PR #20288
                    if (do_checkpoint) {
                        static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                        bool should_break = false;
                        for (int offset : checkpoint_offsets) {
                            const int n_last = std::min(n_batch, offset);
                            if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                should_break = true;
                                break;
                            }
                        }
                        if (should_break) {
                            break;
                        }
                    }
                }

                // the number of tokens added to the batch for the current slot
                const auto n_tokens_cur = batch.size() - n_tokens_prev;

                const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                const bool is_user_start = spans.is_user_start(n_tokens_start);
                const bool is_last_user_message = n_tokens_start == last_user_pos;

                // entire prompt has been processed
                if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                    slot.state = SLOT_STATE_DONE_PROMPT;

                    GGML_ASSERT(batch.size() > 0);

                    // extract the logits only for the last token
                    batch.set_output(batch.size() - 1, true);

                    slot.stats.n_gen = 0;
                    slot.i_batch     = batch.size() - 1;

                    slot.init_sampler();
                } else {
                    // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                    // message or we are near the end of the prompt
                    if (!is_user_start && !near_prompt_end) {
                        do_checkpoint = false;
                    }
                }

                const auto pos_min = nano_memory_seq_pos_min(nano_get_memory(ctx_tgt), slot.id);
                const auto pos_max = nano_memory_seq_pos_max(nano_get_memory(ctx_tgt), slot.id);

                // nothing to checkpoint yet
                // TODO: is this check needed?
                if (do_checkpoint && pos_min < 0) {
                    do_checkpoint = false;
                }

                // no need to create checkpoints that are too close together, unless it's the last user message
                do_checkpoint = do_checkpoint && (
                        slot.prompt.checkpoints.empty() ||
                        is_last_user_message || near_prompt_end ||
                        n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                // note: we create the checkpoint before calling nano_decode(), so the current batch is not
                //       yet processed and therefore it is not part of the checkpoint.
                if (do_checkpoint) {
                    create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                }
            }

            if (!slot_batched) {
                slot_batched = &slot;
            }
        });
    }
}

// the KV cache is full: pause the request that the scheduler picks so that the others can go on
// the batch entries from `off` on are not decoded yet, the ones of the paused request are dropped
// returns false when no request can be paused to make room
bool server_context_impl::preempt_slot(int32_t off) {
    GGML_ASSERT(off >= 0 && off < batch.size());

    // tokens of each slot in the batch that are not decoded yet
    std::vector<int32_t> n_undecoded;
    for (const auto & slot : slots) {
        n_undecoded.push_back((int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.end(), [&](const auto & t) { return t.id_slot == slot.id; }));
    }

    const int id_victim = slot_sched.select_preempt_victim(get_slot_infos(), batch.tokens[off].id_slot, n_undecoded);
    if (id_victim < 0) {
        return false;
    }

    server_slot * victim = get_slot_by_id(id_victim);

    // the entries of the victim that are not decoded yet and sit before batch index i
    const auto n_removed_before = [&](int32_t i) {
        return (int32_t) std::count_if(batch.tokens.begin() + off, batch.tokens.begin() + std::max(i, off),
                [&](const auto & t) { return t.id_slot == victim->id; });
    };

    // fix the batch index of the other slots, then drop the entries of the victim
    victim->i_batch = -1;

    for (auto & slot : slots) {
        if (slot.i_batch >= 0) {
            slot.i_batch -= n_removed_before(slot.i_batch);
        }
        for (auto & i : slot.spec_i_batch) {
            i -= n_removed_before(i);
        }
    }

    const int32_t n_removed = n_removed_before(batch.size());
    batch.remove_slot(victim->id, off);

    victim->prompt.tokens.keep_first(victim->prompt.n_tokens() - n_removed);

    // the drafts were in the entries removed above, they are made again after resuming
    if (victim->can_speculate()) {
        victim->spec_draft.clear();
        victim->spec_draft_q.clear();
        victim->spec_i_batch.clear();
        victim->spec_ckpt.clear();
        victim->spec_is_replay = false;
    }

    if (victim->state != SLOT_STATE_PREEMPTED) {
        victim->preempt_tokens = victim->prompt.tokens.get_text_tokens();
        victim->preempt_checkpoints = std::move(victim->prompt.checkpoints);
        victim->preempt_state  = victim->state == SLOT_STATE_GENERATING ? SLOT_STATE_GENERATING : SLOT_STATE_PROCESSING_PROMPT;
    }

    // cells shared with another slot (see copy_prefix_to) stay with it, only the cells of this request are freed
    // prompt_clear() ends the sharing, the recompute fills cells of its own
    victim->prompt_clear();
    victim->state         = SLOT_STATE_PREEMPTED;
    victim->preempt_epoch = n_slot_release;

    return true;
}

// returns true = success ; false = retry with smaller batch size
// throw std::runtime_error on fatal error
bool server_context_impl::decode(int32_t & n_batch, int32_t off) {
    SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

    if (batch.size() == 0) {
        SRV_WRN("%s", "no tokens to decode\n");

        if (++n_empty_consecutive > 3) {
            GGML_ABORT("fatal error - please provide logs and repro in %s\n", "upstream PR #20277");
        }

        return true; // nothing to decode
    } else {
        n_empty_consecutive = 0;
    }

    bool has_output = false;
    for (int i = off; i < off + batch.view.size(); ++i) {
        has_output |= batch.tokens[i].output;
    }

    const bool skip_sampled_logits = std::none_of(slots.begin(), slots.end(), [](const server_slot & slot) {
        return slot.is_processing() && (slot.task->params.sampling.n_probs > 0 || slot.task->params.post_sampling_probs);
    });
    nano_set_backend_sampling_skip_logits(ctx_tgt, skip_sampled_logits);

    int ret = nano_process(ctx_tgt, NANO_PROCESS_TYPE_DECODE, batch.view.get());

    if (ret != 0) {
        // a failing batch is retried in halves, so with a single token the one at `off` is the one that cannot
        // get a cell and no smaller batch can fit: make room by pausing a request.
        // A smaller batch splits the drafts of a slot, which is not supported, so with speculative decoding
        // a request is paused at the first failure
        // TODO: should a request be paused before n_batch is halved down to 1?
        if (ret == 1 && params_base.kv_unified_preempt && params_base.kv_unified && (n_batch == 1 || spec)) {
            // idle slots keep their cells until the next task, free them before pausing a running request
            if (try_clear_idle_slots() || preempt_slot(off)) {
                return false; // retry, cells were freed
            }
        }

        {
            std::string err;

            if (n_batch == 1 && ret == 1) {
                // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                //       need to remove the tokens from the current batch too
                err = "Context size has been exceeded.";
            }

            if (ret == -1) {
                err = "Invalid input batch.";
            }

            if (ret < -1) {
                // TODO: update slot state based on nano_memory_seq_pos_min() and nano_memory_seq_pos_max()
                err = "Compute error.";
            }

            // TODO: handle ret == 2 (abort) when we start aborting

            if (!err.empty()) {
                SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                for (auto & slot : slots) {
                    if (slot.is_processing()) {
                        send_error(slot, err);
                        slot.release();

                        // note: it's complicated to keep track of how much of the current batch has been
                        //       processed before the error occurred, so we simply clear the entire context
                        slot.prompt_clear();
                    }
                }

                // stop, do not retry with smaller batch size
                throw std::runtime_error(err);
            }
        }

        // retry with half the batch size to try to find a free slot in the KV cache
        if (!try_clear_idle_slots()) {
            n_batch /= 2;
        }

        SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

        return false; // retry with the updated n_batch
    }

    // Queue drafter feature injection while ctx_tgt finishes on GPU (ordered by ev_layer_inp_written)
    if (spec) {
        const bool ok = common_speculative_process(spec.get(), batch.view);

        if (!ok) {
            SRV_ERR("%s", "failed to process speculative batch\n");

            // TODO: handle error
            throw std::runtime_error("failed to process speculative batch");
        }
    }
    if (has_output) {
        nano_synchronize(ctx_tgt);
    }
    prompt_stats_post_decode(off, batch.view.size(), has_output);

    // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
    for (auto & slot : slots) {
        if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
            std::vector<server_slot *> children;
            for (auto & other : slots) {
                if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                    children.push_back(&other);
                }
            }

            // all children slots should already launched by launch_slots_with_parent_task()
            // copy state to the child slots
            for (auto & child : children) {
                SLT_TRC(slot, " - copying state to child %d\n", child->id);

                GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);

                slot.copy_state_to(*child);
                child->state = SLOT_STATE_DONE_PROMPT;
            }
        }
    }

    return true;
}

void server_context_impl::post_decode(int32_t n_batch_tokens, int32_t off) {
    // for checking if a given batch index is inside the current sub-batch
    auto is_inside_view = [&](int32_t idx) {
        return idx >= off && idx < off + n_batch_tokens;
    };

    // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
    // so for now we will throw an error in this case: upstream issue #24840
    iterate(slots, [&](server_slot & slot) {
        for (auto & i : slot.spec_i_batch) {
            if (!is_inside_view(i)) {
                throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
            }
        }
    });

    auto accept_special_token = [&](server_slot & slot, nano_token token) {
        return params_base.special ||
            slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
    };

    iterate(slots, [&](server_slot & slot) {
        // optionally send prompt processing progress
        if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
            if (slot.task->params.stream && slot.task->params.return_progress) {
                send_partial_response(slot, {}, true);
            }
        }

        if (!is_inside_view(slot.i_batch)) {
            // the required token not in this sub-batch, skip
            return;
        }

        if (slot.state == SLOT_STATE_DONE_PROMPT) {
            GGML_ASSERT(slot.task->need_sampling());

            // prompt evaluated for next-token prediction
            slot.state = SLOT_STATE_GENERATING;

            if (slot.can_speculate()) {
                common_speculative_begin(spec.get(), slot.id, slot.get_spec_prompt());
            }
        } else if (slot.state != SLOT_STATE_GENERATING) {
            return;
        }

        if (slot.can_speculate() && !slot.spec_draft.empty()) {
            return; // sample using speculative decoding
        }

        // shifted according to the current sub-batch
        const int tok_idx = slot.i_batch - off;

        nano_token id;
        {
            scoped_timer timer(t_sampl, n_sampl);
            id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
        }

        if (server_tape * tape = server_tape::get()) {
            if (slot.stats.n_gen == 0) {
                tape->begin_request();
            }
            if (tape->replays() && tape->only_text) {
                id = tape->take(id);
            } else if (tape->replays()) {
                // the draft of this round was empty, or it is the first token of the request
                if (tape->tokens.empty()) {
                    tape->next();
                }
                id = tape->tokens.front();
                tape->tokens.clear();
            } else {
                tape->write({}, { id });
            }
        }

        slot.i_batch = -1;

        common_sampler_accept(slot.smpl.get(), id, true);

        // here we have synchronized the nano_context (due to the sampling above), so we can do time measurement
        const int64_t t_now = ggml_time_us();

        slot.stats.n_gen += 1;

        if (slot.stats.n_gen == 1) {
            slot.stats.update_prompt_last();
            slot.t_print_last = t_now;
            slot.n_gen_last = 0;
        }

        slot.stats.update_gen_last();

        completion_token_output result;
        result.tok          = id;
        result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
        result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

        if (slot.task->params.sampling.n_probs > 0) {
            populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
        }

        if (!process_token(result, slot)) {
            // release slot because of stop condition
            slot.print_timings();
            send_final_response(slot);
            slot.release();

            return;
        }

        slot.print_timings_tg();
    });

    // speculative decoding - main model sample and accept
    iterate(slots, [&](server_slot & slot) {
        if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
            return;
        }

        // save the original draft size
        const size_t n_draft = slot.spec_draft.size();

        GGML_ASSERT(n_draft > 0);

        // batch indices of the draft tokens, used to get the token probabilities below
        auto spec_i_batch = std::move(slot.spec_i_batch);

        // verify and try to accept the draft
        {
            const bool use_ckpt_tgt = needs_spec_ckpt(n_draft);
            common_sampler_ptr smpl_save(use_ckpt_tgt ? common_sampler_clone(slot.smpl.get()) : nullptr);

            GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
            GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
            const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

            // drafters that fill no distribution fall back here
            const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();
            server_tape * tape = server_tape::get();
            GGML_ASSERT(!tape || !use_ckpt_tgt);

            std::vector<nano_token> accepted;
            if (tape && tape->replays() && tape->only_text) {
                accepted = server_accept_text(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, *tape);
            } else if (tape && tape->replays()) {
                accepted = server_accept_tape(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, tape->tokens);
                tape->tokens.clear();
            } else if (!synth_probs.empty()) {
                // synthetic acceptance replaces verification entirely, so it comes first
                accepted = server_sample_and_accept_synth(
                        slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                        synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
            } else if (slot.spec_is_replay) {
                accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
            } else if (use_rejection) {
                accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
            } else {
                accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
            }

            GGML_ASSERT(accepted.size() >= 1);

            if (tape && !tape->replays()) {
                tape->write(slot.spec_draft, accepted);
            }

            const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

            // check for partial draft acceptance
            if (n_rollback > 0) {
                if (use_ckpt_tgt) {
                    if (trace > 0) {
                        SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                    }

                    // partial acceptance is not supported by the context -> truncate the draft and restore the state
                    slot.spec_is_replay = true;
                    slot.spec_draft = std::move(accepted);

                    const auto & ckpt = slot.spec_ckpt;

                    SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                    GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                    if (slot.ctx_dft) {
                        GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    }

                    slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                    slot.prompt.tokens.keep_first(ckpt.n_tokens);
                    common_sampler_copy(smpl_save.get(), slot.smpl.get());

                    return;
                }
            }

            if (trace > 0) {
                SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
            }

            common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

            slot.spec_draft = std::move(accepted);
        }

        const auto ids = std::move(slot.spec_draft);

        size_t n_accepted = ids.size() - 1;
        if (slot.spec_is_replay && n_accepted > 0) {
            n_accepted--;
        }
        slot.spec_is_replay = false;

        slot.stats.update_gen_last();

        // update how many tokens out of those tested were accepted
        slot.stats.n_draft_accepted += n_accepted;
        slot.stats.n_draft_verif_steps += 1;

        auto & n_accepted_per_pos = slot.n_accepted_per_pos;
        if (n_accepted_per_pos.empty()) {
            n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
        }
        for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
            n_accepted_per_pos[i]++;
        }

        // add accepted tokens to the prompt
        slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
        slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

        slot.sampled = ids.back(); // last accepted token
        SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

        slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);

        for (size_t i = 0; i < ids.size(); ++i) {
            completion_token_output result;

            result.tok          = ids[i];
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // set later

            // post_sampling_probs is not supported with speculative decoding
            if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
            }

            slot.stats.n_gen += 1;

            if (!process_token(result, slot)) {
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }
        }

        slot.print_timings_tg();

        SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
    });
}

