#pragma once

#include "server-slot.h"

struct server_context_impl {
    friend struct server_context;
    friend struct server_routes;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    nano_model * model_tgt = nullptr;

    const nano_vocab * vocab = nullptr;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_context_impl() = default;

    ~server_context_impl() {
        destroy();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr nano_init;

    nano_context * ctx_tgt = nullptr;

    bool logits_on_demand = false; // see nano_set_logits_on_demand()

    server_batch batch;

    nano_model   * model_dft = nullptr;
    nano_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // true if one of the contexts cannot take back n_draft tokens, then both go back to the checkpoint
    bool needs_spec_ckpt(size_t n_draft) const {
        const auto needs_ckpt = [&](const nano_context * ctx, common_context_seq_rm_type type) {
            return type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || (type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > nano_n_rs_seq(ctx));
        };
        return needs_ckpt(ctx_tgt, ctx_tgt_seq_rm_type) || (ctx_dft != nullptr && needs_ckpt(ctx_dft, ctx_dft_seq_rm_type));
    }

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to nano_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: NANO_TRACE
    int slots_debug = 0;  // env: NANO_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: NANO_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    // lifecycle, tasks & checkpoints (server-context.cpp)
    void destroy();
    bool load_model(common_params & params);
    bool init();

    server_slot * get_slot_by_id(int id_slot);
    std::vector<server_slot_info> get_slot_infos() const;
    static bool can_share_task(const server_task & task);
    server_slot_donor find_donor(const server_slot & slot, const server_task & task);
    void start_waiting_slots();
    void cache_idle_slots(int32_t id_slot_keep = -1);
    void update_prompt_cache(server_slot & slot, const server_task & task);
    bool try_clear_idle_slots();
    bool launch_slot_with_task(server_slot & slot, server_task && task);
    bool process_token(completion_token_output & result, server_slot & slot);
    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const;

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);
    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);
    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0);
    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false);
    void send_final_response(server_slot & slot);

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot);
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task);
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, nano_pos pos_min, nano_pos pos_max);
    void process_single_task(server_task && task);

    // core inference decode loop (server-loop.cpp)
    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback);
    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback);
    void abort_all_slots(const std::string & reason);
    void update_slots();
    void pre_decode();
    bool preempt_slot(int32_t off);
    bool decode(int32_t & n_batch, int32_t off);
    void post_decode(int32_t n_batch_tokens, int32_t off);

    // context size of a single slot, capped by the training context of the model
    int n_ctx_slot() const {
        return std::min((int) nano_n_ctx_seq(ctx_tgt), nano_model_n_ctx_train(model_tgt));
    }

    // update slot prompt stats (timings.prompt_n and prompt_ms)
    void prompt_stats_post_decode(int32_t off, int32_t n_tokens, bool /*has_output*/) {
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            if (t.is_prompt) {
                auto & slot = slots[t.id_slot];
                if (slot.stats.is_set()) {
                    slot.stats.n_prompt_processed++;
                    slot.stats.set_prompt_last(t_now);
                }
            }
        }
    }
};
