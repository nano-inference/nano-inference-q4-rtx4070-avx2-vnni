#include "server-slot-sched.h"

#include "common.h"
#include "nano.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, nano_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const nano_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

// lcp: the tokens that a saved prompt of n_tokens shares with the new one
// it must share more than the best prompt so far, and keep a larger part of its own tokens or gain more tokens than it drops
static bool is_better_match(size_t lcp, size_t n_tokens, size_t lcp_best, float f_keep_best) {
    const float f_keep = float(lcp) / n_tokens;

    return lcp > lcp_best && f_keep >= 0.25f && (f_keep > f_keep_best || lcp - lcp_best >= n_tokens - lcp);
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

// Marconi FLOPs-per-byte utility constants (see BIB-048, BIB-018)
static constexpr double MARCONI_QUAD_SCALE      = 131072.0;
static constexpr double MARCONI_DECAY_HALF_LIFE = 16.0;

double server_prompt_cache::marconi_work(size_t n_tokens) {
    const double L = (double) n_tokens;
    return L * (1.0 + L / MARCONI_QUAD_SCALE);
}

double server_prompt_cache::marconi_utility(size_t n_tokens, size_t n_bytes, uint32_t n_reuses, uint64_t age) {
    const double work    = marconi_work(n_tokens);
    const double freq    = 1.0 + std::log2(1.0 + (double) n_reuses);
    const double recency = std::exp2(-(double) age / MARCONI_DECAY_HALF_LIFE);
    return (work * freq * recency) / (double) std::max<size_t>(1, n_bytes);
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    ++access_epoch;

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const size_t cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (size_t) prompt.tokens.size()) {
            it->last_access_epoch = access_epoch;
            SRV_TRC("%s", " - prompt is already in the cache, refreshing access epoch\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // collect any cached prompts that are fully contained in the current prompt (defer erase until admission succeeds)
    using state_iter = std::list<server_prompt_cache_state>::iterator;
    std::vector<state_iter> obsolete_iters;
    size_t obsolete_size = 0;
    uint32_t eff_reuses = prompt.n_reuses;

    for (auto it = states.begin(); it != states.end(); ++it) {
        const size_t len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (size_t) it->prompt.tokens.size()) {
            obsolete_iters.push_back(it);
            obsolete_size += it->size();
            eff_reuses = std::max(eff_reuses, it->prompt.n_reuses);
        }
    }

    // Marconi admission and victim selection (atomic: rejected admission leaves existing entries untouched)
    std::vector<state_iter> victim_iters;
    if (limit_size > 0) {
        const size_t cur_size = size();
        const size_t size_after_obsolete = cur_size >= obsolete_size ? cur_size - obsolete_size : 0;
        if (size_after_obsolete + state_size_new > limit_size) {
            const size_t needed = size_after_obsolete + state_size_new - limit_size;
            const double u_new = marconi_utility(prompt.n_tokens(), state_size_new, eff_reuses, 0);

            struct victim_candidate {
                state_iter it;
                size_t     bytes;
                double     utility;
                uint64_t   last_access_epoch;
            };

            std::vector<victim_candidate> candidates;
            candidates.reserve(states.size());
            for (auto it = states.begin(); it != states.end(); ++it) {
                const bool is_obsolete = std::find(obsolete_iters.begin(), obsolete_iters.end(), it) != obsolete_iters.end();
                if (is_obsolete) {
                    continue;
                }
                const uint64_t age = access_epoch >= it->last_access_epoch ? access_epoch - it->last_access_epoch : 0;
                const size_t entry_bytes = it->size();
                candidates.push_back({
                    it,
                    entry_bytes,
                    marconi_utility(it->prompt.n_tokens(), entry_bytes, it->prompt.n_reuses, age),
                    it->last_access_epoch,
                });
            }

            std::sort(candidates.begin(), candidates.end(), [](const victim_candidate & a, const victim_candidate & b) {
                if (a.utility != b.utility) {
                    return a.utility < b.utility;
                }
                return a.last_access_epoch < b.last_access_epoch;
            });

            size_t victim_bytes = 0;
            double victim_weighted_u = 0.0;
            for (const auto & c : candidates) {
                victim_iters.push_back(c.it);
                victim_bytes += c.bytes;
                victim_weighted_u += c.utility * (double) c.bytes;
                if (victim_bytes >= needed) {
                    break;
                }
            }

            const double victim_utility_density = victim_weighted_u / (double) std::max<size_t>(1, victim_bytes);
            if (u_new < victim_utility_density) {
                SRV_TRC(" - marconi admission rejected (tokens=%d, size=%.3f MiB, reuses=%u, u=%.6g < victim_u=%.6g)\n",
                        prompt.n_tokens(), state_size_new / (1024.0 * 1024.0), eff_reuses, u_new, victim_utility_density);
                return nullptr;
            }
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // allocate before erasing so an OOM failure preserves the cache
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    for (auto it : obsolete_iters) {
        SRV_TRC(" - removing obsolete cached prompt with length %d (reuses=%u)\n",
                it->prompt.n_tokens(), it->prompt.n_reuses);
        states.erase(it);
    }

    for (auto it : victim_iters) {
        const uint64_t age = access_epoch >= it->last_access_epoch ? access_epoch - it->last_access_epoch : 0;
        const double u = marconi_utility(it->prompt.n_tokens(), it->size(), it->prompt.n_reuses, age);
        SRV_WRN(" - making room for prompt cache entry, evicting marconi victim (tokens = %d, size = %.3f MiB, reuses = %u, u = %.6g)\n",
                it->prompt.n_tokens(), it->size() / (1024.0 * 1024.0), it->prompt.n_reuses, u);
        states.erase(it);
    }

    server_prompt cloned = prompt.clone();
    cloned.n_reuses = eff_reuses;

    states.push_back({
        /*.prompt            =*/ std::move(cloned),
        /*.data              =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
        /*.last_access_epoch =*/ access_epoch,
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::select_victim() {
    auto it_victim = states.end();
    double u_victim = 0.0;
    uint64_t epoch_victim = 0;

    for (auto it = states.begin(); it != states.end(); ++it) {
        const uint64_t age = access_epoch >= it->last_access_epoch ? access_epoch - it->last_access_epoch : 0;
        const double u = marconi_utility(it->prompt.n_tokens(), it->size(), it->prompt.n_reuses, age);

        if (it_victim == states.end() || u < u_victim || (u == u_victim && it->last_access_epoch < epoch_victim)) {
            it_victim = it;
            u_victim = u;
            epoch_victim = it->last_access_epoch;
        }
    }

    return it_victim;
}

void server_prompt_cache::pop_victim() {
    auto it = select_victim();
    if (it != states.end()) {
        states.erase(it);
    }
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, int & lcp, float & f_keep_best) const {
    const bool is_empty = prompt.tokens.empty();

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        if (is_better_match(lcp_cur, it->prompt.tokens.size(), lcp, f_keep_best)) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new) const {
    int lcp = 0;
    float f_keep = -1.0f;
    return find_better(prompt, tokens_new, lcp, f_keep) != states.cend();
}

std::list<server_prompt_cache_state> server_prompt_cache::take_better(const server_prompt & prompt, const server_tokens & tokens_new, int & lcp_best) {
    std::list<server_prompt_cache_state> res;

    lcp_best = 0;
    float f_keep_best = -1.0f;
    auto it_found = find_better(prompt, tokens_new, lcp_best, f_keep_best);
    if (it_found == states.cend()) {
        return res;
    }

    // an empty erase gives a mutable iterator to the same entry
    const auto it_best = states.erase(it_found, it_found);
    res.splice(res.end(), states, it_best);
    return res;
}

bool server_prompt_cache::restore(server_prompt & prompt, std::list<server_prompt_cache_state> & entry, int lcp_best, nano_context * ctx_tgt, nano_context * ctx_dft, int32_t id_slot) {
    if (entry.empty()) {
        return true;
    }

    auto it_best = entry.begin();
    const int64_t t_start = ggml_time_us();

    const bool has_draft_state = !it_best->data.drft.empty();
    if (has_draft_state != (ctx_dft != nullptr)) {
        SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
        entry.clear();
        return true;
    }

    {
        const auto & data = it_best->data.main;

        const size_t size = data.size();
        const size_t n = nano_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
        if (n != size) {
            SRV_ERR("failed to restore state with size %zu\n", size);

            return false;
        }
    }

    {
        const auto & data = it_best->data.drft;

        if (ctx_dft) {
            const size_t size = data.size();
            const size_t n = nano_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_WRN("failed to restore state with size %zu\n", size);

                return false;
            }
        }
    }

    SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

    // the whole cached prompt is a prefix of the new one
    if (lcp_best == (int) it_best->prompt.tokens.size()) {
        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
    }

    ++access_epoch;
    it_best->prompt.n_reuses += 1;

    prompt = std::move(it_best->prompt);

    entry.clear();

    SRV_TRC("slot %d: prompt cache restore took %.2f ms (reuses=%u)\n",
            id_slot, (ggml_time_us() - t_start) / 1000.0, prompt.n_reuses);

    return true;
}

void server_prompt_cache::return_taken(std::list<server_prompt_cache_state> & entry) {
    if (!entry.empty()) {
        states.splice(states.end(), entry);
    }
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, nano_context * ctx_tgt, nano_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;
    auto taken = take_better(prompt, tokens_new, lcp_best);
    if (taken.empty()) {
        return true;
    }

    const bool ok = restore(prompt, taken, lcp_best, ctx_tgt, ctx_dft, id_slot);
    if (!ok) {
        return_taken(taken);
    }

    return ok;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            auto it_victim = select_victim();
            const uint64_t age = access_epoch >= it_victim->last_access_epoch ? access_epoch - it_victim->last_access_epoch : 0;
            const double u = marconi_utility(it_victim->prompt.n_tokens(), it_victim->size(), it_victim->prompt.n_reuses, age);
            SRV_WRN(" - cache size limit reached, evicting marconi victim (tokens = %d, size = %.3f MiB, reuses = %u, u = %.6g)\n",
                    it_victim->prompt.n_tokens(), it_victim->size() / (1024.0 * 1024.0), it_victim->prompt.n_reuses, u);

            states.erase(it_victim);
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            auto it_victim = select_victim();
            const uint64_t age = access_epoch >= it_victim->last_access_epoch ? access_epoch - it_victim->last_access_epoch : 0;
            const double u = marconi_utility(it_victim->prompt.n_tokens(), it_victim->size(), it_victim->prompt.n_reuses, age);
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, evicting marconi victim (tokens = %d, size = %.3f MiB, reuses = %u, u = %.6g)\n",
                    limit_tokens, limit_tokens_cur, it_victim->prompt.n_tokens(), it_victim->size() / (1024.0 * 1024.0), it_victim->prompt.n_reuses, u);

            states.erase(it_victim);
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        const uint64_t age = access_epoch >= state.last_access_epoch ? access_epoch - state.last_access_epoch : 0;
        const double u = marconi_utility(state.prompt.n_tokens(), state.size(), state.prompt.n_reuses, age);
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, reuses: %u, u: %.6g, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(),
                state.prompt.n_reuses, u, state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused) {
            return {};
        }
    }

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    if (prompt_cache == nullptr) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens);

    return { ret->id, update_cache };
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child()) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return true;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
