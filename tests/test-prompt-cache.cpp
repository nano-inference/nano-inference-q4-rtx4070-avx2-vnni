#include "server-slot-sched.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <vector>

static constexpr size_t KiB = 1024ull;

static void check(bool cond, const char * msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

static server_prompt make_prompt(int32_t prefix_id, size_t n_tokens, uint32_t n_reuses = 0) {
    server_prompt p;
    nano_tokens toks;
    toks.reserve(n_tokens);
    // Distinct prefix namespace followed by deterministic payload tokens
    if (n_tokens > 0) {
        toks.push_back(100000 + prefix_id);
    }
    for (size_t i = 1; i < n_tokens; ++i) {
        toks.push_back((nano_token) ((prefix_id * 1000003u + i) % 90000u + 1u));
    }
    p.tokens = server_tokens(toks);
    p.n_reuses = n_reuses;
    return p;
}

static bool has_prefix_id(const server_prompt_cache & cache, int32_t prefix_id) {
    for (const auto & st : cache.states) {
        if (st.prompt.n_tokens() > 0 && st.prompt.tokens[0] == 100000 + prefix_id) {
            return true;
        }
    }
    return false;
}

static bool has_exact_prompt(const server_prompt_cache & cache, int32_t prefix_id, int32_t n_tokens) {
    for (const auto & st : cache.states) {
        if (st.prompt.n_tokens() == n_tokens && st.prompt.tokens[0] == 100000 + prefix_id) {
            return true;
        }
    }
    return false;
}

static server_prompt_cache make_cache_bytes(size_t limit_bytes, size_t limit_tokens = 0) {
    server_prompt_cache c(0, limit_tokens);
    c.limit_size = limit_bytes;
    return c;
}

static void test_protects_long_prefix_from_short_eviction() {
    auto cache = make_cache_bytes(600 * KiB);
    auto p_long  = make_prompt(1, 40000, 2);
    auto p_short1 = make_prompt(2, 500, 0);
    auto p_short2 = make_prompt(3, 500, 0);

    CHECK(cache.alloc(p_long, 499 * KiB, 0) != nullptr);
    CHECK(cache.alloc(p_short1, 89 * KiB, 0) != nullptr);
    CHECK(cache.states.size() == 2);

    // Cache holds 588 KiB; adding 89 KiB must evict p_short1, not p_long.
    CHECK(cache.alloc(p_short2, 89 * KiB, 0) != nullptr);
    CHECK(has_prefix_id(cache, 1));
    CHECK(!has_prefix_id(cache, 2));
    CHECK(has_prefix_id(cache, 3));
    CHECK(cache.size() <= 600 * KiB);
    std::printf("[PASS] test_protects_long_prefix_from_short_eviction\n");
}

static void test_admission_blocks_thrashing_by_tiny_one_off() {
    auto cache = make_cache_bytes(550 * KiB);
    auto p_long = make_prompt(1, 40000, 2);
    auto p_tiny = make_prompt(2, 300, 0);

    CHECK(cache.alloc(p_long, 499 * KiB, 0) != nullptr);
    // Tiny one-off has far lower utility density than 40k reused prefix -> rejected.
    CHECK(cache.alloc(p_tiny, 89 * KiB, 0) == nullptr);
    CHECK(cache.states.size() == 1);
    CHECK(has_prefix_id(cache, 1));
    CHECK(!has_prefix_id(cache, 2));
    std::printf("[PASS] test_admission_blocks_thrashing_by_tiny_one_off\n");
}

static void test_decay_prevents_starvation() {
    auto cache = make_cache_bytes(600 * KiB);
    auto p_abandoned = make_prompt(1, 40000, 0);
    auto p_active    = make_prompt(2, 15000, 2);

    CHECK(cache.alloc(p_abandoned, 499 * KiB, 0) != nullptr);
    // Initially the 40k abandoned prompt outranks a fresh 15k entry if age=0.
    // Advance epochs via repeated dummy lookups/refresh attempts to simulate idle abandonment.
    for (int i = 0; i < 64; ++i) {
        auto p_probe = make_prompt(100 + i, 200, 0);
        (void) cache.alloc(p_probe, 120 * KiB, 0);
    }

    CHECK(has_prefix_id(cache, 1));
    // After 64 epochs (4 half-lives), p_abandoned decayed by 16x and must yield to active 15k session.
    CHECK(cache.alloc(p_active, 250 * KiB, 0) != nullptr);
    CHECK(!has_prefix_id(cache, 1));
    CHECK(has_prefix_id(cache, 2));
    CHECK(cache.size() <= 600 * KiB);
    std::printf("[PASS] test_decay_prevents_starvation\n");
}

static void test_equal_utility_evicts_oldest() {
    auto cache = make_cache_bytes(200 * KiB);
    auto p1 = make_prompt(1, 1000, 0);
    auto p2 = make_prompt(2, 1000, 0);
    auto p3 = make_prompt(3, 1000, 0);

    // Manually align epochs to test deterministic tie-breaking by oldest last_access_epoch.
    CHECK(cache.alloc(p1, 90 * KiB, 0) != nullptr);
    CHECK(cache.alloc(p2, 90 * KiB, 0) != nullptr);
    cache.states.front().last_access_epoch = 10;
    cache.states.back().last_access_epoch  = 10;
    // Equal utility, equal epoch; make p1 strictly older epoch with same age behavior via update().
    cache.states.front().last_access_epoch = 5;
    cache.states.back().last_access_epoch  = 10;
    cache.access_epoch = 10;

    // Adding p3 must evict p1 (older epoch = 5, lower decayed utility).
    CHECK(cache.alloc(p3, 90 * KiB, 0) != nullptr);
    CHECK(!has_prefix_id(cache, 1));
    CHECK(has_prefix_id(cache, 2));
    CHECK(has_prefix_id(cache, 3));

    // Also test exact equal-utility tie-break inside update() directly.
    auto cache2 = make_cache_bytes(200 * KiB);
    auto q1 = make_prompt(11, 1000, 0);
    auto q2 = make_prompt(12, 1000, 0);
    CHECK(cache2.alloc(q1, 90 * KiB, 0) != nullptr);
    CHECK(cache2.alloc(q2, 90 * KiB, 0) != nullptr);
    cache2.limit_size = 100 * KiB;
    cache2.update();
    CHECK(!has_prefix_id(cache2, 11));
    CHECK(has_prefix_id(cache2, 12));
    std::printf("[PASS] test_equal_utility_evicts_oldest\n");
}

static void test_obsolete_prefix_reuse_inheritance_and_atomic_rejection() {
    auto cache = make_cache_bytes(550 * KiB);
    auto p_long = make_prompt(1, 40000, 4);
    CHECK(cache.alloc(p_long, 499 * KiB, 0) != nullptr);

    // Extending cached prefix inherits n_reuses=4.
    auto p_long_ext = make_prompt(1, 41000, 0);
    auto * st_ext = cache.alloc(p_long_ext, 509 * KiB, 0);
    CHECK(st_ext != nullptr);
    CHECK(st_ext->prompt.n_reuses == 4);
    CHECK(cache.states.size() == 1);
    CHECK(has_exact_prompt(cache, 1, 41000));

    // Now test atomic rejection: obsolete prefix must NOT be erased if admission fails.
    auto cache2 = make_cache_bytes(550 * KiB);
    auto p_big   = make_prompt(10, 40000, 4);
    auto p_small = make_prompt(20, 1000, 0);
    CHECK(cache2.alloc(p_big, 499 * KiB, 0) != nullptr);
    CHECK(cache2.alloc(p_small, 40 * KiB, 0) != nullptr);

    auto p_small_ext = make_prompt(20, 1500, 0);
    // Replacing 40 KiB with 80 KiB would need to evict p_big (499 KiB) -> rejected atomically!
    CHECK(cache2.alloc(p_small_ext, 80 * KiB, 0) == nullptr);
    CHECK(cache2.states.size() == 2);
    CHECK(has_exact_prompt(cache2, 10, 40000));
    CHECK(has_exact_prompt(cache2, 20, 1000));
    std::printf("[PASS] test_obsolete_prefix_reuse_inheritance_and_atomic_rejection\n");
}

static void test_update_evicts_lowest_utility_under_size_and_token_limits() {
    // Size limit eviction
    auto cache = make_cache_bytes(1000 * KiB);
    CHECK(cache.alloc(make_prompt(1, 500, 0), 100 * KiB, 0) != nullptr);
    CHECK(cache.alloc(make_prompt(2, 40000, 3), 400 * KiB, 0) != nullptr);
    CHECK(cache.alloc(make_prompt(3, 800, 0), 100 * KiB, 0) != nullptr);

    cache.limit_size = 550 * KiB;
    cache.update();
    CHECK(cache.size() <= 550 * KiB);
    CHECK(has_prefix_id(cache, 2));
    CHECK(!has_prefix_id(cache, 1));

    // Token limit eviction
    auto cache_tok = make_cache_bytes(0, 42000);
    CHECK(cache_tok.alloc(make_prompt(1, 500, 0), 100 * KiB, 0) != nullptr);
    CHECK(cache_tok.alloc(make_prompt(2, 40000, 3), 100 * KiB, 0) != nullptr);
    CHECK(cache_tok.alloc(make_prompt(3, 2000, 0), 100 * KiB, 0) != nullptr);

    cache_tok.update();
    CHECK(cache_tok.n_tokens() <= 42000);
    CHECK(has_prefix_id(cache_tok, 2));
    CHECK(!has_prefix_id(cache_tok, 1));
    std::printf("[PASS] test_update_evicts_lowest_utility_under_size_and_token_limits\n");
}

// Mirror of legacy FIFO eviction policy for apples-to-apples simulation comparison
struct fifo_prompt_cache {
    size_t limit_size = 0;
    std::list<server_prompt_cache_state> states;

    size_t size() const {
        size_t res = 0;
        for (const auto & s : states) {
            res += s.size();
        }
        return res;
    }

    size_t load_prefix_tokens(const server_tokens & toks, server_prompt & out_prompt) {
        size_t best_lcp = 0;
        float  best_keep = -1.0f;
        auto it_best = states.end();
        for (auto it = states.begin(); it != states.end(); ++it) {
            const size_t lcp = it->prompt.tokens.get_common_prefix(toks);
            const float f_keep = float(lcp) / it->prompt.tokens.size();
            if (lcp > best_lcp && f_keep >= 0.25f && (f_keep > best_keep || lcp - best_lcp >= it->prompt.tokens.size() - lcp)) {
                best_lcp = lcp;
                best_keep = f_keep;
                it_best = it;
            }
        }
        if (it_best != states.end()) {
            out_prompt = std::move(it_best->prompt);
            states.erase(it_best);
            return best_lcp;
        }
        return 0;
    }

    void save(const server_prompt & prompt, size_t n_bytes) {
        for (auto it = states.begin(); it != states.end(); ++it) {
            if (it->prompt.tokens.get_common_prefix(prompt.tokens) == (size_t) prompt.tokens.size()) {
                return;
            }
        }
        if (n_bytes > limit_size) {
            return;
        }
        for (auto it = states.begin(); it != states.end();) {
            if (it->prompt.tokens.get_common_prefix(prompt.tokens) == (size_t) it->prompt.tokens.size()) {
                it = states.erase(it);
            } else {
                ++it;
            }
        }
        while (!states.empty() && size() + n_bytes > limit_size) {
            states.pop_front();
        }
        common_state_data main_data(n_bytes);
        states.push_back({ prompt.clone(), { std::move(main_data), {} }, 0 });
    }
};

static size_t marconi_sim_load(server_prompt_cache & cache, const server_tokens & toks, server_prompt & out_prompt) {
    int lcp = 0;
    float f_keep = -1.0f;
    server_prompt empty;
    auto it_found = cache.find_better(empty, toks, lcp, f_keep);
    if (it_found == cache.states.end()) {
        return 0;
    }
    auto it_mut = cache.states.erase(it_found, it_found);
    ++cache.access_epoch;
    it_mut->prompt.n_reuses += 1;
    out_prompt = std::move(it_mut->prompt);
    cache.states.erase(it_mut);
    return (size_t) lcp;
}

static void test_multi_agent_trace_beats_fifo() {
    constexpr size_t BUDGET = 2048 * KiB;
    auto bytes_for_tokens = [](size_t n_tokens) -> size_t {
        // Scaled model mirroring fixed GDN state (~80 KiB) + linear KV bytes (~12 B/tok)
        return 80 * KiB + n_tokens * 12;
    };

    server_prompt_cache marconi = make_cache_bytes(BUDGET);
    fifo_prompt_cache   fifo{ BUDGET, {} };

    size_t marconi_saved_tokens = 0;
    size_t fifo_saved_tokens    = 0;
    size_t total_prompt_tokens  = 0;

    // 200-request deterministic trace: 2 long agent sessions (30k & 40k tokens)
    // interleaved with bursts of 300..800-token one-off queries (20 one-offs per agent turn pair).
    int32_t next_oneoff_id = 1000;
    for (int i = 0; i < 200; ++i) {
        server_prompt req;
        const int phase = i % 22;
        if (phase == 0) {
            req = make_prompt(1, 30000);
        } else if (phase == 1) {
            req = make_prompt(2, 40000);
        } else {
            const size_t len = 300 + (size_t) ((i * 137) % 501);
            req = make_prompt(next_oneoff_id++, len);
        }
        total_prompt_tokens += (size_t) req.n_tokens();
        const size_t req_bytes = bytes_for_tokens((size_t) req.n_tokens());

        server_prompt m_loaded;
        const size_t m_hit = marconi_sim_load(marconi, req.tokens, m_loaded);
        marconi_saved_tokens += m_hit;
        req.n_reuses = (m_hit > 0) ? m_loaded.n_reuses : 0;
        (void) marconi.alloc(req, req_bytes, 0);

        server_prompt f_loaded;
        const size_t f_hit = fifo.load_prefix_tokens(req.tokens, f_loaded);
        fifo_saved_tokens += f_hit;
        fifo.save(req, req_bytes);
    }

    const double ratio = (double) marconi_saved_tokens / (double) std::max<size_t>(1, fifo_saved_tokens);
    std::printf(
        "[INFO] multi-agent trace (200 reqs, %zu total prompt tok): FIFO saved=%zu tok | Marconi saved=%zu tok (%.2fx)\n",
        total_prompt_tokens, fifo_saved_tokens, marconi_saved_tokens, ratio
    );
    CHECK(marconi_saved_tokens > 2 * fifo_saved_tokens);
    std::printf("[PASS] test_multi_agent_trace_beats_fifo\n");
}

static server_prompt make_branched_prompt(int32_t branch_id, size_t shared_len, size_t total_len, uint32_t n_reuses = 0) {
    server_prompt p;
    nano_tokens toks;
    toks.reserve(total_len);
    const size_t n_shared = std::min(shared_len, total_len);
    for (size_t i = 0; i < n_shared; ++i) {
        toks.push_back((nano_token) ((i * 2654435761u) % 90000u + 1u));
    }
    for (size_t i = n_shared; i < total_len; ++i) {
        toks.push_back((nano_token) ((branch_id * 1000003u + i) % 90000u + 100001u));
    }
    p.tokens = server_tokens(toks);
    p.n_reuses = n_reuses;
    return p;
}

static void test_take_better_prevents_self_eviction_on_ping_pong() {
    auto cache = make_cache_bytes(2048 * KiB);
    auto p_a     = make_branched_prompt(1, 17700, 112182, 0);
    auto p_b     = make_branched_prompt(2, 17700, 108578, 0);
    auto p_a_ext = make_branched_prompt(1, 17700, 116000, 0);
    auto p_b_ext = make_branched_prompt(2, 17700, 110000, 0);

    CHECK(cache.alloc(p_a, 1972 * KiB, 0) != nullptr);
    CHECK(cache.size() == 1972 * KiB);

    // Swap 1: outgoing slot holds Session B (108,578 tok), incoming extends Session A (116,000 tok).
    // Taking Session A before saving Session B avoids evicting Session A under the 2,048 KiB limit.
    int lcp_best = 0;
    auto taken_a = cache.take_better(p_b, p_a_ext.tokens, lcp_best);
    CHECK(taken_a.size() == 1);
    CHECK(lcp_best == 112182);
    CHECK(taken_a.front().prompt.n_tokens() == 112182);
    CHECK(cache.size() == 0);

    CHECK(cache.alloc(p_b, 1915 * KiB, 0) != nullptr);
    CHECK(cache.states.size() == 1);
    CHECK(taken_a.size() == 1);
    CHECK(taken_a.front().prompt.n_tokens() == 112182);
    taken_a.clear();

    // Swap 2: outgoing slot holds Session A (112,182 tok), incoming extends Session B (110,000 tok).
    auto taken_b = cache.take_better(p_a, p_b_ext.tokens, lcp_best);
    CHECK(taken_b.size() == 1);
    CHECK(lcp_best == 108578);
    CHECK(taken_b.front().prompt.n_tokens() == 108578);
    CHECK(cache.size() == 0);

    CHECK(cache.alloc(p_a, 1972 * KiB, 0) != nullptr);
    CHECK(cache.states.size() == 1);
    CHECK(cache.size() == 1972 * KiB);

    // Returning an unrestored entry and calling update() must enforce the size budget cleanly.
    cache.return_taken(taken_b);
    CHECK(taken_b.empty());
    cache.update();
    CHECK(cache.size() <= 2048 * KiB);
    std::printf("[PASS] test_take_better_prevents_self_eviction_on_ping_pong\n");
}

static void test_outgoing_prefix_covered_by_taken() {
    auto cache = make_cache_bytes(2048 * KiB);
    auto p_full     = make_branched_prompt(1, 10000, 100000, 1);
    auto p_outgoing = make_branched_prompt(1, 10000, 10000, 0);
    auto p_incoming = make_branched_prompt(1, 10000, 101000, 0);

    CHECK(cache.alloc(p_full, 1500 * KiB, 0) != nullptr);

    int lcp_best = 0;
    auto taken = cache.take_better(p_outgoing, p_incoming.tokens, lcp_best);
    CHECK(taken.size() == 1);
    CHECK(lcp_best == 100000);
    CHECK(taken.front().prompt.tokens.get_common_prefix(p_outgoing.tokens) == (size_t) p_outgoing.tokens.size());
    std::printf("[PASS] test_outgoing_prefix_covered_by_taken\n");
}

int main() {
    test_protects_long_prefix_from_short_eviction();
    test_admission_blocks_thrashing_by_tiny_one_off();
    test_decay_prevents_starvation();
    test_equal_utility_evicts_oldest();
    test_obsolete_prefix_reuse_inheritance_and_atomic_rejection();
    test_update_evicts_lowest_utility_under_size_and_token_limits();
    test_multi_agent_trace_beats_fifo();
    test_take_better_prevents_self_eviction_on_ping_pong();
    test_outgoing_prefix_covered_by_taken();
    std::printf("ALL test-prompt-cache tests PASSED\n");
    return 0;
}
