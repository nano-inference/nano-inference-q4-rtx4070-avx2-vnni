#include "common/speculative/speculative.h"
#include "common/cli/common.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

static nano_tokens brute_force_copy(
        const nano_tokens & hist,
        nano_token          id_last,
        int32_t             min_match,
        int32_t             n_max,
        int32_t             max_visits = 48) {
    constexpr int32_t KEY_LEN        = 5;
    constexpr int32_t MAX_MATCH_SCAN = 128;
    constexpr int32_t AGREE_MIN_LEN  = 8;

    const int32_t H = (int32_t) hist.size();
    if (H < KEY_LEN - 1 || n_max <= 0) {
        return {};
    }
    auto tok_at = [&](int32_t idx) -> nano_token {
        return idx < H ? hist[(size_t) idx] : id_last;
    };

    int32_t best_len = 0, best_pos = -1;
    int32_t second_len = 0, second_pos = -1;
    int32_t visits = 0;

    for (int32_t p = H - 1; p >= KEY_LEN - 1 && visits < max_visits; --p) {
        bool match5 = true;
        for (int32_t k = 0; k < KEY_LEN; ++k) {
            if (hist[(size_t) (p - 4 + k)] != tok_at(H - 4 + k)) {
                match5 = false;
                break;
            }
        }
        if (!match5) {
            continue;
        }
        ++visits;
        int32_t len = KEY_LEN;
        while (len < MAX_MATCH_SCAN && p - len >= 0 && H - len >= 0 &&
               hist[(size_t) (p - len)] == tok_at(H - len)) {
            ++len;
        }
        if (len > best_len) {
            second_len = best_len;
            second_pos = best_pos;
            best_len   = len;
            best_pos   = p;
        } else if (len > second_len) {
            second_len = len;
            second_pos = p;
        }
    }

    if (best_len < min_match || best_pos < 0) {
        return {};
    }
    if (second_len >= AGREE_MIN_LEN && best_len < 2 * second_len &&
        second_pos >= 0 && tok_at(second_pos + 1) != tok_at(best_pos + 1)) {
        return {};
    }

    const int32_t n_copy = std::min<int32_t>(n_max, H - best_pos);
    nano_tokens out;
    for (int32_t i = 0; i < n_copy; ++i) {
        out.push_back(tok_at(best_pos + 1 + i));
    }
    return out;
}

static nano_tokens run_draft(
        common_speculative * spec,
        const nano_tokens &  prompt,
        nano_token           id_last,
        int32_t              n_max_override = -1,
        std::vector<std::vector<nano_token_data>> * q = nullptr) {
    nano_tokens out;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp = {};
    dp.drafting = true;
    dp.n_max    = n_max_override;
    dp.pos0     = (nano_pos) prompt.size();
    dp.id_last  = id_last;
    dp.prompt   = &prompt;
    dp.result   = &out;
    dp.result_q = q;
    common_speculative_draft(spec);
    return out;
}

int main() {
    common_params_speculative params;
    params.types = common_speculative_types_from_names({ "context-copy" });
    params.context_copy.min_match  = 15;
    params.context_copy.n_max      = 7;
    params.context_copy.max_visits = 48;
    assert(params.types.size() == 1 && params.types[0] == COMMON_SPECULATIVE_TYPE_CONTEXT_COPY);
    assert(common_speculative_n_max(&params) == 7);

    common_speculative_ptr spec(common_speculative_init(params, 2));
    assert(spec != nullptr);

    // 1. Short match (< 15) must abstain
    {
        nano_tokens prompt;
        for (int i = 0; i < 100; ++i) prompt.push_back(1000 + i);
        for (int i = 0; i < 10; ++i) prompt.push_back(1020 + i); // 11-token match with id_last
        common_speculative_begin(spec.get(), 0, prompt);
        std::vector<std::vector<nano_token_data>> q(1);
        auto got = run_draft(spec.get(), prompt, 1030, -1, &q);
        assert(got.empty());
    }

    // 2. Second-best agreement rule
    {
        nano_tokens prompt;
        // Occurrence A (older): tokens 10..29 followed by 999
        for (int i = 10; i < 30; ++i) prompt.push_back(i);
        prompt.push_back(999);
        for (int i = 0; i < 50; ++i) prompt.push_back(500 + i);
        // Occurrence B (newer): same 20 tokens 10..29 followed by 888 (disagrees)
        for (int i = 10; i < 30; ++i) prompt.push_back(i);
        prompt.push_back(888);
        for (int i = 0; i < 50; ++i) prompt.push_back(600 + i);
        // Suffix matching 20 tokens (10..29): tied best=20, second=20, disagree -> abstain
        for (int i = 10; i < 29; ++i) prompt.push_back(i);
        common_speculative_begin(spec.get(), 0, prompt);
        auto got_disagree = run_draft(spec.get(), prompt, 29);
        assert(got_disagree.empty());

        // Make occurrence B agree on next token (999) -> must draft 999, 600..
        prompt[20 + 1 + 50 + 20] = 999;
        common_speculative_begin(spec.get(), 0, prompt);
        std::vector<std::vector<nano_token_data>> q(2);
        auto got_agree = run_draft(spec.get(), prompt, 29, -1, &q);
        assert(got_agree.size() == 7);
        assert(got_agree[0] == 999);
        assert(got_agree[1] == 600);
        assert(q.empty());

        // Dominant match >= 2 * second_len (20 vs 8) must draft even if disagreeing
        nano_tokens dom;
        for (int i = 100; i < 120; ++i) dom.push_back(i);
        dom.push_back(777); // followed by 777
        for (int i = 0; i < 30; ++i) dom.push_back(2000 + i);
        for (int i = 112; i < 120; ++i) dom.push_back(i); // only 8-token match
        dom.push_back(888); // disagrees
        for (int i = 0; i < 30; ++i) dom.push_back(3000 + i);
        for (int i = 100; i < 119; ++i) dom.push_back(i); // 20-token suffix matching dom[0..19]
        common_speculative_begin(spec.get(), 0, dom);
        auto got_dom = run_draft(spec.get(), dom, 119, 4);
        assert(got_dom.size() == 4);
        assert(got_dom[0] == 777);
        assert(got_dom[1] == 2000);
    }

    // 3. Exact brute-force parity across 2,500 tokens including repeats, incremental appends, rollbacks, and switches
    {
        std::mt19937 rng(12345);
        nano_tokens hist;
        hist.reserve(2500);
        for (int step = 0; step < 2500; ++step) {
            if (step > 40 && (rng() % 5) == 0) {
                const int src = (int) (rng() % (step - 32));
                const int len = 5 + (int) (rng() % 28);
                for (int k = 0; k < len && step < 2500; ++k, ++step) {
                    hist.push_back(hist[(size_t) (src + k)]);
                }
                --step;
            } else {
                hist.push_back((nano_token) (rng() % 64));
            }
        }

        common_speculative_begin(spec.get(), 0, {});
        nano_tokens cur;
        int n_hits = 0;
        for (size_t i = 0; i + 1 < hist.size(); ++i) {
            cur.push_back(hist[i]);
            if (i % 7 == 0 && i > 10) {
                const auto got = run_draft(spec.get(), cur, hist[i + 1]);
                const auto ref = brute_force_copy(cur, hist[i + 1], 15, 7, 48);
                assert(got == ref);
                if (!got.empty()) ++n_hits;
            }
        }
        assert(n_hits > 10);
        (void) n_hits;

        // Rollback test: truncate back and append different tokens
        cur.resize(120);
        for (int i = 0; i < 40; ++i) cur.push_back(9000 + i);
        for (int i = 0; i < 18; ++i) cur.push_back(9005 + i);
        const auto got_rb = run_draft(spec.get(), cur, 9023);
        const auto ref_rb = brute_force_copy(cur, 9023, 15, 7, 48);
        assert(got_rb == ref_rb && got_rb.size() == 7 && got_rb[0] == 9024);

        // Switch to completely different conversation
        nano_tokens other;
        for (int i = 0; i < 200; ++i) other.push_back(50000 + i);
        for (int i = 0; i < 19; ++i) other.push_back(50010 + i);
        const auto got_sw = run_draft(spec.get(), other, 50029);
        const auto ref_sw = brute_force_copy(other, 50029, 15, 7, 48);
        assert(got_sw == ref_sw && got_sw.size() == 7 && got_sw[0] == 50030);
    }

    // 4. Scale and latency check at 400,000 tokens
    {
        std::mt19937 rng(99);
        nano_tokens big;
        big.reserve(400000);
        for (int i = 0; i < 400000; ++i) {
            big.push_back((nano_token) (rng() % 50000));
        }
        // Plant a far 24-token block at position 5000 and query at end
        for (int i = 0; i < 23; ++i) {
            big[(size_t) (400000 - 23 + i)] = big[(size_t) (5000 + i)];
        }
        const nano_token query_last = big[5023];

        const auto t0 = std::chrono::steady_clock::now();
        common_speculative_begin(spec.get(), 0, big);
        const auto t1 = std::chrono::steady_clock::now();
        const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto t2 = std::chrono::steady_clock::now();
        nano_tokens got;
        for (int r = 0; r < 100; ++r) {
            got = run_draft(spec.get(), big, query_last);
        }
        const auto t3 = std::chrono::steady_clock::now();
        const double lookup_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / 100.0;

        assert(got.size() == 7);
        for (int i = 0; i < 7; ++i) {
            assert(got[(size_t) i] == big[(size_t) (5024 + i)]);
        }
        std::printf("test-context-copy: 400k build=%.2f ms, lookup=%.2f us/round, PASS\n", build_ms, lookup_us);
        assert(build_ms < 200.0);
        assert(lookup_us < 100.0);
    }

    std::printf("test-context-copy: ALL PASS\n");
    return 0;
}
