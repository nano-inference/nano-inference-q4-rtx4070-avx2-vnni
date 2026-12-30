#pragma once

#include "server-context.h"
#include <atomic>
#include <thread>
#include "server-chat.h"
#include "server-common.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-slot-sched.h"

#include "build-info.h"
#include "common.h"
#include "nano.h"
#include "nano-ext.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <sstream>
#include <utility>
#include <fstream>

// fix problem with std::min and std::max

constexpr int HTTP_POLLING_SECONDS = 1;

static inline common_speculative_output_limits server_output_limits(const common_params & params) {
    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static inline std::vector<nano_token> server_accept_replay(
        common_sampler * smpl,
        nano_context * ctx,
        const std::vector<int32_t> & idxs,
        const nano_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<nano_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const nano_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// tape of the rounds of a server, to compare two builds with the same work
// NANO_SPEC_TAPE names the file: the first server writes it, the next ones get the same requests and repeat its drafts and tokens
// a round is one line: the draft tokens, a bar, the accepted tokens. A line with # starts a request
// NANO_SPEC_TAPE_TEXT=1 repeats only the text: the drafts are new and are accepted as far as they match it, to compare ways to draft
struct server_tape {
    std::ofstream out;
    std::ifstream in;
    nano_tokens draft;
    nano_tokens tokens;
    const bool only_text = std::getenv("NANO_SPEC_TAPE_TEXT") != nullptr;
    size_t n_taken = 0; // of tokens, which has the text of the request if only_text
    size_t n_same  = 0; // taken tokens that the model samples too

    explicit server_tape(const char * path) : in(path) {
        if (!in) {
            out.open(path);
            GGML_ASSERT(out && "cannot write the tape");
        }
    }

    bool replays() const {
        return in.is_open();
    }

    void begin_request() {
        if (!replays()) {
            out << '#' << std::endl;
        } else if (only_text) {
            nano_tokens text;
            for (std::string line; std::getline(in, line) && (line != "#" || text.empty()); ) {
                if (line != "#") {
                    parse(line);
                    text.insert(text.end(), tokens.begin(), tokens.end());
                }
            }
            GGML_ASSERT(!text.empty() && "the tape ended before the requests");
            tokens  = std::move(text);
            n_taken = 0;
            n_same  = 0;
        }
    }

    // the next token of the text, the sampled one after its end: the last draft can reach past it
    nano_token take(nano_token sampled) {
        if (n_taken == tokens.size()) {
            return sampled;
        }
        n_same += sampled == tokens[n_taken];
        if (n_taken + 1 == tokens.size()) {
            LOG_INF("tape: the model samples %zu of the %zu tokens of the text\n", n_same, tokens.size());
        }
        return tokens[n_taken++];
    }

    void next() {
        std::string line;
        do {
            GGML_ASSERT(std::getline(in, line) && "the tape ended before the requests");
        } while (line == "#");
        parse(line);
    }

    void parse(const std::string & line) {
        draft.clear();
        tokens.clear();
        std::istringstream words(line);
        std::string word;
        for (nano_tokens * to = &draft; words >> word; ) {
            if (word == "|") {
                to = &tokens;
            } else {
                to->push_back(std::stoi(word));
            }
        }
        GGML_ASSERT(!tokens.empty());
    }

    void write(const nano_tokens & draft, const nano_tokens & tokens) {
        for (const nano_token id : draft) {
            out << id << ' ';
        }
        out << '|';
        for (const nano_token id : tokens) {
            out << ' ' << id;
        }
        out << std::endl;
    }

    static server_tape * get() {
        static const char * path = std::getenv("NANO_SPEC_TAPE");
        static std::unique_ptr<server_tape> tape(path ? new server_tape(path) : nullptr);
        return tape.get();
    }
};

// sample as usual, then take the tokens of the tape
static inline nano_tokens server_accept_tape(common_sampler * smpl, nano_context * ctx, const std::vector<int32_t> & idxs, const nano_tokens & tokens) {
    GGML_ASSERT(tokens.size() <= idxs.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, tokens[i], true);
    }
    return tokens;
}

// sample as usual, then take the text of the tape up to the first token that the draft does not have
static inline nano_tokens server_accept_text(common_sampler * smpl, nano_context * ctx, const std::vector<int32_t> & idxs, const nano_tokens & draft, server_tape & tape) {
    nano_tokens result;
    for (size_t i = 0; i < idxs.size(); ++i) {
        const nano_token id = tape.take(common_sampler_sample(smpl, ctx, idxs[i]));
        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        if (i == draft.size() || id != draft[i]) {
            break;
        }
    }
    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static inline std::vector<nano_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        nano_context * ctx,
        const std::vector<int32_t> & idxs,
        const nano_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<nano_token> result;
    result.reserve(idxs.size());

    const nano_vocab * vocab = nano_model_get_vocab(nano_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const nano_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !nano_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const nano_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}
