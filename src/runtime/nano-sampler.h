#pragma once

#include "nano.h"

#include <vector>

struct nano_vocab;
struct nano_grammar;

// sampler chain

struct nano_sampler_chain {
    nano_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        nano_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for nano_sampler_sample to avoid repeated allocations
    std::vector<nano_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t nano_sampler_backend_n_nodes(const nano_sampler * sampler);
void nano_sampler_backend_begin(nano_sampler * sampler);

// the backend samplers with inputs keep the tensors of the last graph only
bool nano_sampler_backend_has_inputs(const nano_sampler * sampler);

struct nano_sampler_input_snapshot {
    const nano_sampler *       sampler;
    std::vector<ggml_tensor *> tensors;
};

// Save and restore per-graph backend input tensor pointers so cached decode
// graphs can reuse sampler chains that carry inputs (dist, penalties, logit_bias).
void nano_sampler_backend_save_inputs   (const nano_sampler * sampler, std::vector<nano_sampler_input_snapshot> & out);
void nano_sampler_backend_restore_inputs(      nano_sampler * sampler, const std::vector<nano_sampler_input_snapshot> & in);

// the type of a sampler: its name is no help, it changes when the sampler runs on a backend
bool    nano_sampler_is_greedy(const nano_sampler * sampler);
int32_t nano_sampler_get_top_k(const nano_sampler * sampler); // -1 for any other sampler

struct nano_sampler * nano_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<nano_token>> & seq_breakers);
