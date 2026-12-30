#include "speculative.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "nano.h"
#include "log.h"
#include "common.h"
#include "sampling.h"
#include "nano-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)

static const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-dflash2", COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
};

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// DFlash2 drafter: injects target hidden features into draft KV cache and walks the selector lattice
struct common_speculative_impl_dflash2 {
    const common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    const uint32_t n_seq;
    int32_t n_max;

    common_params_speculative_draft params;

    common_batch batch;
    common_batch batch_inject;
    std::vector<float> features_buf;

    int32_t n_embd_dec     = 0;
    int32_t n_embd_enc     = 0;
    int32_t n_embd_tgt     = 0;
    int32_t block_size     = 0;
    int32_t selector_top_k = 0;
    nano_token mask_token_id = 0;

    bool causal_attn      = false;
    bool use_dev_features = false;
    int32_t swa_bound     = 0;

    const int32_t * target_layer_ids   = nullptr;
    uint32_t        target_layer_ids_n = 0;

    std::vector<std::mt19937> rng;
    std::vector<int64_t>      seed;

    // stats
    size_t n_call_begin  = 0;
    size_t n_call_draft  = 0;
    size_t n_call_accept = 0;
    size_t n_gen_drafts  = 0;
    size_t n_gen_tokens  = 0;
    size_t n_acc_drafts  = 0;
    size_t n_acc_tokens  = 0;
    std::vector<size_t> n_acc_tokens_per_pos;

    int64_t t_begin_us  = 0;
    int64_t t_draft_us  = 0;
    int64_t t_accept_us = 0;

    common_speculative_impl_dflash2(const common_params_speculative & spec_params, uint32_t n_seq)
        : n_seq(n_seq)
        , n_max(spec_params.draft.n_max)
        , params(spec_params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash2 requires ctx_tgt and ctx_dft");

        const nano_model * model_dft = nano_get_model(ctx_dft);
        const nano_model * model_tgt = nano_get_model(ctx_tgt);

        if (nano_model_dflash_variant(model_dft) != NANO_DFLASH_VARIANT_DFLASH2) {
            throw std::runtime_error("--spec-type draft-dflash2 requires a DFlash2 draft model");
        }

        target_layer_ids   = nano_model_target_layer_ids  (model_dft);
        target_layer_ids_n = nano_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash2 model has no target_layer_ids");

        n_embd_tgt     = nano_model_n_embd(model_tgt);
        n_embd_dec     = nano_model_n_embd(model_dft);
        n_embd_enc     = (int32_t) target_layer_ids_n * n_embd_tgt;
        selector_top_k = nano_model_dflash_selector_top_k(model_dft);

        block_size = 16;
        {
            char buf[32] = {};
            if (nano_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (nano_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = nano_vocab_mask(nano_model_get_vocab(model_dft));

        const int32_t n_swa_dft = nano_model_n_swa(model_dft);
        if (n_swa_dft > 1 && nano_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0) {
            GGML_ASSERT(nano_model_n_layer(model_dft) == nano_model_n_layer_swa(model_dft));
            swa_bound = n_swa_dft - 1 + (int32_t) nano_n_rs_seq(ctx_tgt);
        }

        const int32_t n_draft_max = block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: clamping draft size (n_max=%d, n_min=%d) to trained block_size-1 = %d\n",
                    __func__, this->params.n_max, this->params.n_min, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        rng.resize(n_seq);
        seed.assign(n_seq, -1);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            nano_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        {
            char tap[32] = {};
            if (nano_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0 &&
                std::strcmp(tap, "layer_input") != 0) {
                if (std::strcmp(tap, "attn_input") != 0) {
                    throw std::runtime_error(std::string("DFlash2: unknown target_feature_tap: ") + tap);
                }
                if (!nano_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                    throw std::runtime_error("DFlash2: target model does not expose attn_input tap");
                }
            }
        }

        {
            const char * env_vl = getenv("NANO_DFLASH_VOCAB_LIMIT");
            int32_t eff_vocab_limit = this->params.vocab_limit;
            if (env_vl != nullptr && env_vl[0] != '\0') {
                eff_vocab_limit = std::atoi(env_vl);
            } else {
                const std::string vl_str = std::to_string(std::max<int32_t>(0, eff_vocab_limit));
                setenv("NANO_DFLASH_VOCAB_LIMIT", vl_str.c_str(), 0);
            }

            const char * env = getenv("NANO_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                nano_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = nano_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    nano_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash2 n_max=%d, p_path=%.2f, vocab_limit=%d, block=%d, features=%s\n",
                    __func__, this->params.n_max, this->params.p_path, eff_vocab_limit, block_size,
                    use_dev_features ? "device" : "host");
        }

        nano_set_embeddings_nextn(ctx_dft, true, false);
        nano_set_causal_attn(ctx_dft, causal_attn);
    }

    void begin(nano_seq_id seq_id, const nano_tokens & prompt) {
        if (seq_id < 0 || seq_id >= (nano_seq_id) n_seq) {
            return;
        }
        seed[seq_id] = -1;

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const nano_pos pos_max = nano_memory_seq_pos_max(nano_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - drafts may degrade\n", __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) {
        if (batch_in.size() <= 0 || !batch_in.has_token()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const nano_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (nano_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = params.ctx_tgt;
        auto * ctx_dft = params.ctx_dft;
        const int32_t n_ubatch = (int32_t) nano_n_ubatch(ctx_dft);

        for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const nano_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                if (start_offset > 0) {
                    const nano_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                    const nano_pos p_last  = nano_memory_seq_pos_max(nano_get_memory(ctx_dft), seq_id);
                    if (p_last >= 0 && p_first != p_last + 1) {
                        nano_memory_seq_rm(nano_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }

            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const nano_pos p          = batch_in.tokens[row].pos[0];
                        const nano_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }
                    const int32_t rc = nano_process(ctx_dft, NANO_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: nano_process(ctx_dft) failed rc=%d\n", __func__, rc);
                        return false;
                    }
                    continue;
                }

                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = nano_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash2: target layer %d input not extracted", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const nano_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const nano_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = nano_process(ctx_dft, NANO_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: nano_process(ctx_dft) failed rc=%d\n", __func__, rc);
                    return false;
                }
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) {
        auto * ctx_dft = params.ctx_dft;
        batch.clear();

        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            const int32_t n = (int32_t) dp.pos0;
            const int32_t n_block_tokens = params.n_max + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        const int ret = nano_process(ctx_dft, NANO_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: nano_process returned %d\n", __func__, ret);
            return;
        }

        const float * lattice = nano_get_embeddings_nextn(ctx_dft);
        GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

        for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];
            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];
            auto & result = *dp.result;

            const bool  sample = params.probabilistic && dp.result_q;
            const float temp   = sample ? dp.temp : 1.0f;

            if (sample && seed[seq_id] != dp.seed) {
                seed[seq_id] = dp.seed;
                rng[seq_id].seed(dp.seed == NANO_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            float   p_path      = 1.0f;
            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row    = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k  = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores, std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || params.p_path > 0.0f || sample) {
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    p_path /= sum;
                    if (!(1.0f / sum >= params.p_min && p_path >= params.p_path)) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (nano_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((nano_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;
    std::unique_ptr<common_speculative_impl_dflash2> impl;
    std::vector<double> synth_probs;
};

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;
    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    return "none,draft-dflash2";
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2: return "draft-dflash2";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());
    for (const auto & name : names) {
        auto it = common_speculative_type_from_name_map.find(name);
        if (it == common_speculative_type_from_name_map.end()) {
            throw std::invalid_argument("unknown speculative type: " + name);
        }
        if (it->second == COMMON_SPECULATIVE_TYPE_NONE) {
            return { COMMON_SPECULATIVE_TYPE_NONE };
        }
        types.push_back(it->second);
    }
    return types;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = { /* .no_alloc = */ true, /* .ctx = */ nullptr };
    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }
    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), arch_id) == GGUF_TYPE_STRING &&
        std::string(gguf_get_val_str(gguf_ctx.get(), arch_id)) == "dflash") {
        return { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    }
    return {};
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    for (const auto type : spec->types) {
        if (type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
            return std::max(0, spec->draft.n_max);
        }
    }
    return 0;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    return (spec && spec->impl) ? std::max(0, spec->impl->n_max) : 0;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }
    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }
        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }
        return rates;
    }

    const double length     = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0, p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0, term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }
            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }
    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    if (params.speculative.has_dft()) {
        if (!params_spec.devices.empty()) {
            result.devices = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        result.kv_offload_dir.clear();

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k   = params_spec.cache_type_k;
    result.cache_type_v   = params_spec.cache_type_v;
    result.moe_cache_size = 0;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    const int32_t per_seq = std::max(1, params_spec.n_max + 1);
    result.n_outputs_max         = params.n_parallel * per_seq;
    result.n_outputs_max_per_seq = params_spec.backend_sampling ? per_seq : 1;

    return result;
}

struct common_speculative_init_result::impl {
    nano_model_ptr   model;
    nano_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      nano_model * /*model_tgt*/,
    nano_context * ctx_tgt) :
    pimpl(new impl{}) {
    if (!params.speculative.has_dft()) {
        return;
    }

    auto mparams = common_model_params_to_nano(params);
    auto cparams = common_context_params_to_nano(params);

    cparams.n_ctx     = nano_n_ctx(ctx_tgt);
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    const uint32_t max_dft_out = std::max<uint32_t>(16u, (uint32_t) (std::max(1, params.speculative.draft.n_max) + 1)) * std::max<uint32_t>(1u, cparams.n_seq_max);
    if (params.speculative.draft.n_ubatch == 0) {
        cparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, max_dft_out);
    }
    cparams.n_outputs_max = std::min(cparams.n_batch, std::max<uint32_t>(max_dft_out, 32u));

    const std::string & model_path = params.speculative.draft.mparams.path;
    LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

    nano_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
    if (model_dft == nullptr) {
        LOG_ERR("%s: failed to load draft model '%s'\n", __func__, model_path.c_str());
        return;
    }
    pimpl->model.reset(model_dft);

    nano_context * ctx_dft = nano_init_from_model(model_dft, cparams);
    if (ctx_dft == nullptr) {
        LOG_ERR("%s: failed to create draft context\n", __func__);
        return;
    }
    pimpl->context.reset(ctx_dft);
}

common_speculative_init_result::~common_speculative_init_result() = default;

nano_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

nano_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, nano_model * model_tgt, nano_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;
    return {
        (int32_t) std::min<int64_t>(n_batch, total),
        (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    const bool enabled = std::find(params.types.begin(), params.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) != params.types.end();
    if (!enabled || params.draft.ctx_dft == nullptr) {
        return nullptr;
    }

    auto impl = std::make_unique<common_speculative_impl_dflash2>(params, n_seq);
    common_speculative_ptr result(new common_speculative {
        common_speculative_draft_params_vec(n_seq),
        std::move(impl),
        {},
    });

    const int32_t n_max_effective = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rate_prev = rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance enabled for benchmarking\n");
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        nano_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (nano_seq_id) spec->dparams.size());
    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, nano_seq_id seq_id, const nano_tokens & prompt) {
    if (spec && spec->impl) {
        common_time_meas tm(spec->impl->t_begin_us, false);
        spec->impl->begin(seq_id, prompt);
        spec->impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    return (spec && spec->impl) ? spec->impl->process(batch) : true;
}

void common_speculative_draft(common_speculative * spec) {
    if (!spec || !spec->impl) {
        return;
    }

    auto & dparams = spec->dparams;
    int n_drafting = 0;
    for (auto & dp : dparams) {
        GGML_ASSERT(!dp.drafting || dp.result->empty());
        if (dp.drafting) {
            n_drafting++;
        }
    }
    if (n_drafting == 0) {
        return;
    }

    {
        common_time_meas tm(spec->impl->t_draft_us, false);
        spec->impl->draft(dparams);
        spec->impl->n_call_draft++;
    }

    for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];
        if (!dp.drafting) {
            continue;
        }
        dp.drafting = false;
        auto & result = *dp.result;
        if (dp.n_max > 0 && (int) result.size() > dp.n_max) {
            result.resize(dp.n_max);
            if (dp.result_q && !dp.result_q->empty()) {
                dp.result_q->resize(dp.n_max);
            }
        }
        if (!result.empty()) {
            spec->impl->n_gen_drafts++;
            spec->impl->n_gen_tokens += result.size();
        }
    }
}

void common_speculative_accept(common_speculative * spec, nano_seq_id /*seq_id*/, uint16_t n_accepted) {
    if (!spec || !spec->impl) {
        return;
    }
    auto & impl = *spec->impl;
    common_time_meas tm(impl.t_accept_us, false);
    if (impl.n_acc_tokens_per_pos.size() < n_accepted) {
        impl.n_acc_tokens_per_pos.resize(n_accepted, 0);
    }
    for (size_t i = 0; i < n_accepted; ++i) {
        impl.n_acc_tokens_per_pos[i]++;
    }
    if (n_accepted > 0) {
        impl.n_acc_drafts++;
        impl.n_acc_tokens += n_accepted;
    }
    impl.n_call_accept++;
}

bool common_speculative_get_state(common_speculative * /*spec*/, nano_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) {
    return false;
}

void common_speculative_set_state(common_speculative * /*spec*/, nano_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (!spec || !spec->impl) {
        return;
    }
    const auto & impl = *spec->impl;
    std::string str_stats;
    if (impl.n_call_accept > 0) {
        const double mean = 1.0 + (double) impl.n_acc_tokens / (double) impl.n_call_accept;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << ", #mean acc len = " << mean;
        str_stats = oss.str();
    }
    SPC_TRC("statistics draft-dflash2: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s\n",
            impl.n_call_begin, impl.n_call_draft, impl.n_call_accept,
            impl.n_gen_drafts, impl.n_acc_drafts, impl.n_gen_tokens, impl.n_acc_tokens,
            str_stats.c_str());
}
