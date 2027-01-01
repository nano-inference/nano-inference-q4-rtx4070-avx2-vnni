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
#include <unordered_map>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
__attribute__((target("avx2,f16c")))
static void fl_f32_to_f16_avx2_f16c(const float * src, ggml_fp16_t * dst, int64_t n) {
    int64_t j = 0;
    for (; j + 7 < n; j += 8) {
        const __m256 v = _mm256_loadu_ps(src + j);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *) (dst + j), h);
    }
    if (j < n) {
        ggml_fp32_to_fp16_row(src + j, dst + j, n - j);
    }
}
__attribute__((target("avx2,f16c")))
static void fl_f16_to_f32_avx2_f16c(const ggml_fp16_t * src, float * dst, int64_t n) {
    int64_t j = 0;
    for (; j + 7 < n; j += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i *) (src + j));
        const __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + j, v);
    }
    if (j < n) {
        ggml_fp16_to_fp32_row(src + j, dst + j, n - j);
    }
}
static bool fl_has_avx2_f16c() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    return ok;
}
#endif

#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)

static const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"context-copy",  COMMON_SPECULATIVE_TYPE_CONTEXT_COPY},
    {"draft-dflash2", COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
};

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

struct common_speculative_impl {
    const common_speculative_type type;
    const uint32_t n_seq;
    int32_t n_max;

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

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max)
        : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(nano_seq_id seq_id, const nano_tokens & prompt) = 0;
    virtual bool process(const common_batch & /*batch*/) { return true; }
    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;
    virtual void accept(nano_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) {}
    virtual bool get_state(nano_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) { return false; }
    virtual void set_state(nano_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

// DFlash2 drafter: injects target hidden features into draft KV cache and walks the selector lattice
struct common_speculative_impl_dflash2 final : public common_speculative_impl {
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
    int32_t n_swa_dft     = 0;
    int32_t freelong_k    = 0;

    struct fl_seq_bank {
        std::vector<ggml_fp16_t> f16_data;
        std::vector<uint8_t>     have;
        bool dirty  = false;
        bool placed = false;
        void clear() {
            f16_data.clear();
            have.clear();
            dirty  = false;
            placed = false;
        }
    };
    std::vector<fl_seq_bank> fl_banks;
    ggml_backend_buffer_ptr  fl_f32_pinned;
    size_t                   fl_f32_pinned_cap = 0;
    std::vector<float>       fl_f32_buf;
    std::vector<float>       fl_inject_buf;

    float * fl_get_f32_staging(size_t n_floats) {
        const size_t n_bytes = n_floats * sizeof(float);
        if (n_bytes > fl_f32_pinned_cap) {
            ggml_backend_buffer_type_t buft = nullptr;
            if (auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
                buft = ggml_backend_dev_host_buffer_type(dev);
            }
            if (buft) {
                fl_f32_pinned.reset(ggml_backend_buft_alloc_buffer(buft, n_bytes));
                fl_f32_pinned_cap = fl_f32_pinned ? n_bytes : 0;
            }
        }
        if (fl_f32_pinned) {
            return (float *) ggml_backend_buffer_get_base(fl_f32_pinned.get());
        }
        fl_f32_buf.resize(n_floats);
        return fl_f32_buf.data();
    }

    const int32_t * target_layer_ids   = nullptr;
    uint32_t        target_layer_ids_n = 0;

    std::vector<std::mt19937> rng;
    std::vector<int64_t>      seed;

    common_speculative_impl_dflash2(const common_params_speculative & spec_params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, n_seq, spec_params.draft.n_max)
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

        n_swa_dft = nano_model_n_swa(model_dft);
        if (n_swa_dft > 1 && nano_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0) {
            GGML_ASSERT(nano_model_n_layer(model_dft) == nano_model_n_layer_swa(model_dft));
            swa_bound = n_swa_dft - 1 + (int32_t) nano_n_rs_seq(ctx_tgt);
        }

        if (this->params.freelong_k > 0 && n_swa_dft >= 256) {
            freelong_k = std::min<int32_t>(this->params.freelong_k, n_swa_dft / 2);
            fl_banks.resize(n_seq);
            LOG_INF("%s: DFlash2 FreeLong enabled (k=%d, n_swa=%d, bank=%.2f KiB/tok F16)\n",
                    __func__, freelong_k, n_swa_dft, (double) n_embd_enc * sizeof(ggml_fp16_t) / 1024.0);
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

    void begin(nano_seq_id seq_id, const nano_tokens & prompt) override {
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

    void fl_store_rows(nano_seq_id seq_id, const float * f32_rows, const common_batch & batch_in, int32_t row_beg, int32_t n_chunk) {
        if (freelong_k <= 0 || n_chunk <= 0) {
            return;
        }
        constexpr int32_t FL_MAX_POS = 262144;
        auto & bank = fl_banks[seq_id];

        nano_pos max_p = -1;
        bool saw_zero = false;
        for (int32_t i = 0; i < n_chunk; ++i) {
            const nano_pos p = batch_in.tokens[row_beg + i].pos[0];
            if (p == 0) {
                saw_zero = true;
            }
            if (p > max_p && p < FL_MAX_POS) {
                max_p = p;
            }
        }
        if (max_p < 0) {
            return;
        }
        if (saw_zero && !bank.have.empty()) {
            std::fill(bank.have.begin(), bank.have.end(), 0);
        }
        if ((size_t) (max_p + 1) > bank.have.size()) {
            const size_t new_n = (size_t) (max_p + 1);
            bank.have.resize(new_n, 0);
            bank.f16_data.resize(new_n * (size_t) n_embd_enc);
        }
        auto f32_to_f16_simd = [](const float * src, ggml_fp16_t * dst, int64_t n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (fl_has_avx2_f16c()) {
                fl_f32_to_f16_avx2_f16c(src, dst, n);
                return;
            }
#endif
            ggml_fp32_to_fp16_row(src, dst, n);
        };
        for (int32_t i = 0; i < n_chunk; ++i) {
            const nano_pos p = batch_in.tokens[row_beg + i].pos[0];
            if (p < 0 || p >= FL_MAX_POS) {
                continue;
            }
            f32_to_f16_simd(
                    f32_rows + (size_t) i * n_embd_enc,
                    bank.f16_data.data() + (size_t) p * (size_t) n_embd_enc,
                    n_embd_enc);
            bank.have[p] = 1;
        }
        bank.dirty = true;
    }

    bool fl_apply_placement(nano_seq_id seq_id, const nano_tokens & prompt) {
        if (freelong_k <= 0 || seq_id < 0 || seq_id >= (nano_seq_id) fl_banks.size()) {
            return false;
        }
        auto & bank = fl_banks[seq_id];
        if (!bank.dirty) {
            return false;
        }
        bank.dirty = false;

        const int32_t prompt_len = (int32_t) prompt.size();
        const int32_t dft_end = (int32_t) nano_memory_seq_pos_max(nano_get_memory(params.ctx_dft), seq_id) + 1;
        const int32_t end_p = std::min<int32_t>(prompt_len, std::min<int32_t>(dft_end, (int32_t) bank.have.size()));
        if (end_p <= n_swa_dft) {
            LOG_INF("%s: FreeLong skipped (end_p=%d, prompt_len=%d, dft_end=%d, bank=%zu)\n",
                    __func__, end_p, prompt_len, dft_end, bank.have.size());
            return false;
        }

        const int32_t n_recent   = std::max<int32_t>(256, (n_swa_dft - 192) - freelong_k);
        const int32_t prefix_end = end_p - n_recent;
        constexpr int32_t BLK = 32;
        const int32_t n_blocks = prefix_end / BLK;
        if (n_blocks < 2) {
            return false;
        }

        const int64_t t0_us = ggml_time_us();

        // Match rare non-special BIGRAMS from the trailing user query that do NOT already appear
        // in the recent SWA window, avoiding false triggers on boilerplate/chat-template tokens.
        const nano_vocab * vocab = nano_model_get_vocab(nano_get_model(params.ctx_tgt));
        auto is_special = [vocab](nano_token t) -> bool {
            const auto attr = nano_vocab_get_attr(vocab, t);
            return (attr & (NANO_TOKEN_ATTR_CONTROL | NANO_TOKEN_ATTR_USER_DEFINED | NANO_TOKEN_ATTR_UNUSED)) != 0 ||
                    nano_vocab_is_eog(vocab, t);
        };
        auto pack_bg = [](nano_token a, nano_token b) -> uint64_t {
            return ((uint64_t) (uint32_t) a << 32) | (uint32_t) b;
        };

        auto is_alpha_bigram = [vocab](nano_token a, nano_token b, int * out_alpha = nullptr) -> bool {
            char ba[64] = {}, bb[64] = {};
            const int na = nano_token_to_piece(vocab, a, ba, sizeof(ba) - 1, 0, false);
            const int nb = nano_token_to_piece(vocab, b, bb, sizeof(bb) - 1, 0, false);
            int n_alpha = 0;
            for (int i = 0; i < na; ++i) {
                if ((ba[i] >= 'A' && ba[i] <= 'Z') || (ba[i] >= 'a' && ba[i] <= 'z')) {
                    ++n_alpha;
                }
            }
            for (int i = 0; i < nb; ++i) {
                if ((bb[i] >= 'A' && bb[i] <= 'Z') || (bb[i] >= 'a' && bb[i] <= 'z')) {
                    ++n_alpha;
                }
            }
            if (out_alpha) *out_alpha = n_alpha;
            return n_alpha >= 4;
        };

        int32_t q_end = prompt_len;
        for (int32_t p = prompt_len - 1; p >= std::max<int32_t>(prefix_end, prompt_len - 48); --p) {
            if (is_special(prompt[p])) {
                q_end = p;
            }
        }
        int32_t q_beg = std::max<int32_t>(prefix_end, q_end - 64);
        // Stop at the last blank-line paragraph break so preceding document context is excluded from the query.
        for (int32_t p = q_end - 4; p >= q_beg; --p) {
            char bp[16] = {};
            const int np = nano_token_to_piece(vocab, prompt[p], bp, sizeof(bp) - 1, 0, false);
            if (np >= 2 && bp[np - 2] == '\n' && bp[np - 1] == '\n') {
                q_beg = p + 1;
                break;
            }
        }
        if (q_end - q_beg < 2) {
            return false;
        }

        auto * ctx_dft = params.ctx_dft;
        const int32_t n_ubatch = (int32_t) nano_n_ubatch(ctx_dft);
        auto f16_to_f32_simd = [](const ggml_fp16_t * src, float * dst, int64_t n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (fl_has_avx2_f16c()) {
                fl_f16_to_f32_avx2_f16c(src, dst, n);
                return;
            }
#endif
            ggml_fp16_to_fp32_row(src, dst, n);
        };
        auto inject_positions = [&](const int32_t * orig_pos, int32_t src_pos0, int32_t count, nano_pos dst_pos0) -> bool {
            for (int32_t off = 0; off < count; off += n_ubatch) {
                const int32_t nc = std::min(n_ubatch, count - off);
                fl_inject_buf.resize((size_t) nc * n_embd_enc);
                batch_inject.clear();
                for (int32_t j = 0; j < nc; ++j) {
                    const int32_t sp = orig_pos ? orig_pos[off + j] : (src_pos0 + off + j);
                    const nano_pos dp = dst_pos0 + off + j;
                    float * dst_row = fl_inject_buf.data() + (size_t) j * n_embd_enc;
                    f16_to_f32_simd(bank.f16_data.data() + (size_t) sp * (size_t) n_embd_enc, dst_row, n_embd_enc);
                    const nano_pos pos_arr[4] = { dp, dp, dp, 0 };
                    batch_inject.add_embd({ dst_row, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                if (nano_process(ctx_dft, NANO_PROCESS_TYPE_DECODE, batch_inject.get()) != 0) {
                    LOG_WRN("%s: FreeLong inject failed (seq=%d, count=%d)\n", __func__, (int) seq_id, nc);
                    return false;
                }
            }
            return true;
        };

        auto restore_recent_if_needed = [&]() {
            if (!bank.placed) {
                return;
            }
            const int32_t n_restore = std::min<int32_t>(end_p, n_swa_dft - 64);
            const int32_t r_start   = end_p - n_restore;
            for (int32_t p = r_start; p < end_p; ++p) {
                if (!bank.have[p]) {
                    return;
                }
            }
            nano_memory_seq_rm(nano_get_memory(ctx_dft), seq_id, -1, -1);
            if (inject_positions(nullptr, r_start, n_restore, r_start)) {
                bank.placed = false;
                LOG_INF("%s: FreeLong restored clean recent window [%d..%d]\n", __func__, r_start, end_p - 1);
            }
        };

        std::unordered_map<uint64_t, uint8_t> recent_bg;
        recent_bg.reserve((size_t) std::min<int32_t>(n_recent, 2048));
        for (int32_t p = prefix_end; p + 1 < q_beg; ++p) {
            recent_bg[pack_bg(prompt[p], prompt[p + 1])] = 1;
        }
        std::unordered_map<uint64_t, int32_t> q_bg_df;
        q_bg_df.reserve((size_t) (q_end - q_beg));
        for (int32_t p = q_beg; p + 1 < q_end; ++p) {
            const nano_token a = prompt[p];
            const nano_token b = prompt[p + 1];
            if (!is_special(a) && !is_special(b) && is_alpha_bigram(a, b)) {
                const uint64_t key = pack_bg(a, b);
                if (recent_bg.find(key) == recent_bg.end()) {
                    q_bg_df.emplace(key, 0);
                }
            }
        }
        if (q_bg_df.empty()) {
            restore_recent_if_needed();
            LOG_INF("%s: FreeLong skipped (no non-recent query bigrams)\n", __func__);
            return false;
        }

        std::unordered_map<uint64_t, int32_t> bg_last_blk;
        bg_last_blk.reserve(q_bg_df.size());
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int32_t p0 = b * BLK;
            const int32_t p1 = std::min(p0 + BLK, prefix_end - 1);
            for (int32_t p = p0; p < p1; ++p) {
                const uint64_t key = pack_bg(prompt[p], prompt[p + 1]);
                auto it = q_bg_df.find(key);
                if (it != q_bg_df.end()) {
                    auto & lb = bg_last_blk[key];
                    if (lb != b + 1) {
                        lb = b + 1;
                        it->second += 1;
                    }
                }
            }
        }

        std::unordered_map<uint64_t, float> q_bg_idf;
        q_bg_idf.reserve(q_bg_df.size());
        for (const auto & kv : q_bg_df) {
            const int32_t df = kv.second;
            if (df > 0 && df <= 4 && df * 8 <= n_blocks) {
                q_bg_idf[kv.first] = std::log(1.0f + (float) n_blocks / (1.0f + (float) df));
            }
        }
        if (q_bg_idf.empty()) {
            restore_recent_if_needed();
            LOG_INF("%s: FreeLong skipped (no rare non-recent query bigrams matched)\n", __func__);
            return false;
        }

        std::vector<float> blk_score(n_blocks, 0.0f);
        std::vector<int32_t> blk_hits(n_blocks, 0);
        bg_last_blk.clear();
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int32_t p0 = b * BLK;
            const int32_t p1 = std::min(p0 + BLK, prefix_end - 1);
            float s = 0.0f;
            int32_t h = 0;
            for (int32_t p = p0; p < p1; ++p) {
                const uint64_t key = pack_bg(prompt[p], prompt[p + 1]);
                auto it = q_bg_idf.find(key);
                if (it != q_bg_idf.end()) {
                    auto & lb = bg_last_blk[key];
                    if (lb != b + 1) {
                        lb = b + 1;
                        s += it->second;
                        h += 1;
                    }
                }
            }
            blk_score[b] = s;
            blk_hits[b]  = h;
        }

        float best_score = 0.0f;
        int32_t best_blk = -1;
        for (int32_t b = 0; b < n_blocks; ++b) {
            if (blk_score[b] > best_score) {
                best_score = blk_score[b];
                best_blk = b;
            }
        }
        // Require either >= 2 rare alpha-bigram hits OR 1 unique (df==1) alpha-bigram with strong IDF (>= 5.2).
        bool strong_single = false;
        if (best_blk >= 0 && blk_hits[best_blk] == 1 && best_score >= 5.2f) {
            const int32_t p0 = best_blk * BLK;
            const int32_t p1 = std::min(p0 + BLK, prefix_end - 1);
            for (int32_t p = p0; p < p1; ++p) {
                const uint64_t key = pack_bg(prompt[p], prompt[p + 1]);
                auto it = q_bg_df.find(key);
                int n_alpha = 0;
                if (it != q_bg_df.end() && it->second == 1 && is_alpha_bigram(prompt[p], prompt[p + 1], &n_alpha) && n_alpha >= 6) {
                    strong_single = true;
                    break;
                }
            }
        }
        if (best_blk < 0 || (!strong_single && (blk_hits[best_blk] < 2 || best_score < 9.0f))) {
            restore_recent_if_needed();
            LOG_INF("%s: FreeLong skipped (best_bg_idf=%.2f, hits=%d at blk=%d)\n",
                    __func__, (double) best_score, best_blk >= 0 ? blk_hits[best_blk] : 0, best_blk);
            return false;
        }

        // Select the top rare-bigram anchor block plus its contiguous span (preferring starting at the first
        // matched block within 6 blocks before best_blk so full schema/function headers are included).
        const int32_t max_blocks = std::max<int32_t>(1, freelong_k / BLK);
        std::vector<uint8_t> chosen(n_blocks, 0);
        int32_t n_chosen = 0;
        auto pick = [&](int32_t b) {
            if (b >= 0 && b < n_blocks && !chosen[b] && n_chosen < max_blocks) {
                chosen[b] = 1;
                n_chosen += 1;
            }
        };

        int32_t span_start = best_blk;
        for (int32_t b = std::max<int32_t>(0, best_blk - 5); b < best_blk; ++b) {
            if (blk_hits[b] > 0) {
                span_start = b;
                break;
            }
        }
        const int32_t anchor_span = std::min<int32_t>(6, max_blocks);
        for (int32_t d = 0; d < anchor_span && n_chosen < max_blocks; ++d) {
            pick(span_start + d);
        }

        std::vector<int32_t> far_pos;
        far_pos.reserve((size_t) n_chosen * BLK);
        for (int32_t b = 0; b < n_blocks; ++b) {
            if (!chosen[b]) {
                continue;
            }
            const int32_t p0 = b * BLK;
            const int32_t p1 = std::min(p0 + BLK, prefix_end);
            for (int32_t p = p0; p < p1; ++p) {
                if (bank.have[p] && !is_special(prompt[p])) {
                    far_pos.push_back(p);
                }
            }
        }
        if (far_pos.empty()) {
            restore_recent_if_needed();
            return false;
        }
        for (int32_t p = prefix_end; p < end_p; ++p) {
            if (!bank.have[p]) {
                LOG_INF("%s: FreeLong skipped (missing recent row p=%d in [%d..%d))\n", __func__, p, prefix_end, end_p);
                return false;
            }
        }

        const int32_t n_far = (int32_t) far_pos.size();
        const nano_pos base_pos = (nano_pos) prefix_end - n_far;

        nano_memory_seq_rm(nano_get_memory(ctx_dft), seq_id, -1, -1);

        if (!inject_positions(far_pos.data(), 0, n_far, base_pos)) {
            return false;
        }
        if (!inject_positions(nullptr, prefix_end, n_recent, prefix_end)) {
            return false;
        }

        bank.placed = true;
        const double dt_ms = (double) (ggml_time_us() - t0_us) / 1000.0;
        LOG_INF("%s: FreeLong placed %d far (%d..%d, best_bg_idf=%.2f, hits=%d) + %d recent at [%d..%d] in %.2f ms\n",
                __func__, n_far, far_pos.front(), far_pos.back(), (double) best_score, blk_hits[best_blk],
                n_recent, (int) base_pos, end_p - 1, dt_ms);
        return true;
    }

    bool process(const common_batch & batch_in) override {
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
                    if (freelong_k > 0 && n_rows > 16) {
                        float * staging = fl_get_f32_staging((size_t) n_chunk * n_embd_enc);
                        if (nano_get_embeddings_layer_inp_dev_rows(ctx_tgt, i_batch_beg[seq_id] + offset, n_chunk, staging)) {
                            fl_store_rows(seq_id, staging, batch_in, i_batch_beg[seq_id] + offset, n_chunk);
                        }
                    }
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
                if (freelong_k > 0 && n_rows > 16) {
                    fl_store_rows(seq_id, features_buf.data(), batch_in, i_batch_beg[seq_id] + offset, n_chunk);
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

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = params.ctx_dft;
        batch.clear();

        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (freelong_k > 0 && dp.prompt) {
                fl_apply_placement(seq_id, *dp.prompt);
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

// O(1) incremental 5-token hash-chain lookup for verbatim context copying beside a neural drafter.
// Walks newest-first so recent occurrences win ties; rolls back cleanly on prompt truncation.
struct common_speculative_impl_context_copy final : public common_speculative_impl {
    static constexpr int32_t  KEY_LEN        = 5;
    static constexpr int32_t  MAX_MATCH_SCAN = 128;
    static constexpr int32_t  AGREE_MIN_LEN  = 8;
    static constexpr uint32_t BUCKET_BITS    = 19;
    static constexpr uint32_t BUCKET_SIZE    = 1u << BUCKET_BITS;
    static constexpr uint32_t BUCKET_MASK    = BUCKET_SIZE - 1u;

    static uint64_t hash5(nano_token t0, nano_token t1, nano_token t2, nano_token t3, nano_token t4) {
        uint64_t h = (uint64_t) (uint32_t) t0 * 0x9e3779b97f4a7c15ULL;
        h ^= (uint64_t) (uint32_t) t1 * 0xbf58476d1ce4e5b9ULL;
        h ^= (uint64_t) (uint32_t) t2 * 0x94d049bb133111ebULL;
        h ^= (uint64_t) (uint32_t) t3 * 0x9e3779b97f4a7c15ULL + (h >> 17) + (h << 11);
        h ^= (uint64_t) (uint32_t) t4 * 0xbf58476d1ce4e5b9ULL + (h >> 23) + (h << 7);
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }

    struct seq_index {
        std::vector<nano_token> tokens;
        std::vector<int32_t>    prev;
        std::vector<int32_t>    buckets;

        void push_token(nano_token t) {
            if (buckets.empty()) {
                buckets.assign(BUCKET_SIZE, -1);
            }
            const int32_t pos = (int32_t) tokens.size();
            tokens.push_back(t);
            if (pos >= KEY_LEN - 1) {
                const uint32_t b = (uint32_t) (hash5(
                    tokens[(size_t) (pos - 4)],
                    tokens[(size_t) (pos - 3)],
                    tokens[(size_t) (pos - 2)],
                    tokens[(size_t) (pos - 1)],
                    tokens[(size_t) pos]) & BUCKET_MASK);
                prev.push_back(buckets[b]);
                buckets[b] = pos;
            } else {
                prev.push_back(-1);
            }
        }

        void rollback(size_t new_len) {
            while (tokens.size() > new_len) {
                const int32_t pos = (int32_t) tokens.size() - 1;
                if (pos >= KEY_LEN - 1 && !buckets.empty()) {
                    const uint32_t b = (uint32_t) (hash5(
                        tokens[(size_t) (pos - 4)],
                        tokens[(size_t) (pos - 3)],
                        tokens[(size_t) (pos - 2)],
                        tokens[(size_t) (pos - 1)],
                        tokens[(size_t) pos]) & BUCKET_MASK);
                    buckets[b] = prev[(size_t) pos];
                }
                tokens.pop_back();
                prev.pop_back();
            }
        }

        void sync_exact(const nano_tokens & hist) {
            const size_t n_common_max = std::min(tokens.size(), hist.size());
            size_t keep = 0;
            while (keep < n_common_max && tokens[keep] == hist[keep]) {
                ++keep;
            }
            if (keep < tokens.size()) {
                rollback(keep);
            }
            for (size_t i = keep; i < hist.size(); ++i) {
                push_token(hist[i]);
            }
        }

        void sync_fast(const nano_tokens & hist) {
            const size_t cur = tokens.size();
            const bool prefix_ok = cur <= hist.size() && (
                cur == 0 || (
                    tokens.front() == hist.front() &&
                    tokens.back() == hist[cur - 1] &&
                    (cur < 8 || tokens[cur / 2] == hist[cur / 2])
                )
            );
            if (!prefix_ok) {
                sync_exact(hist);
                return;
            }
            for (size_t i = cur; i < hist.size(); ++i) {
                push_token(hist[i]);
            }
        }
    };

    int32_t min_match  = 15;
    int32_t max_visits = 48;
    std::vector<seq_index> seqs;

    common_speculative_impl_context_copy(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_CONTEXT_COPY, n_seq, params.context_copy.n_max)
        , min_match(params.context_copy.min_match)
        , max_visits(params.context_copy.max_visits)
        , seqs(n_seq) {}

    void begin(nano_seq_id seq_id, const nano_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (nano_seq_id) n_seq) {
            seqs[(size_t) seq_id].sync_exact(prompt);
        }
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[(size_t) seq_id];
            if (!dp.drafting || dp.prompt == nullptr) {
                continue;
            }
            auto & s = seqs[(size_t) seq_id];
            s.sync_fast(*dp.prompt);

            const int32_t H = (int32_t) s.tokens.size();
            const int32_t n_limit = dp.n_max > 0 ? std::min(n_max, dp.n_max) : n_max;
            if (H < KEY_LEN - 1 || n_limit <= 0 || s.buckets.empty()) {
                continue;
            }

            auto tok_at = [&](int32_t idx) -> nano_token {
                return idx < H ? s.tokens[(size_t) idx] : dp.id_last;
            };

            const uint32_t b = (uint32_t) (hash5(
                tok_at(H - 4), tok_at(H - 3), tok_at(H - 2), tok_at(H - 1), dp.id_last) & BUCKET_MASK);

            int32_t best_len   = 0;
            int32_t best_pos   = -1;
            int32_t second_len = 0;
            int32_t second_pos = -1;

            int32_t p = s.buckets[b];
            for (int32_t visits = 0; p >= KEY_LEN - 1 && visits < max_visits; p = s.prev[(size_t) p], ++visits) {
                if (p >= H) {
                    continue;
                }
                bool match5 = true;
                for (int32_t k = 0; k < KEY_LEN; ++k) {
                    if (s.tokens[(size_t) (p - 4 + k)] != tok_at(H - 4 + k)) {
                        match5 = false;
                        break;
                    }
                }
                if (!match5) {
                    continue;
                }
                int32_t len = KEY_LEN;
                while (len < MAX_MATCH_SCAN && p - len >= 0 && H - len >= 0 &&
                       s.tokens[(size_t) (p - len)] == tok_at(H - len)) {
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
                continue;
            }
            if (second_len >= AGREE_MIN_LEN && best_len < 2 * second_len &&
                second_pos >= 0 && tok_at(second_pos + 1) != tok_at(best_pos + 1)) {
                continue;
            }

            const int32_t n_copy = std::min<int32_t>(n_limit, H - best_pos);
            if (n_copy <= 0) {
                continue;
            }
            auto & result = *dp.result;
            result.reserve((size_t) n_copy);
            for (int32_t i = 0; i < n_copy; ++i) {
                result.push_back(tok_at(best_pos + 1 + i));
            }
            if (dp.result_q != nullptr) {
                dp.result_q->clear();
            }
        }
    }

    void accept(nano_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // synced incrementally from *dp.prompt on the next begin()/draft()
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;
    std::vector<std::unique_ptr<common_speculative_impl>> impls;
    std::vector<common_speculative_impl *> impl_last;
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
    return "none,context-copy,draft-dflash2";
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_CONTEXT_COPY:  return "context-copy";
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

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (const auto type : configs) {
        if (type == COMMON_SPECULATIVE_TYPE_NONE) {
            result = 0;
        } else {
            result |= (1u << type);
        }
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;
    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_CONTEXT_COPY:
                n_max = std::max(n_max, std::max(0, spec->context_copy.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            default:
                break;
        }
    }
    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    if (!spec) {
        return 0;
    }
    int32_t n_max = 0;
    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }
    return n_max;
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
    static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 3);

    const uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // context-copy runs before draft-dflash2 so strong verbatim matches skip GPU drafting
    if (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_CONTEXT_COPY)) {
        impls.push_back(std::make_unique<common_speculative_impl_context_copy>(params, n_seq));
    }
    if (params.draft.ctx_dft != nullptr && (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2))) {
        impls.push_back(std::make_unique<common_speculative_impl_dflash2>(params, n_seq));
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    common_speculative_ptr result(new common_speculative {
        common_speculative_draft_params_vec(n_seq),
        std::move(impls),
        std::vector<common_speculative_impl *>(n_seq, nullptr),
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
    if (!spec) {
        return;
    }
    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, false);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    if (!spec) {
        return true;
    }
    bool ok = true;
    for (auto & impl : spec->impls) {
        ok = ok && impl->process(batch);
    }
    return ok;
}

void common_speculative_draft(common_speculative * spec) {
    if (!spec) {
        return;
    }

    auto & dparams = spec->dparams;
    {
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
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, false);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;
        for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            auto & result = *dp.result;
            if (!result.empty()) {
                dp.drafting = false;
                if (dp.n_max > 0 && (int) result.size() > dp.n_max) {
                    result.resize(dp.n_max);
                    if (dp.result_q && !dp.result_q->empty()) {
                        dp.result_q->resize(dp.n_max);
                    }
                }
                if (!result.empty()) {
                    spec->impl_last[seq_id] = impl.get();
                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }
            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    for (nano_seq_id seq_id = 0; seq_id < (nano_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];
        if (dp.drafting) {
            dp.drafting = false;
            spec->impl_last[seq_id] = nullptr;
        }
    }
}

void common_speculative_accept(common_speculative * spec, nano_seq_id seq_id, uint16_t n_accepted) {
    if (!spec || seq_id < 0 || seq_id >= (nano_seq_id) spec->impl_last.size()) {
        return;
    }
    common_speculative_impl * impl = spec->impl_last[seq_id];
    if (impl == nullptr) {
        return;
    }
    {
        common_time_meas tm(impl->t_accept_us, false);
        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }
        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }
        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

bool common_speculative_get_state(common_speculative * spec, nano_seq_id seq_id, std::vector<uint8_t> & data) {
    if (!spec) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }
    return false;
}

void common_speculative_set_state(common_speculative * spec, nano_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (!spec) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (!spec) {
        return;
    }
    for (const auto & impl : spec->impls) {
        std::string str_perf;
        {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean = 1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts, impl->n_acc_drafts, impl->n_gen_tokens, impl->n_acc_tokens,
                str_stats.c_str(), str_perf.c_str());
    }
}
