#include "models.h"

#include "nano-impl.h"
#include "nano-kv-cache.h"
#include "nano-kv-cache-iswa.h"

void nano_model_dflash::load_arch_hparams(nano_model_loader & ml) {
    ml.get_key(LLM_KV_EMBEDDING_SCALE,       hparams.f_embedding_scale,  false);
    ml.get_key(LLM_KV_ATTENTION_SCALE,       hparams.f_attention_scale,  false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_SCALE, hparams.f_attn_value_scale, false);

    hparams.llm_ffn_op = LLM_FFN_SILU;
    std::string hidden_act;
    if (ml.get_key(LLM_KV_HIDDEN_ACT, hidden_act, false) && hidden_act != "silu") {
        throw std::runtime_error("unsupported DFlash2 hidden activation: " + hidden_act);
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale, false);
    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,       hparams.dflash_block_size,       false);
    ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size, false);
    ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size,  false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank,    false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,   hparams.dflash_selector_top_k,   false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_SOFTCAP_AFTER_CORRECTION, hparams.dflash_softcap_post, false);

    if (ml.get_tensor_meta("selector_hidden.weight") == nullptr) {
        throw std::runtime_error("only DFlash2 drafters with a selector head are supported");
    }

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false) || target_layer_ids.empty()) {
        throw std::runtime_error("DFlash2 requires non-empty 'target_layers' in GGUF metadata");
    }
    for (const auto & id : target_layer_ids) {
        if (id < 0) {
            throw std::runtime_error(format("DFlash2 'target_layers' has a negative entry %d", id));
        }
    }

    const uint64_t n_embd_inp_enc = (uint64_t) target_layer_ids.size() * hparams.n_embd;
    if (n_embd_inp_enc == 0 || n_embd_inp_enc > UINT32_MAX) {
        throw std::runtime_error("DFlash2 encoder input width is out of range");
    }
    hparams.n_embd_inp_enc_impl = (uint32_t) n_embd_inp_enc;

    std::string layers_str;
    const char * sep = "";
    for (const auto id : target_layer_ids) {
        layers_str += sep;
        layers_str += std::to_string(id);
        sep = ", ";
    }
    NANO_LOG_INFO("%s: DFlash2 extract_layers = [%s]\n", __func__, layers_str.c_str());

    if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false) && hparams.n_swa > 0) {
        hparams.swa_type = NANO_SWA_TYPE_STANDARD;
        ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    }

    ml.get_key_or_arr(LLM_KV_ATTENTION_ROPE_PATTERN, hparams.rope_pattern, hparams.n_layer(), false);

    type = LLM_TYPE_UNKNOWN;
}

void nano_model_dflash::load_arch_tensors(nano_model_loader &) {
    NANO_LOAD_LOCALS;

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    const int64_t rank       = hparams.dflash_selector_rank;

    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash2 hidden size must be divisible by conv_group_size");
    }

    tok_embd               = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,             "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    output                 = create_tensor(tn(LLM_TENSOR_OUTPUT,                 "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    fc              = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { n_embd_inp, n_embd }, 0);
    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output_norm     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,     "weight"), { n_embd }, 0);

    const int64_t kernel    = hparams.dflash_conv_kernel_size;
    const int64_t groups    = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);

        layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM,   "weight", i), { n_embd }, 0);
        layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wk          = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv          = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), { n_embd_head_k * n_head, n_embd }, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, TENSOR_NOT_REQUIRED);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
    }

    NANO_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

uint32_t nano_model_dflash::graph_nodes_per_tensor() const {
    return 12u * std::max<uint32_t>(1u, hparams.dflash_block_size / 8u);
}

static ggml_tensor * build_inp_target_features(llm_graph_context & g, llm_graph_input_embd & inp, int64_t n_embd_inp) {
    if (g.ubatch.embd_row) {
        GGML_ASSERT(g.layer_inp_src != nullptr && g.layer_inp_src->ne[0] == n_embd_inp);

        inp.embd_rows = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, g.n_tokens);
        ggml_set_input(inp.embd_rows);

        ggml_tensor * rows = ggml_get_rows(g.ctx0, g.layer_inp_src, inp.embd_rows);

        ggml_backend_dev_t dev_src = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(g.layer_inp_src->buffer));
        for (int i = 0; i < ggml_backend_sched_get_n_backends(g.sched); ++i) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(g.sched, i);
            if (ggml_backend_get_device(backend) == dev_src) {
                ggml_backend_sched_set_tensor_backend(g.sched, rows, backend);
                break;
            }
        }

        return rows;
    }

    inp.embd = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, n_embd_inp, g.n_tokens);
    ggml_set_input(inp.embd);

    return inp.embd;
}

ggml_tensor * nano_model_dflash::get_tok_embd(const llm_graph_context & g, const nano_model & model) {
    if (model.tok_embd) {
        return model.tok_embd;
    }
    GGML_ASSERT(g.cparams.ctx_other != nullptr);
    const auto * model_other = nano_get_model(g.cparams.ctx_other);
    GGML_ASSERT(model_other->tok_embd != nullptr && "DFlash2 draft requires target token embeddings");
    return model_other->tok_embd;
}

ggml_tensor * nano_model_dflash::get_lm_head(const llm_graph_context & g, const nano_model & model) {
    if (model.output) {
        return model.output;
    }
    GGML_ASSERT(g.cparams.ctx_other != nullptr);
    const auto * model_other = nano_get_model(g.cparams.ctx_other);

    GGML_ASSERT(model_other->output != nullptr && "DFlash2 draft requires target output projection");
    return model_other->output;
}

ggml_tensor * nano_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side,
        int il) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }

    if (g.cparams.fused_dflash2_conv) {
        ggml_tensor * args[] = { hidden, dynamic, base };
        ggml_tensor * res = ggml_custom_4d(ctx0, GGML_TYPE_F32, hidden_size, n_tokens, 1, 1, args, 3,
                nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_dflash2_conv"));
        const int32_t params[4] = { (int32_t) block_size, (int32_t) kernel_size, (int32_t) group_size, (int32_t) side };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
        g.res->add_fused_node({LLM_FUSED_OP_DFLASH2_CONV, res, il});
        return res;
    }

    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeff_all = ggml_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tokens,
            coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_view_2d(ctx0, weight_all, hidden_size, n_tokens,
                weight_all->nb[3], tap * weight_all->nb[2]);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

struct dflash2_shortlist_cfg {
    int64_t prefix = 0;     // 0 = disabled (full vocab)
    int64_t tail_start = 0; // first special-token id preserved from end of vocab
    int64_t tail_count = 0; // number of trailing special tokens preserved
};

static dflash2_shortlist_cfg get_dflash2_shortlist_cfg(const llm_graph_context & g, const nano_model & model) {
    dflash2_shortlist_cfg cfg;
    const bool has_softcap = g.hparams.dflash_softcap_post && g.hparams.f_final_logit_softcapping > 0.0f;
    if (!g.cparams.fused_dflash2_selector || has_softcap) {
        return cfg;
    }
    const char * env = std::getenv("NANO_DFLASH_VOCAB_LIMIT");
    if (!env || env[0] == '\0') {
        return cfg;
    }
    const int64_t req = std::strtoll(env, nullptr, 10);
    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();
    constexpr int64_t k_tail_count = 276; // preserves [248044..248319] (eos, im_start/end, think, tool_call)
    if (req <= 0 || req + k_tail_count >= n_vocab) {
        return cfg;
    }
    cfg.prefix     = req;
    cfg.tail_count = k_tail_count;
    cfg.tail_start = n_vocab - k_tail_count;
    return cfg;
}

static void build_dflash2_selector(llm_graph_context & g, const nano_model & model, ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates  = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    ggml_build_forward_expand(g.gf, unary);
    ggml_tensor * gate = g.build_mm(model.dflash_selector_hidden, res->t_embd);

    const bool has_softcap = hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f;
    if (g.cparams.fused_dflash2_selector && !has_softcap) {
        const auto sl = get_dflash2_shortlist_cfg(g, model);
        ggml_tensor * args[] = { tokens, candidates, unary, gate, model.dflash_selector_prev, model.dflash_selector_next };
        ggml_tensor * packed = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, block_size * n_blocks, 1, 1, args, 6,
                nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_dflash2_selector"));
        packed->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) tokens_per_block;
        packed->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) sl.prefix;
        packed->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) (sl.prefix > 0 ? (sl.tail_start - sl.prefix) : 0);
        res->add_fused_node({LLM_FUSED_OP_DFLASH2_SELECTOR, packed, (int) g.n_layer - 1});
        g.cb(packed, "dflash2_lattice", -1);
        res->t_h_nextn = packed;
        ggml_build_forward_expand(g.gf, packed);
        return;
    }

    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, gate_bcast);
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, unary_bcast);
        if (has_softcap) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

nano_model_dflash::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    inp_pos  = build_inp_pos();
    use_iswa = hparams.swa_type != NANO_SWA_TYPE_NONE;
    if (use_iswa) {
        inp_attn_iswa = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);
    build_logits(cur);
    build_dflash2_selector(*this, model, inp_tokens);
}

ggml_tensor * nano_model_dflash::graph::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) {
    if (!hparams.has_rope(il)) {
        return cur;
    }

    return rope_type == GGML_ROPE_TYPE_MROPE
        ? ggml_rope_multi(ctx0, cur, pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow)
        : ggml_rope_ext(ctx0, cur, pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
}

void nano_model_dflash::graph::store_inject_kv(ggml_tensor * Kcur, ggml_tensor * Vcur, int il) {
    if (use_iswa) {
        const bool    is_swa = hparams.is_swa(il);
        const auto  * kv     = is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base();
        ggml_tensor * k_idxs = is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs();
        ggml_tensor * v_idxs = is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs();
        ggml_tensor * k_rot  = is_swa ? inp_attn_iswa->self_k_rot_swa[il] : inp_attn_iswa->self_k_rot[il];
        ggml_tensor * v_rot  = is_swa ? inp_attn_iswa->self_v_rot_swa[il] : inp_attn_iswa->self_v_rot[il];
        if (k_rot) {
            Kcur = nano_mul_mat_hadamard(ctx0, Kcur, k_rot);
        }
        if (v_rot) {
            Vcur = nano_mul_mat_hadamard(ctx0, Vcur, v_rot);
        }
        ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
        ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
    } else {
        if (inp_attn->self_k_rot[il]) {
            Kcur = nano_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot[il]);
        }
        if (inp_attn->self_v_rot[il]) {
            Vcur = nano_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot[il]);
        }
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
    }
}

ggml_tensor * nano_model_dflash::graph::build_inject() {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);
    ggml_tensor * inp_target = build_inp_target_features(*this, *inp, n_embd_inp);
    cb(inp_target, "inp_target_features", -1);
    res->add_input(std::move(inp));

    ggml_tensor * inp_g = build_norm(build_mm(model.fc, inp_target), model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
    cb(inp_g, "inp_g_embeddings", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_mm(layer.wk, inp_g), n_embd_head, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_mm(layer.wv, inp_g), n_embd_head, n_head_kv, n_tokens);

        if (layer.attn_k_norm) {
            Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        }
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Kcur, "Kcur_injected", il);
        cb(Vcur, "Vcur_injected", il);

        store_inject_kv(Kcur, Vcur, il);
    }

    ggml_build_forward_expand(gf, inp_g);
    return inp_g;
}

ggml_tensor * nano_model_dflash::graph::build_inp_tokens() {
    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
    inp->tokens = inp_tokens;
    res->add_input(std::move(inp));

    return inp_tokens;
}

ggml_tensor * nano_model_dflash::graph::build_layers(ggml_tensor * inp_tokens) {
    const float kq_scale = hparams.f_attention_scale != 0.0f ? hparams.f_attention_scale : 1.0f / sqrtf(float(n_embd_head));

    ggml_tensor * inpL = ggml_get_rows(ctx0, get_tok_embd(*this, model), inp_tokens);
    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx0, inpL, hparams.f_embedding_scale);
    }
    cb(inpL, "inp_noise_embd", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * noise_norm = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(noise_norm, "noise_norm", il);

        ggml_tensor * attn_dynamic = build_mm(layer.dflash_attn_conv_proj, noise_norm);
        noise_norm = build_dflash2_conv(*this, noise_norm, attn_dynamic, layer.dflash_attn_conv_base, 0, il);
        cb(noise_norm, "attn_conv_in", il);

        ggml_tensor * Qcur = ggml_reshape_3d(ctx0, build_mm(layer.wq, noise_norm), n_embd_head, n_head,    n_tokens);
        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_mm(layer.wk, noise_norm), n_embd_head, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_mm(layer.wv, noise_norm), n_embd_head, n_head_kv, n_tokens);

        if (layer.attn_q_norm) {
            Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        }
        if (layer.attn_k_norm) {
            Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        }

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        ggml_tensor * cur = use_iswa
            ? build_attn(inp_attn_iswa, layer.wo, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il)
            : build_attn(inp_attn,      layer.wo, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);

        if (hparams.f_attn_value_scale != 0.0f) {
            cur = ggml_scale(ctx0, cur, hparams.f_attn_value_scale);
            cb(cur, "attn_out_scaled", il);
        }

        cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 1, il);
        cb(cur, "attn_conv_out", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_dynamic = build_mm(layer.dflash_ffn_conv_proj, cur);
        cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0, il);
        cb(cur, "ffn_conv_in", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr,
                hparams.llm_ffn_op, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1, il);
        cb(cur, "ffn_conv_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;
    return cur;
}

ggml_tensor * nano_model_dflash::graph::build_logits(ggml_tensor * cur) {
    auto * output = get_lm_head(*this, model);
    const auto sl = get_dflash2_shortlist_cfg(*this, model);
    if (sl.prefix > 0) {
        ggml_tensor * out_head = ggml_view_2d(ctx0, output, output->ne[0], sl.prefix, output->nb[1], 0);
        ggml_tensor * out_tail = ggml_view_2d(ctx0, output, output->ne[0], sl.tail_count, output->nb[1],
                (size_t) sl.tail_start * output->nb[1]);
        ggml_tensor * l_head = build_mm(out_head, cur);
        ggml_tensor * l_tail = build_mm(out_tail, cur);
        cur = ggml_concat(ctx0, l_head, l_tail, 0);
    } else {
        cur = build_mm(output, cur);
    }

    if (cur->ne[0] > (int64_t) model.vocab.n_tokens()) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, model.vocab.n_tokens(), cur->ne[1], cur->nb[1], 0));
    }

    if (hparams.f_logit_scale != 0.0f && hparams.f_logit_scale != 1.0f) {
        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
    }
    if (hparams.f_final_logit_softcapping > 0.0f && !hparams.dflash_softcap_post) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
    return cur;
}

std::unique_ptr<llm_graph_context> nano_model_dflash::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
