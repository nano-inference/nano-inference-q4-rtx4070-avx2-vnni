#pragma once

#include "nano.h"

#include <array>
#include <bitset>
#include <cassert>
#include <cmath>

// bump if necessary
#define NANO_MAX_LAYERS  512
#define NANO_MAX_EXPERTS 1024 // Kimi K3
#define NANO_MAX_PLE_NGRAM 8  // qwen4exp, deepseek41 (all hash modules)
#define NANO_MAX_PLE_HEADS 64 // qwen4exp, deepseek41 (all hash modules)

enum nano_expert_gating_func_type {
    NANO_EXPERT_GATING_FUNC_TYPE_NONE           = 0,
    NANO_EXPERT_GATING_FUNC_TYPE_SOFTMAX        = 1,
    NANO_EXPERT_GATING_FUNC_TYPE_SIGMOID        = 2,
    NANO_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT = 3, // applied to the router weights instead of the logits
    NANO_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS  = 4,
};

enum nano_swa_type {
    NANO_SWA_TYPE_NONE      = 0,
    NANO_SWA_TYPE_STANDARD  = 1,
    NANO_SWA_TYPE_CHUNKED   = 2,
    NANO_SWA_TYPE_SYMMETRIC = 3,
};

// how the non-causal mask should be constructed with nano_set_causal_attn(ctx, false)
// (e.g. mtmd decoding image tokens)
enum nano_non_causal_type {
    NANO_NON_CAUSAL_TYPE_ALL      = 0, // all layers non-causal, SWA still applied (gemma 3, qwen-vl, ...)
    NANO_NON_CAUSAL_TYPE_SWA_ONLY = 1, // SWA layers non-causal, dense layers stay causal (gemma 4)
    NANO_NON_CAUSAL_TYPE_SWA_FULL = 2, // all layers non-causal, SWA not applied between tokens of the current ubatch (deepseek 4)
    NANO_NON_CAUSAL_TYPE_DENSE_ONLY = 3, // dense layers non-causal, SWA layers stay causal (lfm3 d1)
};

// M-RoPE: which input position slot feeds each RoPE section
enum nano_rope_section_order {
    NANO_ROPE_SECTION_ORDER_UNSPECIFIED = -1,
    NANO_ROPE_SECTION_ORDER_TYXZ        = 0, // default, slot i feeds section i
    NANO_ROPE_SECTION_ORDER_ZYXT        = 1, // MiniCPM-V 4.7: time last
};

// forward declaration; full definition in nano-graph.h
enum llm_ffn_op_type : int;

struct nano_hparams {
    // note: use the `_impl` suffix to avoid name conflict between members and getters
    //       for example: n_embd_out() vs n_embd_out_impl

    bool vocab_only;
    bool rope_finetuned;

    uint32_t n_ctx_train; // context size the model was trained on
    uint32_t n_embd;
    uint32_t n_layer_all;
    uint32_t n_layer_nextn = 0;

    // granite-switch: index of the single-head "router" KV layer that encodes
    // per-token adapter selection. -1 when the model has no such layer.
    uint32_t n_expert = 0;

    // TODO: this needs to be reworked


    // different head size for full_attention and SWA layers
    uint32_t n_embd_head_k_full; // dimension of keys (d_k). d_q is assumed to be the same, but there are n_head q heads, and only n_head_kv k-v heads
    uint32_t n_embd_head_v_full; // dimension of values (d_v) aka n_embd_head
    uint32_t n_embd_head_k_swa;
    uint32_t n_embd_head_v_swa;

    // different RoPE dimensions for full_attention and SWA layers
    uint32_t n_rot_full;
    uint32_t n_rot_swa;

    // note: deepseek2 using MLA converts into MQA with larger heads, then decompresses to MHA
    uint32_t n_embd_head_k_mla_impl = 0;
    uint32_t n_embd_head_v_mla_impl = 0;

    // for WavTokenizer

    std::array<uint32_t, NANO_MAX_LAYERS> n_head_arr;
    std::array<uint32_t, NANO_MAX_LAYERS> n_head_kv_arr;
    std::array<uint32_t, NANO_MAX_LAYERS> n_ff_arr;

    // per-layer expert feed-forward size
    std::array<uint32_t, NANO_MAX_LAYERS> n_ff_exp_arr;
    // per-layer top-k expert routing count
    std::array<uint32_t, NANO_MAX_LAYERS> n_expert_used_arr;

    uint32_t n_ff_shexp         = 0;
    uint32_t n_expert_groups    = 0;
    uint32_t n_group_used       = 0;

    // MLA + SWA (i.e. dots3note)

    float    expert_weights_scale = 0.0f;
    bool     router_bias_on_logits = false;
    float    expert_weights_norm_eps = 0.0f; // > 0: weights / (sum + eps), else the sum is clamped
    bool     expert_router_f32    = false;   // compute the router logits in F32
    uint32_t expert_gating_func   = NANO_EXPERT_GATING_FUNC_TYPE_NONE;

    float f_norm_eps;
    float f_norm_rms_eps;

    // post norms use their own epsilon

    float f_attn_logit_softcapping   = 50.0f;
    float f_final_logit_softcapping  = 30.0f;

    // for RWKV

    float    rope_attn_factor = 1.0f;
    float    rope_freq_base_train;
    float    rope_freq_base_train_swa  = 10000.0f;
    float    rope_freq_scale_train;
    float    rope_freq_scale_train_swa = 1.0f;
    float    rope_scaling_alpha        = 0.0f;  // NTK-aware alpha for XDRoPE

    uint32_t n_ctx_orig_yarn;
    float    rope_yarn_log_mul = 0.0f;

    float    yarn_ext_factor  = -1.0f;
    float    yarn_attn_factor =  1.0f;
    float    yarn_beta_fast   = 32.0f;
    float    yarn_beta_slow   =  1.0f;

    std::array<int, 4> rope_sections;

    enum nano_rope_section_order rope_section_order = NANO_ROPE_SECTION_ORDER_TYXZ;

    // Per-layer RoPE enable flags (1 = use RoPE, 0 = NoPE)
    // by default, all layers use RoPE (controlled by rope_finetuned)
    std::array<uint32_t, NANO_MAX_LAYERS> rope_pattern;

    // Sliding Window Attention (SWA)
    nano_swa_type swa_type = NANO_SWA_TYPE_NONE;
    // the size of the sliding window (0 - no SWA)
    uint32_t n_swa = 0;

    // see nano_non_causal_type
    // note: for SWA_FULL, older tokens (outside the current ubatch) are still window-clipped
    nano_non_causal_type non_causal_type = NANO_NON_CAUSAL_TYPE_ALL;

    // if is_swa_impl[il] == 1, then layer il is SWA
    // if is_swa_impl[il] == 0, then layer il is dense (i.e. non-SWA)
    // by default, all layers are dense
    // note: using uint32_t type for compatibility reason
    std::array<uint32_t, NANO_MAX_LAYERS> is_swa_impl;

    // for hybrid state space models
    std::array<uint32_t, NANO_MAX_LAYERS> is_recr_impl;

    // for State Space Models
    uint32_t ssm_d_conv  = 0;
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_n_group = 0;
    uint32_t ssm_householder_count = 0;

    // for MiniMax-Text-01 linear attention

    // for Kimi Linear KDA
    uint32_t n_embd_head_kda = 0;

    // for ZAYA1 CCA layers: q + k channels in the conv state

    // for ZAYA1: width of the router MLP

    // hrm-text (looped H/L stacks)

    // metis16 (passes over shared layers, depth memory)

    // limite

    // inkling2

    float f_clamp_kqv      = 0.0f;
    float f_max_alibi_bias = 0.0f;
    float f_logit_scale    = 0.0f;

    // Additional scale factors (Granite/Granite MoE)
    float f_embedding_scale = 0.0f;
    float f_attention_scale = 0.0f;

    // grok-2

    float    f_attn_value_scale = 0.0f;

    bool causal_attn   = true;
    bool use_alibi     = false;
    bool attn_soft_cap = false;

    // input embedding dimension (0 = use n_embd)

    // encoder input embedding dimension (0 = use n_embd_inp())
    // e.g. the eagle3 encoder fuses target_layers * target_hidden features
    uint32_t n_embd_inp_enc_impl = 0;

    // output embedding dimension (0 = use n_embd)
    uint32_t n_embd_out_impl = 0;

    // width of the hidden state read by the NextN/MTP head (0 = use n_embd_out())
    // e.g. hyper-connection models pass all hc residual streams
    uint32_t n_embd_nextn_impl = 0;

    // output vocabulary size (0 = use the tokenizer vocabulary size)
    uint32_t n_vocab_out_impl = 0;

    uint32_t dflash_block_size       = 0;
    uint32_t dflash_conv_kernel_size = 0;
    uint32_t dflash_conv_group_size  = 0;
    uint32_t dflash_selector_rank    = 0;
    uint32_t dflash_selector_top_k   = 0;
    bool     dflash_softcap_post     = false; // DFlash2 softcaps the selector scores instead of the logits

    // nano4 smallthinker
    // use (1 + (pos + offset) / floor_scale) ^ scale instead of the nano4 log form

    // realtime models: number of tokens the output lags behind the audio input

    // each sequence is paired with an unconditional one

    // gemma3n altup

    // needed for sentence-transformers dense layers

    // xIELU

    // DSA (deepseek sparse attention)
    uint32_t indexer_n_head    = 0;
    uint32_t indexer_head_size = 0;
    uint32_t indexer_top_k     = 0;
    uint32_t indexer_kpool     = 0; // k-pool size
    // head-size parts of the cached indexer row of a token (key | gate), the pooled keys are not cached per token
    uint32_t indexer_kpool_row = 2;
    // pools are consecutive cells in sequence order, not runs of consecutive positions
    bool     indexer_kpool_by_order = false;
    // MSA

    // Indexer is "full" (1) or "shared" (0)
    // Shared indexers reuse top-k from previous full layer

    // DeepSeek-V4
    uint32_t dsv4_hc_mult              = 0;
    std::array<uint32_t, NANO_MAX_LAYERS> dsv4_compress_ratios;

    // deepseek41

    // 0 = full rank (DeepSeek-V4)
    uint32_t hc_low_rank = 0;

    // scale of the hyper-connection post gate (DeepSeek-V4 hardcodes 2.0)

    uint32_t ple_ngram_size      = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_conv_kernel     = 0;
    uint32_t ple_n_heads         = 0;   // (ngram_size - 1) * heads_per_ngram
    uint32_t ple_head_dim        = 0;
    uint32_t ple_eos_token_id    = 0;
    // the id the PLE hash stands in at image positions; 0 makes the loader fall back to EOS
    uint32_t ple_image_token_id  = 0;
    // the id the KV cells record at embedding (image) positions for the n-gram history; NANO_TOKEN_NULL = none
    nano_token ple_embd_token   = NANO_TOKEN_NULL;
    // hash constant sets, stored back to back: 1 shared by all PLE layers (qwen4exp), or 1 per PLE layer in layer order (deepseek41)
    // deepseek41 Engram: the token that pads the n-gram history, an index into nano_model::engram_token_map
    // the file lists PLE layer indices, so this is never a per-layer gguf array and can hold one bit per layer
    std::bitset<NANO_MAX_LAYERS> is_ple_impl;
    // the hash multipliers reach ~2e13 and have to stay 64-bit
    std::array<uint64_t, NANO_MAX_PLE_NGRAM>  ple_layer_multipliers;
    // head offsets and vocab sizes are token-space indices; the gather truncates them to int32 anyway
    std::array<uint32_t, NANO_MAX_PLE_HEADS>  ple_head_offsets;
    std::array<uint32_t, NANO_MAX_PLE_HEADS>  ple_head_vocab_sizes;

    bool is_ple(uint32_t il) const;

    // PLE conv history rows: (kernel - 1) * ngram_size; 0 without a PLE module
    uint32_t ple_conv_state() const;

    // qwen3vl deepstack
    // When parsed from GGUF, this implies the first N layers consume the first
    // N deepstack embeddings. Use deepstack_mapping_arr if you need a more
    // complex mapping. If using deepstack_mapping_arr, also make sure to set
    // n_deepstack_layers to the number of unique deepstack layers so that
    // n_embd_imp is accurate (see granite.cpp).
    // TODO: can be expressed via the `new n_embd_inp_impl` and remove this param
    uint32_t n_deepstack_layers = 0;

    // deepstack layer array (Granite4 Vision)
    // -1  => no deepstack
    // >=0 => input embedding index for deepstack injection

    // gemma4 per-layer embedding
    uint32_t n_embd_per_layer = 0;

    // needed by encoder-decoder models (e.g. T5, FLAN-T5)
    // ref: upstream PR #8141

    enum nano_rope_type         rope_type               = NANO_ROPE_TYPE_NONE;
    enum nano_rope_scaling_type rope_scaling_type_train = NANO_ROPE_SCALING_TYPE_NONE;

    // Resolved FFN activation flavor. Defaults to LLM_FFN_NONE (sentinel = 0).
    enum llm_ffn_op_type llm_ffn_op;

    // Step35: optional per-layer clamps for (Swi)GLU

    // this value n_pattern means that every nth layer is dense (i.e. non-SWA)
    // dense_first means whether the pattern is start with a dense layer
    // note that if n_pattern == 0, all layers are SWA
    //           if n_pattern == 1, all layers are dense
    // example 1: n_pattern = 3, dense_first = false
    //   il == 0: swa
    //   il == 1: swa
    //   il == 2: dense
    //   il == 3: swa
    //   il == 4: swa
    //   il == 5: dense
    //   il == 6: swa
    //   etc ...
    // example 2: n_pattern = 2, dense_first = true
    //   il == 0: dense
    //   il == 1: swa
    //   il == 2: dense
    //   il == 3: swa
    //   etc ...
    bool is_swa_any() const;

    bool is_swa(uint32_t il) const;

    bool is_recr(uint32_t il) const;

    uint32_t n_head(uint32_t il = 0) const;

    uint32_t n_head_kv(uint32_t il = 0) const;

    uint32_t n_ff(uint32_t il = 0) const;

    uint32_t n_ff_exp(uint32_t il = 0) const;

    uint32_t n_expert_used(uint32_t il = 0) const;

    // return the maximum n_expert_used across all layers
    uint32_t n_expert_used_max() const;

    uint32_t n_gqa(uint32_t il = 0) const;

    uint32_t n_rot(uint32_t il = 0) const;

    // dimension of main + auxiliary input embeddings
    uint32_t n_embd_inp() const;

    // dimension of the encoder input embeddings
    uint32_t n_embd_inp_enc() const;

    // dimension of output embeddings
    uint32_t n_embd_out() const;

    // dimension of the hidden state read by the NextN/MTP head
    uint32_t n_embd_nextn() const;

    // dimension of key/value embeddings for each head (per layer)
    uint32_t n_embd_head_k(uint32_t il = 0) const;
    uint32_t n_embd_head_v(uint32_t il = 0) const;

    // dimension of key embeddings across all k-v heads
    uint32_t n_embd_k_gqa(uint32_t il = 0) const;

    // dimension of value embeddings across all k-v heads
    uint32_t n_embd_v_gqa(uint32_t il = 0) const;

    // true if any layer has a different n_embd_k_gqa/n_embd_v_gqa
    bool is_n_embd_v_gqa_variable() const;

    // return the maximum n_embd_k_gqa/n_embd_v_gqa across all layers
    uint32_t n_embd_v_gqa_max() const;

    // dimension of the rolling state embeddings
    // corresponds to Mamba's conv_states size or RWKV's token_shift states size
    uint32_t n_embd_r() const;

    // dimension of the recurrent state embeddings
    uint32_t n_embd_s() const;

    uint32_t n_pos_per_embd() const;

    // note: currently only support if either all or none of the layers are MLA
    bool is_mla() const;

    bool has_rope(uint32_t il) const;

    // number of effective layers (excludes nextn layers)
    uint32_t n_layer() const;

    // note that this function uses different SWA parameters from those in the hparams
    // note: inlined on purpose for performance reasons
    // TODO: think of a better place for this function
    // TODO: pack the SWA params in a struct?
    static bool is_masked_swa(uint32_t n_swa, nano_swa_type swa_type, nano_pos p0, nano_pos p1) {
        assert(p0 >= 0 && p1 >= 0);

        switch (swa_type) {
            case NANO_SWA_TYPE_NONE:
                {
                } break;
            case NANO_SWA_TYPE_STANDARD:
                {
                    if (p1 - p0 >= (int32_t) n_swa) {
                        return true;
                    }
                } break;
            case NANO_SWA_TYPE_CHUNKED:
                {
                    const nano_pos pos_chunk_start = (p1 / n_swa) * n_swa;

                    if (p0 < pos_chunk_start) {
                        return true;
                    }
                } break;
            case NANO_SWA_TYPE_SYMMETRIC:
                {
                    const int32_t half_n_swa = (int32_t) n_swa / 2;
                    const int32_t pos_diff = p1 - p0;

                    // Mask if outside the symmetric window
                    if (pos_diff < -half_n_swa || pos_diff > half_n_swa) {
                        return true;
                    }
                } break;
        }

        return false;
    }

};

static_assert(std::is_trivially_copyable<nano_hparams>::value, "nano_hparams must be trivially copyable");
