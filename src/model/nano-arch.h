#pragma once

#include "ggml.h" // ggml_op

#include <string>
#include <set>
#include <vector>

//
// gguf constants (sync with gguf.py)
//

enum llm_arch {
    LLM_ARCH_QWEN4EXP,
    LLM_ARCH_DFLASH,
    LLM_ARCH_UNKNOWN,
};

enum llm_kv {
    LLM_KV_GENERAL_ARCHITECTURE,
    LLM_KV_GENERAL_FILE_TYPE,
    LLM_KV_GENERAL_NAME,
    LLM_KV_GENERAL_TENSOR_EXTRA_NAME,
    LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4,

    LLM_KV_VOCAB_SIZE,
    LLM_KV_VOCAB_SIZE_OUT,
    LLM_KV_CONTEXT_LENGTH,
    LLM_KV_EMBEDDING_LENGTH,
    LLM_KV_EMBEDDING_LENGTH_OUT,
    LLM_KV_EMBEDDING_LENGTH_PER_LAYER,
    LLM_KV_BLOCK_COUNT,
    LLM_KV_FEED_FORWARD_LENGTH,
    LLM_KV_EXPERT_FEED_FORWARD_LENGTH,
    LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH,
    LLM_KV_EXPERT_COUNT,
    LLM_KV_EXPERT_USED_COUNT,
    LLM_KV_EXPERT_GROUP_COUNT,
    LLM_KV_EXPERT_GROUP_USED_COUNT,
    LLM_KV_NEXTN_PREDICT_LAYERS,
    LLM_KV_HIDDEN_ACT,
    LLM_KV_LOGIT_SCALE,
    LLM_KV_FINAL_LOGIT_SOFTCAPPING,
    LLM_KV_EMBEDDING_SCALE,
    LLM_KV_FULL_ATTENTION_INTERVAL,

    LLM_KV_ATTENTION_HEAD_COUNT,
    LLM_KV_ATTENTION_HEAD_COUNT_KV,
    LLM_KV_ATTENTION_KEY_LENGTH,
    LLM_KV_ATTENTION_VALUE_LENGTH,
    LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,
    LLM_KV_ATTENTION_CAUSAL,
    LLM_KV_ATTENTION_SLIDING_WINDOW,
    LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN,
    LLM_KV_ATTENTION_SCALE,
    LLM_KV_ATTENTION_ROPE_PATTERN,

    LLM_KV_ATTENTION_VALUE_SCALE,
    LLM_KV_ATTENTION_KEY_LENGTH_SWA,
    LLM_KV_ATTENTION_VALUE_LENGTH_SWA,
    LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,
    LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
    LLM_KV_ATTENTION_INDEXER_TOP_K,
    LLM_KV_ATTENTION_COMPRESS_RATIOS,
    LLM_KV_ATTENTION_RECURRENT_LAYERS,

    LLM_KV_HYPER_CONNECTION_COUNT,
    LLM_KV_HYPER_CONNECTION_LOW_RANK,


    LLM_KV_PLE_LAYERS,
    LLM_KV_PLE_NGRAM_SIZE,
    LLM_KV_PLE_HEADS_PER_NGRAM,
    LLM_KV_PLE_CONV_KERNEL,
    LLM_KV_PLE_LAYER_MULTIPLIERS,
    LLM_KV_PLE_HEAD_OFFSETS,
    LLM_KV_PLE_HEAD_VOCAB_SIZES,
    LLM_KV_PLE_EOS_TOKEN_ID,
    LLM_KV_PLE_IMAGE_TOKEN_ID,


    LLM_KV_ROPE_DIMENSION_COUNT,
    LLM_KV_ROPE_DIMENSION_COUNT_SWA,
    LLM_KV_ROPE_DIMENSION_SECTIONS,
    LLM_KV_ROPE_SECTION_ORDER,
    LLM_KV_ROPE_FREQ_BASE,
    LLM_KV_ROPE_SCALE_LINEAR,
    LLM_KV_ROPE_SCALING_TYPE,
    LLM_KV_ROPE_SCALING_FACTOR,
    LLM_KV_ROPE_SCALING_ALPHA,
    LLM_KV_ROPE_SCALING_ATTN_FACTOR,
    LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,
    LLM_KV_ROPE_SCALING_FINETUNED,
    LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,
    LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR,
    LLM_KV_ROPE_SCALING_YARN_BETA_FAST,
    LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,

    LLM_KV_SPLIT_NO,
    LLM_KV_SPLIT_COUNT,
    LLM_KV_SPLIT_TENSORS_COUNT,

    LLM_KV_SSM_INNER_SIZE,
    LLM_KV_SSM_CONV_KERNEL,
    LLM_KV_SSM_STATE_SIZE,
    LLM_KV_SSM_TIME_STEP_RANK,
    LLM_KV_SSM_GROUP_COUNT,



    LLM_KV_TOKENIZER_MODEL,
    LLM_KV_TOKENIZER_PRE,
    LLM_KV_TOKENIZER_LIST,
    LLM_KV_TOKENIZER_TOKEN_TYPE,
    LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT,
    LLM_KV_TOKENIZER_SCORES,
    LLM_KV_TOKENIZER_MERGES,
    LLM_KV_TOKENIZER_BOS_ID,
    LLM_KV_TOKENIZER_EOS_ID,
    LLM_KV_TOKENIZER_EOT_ID,
    LLM_KV_TOKENIZER_EOM_ID,
    LLM_KV_TOKENIZER_UNK_ID,
    LLM_KV_TOKENIZER_SEP_ID,
    LLM_KV_TOKENIZER_PAD_ID,
    LLM_KV_TOKENIZER_MASK_ID,
    LLM_KV_TOKENIZER_ADD_BOS,
    LLM_KV_TOKENIZER_ADD_EOS,
    LLM_KV_TOKENIZER_ADD_SEP,
    LLM_KV_TOKENIZER_DNA_AUTO_TAGS,
    LLM_KV_TOKENIZER_ADD_PREFIX,
    LLM_KV_TOKENIZER_REMOVE_EXTRA_WS,
    LLM_KV_TOKENIZER_CLEAN_SPACES,
    LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP,
    LLM_KV_TOKENIZER_CHAT_TEMPLATE,
    LLM_KV_TOKENIZER_NORMALIZER_NFC,
    LLM_KV_TOKENIZER_NORMALIZER_LOWERCASE,
    LLM_KV_TOKENIZER_NORMALIZER_STRIP_ACCENTS,
    LLM_KV_TOKENIZER_METASPACE_PREPEND_SCHEME,
    LLM_KV_TOKENIZER_FIM_PRE_ID,
    LLM_KV_TOKENIZER_FIM_SUF_ID,
    LLM_KV_TOKENIZER_FIM_MID_ID,
    LLM_KV_TOKENIZER_FIM_PAD_ID,
    LLM_KV_TOKENIZER_FIM_REP_ID,
    LLM_KV_TOKENIZER_FIM_SEP_ID,
    LLM_KV_TOKENIZER_SUPPRESS_TOKENS,




    LLM_KV_TARGET_LAYERS,
    LLM_KV_DFLASH_BLOCK_SIZE,
    LLM_KV_DFLASH_CONV_KERNEL_SIZE,
    LLM_KV_DFLASH_CONV_GROUP_SIZE,
    LLM_KV_DFLASH_SELECTOR_RANK,
    LLM_KV_DFLASH_SELECTOR_TOP_K,
    LLM_KV_DFLASH_SELECTOR_SOFTCAP_AFTER_CORRECTION,

    // deprecated:
    LLM_KV_TOKENIZER_PREFIX_ID,
    LLM_KV_TOKENIZER_SUFFIX_ID,
    LLM_KV_TOKENIZER_MIDDLE_ID,

    // sentence-transformers dense layers in and out features
};

enum llm_tensor {
    LLM_TENSOR_TOKEN_EMBD,
    LLM_TENSOR_OUTPUT,
    LLM_TENSOR_OUTPUT_NORM,
    LLM_TENSOR_ATTN_Q,
    LLM_TENSOR_ATTN_K,
    LLM_TENSOR_ATTN_V,
    LLM_TENSOR_ATTN_QKV,
    LLM_TENSOR_ATTN_OUT,
    LLM_TENSOR_ATTN_NORM,
    LLM_TENSOR_ATTN_GATE,
    LLM_TENSOR_FFN_GATE_INP,
    LLM_TENSOR_FFN_GATE_INP_SHEXP,
    LLM_TENSOR_FFN_NORM,
    LLM_TENSOR_FFN_GATE,
    LLM_TENSOR_FFN_DOWN,
    LLM_TENSOR_FFN_UP,
    LLM_TENSOR_FFN_DOWN_EXPS, // merged experts
    LLM_TENSOR_FFN_GATE_EXPS,
    LLM_TENSOR_FFN_UP_EXPS,
    LLM_TENSOR_FFN_GATE_UP_EXPS,
    LLM_TENSOR_FFN_DOWN_SHEXP,
    LLM_TENSOR_FFN_GATE_SHEXP,
    LLM_TENSOR_FFN_UP_SHEXP,
    LLM_TENSOR_ATTN_Q_NORM,
    LLM_TENSOR_ATTN_K_NORM,
    LLM_TENSOR_PER_LAYER_TOKEN_EMBD, // gemma3n
    LLM_TENSOR_SSM_CONV1D,
    LLM_TENSOR_SSM_DT,
    LLM_TENSOR_SSM_A_NOSCAN,        // qwen3next special case with MUL instead of SSM_SCAN
    LLM_TENSOR_SSM_NORM,
    LLM_TENSOR_SSM_OUT,
    LLM_TENSOR_SSM_ALPHA,           // qwen3.5
    // Kimi Linear KDA (using SSM_ prefix for consistency)
    LLM_TENSOR_SSM_BETA,            // kimi: beta mixing coefficient and qwen3.5
    LLM_TENSOR_HC_HEAD_NORM,   // qwen4exp
    LLM_TENSOR_HC_HEAD_DOWN,   // qwen4exp
    LLM_TENSOR_HC_HEAD_UP,     // qwen4exp
    LLM_TENSOR_HC_ATTN_NORM,   // qwen4exp
    LLM_TENSOR_HC_ATTN_DOWN,   // qwen4exp
    LLM_TENSOR_HC_ATTN_UP,     // qwen4exp
    LLM_TENSOR_HC_ATTN_INJECT, // qwen4exp
    LLM_TENSOR_HC_FFN_NORM,    // qwen4exp
    LLM_TENSOR_HC_FFN_DOWN,    // qwen4exp
    LLM_TENSOR_HC_FFN_UP,      // qwen4exp
    LLM_TENSOR_HC_FFN_INJECT,  // qwen4exp
    LLM_TENSOR_HC_ATTN_DOWN_INJECT, // qwen4exp
    LLM_TENSOR_HC_FFN_DOWN_INJECT,  // qwen4exp
    LLM_TENSOR_ATTN_QKV_GATE,       // qwen4exp
    LLM_TENSOR_SSM_BETA_ALPHA_CAT,  // qwen4exp
    LLM_TENSOR_PLE_KEY,        // qwen4exp
    LLM_TENSOR_PLE_VALUE,      // qwen4exp
    LLM_TENSOR_PLE_NORM_KEY,   // qwen4exp
    LLM_TENSOR_PLE_NORM_QUERY, // qwen4exp
    LLM_TENSOR_PLE_NORM_CONV,  // qwen4exp
    LLM_TENSOR_PLE_CONV1D,     // qwen4exp
    LLM_TENSOR_ENC_OUTPUT_NORM,
    LLM_TENSOR_INDEXER_K_NORM,
    LLM_TENSOR_INDEXER_Q_PROJ,
    LLM_TENSOR_INDEXER_K_PROJ,
    LLM_TENSOR_INDEXER_Q_NORM,
    LLM_TENSOR_NEXTN_EH_PROJ,
    LLM_TENSOR_NEXTN_ENORM,
    LLM_TENSOR_NEXTN_HNORM,
    LLM_TENSOR_NEXTN_HC_HEAD_NORM, // qwen4exp: the MTP block's own hyper-connection mixer
    LLM_TENSOR_NEXTN_HC_HEAD_DOWN,
    LLM_TENSOR_NEXTN_HC_HEAD_UP,
    LLM_TENSOR_FC,
    LLM_TENSOR_DFLASH_ATTN_CONV_BASE,
    LLM_TENSOR_DFLASH_ATTN_CONV_PROJ,
    LLM_TENSOR_DFLASH_FFN_CONV_BASE,
    LLM_TENSOR_DFLASH_FFN_CONV_PROJ,
    LLM_TENSOR_DFLASH_SELECTOR_PREV,
    LLM_TENSOR_DFLASH_SELECTOR_NEXT,
    LLM_TENSOR_DFLASH_SELECTOR_HIDDEN,
};

enum llm_tensor_layer {
    LLM_TENSOR_LAYER_INPUT,
    LLM_TENSOR_LAYER_REPEATING,
    LLM_TENSOR_LAYER_OUTPUT,
};

struct LLM_KV {
    LLM_KV(llm_arch arch, const char * suffix = nullptr);

    llm_arch arch;
    const char * suffix;

    std::string operator()(llm_kv kv) const;
};

// helper to handle gguf constants
// usage:
//
//   const auto tn = LLM_TN(LLM_ARCH_NANO);
//
//   std::string name = tn(LLM_TENSOR_OUTPUT);                     -> "output"
//   std::string name = tn(LLM_TENSOR_TOKEN_EMBD, "bias");         -> "token_embd.bias"
//   std::string name = tn(LLM_TENSOR_ATTN_NORM, "weight", 3);     -> "blk.3.attn_norm.weight"
//
struct LLM_TN_IMPL {
    const llm_arch arch;
    const llm_tensor tensor;
    const char * const suffix;
    const int bid;
    const int xid;

    LLM_TN_IMPL(llm_arch arch, llm_tensor tensor, const char * suffix, int bid, int xid);

    std::string str() const;

    operator std::string() const {
        return str();
    }

    friend bool operator==(const std::string & str, const LLM_TN_IMPL & tn) {
        return str == tn.str();
    }

    friend bool operator!=(const std::string & str, const LLM_TN_IMPL & tn) {
        return str != tn.str();
    }
};

struct LLM_TN {
    LLM_TN(llm_arch arch) : arch(arch) {}

    llm_arch arch;

    LLM_TN_IMPL operator()(llm_tensor tensor, const char * suffix, int bid = -1, int xid = -1) const {
        return LLM_TN_IMPL(arch, tensor, suffix, bid, xid);
    }

    LLM_TN_IMPL operator()(llm_tensor tensor, int bid = -1, int xid = -1) const {
        return LLM_TN_IMPL(arch, tensor, nullptr, bid, xid);
    }
};

struct llm_tensor_info {
    llm_tensor_layer layer;
    ggml_op op;
};

const char * llm_arch_name(llm_arch arch);

llm_arch llm_arch_from_string(const std::string & name);

const llm_tensor_info & llm_tensor_info_for(llm_tensor tensor);

bool llm_arch_is_recurrent      (const llm_arch & arch);
bool llm_arch_is_hybrid         (const llm_arch & arch);
bool llm_arch_supports_rs_rollback(const llm_arch & arch);
bool llm_arch_supports_mixed_batch(const llm_arch & arch);
bool llm_arch_supports_act_bf16(const llm_arch & arch); // tested with BF16 activations, the other architectures use F32
