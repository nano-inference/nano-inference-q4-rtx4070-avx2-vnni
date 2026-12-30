#pragma once

#include "nano.h"
#include "nano-arch.h"
#include "nano-graph.h"
#include "nano-hparams.h"
#include "nano-memory.h"
#include "nano-vocab.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct nano_cparams;
struct nano_ubatch;
struct nano_model_loader;
struct nano_model;

// available models
enum llm_type {
    LLM_TYPE_UNKNOWN,
    LLM_TYPE_14M,
    LLM_TYPE_17M,
    LLM_TYPE_22M,
    LLM_TYPE_33M,
    LLM_TYPE_47M,
    LLM_TYPE_60M,
    LLM_TYPE_70M,
    LLM_TYPE_80M,
    LLM_TYPE_109M,
    LLM_TYPE_137M,
    LLM_TYPE_140M,
    LLM_TYPE_149M,
    LLM_TYPE_160M,
    LLM_TYPE_190M,
    LLM_TYPE_220M,
    LLM_TYPE_230M,
    LLM_TYPE_250M,
    LLM_TYPE_256M,
    LLM_TYPE_270M,
    LLM_TYPE_335M,
    LLM_TYPE_350M,
    LLM_TYPE_360M,
    LLM_TYPE_395M,
    LLM_TYPE_410M,
    LLM_TYPE_450M,
    LLM_TYPE_475M,
    LLM_TYPE_558M,
    LLM_TYPE_700M,
    LLM_TYPE_770M,
    LLM_TYPE_780M,
    LLM_TYPE_950M,
    LLM_TYPE_0_3B,
    LLM_TYPE_0_5B,
    LLM_TYPE_0_6B,
    LLM_TYPE_0_8B,
    LLM_TYPE_1B,
    LLM_TYPE_1_2B,
    LLM_TYPE_1_3B,
    LLM_TYPE_1_4B,
    LLM_TYPE_1_5B,
    LLM_TYPE_1_6B,
    LLM_TYPE_1_7B,
    LLM_TYPE_1_8B,
    LLM_TYPE_2B,
    LLM_TYPE_2_6B,
    LLM_TYPE_2_8B,
    LLM_TYPE_2_9B,
    LLM_TYPE_3B,
    LLM_TYPE_4B,
    LLM_TYPE_6B,
    LLM_TYPE_6_9B,
    LLM_TYPE_7B,
    LLM_TYPE_8B,
    LLM_TYPE_9B,
    LLM_TYPE_10B,
    LLM_TYPE_11B,
    LLM_TYPE_12B,
    LLM_TYPE_13B,
    LLM_TYPE_14B,
    LLM_TYPE_15B,
    LLM_TYPE_16B,
    LLM_TYPE_20B,
    LLM_TYPE_26B,
    LLM_TYPE_27B,
    LLM_TYPE_30B,
    LLM_TYPE_31B,
    LLM_TYPE_32B,
    LLM_TYPE_34B,
    LLM_TYPE_35B,
    LLM_TYPE_36B,
    LLM_TYPE_40B,
    LLM_TYPE_65B,
    LLM_TYPE_70B,
    LLM_TYPE_120B,
    LLM_TYPE_142B,
    LLM_TYPE_236B,
    LLM_TYPE_290B,
    LLM_TYPE_314B,
    LLM_TYPE_405B,
    LLM_TYPE_456B,
    LLM_TYPE_671B,
    LLM_TYPE_SMALL,
    LLM_TYPE_MEDIUM,
    LLM_TYPE_LARGE,
    LLM_TYPE_XL,
    LLM_TYPE_A1_7B,
    LLM_TYPE_A2_7B,
    LLM_TYPE_8x7B,
    LLM_TYPE_8x22B,
    LLM_TYPE_16x12B,
    LLM_TYPE_16x3_8B,
    LLM_TYPE_10B_128x3_66B,
    LLM_TYPE_57B_A14B,
    LLM_TYPE_816B_A42B,
    LLM_TYPE_78B_A3_5B,  // Bienenelfe1
    LLM_TYPE_17B_16E, // nano4 Scout
    LLM_TYPE_17B_128E, // nano4 Maverick
    LLM_TYPE_A13B,
    LLM_TYPE_1B_A400M, // Granite3 MoE
    LLM_TYPE_3B_A800M, // Granite3 MoE
    LLM_TYPE_7B_A1B,
    LLM_TYPE_8B_A1B, // lfm2moe
    LLM_TYPE_7_9B_A1_3B, // Ling-3.0-tiny
    LLM_TYPE_12B_A2_5B,
    LLM_TYPE_16B_A1B,
    LLM_TYPE_21B_A3B, // Ernie MoE small
    LLM_TYPE_24B_A2B, // lfm2moe
    LLM_TYPE_26B_A4B, // Gemma4
    LLM_TYPE_29B_A4B, // Raon-1 mini
    LLM_TYPE_30B_A3B,
    LLM_TYPE_31B_A3_5B,
    LLM_TYPE_32B_A9B, // Granite4 Hybrid
    LLM_TYPE_35B_A3B, // Qwen3.5
    LLM_TYPE_48B_A3B, // Kimi Linear
    LLM_TYPE_75B_A9B, // Nemotron 3 Puzzle
    LLM_TYPE_80B_A3B, // Qwen3 Next
    LLM_TYPE_A3B,     // Qwen3.8 Flash Next
    LLM_TYPE_100B_A6B,
    LLM_TYPE_102B_A12B, // Solar-Open
    LLM_TYPE_106B_A12B, // GLM-4.5-Air
    LLM_TYPE_118B_A8B,  // Laguna-S-2
    LLM_TYPE_120B_A12B, // Nemotron 3 Super
    LLM_TYPE_122B_A10B, // Qwen3.5
    LLM_TYPE_124B_A5_1B, // Ling-3.0-flash
    LLM_TYPE_196B_A11B, // Step3.5-Flash
    LLM_TYPE_230B_A10B, // Minimax M2
    LLM_TYPE_428B_A23B, // Minimax M3
    LLM_TYPE_235B_A22B,
    LLM_TYPE_288B_A19B, // dots3-note
    LLM_TYPE_300B_A47B, // Ernie MoE big
    LLM_TYPE_310B_A15B, // /MiMo-V2-Flash
    LLM_TYPE_355B_A32B, // GLM-4.5
    LLM_TYPE_397B_A17B, // Qwen3.5
    LLM_TYPE_685B_A37B, // DeepSeek V3.2
    LLM_TYPE_744B_A40B, // GLM-5
    LLM_TYPE_2_8T_A50B, // Kimi-K3
    LLM_TYPE_320B_A18B, // GLM-5.3-Flash
    LLM_TYPE_E2B,
    LLM_TYPE_E4B,
};

std::string nano_rope_scaling_type_name(nano_rope_scaling_type rope_scaling_type);
std::string nano_rope_section_order_name(nano_rope_section_order rope_section_order);

struct nano_layer_nextn {
    struct ggml_tensor * eh_proj               = nullptr;
    struct ggml_tensor * enorm                 = nullptr;
    struct ggml_tensor * hnorm                 = nullptr;

    // qwen4exp: the MTP block collapses its hyper-connection streams with its own mixer
    struct ggml_tensor * hc_head_norm          = nullptr;
    struct ggml_tensor * hc_head_down          = nullptr;
    struct ggml_tensor * hc_head_up            = nullptr;
};

struct nano_layer {
    // normalization
    struct ggml_tensor * attn_norm       = nullptr;
    struct ggml_tensor * attn_q_norm     = nullptr;
    struct ggml_tensor * attn_k_norm     = nullptr;
    struct ggml_tensor * ssm_norm        = nullptr;

    // attention
    struct ggml_tensor * wq        = nullptr;
    struct ggml_tensor * wk        = nullptr;
    struct ggml_tensor * wv        = nullptr;
    struct ggml_tensor * k_cache_s = nullptr;
    struct ggml_tensor * v_cache_s = nullptr;
    struct ggml_tensor * wo        = nullptr;
    struct ggml_tensor * wqkv      = nullptr;
    struct ggml_tensor * wq_b      = nullptr;
    struct ggml_tensor * wk_b      = nullptr;
    struct ggml_tensor * wv_b      = nullptr;
    struct ggml_tensor * wqkv_b    = nullptr;
    struct ggml_tensor * wqkv_gate = nullptr;
    // K2 Horizon MoVA

    // relative position bias

    // normalization
    struct ggml_tensor * ffn_norm         = nullptr;

    // ff
    struct ggml_tensor * ffn_gate     = nullptr; // w1
    struct ggml_tensor * ffn_down     = nullptr; // w2
    struct ggml_tensor * ffn_up       = nullptr; // w3

    // ff MoE
    struct ggml_tensor * ffn_gate_inp      = nullptr;
    struct ggml_tensor * ffn_gate_exps     = nullptr;
    struct ggml_tensor * ffn_down_exps     = nullptr;
    struct ggml_tensor * ffn_up_exps       = nullptr;
    struct ggml_tensor * ffn_gate_up_exps  = nullptr;

    // ff MoE latent proj

    // ff MoE norms around the experts, in latent space

    // ff shared expert output norm

    // norm preserving residual coefficients

    // value residual mix

    // ff shared expert (shexp)
    struct ggml_tensor * ffn_gate_inp_shexp = nullptr;
    struct ggml_tensor * ffn_gate_shexp     = nullptr;
    struct ggml_tensor * ffn_down_shexp     = nullptr;
    struct ggml_tensor * ffn_up_shexp       = nullptr;

    // ff adjugate experts (chexps)

    // ff bias

    struct ggml_tensor * dflash_attn_conv_base = nullptr;
    struct ggml_tensor * dflash_attn_conv_proj = nullptr;
    struct ggml_tensor * dflash_ffn_conv_base  = nullptr;
    struct ggml_tensor * dflash_ffn_conv_proj  = nullptr;

    // mamba proj
    struct ggml_tensor * ssm_dt  = nullptr;
    struct ggml_tensor * ssm_out = nullptr;

    // mamba
    struct ggml_tensor * ssm_conv1d = nullptr;
    struct ggml_tensor * ssm_a      = nullptr;

    // mamba bias

    // qwen3next

    // qwen3.5
    struct ggml_tensor * ssm_alpha = nullptr;

    // rwkv

    // rwkv7

    // rope factors
    struct ggml_tensor * rope_freqs = nullptr;

    // altup & laurel

    // openai-moe

    // quark

    // DeepSeek-V4

    // cogvlm

    // xIELU activation parameters for Apertus

    // Kimi Linear KDA (using ssm_ prefix for consistency)
    // Note: ssm_dt_b already exists above (mamba bias), reused for Kimi dt_bias
    struct ggml_tensor * ssm_beta   = nullptr;

    // kimi-k3

    // DSA (deepseek sparse attention)

    // SSMax: per-head query scale s * log(pos + 1) + b

    // glm5-next k-pool indexer
    // hy_v4_flash: what the k-pool pools

    // deepseek41
    // hy_v4_flash: engram_kv bias, per-head norm of the looked-up rows, scale and offset of the delta

    // MSA
    struct ggml_tensor * index_q_proj = nullptr;
    struct ggml_tensor * index_k_proj = nullptr;
    struct ggml_tensor * index_q_norm = nullptr;
    struct ggml_tensor * index_k_norm = nullptr;

    struct ggml_tensor * hc_attn_norm   = nullptr;
    struct ggml_tensor * hc_attn_down   = nullptr;
    struct ggml_tensor * hc_attn_up     = nullptr;
    struct ggml_tensor * hc_attn_inject = nullptr;
    struct ggml_tensor * hc_ffn_norm    = nullptr;
    struct ggml_tensor * hc_ffn_down    = nullptr;
    struct ggml_tensor * hc_ffn_up      = nullptr;
    struct ggml_tensor * hc_ffn_inject  = nullptr;
    struct ggml_tensor * hc_attn_down_inject = nullptr; // [hc_attn_down | hc_attn_inject] in one weight
    struct ggml_tensor * hc_ffn_down_inject  = nullptr; // [hc_ffn_down | hc_ffn_inject] in one weight
    struct ggml_tensor * wqkv_z              = nullptr; // [wqkv | wqkv_gate] in one weight
    struct ggml_tensor * ssm_beta_alpha_cat  = nullptr; // [ssm_beta | ssm_alpha] in one weight, unlike the grouped ssm_beta_alpha

    struct ggml_tensor * ple_key        = nullptr;
    struct ggml_tensor * ple_value      = nullptr;
    struct ggml_tensor * ple_norm_key   = nullptr;
    struct ggml_tensor * ple_norm_query = nullptr;
    struct ggml_tensor * ple_norm_conv  = nullptr;
    struct ggml_tensor * ple_conv1d     = nullptr;

    // gemma4 layer output scale, reused for talkie embedding skip scale

    // metis16 per-pass hyper-connection mixes, attention pass LoRA, expert route embeddings

    // limite

    // inkling2

    struct nano_layer_nextn nextn;

};

struct nano_device {
    ggml_backend_dev_t dev;
};

struct nano_prec_policy {
    // the key is the weight tensor `res->src[0]`, stores the recommended accumulation type of the op
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_acc;

    // the key is the weight tensor `res->src[0]`, stores the recommended activation precision type
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_src1;

    bool apply(ggml_tensor * res, const ggml_tensor * w = nullptr) const;

    void set_acc(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_acc[w] = prec;
        }
    }

    void set_src1(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_src1[w] = prec;
        }
    }

    ggml_prec get_src1(const ggml_tensor * w) const {
        const auto it = prec_src1.find(w);
        return it != prec_src1.end() ? it->second : GGML_PREC_UNDEFINED;
    }

    void load(nano_model_loader & ml, const nano_model & model);
};

// ".scale" / ".input_scale" tensors of the matmul weights, keyed by weight
struct nano_weight_scales {
    std::unordered_map<const ggml_tensor *, ggml_tensor *> scale;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> input_scale;

    ggml_tensor * get(const ggml_tensor * w) const {
        auto it = scale.find(w);
        if (it == scale.end() && w->view_src) {
            it = scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            GGML_ASSERT(it == scale.end() || ggml_nelements(it->second) == 1);
        }
        return it == scale.end() ? nullptr : it->second;
    }

    ggml_tensor * get_input(const ggml_tensor * w) const {
        auto it = input_scale.find(w);
        if (it == input_scale.end() && w->view_src) {
            it = input_scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            GGML_ASSERT(it == input_scale.end() || ggml_nelements(it->second) == 1);
        }
        return it == input_scale.end() ? nullptr : it->second;
    }
};

struct nano_rope_params {
    int32_t n_rot      = 0; // 0 if the layer has no RoPE
    int32_t n_offs     = 0; // first rotated dim in a cached K head
    int32_t type       = NANO_ROPE_TYPE_NONE;
    int32_t n_ctx_orig = 0;

    float freq_base   = 0.0f;
    float freq_scale  = 0.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast   = 0.0f;
    float beta_slow   = 0.0f;

    ggml_tensor * factors = nullptr;
    ggml_tensor * k_norm  = nullptr; // K norm weight applied after RoPE, a K-shift has to undo it
};

struct nano_model {
    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;
    const LLM_TN tn;
    nano_model_loader * ml = nullptr;

    static constexpr int TENSOR_NOT_REQUIRED    = 1 << 0;
    static constexpr int TENSOR_DUPLICATED      = 1 << 1;
    static constexpr int TENSOR_SKIP            = 1 << 2;
    static constexpr int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static constexpr int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static constexpr int TENSOR_READ_LAZY       = 1 << 5;
    static constexpr int TENSOR_NO_SCALE        = 1 << 6;

    std::string name = "n/a";

    nano_hparams hparams = {};
    nano_vocab   vocab;

    // per-tensor activation precision policy
    nano_prec_policy prec_policy;

    nano_weight_scales w_scales;

    // see nano_model_set_attn_rot
    bool attn_rot = true;

    struct ggml_tensor * tok_embd   = nullptr;

    struct ggml_tensor * output_norm     = nullptr;
    struct ggml_tensor * output_norm_b   = nullptr;
    struct ggml_tensor * output          = nullptr;
    struct ggml_tensor * output_norm_enc = nullptr;

    // gemma3n altup
    struct ggml_tensor * per_layer_tok_embd   = nullptr;
    struct ggml_tensor * per_layer_tok_embd_s = nullptr; // optional scalar scale of an FP8 table
    float per_layer_tok_embd_scale            = 1.0f;    // value of per_layer_tok_embd_s, read after load
    // Destruction order matters: ple_reader (declared second) joins its reaper thread before ple_async_buf is freed.
    ggml_backend_buffer_ptr                       ple_async_buf; // 2-slot pinned mapped staging buffer for async PLE overlap
    std::unique_ptr<struct nano_file_row_reader> ple_reader;    // batched io_uring page-cache reader for file-mapped PLE

    // limite value embeddings

    struct ggml_tensor * hc_head_norm = nullptr;
    struct ggml_tensor * hc_head_down = nullptr;
    struct ggml_tensor * hc_head_up   = nullptr;

    // dflash2 feature fusion and selector
    struct ggml_tensor * fc = nullptr;

    struct ggml_tensor * dflash_selector_prev   = nullptr;
    struct ggml_tensor * dflash_selector_next   = nullptr;
    struct ggml_tensor * dflash_selector_hidden = nullptr;

    // target-model extracted layer ids for dflash2
    std::vector<int32_t> target_layer_ids;

    std::vector<nano_layer> layers;

    // Trailing KV slots share the weights and device of these layers.
    std::vector<uint32_t> layer_reuse;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // the gguf metadata string arrays kept after load, see load_hparams()
    std::unordered_map<std::string, std::vector<std::string>> gguf_kv_arr;

    // list of devices used in this model
    std::vector<nano_device> devices;

    // the model files memory mapped in host memory
    struct mapping {
        std::string  path;
        const void * addr;
        size_t       size;
    };
    std::vector<mapping> get_mappings() const;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    // which tensors can be prefetched - driven by TENSOR_READ_LAZY
    std::unordered_set<const ggml_tensor *> can_prefetch;

    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    explicit nano_model(const nano_model_params & params);
    virtual ~nano_model();

    std::string arch_name() const;
    std::string type_name() const;

    std::string desc() const;

    nano_ftype ftype() const;

    size_t size() const; // file size
    size_t n_tensors() const;
    size_t n_devices() const;
    const float * tensor_split() const;

    uint32_t n_gpu_layers() const;
    nano_split_mode split_mode() const;
    nano_load_mode  load_mode()  const;
    bool no_alloc() const;
    bool no_host()  const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // part of the host memory in memory_breakdown that is read on demand from the mapped file, whatever the load mode
    size_t lazy_size() const;

    // total number of parameters in the model
    uint64_t n_elements() const;

    void print_info() const;

    ggml_backend_dev_t dev_layer(int il) const;
    ggml_backend_dev_t dev_output() const;

    ggml_backend_buffer_type_t select_buft(int il) const;

    bool has_tensor_overrides() const;

    const struct ggml_tensor * get_tensor(const char * name) const;

    // the RoPE of a layer, used by both the model graph and the K-shift
    nano_rope_params get_rope_params(const nano_cparams & cparams, int il) const;

    // same, for the keys of the lightning indexer
    nano_rope_params get_rope_params_indexer(const nano_cparams & cparams, int il) const;

    // the YaRN attention factor before the ggml cancellation and rope_attn_factor multiplier
    float get_yarn_attn_factor(const nano_cparams & cparams) const;

    float get_rope_freq_base (const nano_cparams & cparams, int il) const;
    float get_rope_freq_scale(const nano_cparams & cparams, int il) const;

    ggml_tensor * get_rope_factors(const nano_cparams & cparams, int il) const;

    // the memory of a context, nullptr when the model keeps nothing between batches
    // the default is a recurrent, hybrid or attention memory, with the layers from get_memory_layers()
    nano_memory_i * create_memory(const nano_memory_params & params, const nano_cparams & cparams) const;

    // the layers kept by each part of the default memory
    struct memory_layers {
        nano_memory_i::layer_filter_cb attn;  // attention KV cache
        nano_memory_i::layer_filter_cb recr;  // recurrent state of hybrid models
        nano_memory_i::layer_filter_cb idx;   // indexer key cache of hybrid models
        nano_memory_i::layer_reuse_cb  reuse; // layers that read the KV cache of another layer
        nano_memory_i::layer_share_cb  share; // layers that read the KV cache of cparams.ctx_other
    };

    virtual memory_layers get_memory_layers(const nano_memory_params & params, const nano_cparams & cparams) const;

    // graph size budget: max graph nodes per model tensor
    virtual uint32_t graph_nodes_per_tensor() const { return 8; }

    ggml_cgraph * build_graph(const llm_graph_params & params) const;

    ggml_tensor * create_tensor(nano_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // convenience overload of create_tensor that doesn't require nano_model_loader
    ggml_tensor * create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // helper: try merged gate_up_exps first, fall back to separate gate and up
    void create_tensor_gate_up_exps(nano_layer & layer, int bid, int64_t n_embd_,
                int64_t n_ff_, int64_t n_expert_, int flags);

    // helper: try to load merged qkv first, fall back to separate q, k, v
    void create_tensor_qkv(nano_layer & layer, int bid,
                int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
                int flags);

    // helper: tensor flags for a file that holds the trunk, the NextN layers, or both
    struct nextn_flags_t {
        int trunk; // TENSOR_NOT_REQUIRED when the file holds only the NextN layers
        int mtp;   // TENSOR_NOT_REQUIRED when the file holds only the trunk, TENSOR_SKIP when MTP is not loaded
    };
    nextn_flags_t nextn_flags(nano_model_loader & ml, llm_tensor trunk_probe = LLM_TENSOR_ATTN_NORM) const;

    void load_stats  (nano_model_loader & ml);
    void load_hparams(nano_model_loader & ml);
    void load_vocab  (nano_model_loader & ml);
    bool load_tensors(nano_model_loader & ml); // returns false if cancelled by progress_callback
    void load_prec_policy(nano_model_loader & ml);

    // model must define these
    virtual void load_arch_hparams(nano_model_loader & ml) = 0;
    virtual void load_arch_tensors(nano_model_loader & ml) = 0;
    virtual std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const = 0;

protected:
    // attention KV cache of the default memory, with SWA when the model uses it
    nano_memory_i * create_memory_attn(const nano_memory_params & params, const nano_cparams & cparams, const memory_layers & layers) const;

    // attention and recurrent layers of the trunk of a hybrid model, without the NextN block
    memory_layers get_memory_layers_trunk() const;

    nano_model_params params;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

nano_model * nano_model_create(llm_arch arch, const nano_model_params & params);
nano_model * nano_model_create(nano_model_loader & ml, const nano_model_params & params);

uint32_t nano_model_n_layer_offload(const struct nano_model * model);

const char * llm_type_name(llm_type type);

// convenience macro for loading local variables for load_tensors() in nano_model
// note: cast to int64_t since we will use these for the tensor dimensions
#define NANO_LOAD_LOCALS \
    const int     n_layer        = hparams.n_layer();        GGML_UNUSED(n_layer); \
    const int     n_layer_all    = hparams.n_layer_all;      GGML_UNUSED(n_layer_all); \
    const int     n_layer_nextn  = hparams.n_layer_nextn;    GGML_UNUSED(n_layer_nextn); \
    const int64_t n_head         = hparams.n_head();         GGML_UNUSED(n_head); \
    const int64_t n_head_kv      = hparams.n_head_kv();      GGML_UNUSED(n_head_kv); \
    const int64_t n_embd         = hparams.n_embd;           GGML_UNUSED(n_embd); \
    const int64_t n_embd_k_gqa   = hparams.n_embd_k_gqa();   GGML_UNUSED(n_embd_k_gqa); \
    const int64_t n_embd_v_gqa   = hparams.n_embd_v_gqa();   GGML_UNUSED(n_embd_v_gqa); \
    const int64_t n_embd_head_k  = hparams.n_embd_head_k();  GGML_UNUSED(n_embd_head_k); \
    const int64_t n_embd_head_v  = hparams.n_embd_head_v();  GGML_UNUSED(n_embd_head_v); \
    const int64_t n_ff           = hparams.n_ff();           GGML_UNUSED(n_ff); \
    const int64_t n_embd_gqa     = n_embd_v_gqa;             GGML_UNUSED(n_embd_gqa); \
    const int64_t n_vocab        = vocab.n_tokens();         GGML_UNUSED(n_vocab); \
    const int64_t n_token_types  = vocab.n_token_types();    GGML_UNUSED(n_token_types); \
    const int64_t n_rot          = hparams.n_rot();          GGML_UNUSED(n_rot); \
    const int64_t n_expert       = hparams.n_expert;         GGML_UNUSED(n_expert); \
    const int64_t n_expert_used  = hparams.n_expert_used();  GGML_UNUSED(n_expert_used); \
    const int64_t n_ctx_train    = hparams.n_ctx_train;      GGML_UNUSED(n_ctx_train);

// For internal test use
// TODO: remove
