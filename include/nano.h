#ifndef NANO_H
#define NANO_H

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

#ifdef NANO_SHARED
#        define NANO_API __attribute__ ((visibility ("default")))
#else
#    define NANO_API
#endif

#    define DEPRECATED(func, hint) func __attribute__((deprecated(hint)))

#define NANO_DEFAULT_SEED 0xFFFFFFFF

#define NANO_TOKEN_NULL -1

#ifdef __cplusplus
extern "C" {
#endif

    //
    // C interface
    //
    // TODO: show sample usage
    //

    struct nano_vocab;
    struct nano_model;
    struct nano_context;
    struct nano_sampler;

    typedef struct nano_memory_i * nano_memory_t;

    typedef int32_t nano_pos;
    typedef int32_t nano_token;
    typedef int32_t nano_seq_id;

    enum nano_vocab_type {
        NANO_VOCAB_TYPE_NONE   = 0, // For models without vocab
        NANO_VOCAB_TYPE_BPE    = 2, // GPT-2 tokenizer based on byte-level BPE
    };

    enum nano_rope_type {
        NANO_ROPE_TYPE_NONE   = -1,
        NANO_ROPE_TYPE_NORM   = 0,
        NANO_ROPE_TYPE_NEOX   = GGML_ROPE_TYPE_NEOX,
        NANO_ROPE_TYPE_MROPE  = GGML_ROPE_TYPE_MROPE,
        NANO_ROPE_TYPE_IMROPE = GGML_ROPE_TYPE_IMROPE,
        NANO_ROPE_TYPE_VISION = GGML_ROPE_TYPE_VISION,
    };

    enum nano_token_type { //TODO: remove, required until per token attributes are available from GGUF file
        NANO_TOKEN_TYPE_UNDEFINED    = 0,
        NANO_TOKEN_TYPE_NORMAL       = 1,
        NANO_TOKEN_TYPE_UNKNOWN      = 2,
        NANO_TOKEN_TYPE_CONTROL      = 3,
        NANO_TOKEN_TYPE_USER_DEFINED = 4,
        NANO_TOKEN_TYPE_UNUSED       = 5,
        NANO_TOKEN_TYPE_BYTE         = 6,
    };

    enum nano_token_attr {
        NANO_TOKEN_ATTR_UNDEFINED    = 0,
        NANO_TOKEN_ATTR_UNKNOWN      = 1 << 0,
        NANO_TOKEN_ATTR_UNUSED       = 1 << 1,
        NANO_TOKEN_ATTR_NORMAL       = 1 << 2,
        NANO_TOKEN_ATTR_CONTROL      = 1 << 3,  // SPECIAL?
        NANO_TOKEN_ATTR_USER_DEFINED = 1 << 4,
        NANO_TOKEN_ATTR_BYTE         = 1 << 5,
        NANO_TOKEN_ATTR_NORMALIZED   = 1 << 6,
        NANO_TOKEN_ATTR_LSTRIP       = 1 << 7,
        NANO_TOKEN_ATTR_RSTRIP       = 1 << 8,
        NANO_TOKEN_ATTR_SINGLE_WORD  = 1 << 9,
    };

    // model file types
    enum nano_ftype {
        NANO_FTYPE_ALL_F32              = 0,
        NANO_FTYPE_MOSTLY_F16           = 1,  // except 1d tensors
        NANO_FTYPE_MOSTLY_Q4_0          = 2,  // except 1d tensors
        NANO_FTYPE_MOSTLY_Q4_1          = 3,  // except 1d tensors
        // NANO_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4,  // tok_embeddings.weight and output.weight are F16
        // NANO_FTYPE_MOSTLY_Q4_2       = 5,  // support has been removed
        // NANO_FTYPE_MOSTLY_Q4_3       = 6,  // support has been removed
        NANO_FTYPE_MOSTLY_Q8_0          = 7,  // except 1d tensors
        NANO_FTYPE_MOSTLY_Q5_0          = 8,  // except 1d tensors
        NANO_FTYPE_MOSTLY_Q5_1          = 9,  // except 1d tensors
        NANO_FTYPE_MOSTLY_Q2_K          = 10, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q3_K_S        = 11, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q3_K_M        = 12, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q3_K_L        = 13, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q4_K_S        = 14, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q4_K_M        = 15, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q5_K_S        = 16, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q5_K_M        = 17, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q6_K          = 18, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ2_XXS       = 19, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ2_XS        = 20, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q2_K_S        = 21, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ3_XS        = 22, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ3_XXS       = 23, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ1_S         = 24, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ4_NL        = 25, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ3_S         = 26, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ3_M         = 27, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ2_S         = 28, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ2_M         = 29, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ4_XS        = 30, // except 1d tensors
        NANO_FTYPE_MOSTLY_IQ1_M         = 31, // except 1d tensors
        NANO_FTYPE_MOSTLY_BF16          = 32, // except 1d tensors
        //NANO_FTYPE_MOSTLY_Q4_0_4_4      = 33, // removed from gguf files, use Q4_0 and runtime repack
        //NANO_FTYPE_MOSTLY_Q4_0_4_8      = 34, // removed from gguf files, use Q4_0 and runtime repack
        //NANO_FTYPE_MOSTLY_Q4_0_8_8      = 35, // removed from gguf files, use Q4_0 and runtime repack
        NANO_FTYPE_MOSTLY_TQ1_0         = 36, // except 1d tensors
        NANO_FTYPE_MOSTLY_TQ2_0         = 37, // except 1d tensors
        NANO_FTYPE_MOSTLY_MXFP4_MOE     = 38, // except 1d tensors
        NANO_FTYPE_MOSTLY_NVFP4         = 39, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q1_0          = 40, // except 1d tensors
        NANO_FTYPE_MOSTLY_Q2_0          = 41, // except 1d tensors
        NANO_FTYPE_MOSTLY_F8_E4M3       = 42, // except 1d tensors
        NANO_FTYPE_MOSTLY_PTQ1_0        = 143, // except 1d tensors

        NANO_FTYPE_GUESSED = 1024, // not specified in the model file
    };

    // Get the model file type (quantization) as a string, e.g. "Q8_0" or "Q4_K - Medium"
    NANO_API const char * nano_ftype_name(enum nano_ftype ftype);

    enum nano_rope_scaling_type {
        NANO_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
        NANO_ROPE_SCALING_TYPE_NONE        = 0,
        NANO_ROPE_SCALING_TYPE_LINEAR      = 1,
        NANO_ROPE_SCALING_TYPE_YARN        = 2,
        NANO_ROPE_SCALING_TYPE_LONGROPE    = 3,
        NANO_ROPE_SCALING_TYPE_MAX_VALUE   = NANO_ROPE_SCALING_TYPE_LONGROPE,
    };

    enum nano_attention_type {
        NANO_ATTENTION_TYPE_UNSPECIFIED = -1,
        NANO_ATTENTION_TYPE_CAUSAL      = 0,
        NANO_ATTENTION_TYPE_NON_CAUSAL  = 1,
    };

    enum nano_flash_attn_type {
        NANO_FLASH_ATTN_TYPE_AUTO     = -1,
        NANO_FLASH_ATTN_TYPE_DISABLED = 0,
        NANO_FLASH_ATTN_TYPE_ENABLED  = 1,
    };

    NANO_API const char * nano_flash_attn_type_name(enum nano_flash_attn_type flash_attn_type);

    enum nano_split_mode {
        NANO_SPLIT_MODE_NONE   = 0, // single GPU
        NANO_SPLIT_MODE_LAYER  = 1, // split layers and KV across GPUs
    };

    enum nano_load_mode {
        NANO_LOAD_MODE_AUTO       = -1, // auto-detect based on device capabilities
        NANO_LOAD_MODE_NONE       =  0, // no special loading mode
        NANO_LOAD_MODE_MMAP       =  1, // memory map the model
        NANO_LOAD_MODE_MLOCK      =  2, // force system to keep model in RAM rather than swapping or compressing
        NANO_LOAD_MODE_MMAP_MLOCK =  3, // mmap + force system to keep model in RAM rather than swapping or compressing
        NANO_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available
    };

    NANO_API const char * nano_load_mode_name(enum nano_load_mode load_mode);
    enum nano_lazy_mode {
        NANO_LAZY_MODE_OFF  = 0, // always read the whole tensor up front
        NANO_LAZY_MODE_AUTO = 1, // lazy only for marked tensors larger than 4 GiB (requires mmap)
        NANO_LAZY_MODE_ON   = 2, // read the rows of tensors marked by the arch on demand (requires mmap)
    };

    enum nano_context_type {
        NANO_CONTEXT_TYPE_DEFAULT = 0,
        NANO_CONTEXT_TYPE_MTP     = 1,
    };

    // the head on the block of a DFlash draft model
    enum nano_dflash_variant {
        NANO_DFLASH_VARIANT_NONE     = -1, // not a DFlash draft model
        NANO_DFLASH_VARIANT_DFLASH2  = 1,
    };

    // TODO: simplify (upstream PR #9294)
    typedef struct nano_token_data {
        nano_token id; // token id
        float logit;    // log-odds of the token
        float p;        // probability of the token
    } nano_token_data;

    typedef struct nano_token_data_array {
        // TODO: consider SoA
        // NOTE: this pointer can be modified by the samplers
        nano_token_data * data;
        size_t size;
        int64_t selected; // this is the index in the data array (i.e. not the token id)
        bool sorted;      // note: do not assume the data is sorted - always check this flag
    } nano_token_data_array;

    typedef bool (*nano_progress_callback)(float progress, void * user_data);

    // Input data for nano_encode/nano_decode
    // A nano_batch object can contain input about one or many sequences
    // The provided arrays (i.e. token, embd, pos, etc.) must have size of n_tokens
    //
    // - token  : the token ids of the input (used when embd is NULL)
    // - embd   : token embeddings (i.e. float vector of size n_embd) (used when token is NULL)
    // - pos    : the positions of the respective token in the sequence
    //            (if set to NULL, the token position will be tracked automatically by nano_encode/nano_decode)
    // - seq_id : the sequence to which the respective token belongs
    //            (if set to NULL, the sequence ID will be assumed to be 0)
    // - logits : if zero, the logits (and/or the embeddings) for the respective token will not be output
    //            (if set to NULL:
    //               - if embeddings: all tokens are output
    //               - if not:        only the last token is output
    //            )
    //
    // [DEPRECATED] use nano_batch_ext instead
    typedef struct nano_batch {
        int32_t n_tokens;

        nano_token  *  token;
        float        *  embd;
        nano_pos    *  pos;
        int32_t      *  n_seq_id;
        nano_seq_id ** seq_id;
        int8_t       *  logits;
    } nano_batch;

    enum nano_model_kv_override_type {
        NANO_KV_OVERRIDE_TYPE_INT,
        NANO_KV_OVERRIDE_TYPE_FLOAT,
        NANO_KV_OVERRIDE_TYPE_BOOL,
        NANO_KV_OVERRIDE_TYPE_STR,
    };

    enum nano_model_meta_key {
        NANO_MODEL_META_KEY_SAMPLING_SEQUENCE,
        NANO_MODEL_META_KEY_SAMPLING_TOP_K,
        NANO_MODEL_META_KEY_SAMPLING_TOP_P,
        NANO_MODEL_META_KEY_SAMPLING_MIN_P,
        NANO_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY,
        NANO_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD,
        NANO_MODEL_META_KEY_SAMPLING_TEMP,
        NANO_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N,
        NANO_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT,
        NANO_MODEL_META_KEY_SAMPLING_MIROSTAT,
        NANO_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU,
        NANO_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA,
    };

    enum nano_process_type {
        NANO_PROCESS_TYPE_DECODE,
    };

    struct nano_model_kv_override {
        enum nano_model_kv_override_type tag;

        char key[128];

        union {
            int64_t val_i64;
            double  val_f64;
            bool    val_bool;
            char    val_str[128];
        };
    };

    struct nano_model_tensor_buft_override {
        const char * pattern;
        ggml_backend_buffer_type_t buft;
    };

    struct nano_model_params {
        // NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)
        ggml_backend_dev_t * devices;

        // NULL-terminated list of buffer types to use for tensors that match a pattern
        const struct nano_model_tensor_buft_override * tensor_buft_overrides;

        int32_t n_gpu_layers; // number of layers to store in VRAM, a negative value means all layers
        enum nano_split_mode split_mode; // how to split the model across multiple GPUs
        enum nano_load_mode  load_mode;  // how to load the model

        enum nano_lazy_mode lazy_mode; // on-demand reading of tensors marked by the arch

        // the GPU that is used for the entire model when split_mode is NANO_SPLIT_MODE_NONE
        int32_t main_gpu;

        // proportion of the model (layers or rows) to offload to each GPU, size: nano_max_devices()
        const float * tensor_split;

        // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
        // If the provided progress_callback returns true, model loading continues.
        // If it returns false, model loading is immediately aborted.
        nano_progress_callback progress_callback;

        // context pointer passed to the progress callback
        void * progress_callback_user_data;

        // override key-value pairs of the model meta data
        const struct nano_model_kv_override * kv_overrides;

        // Keep the booleans together to avoid misalignment during copy-by-value.
        bool vocab_only;      // only load the vocabulary, no weights
        bool check_tensors;   // validate model tensor data
        bool use_extra_bufts; // use extra buffer types (used for weight repacking)
        bool no_host;         // bypass host buffer allowing extra buffers to be used
        bool no_alloc;        // only load metadata and simulate memory allocations
    };

    struct nano_sampler_seq_config {
        nano_seq_id           seq_id;
        struct nano_sampler * sampler;
    };

    // NOTE: changing the default values of parameters marked as [EXPERIMENTAL] may cause crashes or incorrect results in certain configurations
    //       upstream PR #7544
    struct nano_context_params {
        uint32_t n_ctx;                 // text context, 0 = from model
        uint32_t n_batch;               // logical maximum batch size that can be submitted to nano_decode
        uint32_t n_ubatch;              // physical maximum batch size
        uint32_t n_seq_max;             // max number of sequences (i.e. distinct states for recurrent models)
        uint32_t n_rs_seq;              // number of recurrent-state snapshots per seq for rollback (0 = no rollback) [EXPERIMENTAL]
        uint32_t n_outputs_max;         // max outputs in a ubatch (0 = n_batch)
        uint32_t n_outputs_max_per_seq; // max outputs per sequence (0 = n_outputs_max)
        int32_t  n_threads;             // number of threads to use for generation
        int32_t  n_threads_batch;       // number of threads to use for batch processing

        enum nano_context_type      ctx_type;          // set the context type (e.g. MTP)
        enum nano_rope_scaling_type rope_scaling_type; // RoPE scaling type, from `enum nano_rope_scaling_type`
        enum nano_attention_type    attention_type;    // attention type to use for embeddings
        enum nano_flash_attn_type   flash_attn_type;   // when to enable Flash Attention

        // ref: upstream PR #2054
        float    rope_freq_base;   // RoPE base frequency, 0 = from model
        float    rope_freq_scale;  // RoPE frequency scaling factor, 0 = from model
        float    yarn_ext_factor;  // YaRN extrapolation mix factor, negative = from model
        float    yarn_attn_factor; // YaRN magnitude scaling factor
        float    yarn_beta_fast;   // YaRN low correction dim
        float    yarn_beta_slow;   // YaRN high correction dim
        uint32_t yarn_orig_ctx;    // YaRN original context size

        ggml_backend_sched_eval_callback cb_eval;
        void * cb_eval_user_data;

        enum ggml_type type_k;   // data type for K cache [EXPERIMENTAL]
        enum ggml_type type_v;   // data type for V cache [EXPERIMENTAL]
        enum ggml_type type_act; // data type for activations: GGML_TYPE_F32, or GGML_TYPE_BF16 where the model and the devices support it (else F32) [EXPERIMENTAL]

        size_t moe_cache_size;      // device cache in bytes for the experts kept in host memory, split among the devices like the layers, 0 = disabled [EXPERIMENTAL]
        float  moe_cache_cpu_share; // share of the MoE cache misses not copied to the cache, 0 = all copied [EXPERIMENTAL]

        // directory for a file that holds the K/V of the sparse attention layers, mapped to host memory, nullptr = off
        // Linux only [EXPERIMENTAL]
        const char * kv_offload_dir;

        // Abort callback
        // if it returns true, execution of nano_decode() will be aborted
        // currently works only with CPU execution
        ggml_abort_callback abort_callback;
        void *              abort_callback_data;

        // Keep the booleans together and at the end of the struct to avoid misalignment during copy-by-value.
        bool embeddings;  // if true, extract embeddings (together with logits, except for a pooling type other than NONE)
        bool offload_kqv; // offload the KQV ops (including the KV cache) to GPU
        bool no_perf;     // measure performance timings
        bool op_offload;  // offload host tensor operations to device
        bool swa_full;    // use full-size SWA cache (upstream PR #13194)
                          // NOTE: setting to false when n_seq_max > 1 can cause bad performance in some cases
                          //       ref: upstream PR #13845
        bool kv_unified;  // use a unified buffer across the input sequences when computing the attention
                          // try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
                          // ref: upstream PR #14363

        // [EXPERIMENTAL]
        // backend sampler chain configuration (make sure the caller keeps the sampler chains alive)
        // note: the samplers must be sampler chains (i.e. use nano_sampler_chain_init)
        struct nano_sampler_seq_config * samplers;
        size_t                            n_samplers;

        // a source/target/parent context
        // can be utilized in various ways, for example by sharing results or nano_memory between 2 contexts
        struct nano_context * ctx_other;
    };

    struct nano_model_tensor_override {
        const char * pattern;
        enum ggml_type type;
    };

    struct nano_model_imatrix_data {
        const char * name;
        const float * data;
        size_t size;
    };

    struct nano_model_probe_data {
        const char *   name;
        enum ggml_type type;
        double         dkl;
    };

    typedef struct nano_logit_bias {
        nano_token token;
        float bias;
    } nano_logit_bias;

    typedef struct nano_sampler_chain_params {
        bool no_perf; // whether to measure performance timings
    } nano_sampler_chain_params;

    NANO_API const char * nano_version(void);

    // Helpers for getting default parameters
    // TODO: update API to start accepting pointers to params structs (upstream discussion #9172)
    NANO_API struct nano_model_params          nano_model_default_params(void);
    NANO_API struct nano_context_params        nano_context_default_params(void);
    NANO_API struct nano_sampler_chain_params  nano_sampler_chain_default_params(void);

    // Initialize the nano + ggml backend
    // Call once at the start of the program
    NANO_API void nano_backend_init(void);

    // Call once at the end of the program - currently only used for MPI
    NANO_API void nano_backend_free(void);

    // Optional: enable numa optimizations
    // TODO: deprecate and make part of nano_backend_init()
    NANO_API void nano_numa_init(enum ggml_numa_strategy numa);

    // Optional: an auto threadpool gets created in ggml if not passed explicitly
    NANO_API void nano_attach_threadpool(
            struct nano_context * ctx,
               ggml_threadpool_t   threadpool,
               ggml_threadpool_t   threadpool_batch);

    typedef void (*nano_model_set_tensor_data_t)(struct ggml_tensor * tensor, void * userdata);

    // Create a new model from GGUF metadata as well as a function to set the tensor data
    //   - tensors are created as GGML_TYPE_F32 by default,
    //     override by adding a tensor with the same name but a different name to the context
    NANO_API struct nano_model * nano_model_init_from_user(
                    struct gguf_context * metadata,
          nano_model_set_tensor_data_t   set_tensor_data,    // function to initialize tensor data with
                                   void * set_tensor_data_ud, // userdata for function
              struct nano_model_params   params);

    // Load a model from a file
    // If the file is split into multiple parts, the file name must follow this pattern: <name>-%05d-of-%05d.gguf
    // If the split file name does not follow this pattern, use nano_model_load_from_splits
    NANO_API struct nano_model * nano_model_load_from_file(
                             const char * path_model,
              struct nano_model_params   params);

    // Load a model from an open FILE pointer
    // The GGUF is read from the current position, so it can be embedded in a larger file
    // mmap needs the GGUF data section at a file offset to be aligned to the CPU tensor alignment (32 bytes)
    // The paths must be in the correct order
    NANO_API struct nano_model * nano_model_load_from_splits(
                             const char ** paths,
                                 size_t    n_paths,
              struct nano_model_params    params);

    NANO_API void nano_model_free(struct nano_model * model);

    NANO_API struct nano_context * nano_init_from_model(
                     struct nano_model * model,
            struct nano_context_params   params);

    // Frees all allocated memory
    NANO_API void nano_free(struct nano_context * ctx);

    NANO_API size_t nano_max_devices(void);
    NANO_API size_t nano_max_tensor_buft_overrides(void);

    NANO_API bool nano_supports_gpu_offload(void);
    //       In some cases the requested values via nano_context_params may differ from the actual values used by the context
    //       ref: upstream PR #17046
    NANO_API uint32_t nano_n_ctx      (const struct nano_context * ctx);
    NANO_API uint32_t nano_n_ctx_seq  (const struct nano_context * ctx);
    NANO_API uint32_t nano_n_batch    (const struct nano_context * ctx);
    NANO_API uint32_t nano_n_ubatch   (const struct nano_context * ctx);
    NANO_API uint32_t nano_n_seq_max  (const struct nano_context * ctx);
    NANO_API uint32_t nano_n_rs_seq   (const struct nano_context * ctx);

    NANO_API const struct nano_model * nano_get_model   (const struct nano_context * ctx);
    NANO_API           nano_memory_t   nano_get_memory  (const struct nano_context * ctx);

    NANO_API const struct nano_vocab * nano_model_get_vocab(const struct nano_model * model);
    NANO_API enum nano_rope_type       nano_model_rope_type(const struct nano_model * model);

    NANO_API int32_t nano_model_n_ctx_train  (const struct nano_model * model);
    NANO_API int32_t nano_model_n_embd       (const struct nano_model * model);
    NANO_API int32_t nano_model_n_layer      (const struct nano_model * model);
    NANO_API int32_t nano_model_n_layer_swa  (const struct nano_model * model);
    NANO_API int32_t nano_model_n_swa        (const struct nano_model * model);

    // Get the model's RoPE frequency scaling factor
    // Undefined behavior for non-classifier models
    NANO_API enum nano_vocab_type nano_vocab_type(const struct nano_vocab * vocab);

    NANO_API int32_t nano_vocab_n_tokens(const struct nano_vocab * vocab);

    // Functions to access the model's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - When retrieving a string, an extra byte must be allocated to account for the null terminator
    // - GGUF array values are not supported by these functions

    // Get metadata value as a string by key name
    NANO_API int32_t nano_model_meta_val_str(const struct nano_model * model, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    NANO_API const char * nano_model_meta_key_str(enum nano_model_meta_key key);

    // Get metadata key name by index
    // currently, only these keys are support:
    // - tokenizer.tts_dicts
    // - tokenizer.tts_dict.*

    // Get the number of elements, or -1 if there is no such array
    NANO_API enum nano_ftype nano_model_ftype(const struct nano_model * model);

    // Returns the total size of all the tensors in the model in bytes
    NANO_API uint64_t nano_model_size(const struct nano_model * model);

    // Get the default chat template. Returns nullptr if not available
    // If name is NULL, returns the default chat template
    NANO_API const char * nano_model_chat_template(const struct nano_model * model, const char * name);

    // Returns the total number of parameters in the model
    NANO_API uint64_t nano_model_n_params(const struct nano_model * model);

    // Returns true if the model contains an encoder that requires nano_encode() call

    // Returns true if the model contains a decoder that requires nano_decode() call
    NANO_API bool nano_model_has_decoder(const struct nano_model * model);

    // Returns true if the model is recurrent (like Mamba, RWKV, etc.)
    NANO_API bool nano_model_is_recurrent(const struct nano_model * model);

    // Returns true if the model is hybrid (like Jamba, Granite, etc.)
    NANO_API bool nano_model_is_hybrid(const struct nano_model * model);

    // Returns true if the model is diffusion-based (like LLaDA, Dream, etc.)
    // NextN / speculative draft model queries
    //

    // the DFlash variant the model loader picked from the head of the draft
    NANO_API enum nano_dflash_variant nano_model_dflash_variant(const struct nano_model * model);

    // DFlash2 selector: number of candidate tokens the draft keeps per block position from its logits
    // (the packed lattice also holds the top_k x top_k pairwise transition scores); 0 if the model has no selector head
    NANO_API int32_t nano_model_dflash_selector_top_k(const struct nano_model * model);

    // returns pointer to the target-model layer indices
    NANO_API const int32_t * nano_model_target_layer_ids  (const struct nano_model * model);
    // returns the number of extracted layers from target model
    NANO_API uint32_t        nano_model_target_layer_ids_n(const struct nano_model * model);

    //
    // Memory
    //

    // Clear the memory contents
    // If data == true, the data buffers will also be cleared together with the metadata
    NANO_API void nano_memory_clear(
            nano_memory_t mem,
                      bool data);

    // Removes all tokens that belong to the specified sequence and have positions in [p0, p1)
    // Returns false if a partial sequence cannot be removed. Removing a whole sequence never fails
    // seq_id < 0 : match any sequence [TAG_NANO_SEQ_ID_NEG]
    // p0 < 0     : [0,  p1]
    // p1 < 0     : [p0, inf)
    NANO_API bool nano_memory_seq_rm(
            nano_memory_t mem,
              nano_seq_id seq_id,
                 nano_pos p0,
                 nano_pos p1);

    // Copy all tokens that belong to the specified sequence to another sequence
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    NANO_API void nano_memory_seq_cp(
            nano_memory_t mem,
              nano_seq_id seq_id_src,
              nano_seq_id seq_id_dst,
                 nano_pos p0,
                 nano_pos p1);

    // Removes all tokens that do not belong to the specified sequence
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    NANO_API void nano_memory_seq_add(
            nano_memory_t mem,
              nano_seq_id seq_id,
                 nano_pos p0,
                 nano_pos p1,
                 nano_pos delta);

    // Integer division of the positions by factor of `d > 1`
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    // This is typically non-zero only for SWA caches
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    NANO_API nano_pos nano_memory_seq_pos_min(
            nano_memory_t mem,
              nano_seq_id seq_id);

    // Returns the largest position present in the memory for the specified sequence
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    NANO_API nano_pos nano_memory_seq_pos_max(
            nano_memory_t mem,
              nano_seq_id seq_id);

    // Check if the memory supports shifting
    NANO_API bool nano_memory_can_shift(nano_memory_t mem);

    //
    // State / sessions
    //

    // Returns the *actual* size in bytes of the state
    // (logits, embedding and memory)
    // Only use when saving the state, not when restoring it, otherwise the size may be too small.
#define NANO_STATE_SEQ_FLAGS_NONE 0

// for backwards-compat
#define NANO_STATE_SEQ_FLAGS_SWA_ONLY 1

// work only with partial states, such as SWA KV cache or recurrent cache (e.g. Mamba)
#define NANO_STATE_SEQ_FLAGS_PARTIAL_ONLY 1

// Keeps the tensor data on device buffers (i.e. not accessible in host memory, but faster save/load).
// Getting the state for a seq_id with this flag invalidates all prior states gotten for that seq_id with this flag.
#define NANO_STATE_SEQ_FLAGS_ON_DEVICE 2

    typedef uint32_t nano_state_seq_flags;

    NANO_API size_t nano_state_seq_get_size_ext(
            struct nano_context * ctx,
                    nano_seq_id   seq_id,
           nano_state_seq_flags   flags);

    NANO_API size_t nano_state_seq_get_data_ext(
            struct nano_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    nano_seq_id   seq_id,
           nano_state_seq_flags   flags);

    NANO_API size_t nano_state_seq_set_data_ext(
            struct nano_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    nano_seq_id   dest_seq_id,
           nano_state_seq_flags   flags);

    //
    // Decoding
    //

    // Return batch for single sequence of tokens
    // The sequence ID will be fixed to 0
    // The position of the tokens will be tracked automatically by nano_decode
    //
    // NOTE: this is a helper function to facilitate transition to the new batch API - avoid using it
    //

    // Allocates a batch of tokens on the heap that can hold a maximum of n_tokens
    // Each token can be assigned up to n_seq_max sequence ids
    // The batch has to be freed with nano_batch_free()
    // If embd != 0, nano_batch.embd will be allocated with size of n_tokens * embd * sizeof(float)
    // Otherwise, nano_batch.token will be allocated to store n_tokens nano_token
    // The rest of the nano_batch members are allocated with size n_tokens
    // All members are left uninitialized

    // Frees a batch of tokens allocated with nano_batch_init()

    // Process a batch of tokens.
    // In contrast to nano_decode() - this call does not use KV cache.
    // For encode-decoder contexts, processes the batch using the encoder.
    // Can store the encoder output internally for later use by the decoder's cross-attention layers.
    //   0 - success
    // < 0 - error. the memory state is restored to the state before this call

    // Process a batch of tokens.
    // Requires the context to have a memory.
    // For encode-decoder contexts, processes the batch using the decoder.
    // Positive return values does not mean a fatal error, but rather a warning.
    // Upon fatal-error or abort, the ubatches that managed to be been processed will remain in the memory state of the context
    //   To handle this correctly, query the memory state using nano_memory_seq_pos_min() and nano_memory_seq_pos_max()
    // Upon other return values, the memory state is restored to the state before this call
    //    0 - success
    //    1 - could not find a KV slot for the batch (try reducing the size of the batch or increase the context)
    //    2 - aborted     (processed ubatches will remain in the context's memory)
    //   -1 - invalid input batch
    // < -1 - fatal error (processed ubatches will remain in the context's memory)

    //
    // Extended batch API
    //

    struct nano_batch_ext;

    struct nano_embd {
        const float * data;
        size_t n_rows; // number of embedding rows in data
        size_t n_embd; // size of one row
    };

    NANO_API struct nano_batch_ext * nano_batch_ext_init (struct nano_context * ctx);
    NANO_API void                     nano_batch_ext_free (struct nano_batch_ext * batch);
    NANO_API void                     nano_batch_ext_clear(struct nano_batch_ext * batch);

    // Add an input token to the batch, with default values:
    //     id = NANO_TOKEN_NULL
    //     embd = nullptr
    //     pos = not set, the caller must set it with nano_batch_ext_set_pos()
    // Returns the batch index (>= 0)
    // On error:
    //     -1: batch is full
    //     -2: token is invalid (id == NANO_TOKEN_NULL or invalid embd)
    //     -3: invalid sequence id

    // Add an input token to the batch, with a specified token ID or token embedding
    NANO_API int32_t nano_batch_ext_add_token(struct nano_batch_ext * batch, nano_seq_id seq_id, nano_token id);
    NANO_API int32_t nano_batch_ext_add_embd (struct nano_batch_ext * batch, nano_seq_id seq_id, struct nano_embd embd);

    // Add the token at index idx in the batch to another sequence id. The position will stays the same.
    // Note: this should be called before other _set() functions
    NANO_API bool nano_batch_ext_add_seq(
                                struct nano_batch_ext * batch,
                                               int32_t   idx,
                                          nano_seq_id   seq_id);

    // Set the token embedding for the token at index idx in the batch
    // use it after nano_batch_ext_add_token() to have an entry with both a token id and an embedding
    NANO_API bool nano_batch_ext_set_embd_token(
                                struct nano_batch_ext * batch,
                                               int32_t   idx,
                                     struct nano_embd   embd);

    // Set the "state" embedding for the token at index idx in the batch
    // "state" here means extra hidden state carried over from a previous stage, e.g.:
    //   - MTP: state from N layers of the target model
    //   - Qwen3 VL (deepstack): state from N layers of the vision encoder
    //   - LiliCorr: context embeddings for the transformers
    // Returns false if the context does not take a state embedding (MTP and LiliCorr contexts do)

    // Add an entry whose embedding is row `row` of the layer input device buffer of ctx_other.
    // All entries of the batch must be of this kind. Positions are set with nano_batch_ext_set_pos(), n_pos_per_embd of them.
    // Returns the batch index (>= 0), or the nano_batch_ext_add() error codes.
    NANO_API int32_t nano_batch_ext_add_embd_row(struct nano_batch_ext * batch, nano_seq_id seq_id, int32_t row);

    // The state of entry idx is row `row` of the h_nextn device buffer of the context set with nano_set_ctx_state_src().
    // All entries of a batch have a state row, or none.

    // Set if output embeddings should be available for the token at index idx in the batch
    // Note: for now, this is equivalent to setting the output logits
    // Note: for now, this is equivalent to setting the output embd
    NANO_API bool nano_batch_ext_set_output_logits(
                                struct nano_batch_ext * batch,
                                               int32_t  idx,
                                                  bool  value);

    // Set custom position for the token at index idx in the batch
    // For M-RoPE models:
    //     - Embedding tokens must have n_pos_per_embd positions per token, in order [t, y, x, z]; t is also the KV cache position
    //     - Text token only requires one single position per token
    NANO_API bool nano_batch_ext_set_pos(
                                struct nano_batch_ext * batch,
                                               int32_t   idx,
                                       const nano_pos * pos);

    // TODO: implement get_embeddings() and get_logits() for nano_batch_ext

    // Return values are the same as nano_decode()
    NANO_API int32_t nano_process(
                                struct nano_context * ctx,
                             enum nano_process_type   type,
                              struct nano_batch_ext * batch);

    // Set the number of threads used for decoding
    // n_threads is the number of threads used for generation (single token)
    // n_threads_batch is the number of threads used for prompt and batch processing (multiple tokens)
    // TODO: rename to avoid confusion with nano_get_embeddings()
    // If set to true, the model will only attend to the past tokens
    NANO_API void nano_set_causal_attn(struct nano_context * ctx, bool causal_attn);

    // Returns whether the context is currently using causal attention
    // This is automatically done when using one of the functions below to obtain the computation results
    // and is not necessary to call it explicitly in most cases
    NANO_API void nano_synchronize(struct nano_context * ctx);

    // Token logits obtained from the last call to nano_decode()
    // The logits for which nano_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // Rows: number of tokens for which nano_batch.logits[i] != 0
    // Cols: n_vocab
    // TODO: deprecate in favor of nano_get_logits_ith() (ref: upstream PR #14853)
    NANO_API float * nano_get_logits(struct nano_context * ctx);

    // Logits for the ith token. For positive indices, Equivalent to:
    // nano_get_logits(ctx) + ctx->output_ids[i]*n_vocab
    // Negative indices can be used to access logits in reverse order, -1 is the last logit.
    // returns NULL for invalid ids.
    NANO_API float * nano_get_logits_ith(struct nano_context * ctx, int32_t i);

    // Get all output token embeddings.
    // when pooling_type == NANO_POOLING_TYPE_NONE or when using a generative model,
    // the embeddings for which nano_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // shape: [n_outputs*n_embd]
    // Otherwise, returns NULL.
    // TODO: deprecate in favor of nano_get_embeddings_ith() (ref: upstream PR #14853)
    // nano_get_embeddings(ctx) + ctx->output_ids[i]*n_embd
    // Negative indices can be used to access embeddings in reverse order, -1 is the last embedding.
    // shape: [n_embd] (1-dimensional)
    // returns NULL for invalid ids.
    // Returns NULL if pooling_type is NANO_POOLING_TYPE_NONE
    // when pooling_type == NANO_POOLING_TYPE_RANK, returns float[n_cls_out] with the rank(s) of the sequence
    // otherwise: float[n_embd] (1-dimensional)
    // NextN / speculative decoding API
    //

    // Set whether the context outputs nextn embeddings or not
    // If masked == true,  output the embeddings only for the tokens with batch.logits != 0
    // If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
    NANO_API void nano_set_embeddings_nextn(struct nano_context * ctx, bool value, bool masked);

    // Select which appended NextN block the DECODER_MTP graph runs (offset past
    // the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
    // chain multiple trained NextN heads. Default 0 (first head).
    NANO_API float * nano_get_embeddings_nextn(struct nano_context * ctx);

    // Get the nextn embeddings for the ith token, mirroring nano_get_embeddings_ith()
    NANO_API void nano_set_embeddings_layer_inp(struct nano_context * ctx, uint32_t lid, bool value);

    // Get the input embeddings of a specific layer, mirroring nano_get_embeddings()
    NANO_API float * nano_get_embeddings_layer_inp(struct nano_context * ctx, uint32_t lid);

    // Copy rows [row0, row0 + n_rows) from the device layer-input buffer into host dst (F32).
    NANO_API bool nano_get_embeddings_layer_inp_dev_rows(struct nano_context * ctx, int32_t row0, int32_t n_rows, float * dst);

    // Write the enabled layer inputs to a device buffer [n_layer_inp*n_embd, n_batch] instead of host memory.
    // Row r holds the token at batch index r, layers in ascending layer id order.
    NANO_API void nano_set_embeddings_layer_inp_dev(struct nano_context * ctx, bool value);

    // Whether decode accepts entries added with nano_batch_ext_add_embd_row()
    // (needs a DFlash/DSpark decoder context whose ctx_other has a layer input device buffer).
    NANO_API bool nano_supports_embd_row(const struct nano_context * ctx);

    // Write the unmasked h_nextn rows (see nano_set_embeddings_nextn) of each decode to a device buffer
    // [n_embd_nextn, n_batch + n_seq_max] instead of host memory: row r < n_batch is the token at batch index r of the last decode,
    // row n_batch + s is free for the caller, e.g. for seq s (see nano_set_embeddings_nextn_rows()).
    // Returns false if the buffer cannot be used, the rows are then extracted to host memory.

    // Copy rows of the h_nextn device buffer to or from host memory, ordered after the last decode and its readers
    // Returns whether decode accepts batches with state rows.

    // The paired context (nano_context_params::ctx_other), e.g. the target context of a draft context; may be nullptr
    // backend sampling API [EXPERIMENTAL]
    // note: use only if the nano_context was created with at least one nano_sampler_seq_config
    //

    // Get the backend sampled token for the ith token.
    // With multiple outputs, sampler state advances when the token is accepted,
    // not when it is read through this function.
    // When accepting multiple outputs, accept a contiguous prefix in output order.
    // Returns NANO_TOKEN_NULL if no token was sampled.
    NANO_API nano_token nano_get_sampled_token_ith(struct nano_context * ctx, int32_t i);

    // Get the backend sampled probabilities for the ith token
    // The index matches nano_get_sampled_token_ith().
    // Returns NULL if no probabilities were generated.
    NANO_API float *  nano_get_sampled_probs_ith      (struct nano_context * ctx, int32_t i);
    NANO_API uint32_t nano_get_sampled_probs_count_ith(struct nano_context * ctx, int32_t i);

    // Get the backend sampled logits for the ith token
    // Returns NULL if no logits were sampled.
    NANO_API float *  nano_get_sampled_logits_ith      (struct nano_context * ctx, int32_t i);
    NANO_API uint32_t nano_get_sampled_logits_count_ith(struct nano_context * ctx, int32_t i);

    // Get the backend sampled candidates (token ids) for the ith token
    // These are needed to map probability/logit indices to vocab token ids.
    // Returns NULL if no candidates were sampled.
    NANO_API nano_token * nano_get_sampled_candidates_ith      (struct nano_context * ctx, int32_t i);

    //
    // Vocab
    //

    NANO_API const char * nano_vocab_get_text(const struct nano_vocab * vocab, nano_token token);

    NANO_API enum nano_token_attr nano_vocab_get_attr(const struct nano_vocab * vocab, nano_token token);

    // Check if the token is supposed to end generation (end-of-generation, eg. EOS, EOT, etc.)
    NANO_API bool nano_vocab_is_eog(const struct nano_vocab * vocab, nano_token token);

    // Identify if Token Id is a control token or a render-able token
    NANO_API nano_token nano_vocab_bos(const struct nano_vocab * vocab); // beginning-of-sentence
    NANO_API nano_token nano_vocab_eos(const struct nano_vocab * vocab); // end-of-sentence
    NANO_API nano_token nano_vocab_mask(const struct nano_vocab * vocab); // mask

    NANO_API bool nano_vocab_get_add_bos(const struct nano_vocab * vocab);
    NANO_API bool nano_vocab_get_add_eos(const struct nano_vocab * vocab);
    NANO_API const nano_token * nano_vocab_get_suppress_tokens(const struct nano_vocab * vocab, int32_t * n_suppress_tokens);

    //
    // The API is thread-safe.
    //

    /// @details Convert the provided text into tokens.
    /// @param tokens The tokens pointer must be large enough to hold the resulting tokens.
    /// @return Returns the number of tokens on success, no more than n_tokens_max
    /// @return Returns a negative number on failure - the number of tokens that would have been returned
    /// @return Returns INT32_MIN on overflow (e.g., tokenization result size exceeds int32_t limit)
    /// @param add_special Allow to add BOS and EOS tokens if model is configured to do so.
    /// @param parse_special Allow tokenizing special and/or control tokens which otherwise are not exposed and treated
    ///                      as plaintext. Does not insert a leading space.
    NANO_API int32_t nano_tokenize(
        const struct nano_vocab * vocab,
                      const char * text,
                         int32_t   text_len,
                     nano_token * tokens,
                         int32_t   n_tokens_max,
                            bool   add_special,
                            bool   parse_special);

    // Token Id -> Piece.
    // Uses the vocabulary in the provided context.
    // Does not write null terminator to the buffer.
    // User can skip up to 'lstrip' leading spaces before copying (useful when encoding/decoding multiple tokens with 'add_space_prefix')
    // @param special If true, special tokens are rendered in the output.
    NANO_API int32_t nano_token_to_piece(
              const struct nano_vocab * vocab,
                           nano_token   token,
                                  char * buf,
                               int32_t   length,
                               int32_t   lstrip,
                                  bool   special);

    //
    // Chat templates
    //

    //
    // Sampling API
    //
    // Sample usage:
    //
    //    // prepare the sampling chain at the start
    //    auto sparams = nano_sampler_chain_default_params();
    //
    //    nano_sampler * smpl = nano_sampler_chain_init(sparams);
    //
    //    nano_sampler_chain_add(smpl, nano_sampler_init_top_k(50));
    //    nano_sampler_chain_add(smpl, nano_sampler_init_top_p(0.9, 1));
    //    nano_sampler_chain_add(smpl, nano_sampler_init_temp (0.8));
    //
    //    // typically, the chain should end with a sampler such as "greedy", "dist" or "mirostat"
    //    // this sampler will be responsible to select the actual token
    //    nano_sampler_chain_add(smpl, nano_sampler_init_dist(seed));
    //
    //    ...
    //
    //    // decoding loop:
    //    while (...) {
    //        ...
    //
    //        nano_decode(ctx, batch);
    //
    //        // sample from the logits of the last token in the batch
    //        const nano_token id = nano_sampler_sample(smpl, ctx, -1);
    //
    //        ...
    //    }
    //
    //    nano_sampler_free(smpl);
    //

    typedef void * nano_sampler_context_t;

    struct nano_sampler_data {
        struct ggml_tensor * logits;
        struct ggml_tensor * probs;
        struct ggml_tensor * sampled;
        struct ggml_tensor * candidates;
    };

    // user code can implement the interface below in order to create custom nano_sampler
    struct nano_sampler_i {
        const char *           (*name)  (const struct nano_sampler * smpl);                                 // can be NULL
        void                   (*accept)(      struct nano_sampler * smpl, nano_token token);              // can be NULL
        void                   (*apply) (      struct nano_sampler * smpl, nano_token_data_array * cur_p); // required
        void                   (*reset) (      struct nano_sampler * smpl);                                 // can be NULL
        struct nano_sampler * (*clone) (const struct nano_sampler * smpl);                                 // can be NULL if ctx is NULL
        void                   (*free)  (      struct nano_sampler * smpl);                                 // can be NULL if ctx is NULL

        // [EXPERIMENTAL]
        // backend sampling interface:

        // return true if the backend supports all ops needed by the sampler and can handle up to n_outputs_max_per_seq outputs per sequence
        // note: call once per sampler
        bool (*backend_init)(
                struct nano_sampler       * smpl,
                ggml_backend_buffer_type_t   buft,
                uint32_t                     n_outputs_max_per_seq);

        // call after .backend_apply()
        void (*backend_accept)(
                struct nano_sampler * smpl,
                struct ggml_context  * ctx,
                struct ggml_cgraph   * gf,
                struct ggml_tensor   * selected_token);

        // call after .backend_init()
        void (*backend_apply)(
                struct nano_sampler      * smpl,
                struct ggml_context       * ctx,
                struct ggml_cgraph        * gf,
                struct nano_sampler_data * data);

        // called before graph execution to set inputs for the current ubatch
        void (*backend_set_input)(struct nano_sampler * smpl);

        // called before rebuilding a sampling graph to clear any internal sampler state
        void (*backend_reset)(struct nano_sampler * smpl);

        // copy mutable state from src into dst while keeping dst's references to the current sampling graph
        // src and dst must have the same type and configuration
        void (*copy_state)(const struct nano_sampler * src, struct nano_sampler * dst);
    };

    struct nano_sampler {
        struct nano_sampler_i * iface;

        nano_sampler_context_t ctx;
    };

    // [EXPERIMENTAL]
    // attach a sampler to the context
    // note: prefer initializing the context with nano_context_params.samplers when possible
    NANO_API bool nano_set_sampler(struct nano_context * ctx, nano_seq_id seq_id, struct nano_sampler * smpl);
    NANO_API void nano_set_backend_sampling_skip_logits(struct nano_context * ctx, bool skip);

    // mirror of nano_sampler_i:
    NANO_API struct nano_sampler * nano_sampler_init  (      struct nano_sampler_i * iface, nano_sampler_context_t ctx);
    NANO_API const char *           nano_sampler_name  (const struct nano_sampler * smpl);
    NANO_API void                   nano_sampler_accept(      struct nano_sampler * smpl, nano_token token);
    NANO_API void                   nano_sampler_apply (      struct nano_sampler * smpl, nano_token_data_array * cur_p);
    NANO_API void                   nano_sampler_reset (      struct nano_sampler * smpl);
    NANO_API struct nano_sampler * nano_sampler_clone (const struct nano_sampler * smpl);
    NANO_API void                   nano_sampler_copy  (const struct nano_sampler * src, struct nano_sampler * dst);
    // important: do not free if the sampler has been added to a nano_sampler_chain (via nano_sampler_chain_add)
    NANO_API void                   nano_sampler_free  (      struct nano_sampler * smpl);

    // nano_sampler_chain
    // a type of nano_sampler that can chain multiple samplers one after another

    NANO_API struct nano_sampler * nano_sampler_chain_init(struct nano_sampler_chain_params params);

    // important: takes ownership of the sampler object and will free it when nano_sampler_free is called
    NANO_API void                   nano_sampler_chain_add(      struct nano_sampler * chain, struct nano_sampler * smpl);

    // return NULL if:
    //   - the sampler is NULL
    //   - the sampler is not a nano_sampler_chain
    //   - the index is out of bounds, unless i == -1
    //   - if i == -1, returns the chain itself (can be used to check if the sampler is a chain)
    NANO_API struct nano_sampler * nano_sampler_chain_get(      struct nano_sampler * chain, int32_t i);

    // the total number of samplers in the chain
    NANO_API int32_t                nano_sampler_chain_n  (const struct nano_sampler * chain);

    // after removing a sampler, the chain will no longer own it, and it will not be freed when the chain is freed

    NANO_API struct nano_sampler * nano_sampler_init_greedy(void);

    /// seed == NANO_DEFAULT_SEED to use a random seed.
    NANO_API struct nano_sampler * nano_sampler_init_dist(uint32_t seed);

    /// @details Top-K sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    /// Setting k <= 0 makes this a noop
    NANO_API struct nano_sampler * nano_sampler_init_top_k      (int32_t k);

    /// @details Nucleus sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    NANO_API struct nano_sampler * nano_sampler_init_top_p      (float   p, size_t min_keep);

    /// @details Minimum P sampling as described in upstream PR #3841
    NANO_API struct nano_sampler * nano_sampler_init_min_p      (float   p, size_t min_keep);

    /// @details Locally Typical Sampling implementation described in the paper https://arxiv.org/abs/2202.00666.
    NANO_API struct nano_sampler * nano_sampler_init_typical    (float   p, size_t min_keep);

    /// #details Updates the logits l_i` = l_i/t. When t <= 0.0f, the maximum logit is kept at it's original value, the rest are set to -inf
    NANO_API struct nano_sampler * nano_sampler_init_temp       (float   t);

    /// @details Dynamic temperature implementation (a.k.a. entropy) described in the paper https://arxiv.org/abs/2309.02772.
    NANO_API struct nano_sampler * nano_sampler_init_temp_ext   (float   t, float   delta, float exponent);

    /// @details XTC sampler as described in https://github.com/oobabooga/text-generation-webui/pull/6335
    NANO_API struct nano_sampler * nano_sampler_init_xtc        (float   p, float   t,     size_t min_keep, uint32_t seed);

    /// @details Top n sigma sampling as described in academic paper "Top-nσ: Not All Logits Are You Need" https://arxiv.org/pdf/2411.07641
    NANO_API struct nano_sampler * nano_sampler_init_top_n_sigma(float   n);

    /// @details Mirostat 1.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `nano_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param m The number of tokens considered in the estimation of `s_hat`. This is an arbitrary value that is used to calculate `s_hat`, which in turn helps to calculate the value of `k`. In the paper, they use `m = 100`, but you can experiment with different values to see how it affects the performance of the algorithm.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    NANO_API struct nano_sampler * nano_sampler_init_mirostat(
                             int32_t   n_vocab,
                            uint32_t   seed,
                               float   tau,
                               float   eta,
                             int32_t   m);

    /// @details Mirostat 2.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `nano_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    NANO_API struct nano_sampler * nano_sampler_init_mirostat_v2(
                            uint32_t   seed,
                               float   tau,
                               float   eta);

    /// @details Initializes a GBNF grammar, see grammars/README.md for details.
    /// @param vocab The vocabulary that this grammar will be used with.
    /// @param grammar_str The production rules for the grammar, encoded as a string. Returns an empty grammar if empty. Returns NULL if parsing of grammar_str fails.
    /// @param grammar_root The name of the start symbol for the grammar.
    NANO_API struct nano_sampler * nano_sampler_init_grammar(
            const struct nano_vocab * vocab,
                          const char * grammar_str,
                          const char * grammar_root);

    /// @details Lazy grammar sampler, introduced in upstream PR #9639
    /// @param trigger_patterns A list of patterns that will trigger the grammar sampler. Pattern will be matched from the start of the generation output, and grammar sampler will be fed content starting from its first match group.
    /// @param trigger_tokens A list of tokens that will trigger the grammar sampler. Grammar sampler will be fed content starting from the trigger token included.
    NANO_API struct nano_sampler * nano_sampler_init_grammar_lazy_patterns(
        const struct nano_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const nano_token * trigger_tokens,
                            size_t num_trigger_tokens);

    /// NOTE: Avoid using on the full vocabulary as searching for repeated tokens can become slow. For example, apply top-k or top-p sampling first.
    NANO_API struct nano_sampler * nano_sampler_init_penalties(
                             int32_t   n_vocab,
                             int32_t   penalty_last_n,   // last n tokens to penalize (0 = disable penalty)
                               float   penalty_repeat,   // must be > 0.0, 1.0 = disabled
                               float   penalty_freq,     // must be finite, 0.0 = disabled
                               float   penalty_present); // must be finite, 0.0 = disabled

    /// maximum number of distinct DRY sequence breakers, duplicates not counted
    /// processing each breaker scans the entire vocabulary, so the init cost is O(num_breakers x n_vocab)
    #define NANO_DRY_MAX_SEQ_BREAKERS 64

    ///  @details DRY sampler, designed by p-e-w, as described in: https://github.com/oobabooga/text-generation-webui/pull/5677, porting Koboldcpp implementation authored by pi6am: https://github.com/LostRuins/koboldcpp/pull/982
    NANO_API struct nano_sampler * nano_sampler_init_dry(
            const struct nano_vocab *  vocab,
                               float    dry_multiplier,
                               float    dry_base,
                             int32_t    dry_allowed_length,
                             int32_t    dry_penalty_last_n, // last n tokens to penalize (0 = disable penalty)
                          const char ** seq_breakers,
                              size_t    num_breakers);

    /// adaptive-p: select tokens near a configurable target probability over time.
    ///
    /// the adaptive-p sampler transforms the token probability distribution to favor tokens
    /// that fall near a user-configurable probability target.
    ///
    /// internally, the sampler maintains an exponential moving average of the *ORIGINAL*
    /// probabilities of selected tokens at each sampling step. it uses this EMA to compute an
    /// adapted target probability at each sampling step, thus maintaining the desired target
    /// probability over time.
    ///
    /// adaptive-p selects a token ID rather than just mutating candidates, so it must be last
    /// in the sampler chain (like mirostat, dist, greedy).
    ///
    /// only mild truncation before this sampler is recommended. we suggest applying min-p
    /// before adaptive-p as the only other active sampler in the chain.
    ///
    /// @param target select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    /// @param decay  EMA decay for adaptation; history ≈ 1/(1-decay) tokens (valid range 0.0 - 0.99)
    /// @param seed   RNG seed
    ///
    /// ref: upstream PR #17927
    ///
    NANO_API struct nano_sampler * nano_sampler_init_adaptive_p(
                               float   target,
                               float   decay,
                            uint32_t   seed);

    NANO_API struct nano_sampler * nano_sampler_init_logit_bias(
                             int32_t   n_vocab,
                             int32_t   n_logit_bias,
              const nano_logit_bias * logit_bias);

    // this sampler is meant to be used for fill-in-the-middle infilling
    // it's supposed to be used after top_k + top_p sampling
    //
    // 1. if the sum of the EOG probs times the number of candidates is higher than the sum of the other probs -> pick EOG
    // 2. combine probs of tokens that have the same prefix
    //
    // example:
    //
    // - before:
    //   "hel":   0.5
    //   "hell":  0.2
    //   "hello": 0.1
    //   "dummy": 0.1
    //
    // - after:
    //   "hel":   0.8
    //   "dummy": 0.1
    //
    // 3. discard non-EOG tokens with low prob
    // 4. if no tokens are left -> pick EOT
    //
    NANO_API struct nano_sampler * nano_sampler_init_infill(const struct nano_vocab * vocab);

    // Returns the seed used by the sampler if applicable, NANO_DEFAULT_SEED otherwise
    NANO_API uint32_t nano_sampler_get_seed(const struct nano_sampler * smpl);

    /// @details Sample and accept a token from the idx-th output of the last evaluation
    // For multiple outputs from one sampler, call this function in output order without gaps.
    //
    // Shorthand for:
    //    const auto * logits = nano_get_logits_ith(ctx, idx);
    //    nano_token_data_array cur_p = { ... init from logits ... };
    //    nano_sampler_apply(smpl, &cur_p);
    //    auto token = cur_p.data[cur_p.selected].id;
    //    nano_sampler_accept(smpl, token);
    //    return token;
    // Returns the sampled token

    // TODO: extend in the future
    //NANO_API void nano_decode_with_sampler(struct nano_context * ctx, struct nano_sampler * smpl, struct nano_batch batch, ...);

    //
    // Model split
    //

    /// @details Build a split GGUF final path for this chunk.
    ///          nano_split_path(split_path, sizeof(split_path), "/models/ggml-model-q4_0", 2, 4) => split_path = "/models/ggml-model-q4_0-00002-of-00004.gguf"
    //  Returns the split_path length.
    NANO_API int32_t nano_split_path(char * split_path, size_t maxlen, const char * path_prefix, int32_t split_no, int32_t split_count);

    /// @details Extract the path prefix from the split_path if and only if the split_no and split_count match.
    ///          nano_split_prefix(split_prefix, 64, "/models/ggml-model-q4_0-00002-of-00004.gguf", 2, 4) => split_prefix = "/models/ggml-model-q4_0"
    //  Returns the split_prefix length.
    NANO_API int32_t nano_split_prefix(char * split_prefix, size_t maxlen, const char * split_path, int32_t split_no, int32_t split_count);

    // Print system information
    NANO_API const char * nano_print_system_info(void);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    // The logger state is global so these functions are NOT thread safe.
    NANO_API void nano_log_set(ggml_log_callback   log_callback, void *  user_data);

    //
    // Performance utils
    //
    // NOTE: Used by Nano Inference examples/tools, avoid using in third-party apps. Instead, do your own performance measurements.
    //

    struct nano_perf_context_data {
        // ms == milliseconds
        double t_start_ms;  // absolute start time
        double t_load_ms;   // time needed for loading the model
        double t_p_eval_ms; // time needed for processing the prompt
        double t_eval_ms;   // time needed for generating tokens

        int32_t n_p_eval;   // number of prompt tokens
        int32_t n_eval;     // number of generated tokens
        int32_t n_reused;   // number of times a ggml compute graph had been reused
        int32_t n_reallocs_same; // number of graph reallocations during inference with an unchanged graph size
        int32_t n_reallocs_diff; // number of graph reallocations during inference with a changed graph size
    };

    struct nano_perf_sampler_data {
        double t_sample_ms; // time needed for sampling in ms

        int32_t n_sample;   // number of sampled tokens
    };

    NANO_API struct nano_perf_context_data nano_perf_context      (const struct nano_context * ctx);
    NANO_API void                           nano_perf_context_print(const struct nano_context * ctx);
    NANO_API void                           nano_perf_context_reset(      struct nano_context * ctx);
#ifdef __cplusplus
}
#endif

#endif // NANO_H
