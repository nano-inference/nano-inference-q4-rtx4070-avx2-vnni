#include "nano-model.h"

#include "nano-arch.h"
#include "nano-hparams.h"
#include "nano-impl.h"
#include "nano-mmap.h"
#include "nano-cparams.h"
#include "nano-model-loader.h"

#include "nano-kv-cache.h"
#include "nano-kv-cache-iswa.h"
#include "nano-memory-hybrid.h"
#include "nano-memory-recurrent.h"

#include "nano.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static nano_model * nano_model_mapping(llm_arch arch, const nano_model_params & params) {
    switch (arch) {
        case LLM_ARCH_QWEN4EXP:
            return new nano_model_qwen4exp(params);
        case LLM_ARCH_DFLASH:
            return new nano_model_dflash(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

nano_model * nano_model_create(llm_arch arch, const nano_model_params & params) {
    nano_model * model = nano_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
    }

    return model;
}

nano_model * nano_model_create(nano_model_loader & ml, const nano_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return nano_model_create(arch, params);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_10B:           return "10B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_456B:          return "456B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_816B_A42B:     return "816B.A42B";
        case LLM_TYPE_78B_A3_5B:     return "78B.A3.5B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_1B_A400M:      return "1B.A400M";
        case LLM_TYPE_3B_A800M:      return "3B.A800M";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_7_9B_A1_3B:    return "7.9B.A1.3B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_29B_A4B:       return "29B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_32B_A9B:       return "32B.A9B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_75B_A9B:       return "75B.A9B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_118B_A8B:      return "118B.A8B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_124B_A5_1B:    return "124B.A5.1B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_428B_A23B:     return "428B.A23B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_288B_A19B:     return "288B.A19B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_2_8T_A50B:     return "2.8T.A50B";
        case LLM_TYPE_320B_A18B:     return "320B.A18B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const std::map<nano_rope_scaling_type, const char *> NANO_ROPE_SCALING_TYPES = {
    { NANO_ROPE_SCALING_TYPE_NONE,       "none"       },
    { NANO_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { NANO_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { NANO_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string nano_rope_scaling_type_name(nano_rope_scaling_type rope_scaling_type) {
    return NANO_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static nano_rope_scaling_type nano_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : NANO_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (nano_rope_scaling_type) kv.first;
        }
    }

    return NANO_ROPE_SCALING_TYPE_UNSPECIFIED;
}

static const std::map<nano_rope_section_order, const char *> NANO_ROPE_SECTION_ORDERS = {
    { NANO_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { NANO_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string nano_rope_section_order_name(nano_rope_section_order rope_section_order) {
    return NANO_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static nano_rope_section_order nano_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : NANO_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return NANO_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<nano_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev) {
    buft_list_t buft_list;

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

struct nano_model::impl {
    impl() = default;
    ~impl() = default;

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    nano_ftype ftype = NANO_FTYPE_ALL_F32;

    // model memory mapped files
    nano_mmaps mappings;
    std::vector<std::string> mapping_paths;

    // objects representing data potentially being locked in memory
    nano_mlocks mlocks;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    // bytes of the tensors that are read on demand from the mapped file
    size_t lazy_size = 0;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;
};

bool nano_prec_policy::apply(ggml_tensor * res, const ggml_tensor * w) const {
    if (!res) {
        return false;
    }

    const ggml_tensor * key = w ? w : res->src[0];
    if (!key) {
        return false;
    }

    bool applied = false;

    const auto it_acc = prec_acc.find(key);
    if (it_acc != prec_acc.end()) {
        applied |= ggml_prec_set_acc(res, it_acc->second);
    }

    const auto it_src1 = prec_src1.find(key);
    if (it_src1 != prec_src1.end()) {
        applied |= ggml_prec_set_src(res, it_src1->second, 1);
    }

    return applied;
}

void nano_prec_policy::load(nano_model_loader & ml, const nano_model & model) {
    std::vector<std::string> tensor_names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != tensor_names.size()) {
        throw std::runtime_error(format(
            "%s tensor/value length mismatch (%zu vs %zu)",
            key.c_str(), tensor_names.size(), n_values));
    }

    // tensors that can not use 4-bit activations, keep src1 at higher precision
    const int8_t * values = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> want;
    for (size_t i = 0; i < n_values; ++i) {
        if (values[i] == 0) {
            want.insert(tensor_names[i]);
        }
    }

    // resolve names to tensor pointers
    for (const auto & [name, w] : model.tensors_by_name) {
        if (want.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

static_assert(nano_model::TENSOR_NOT_REQUIRED    == nano_model_loader::TENSOR_NOT_REQUIRED);
static_assert(nano_model::TENSOR_DUPLICATED      == nano_model_loader::TENSOR_DUPLICATED);
static_assert(nano_model::TENSOR_SKIP            == nano_model_loader::TENSOR_SKIP);
static_assert(nano_model::TENSOR_SKIP_IF_VIRTUAL == nano_model_loader::TENSOR_SKIP_IF_VIRTUAL);
static_assert(nano_model::TENSOR_ALLOW_RESHAPE   == nano_model_loader::TENSOR_ALLOW_RESHAPE);
static_assert(nano_model::TENSOR_READ_LAZY       == nano_model_loader::TENSOR_READ_LAZY);
static_assert(nano_model::TENSOR_NO_SCALE        == nano_model_loader::TENSOR_NO_SCALE);

nano_model::nano_model(const nano_model_params & params) : tn(arch), params(params), pimpl(std::make_unique<impl>()) {
    if (params.tensor_split != nullptr) {
        // nano_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + nano_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

nano_model::~nano_model() = default;

void nano_model::load_stats(nano_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void nano_model::load_hparams(nano_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            // only the string arrays listed here are kept, see nano_model_meta_arr_str()
            static const char * const kept_prefixes[] = { "tokenizer.tts_dict" };
            const std::string arr_name = gguf_get_key(ctx, i);
            const bool is_kept = std::any_of(std::begin(kept_prefixes), std::end(kept_prefixes), [&](const char * prefix) {
                return arr_name.rfind(prefix, 0) == 0;
            });
            if (is_kept && gguf_get_arr_type(ctx, i) == GGUF_TYPE_STRING) {
                auto & arr = gguf_kv_arr[arr_name];
                const size_t n = gguf_get_arr_n(ctx, i);
                arr.reserve(n);
                for (size_t j = 0; j < n; j++) {
                    arr.emplace_back(gguf_get_arr_str(ctx, i, j));
                }
            }
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    if (hparams.vocab_only) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_VOCAB_SIZE_OUT,          hparams.n_vocab_out_impl, false);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= NANO_MAX_LAYERS);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,    hparams.n_layer_nextn,   false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    // models may route a different number of experts per layer, so validate the maximum
    uint32_t n_expert_used_max = hparams.n_expert_used_max();

    if (hparams.n_expert > NANO_MAX_EXPERTS || n_expert_used_max > hparams.n_expert ||
            (hparams.n_expert > 0 && n_expert_used_max == 0)) {
        throw std::runtime_error(format("invalid expert count: %u experts, %u used", hparams.n_expert, n_expert_used_max));
    }
    if (hparams.n_expert > 0) {
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),       hparams.n_head_arr.end(),       0);
    std::fill(hparams.n_head_kv_arr.begin(),    hparams.n_head_kv_arr.end(),    0);
    std::fill(hparams.n_ff_arr.begin(),         hparams.n_ff_arr.end(),         0);
    std::fill(hparams.n_ff_exp_arr.begin(),     hparams.n_ff_exp_arr.end(),     0);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(), 1);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer_all, false);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer_all, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = nano_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != NANO_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = nano_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == NANO_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR,      hparams.rope_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,            hparams.rope_scaling_alpha, false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  hparams.yarn_ext_factor,    false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,     false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,     false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // per-arch hparams
    load_arch_hparams(ml);

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = nano_model_rope_type(this);

    if (hparams.rope_section_order != NANO_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + nano_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void nano_model::load_vocab(nano_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

void nano_model::load_prec_policy(nano_model_loader & ml) {
    // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L565
    if (hparams.expert_gating_func == NANO_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32) {
        for (const auto & layer : layers) {
            prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        }
    }

    // per-tensor activation precision policy
    prec_policy.load(ml, *this);
}

bool nano_model::load_tensors(nano_model_loader & ml) {
    const bool use_mlock      = params.load_mode == NANO_LOAD_MODE_MLOCK || params.load_mode == NANO_LOAD_MODE_MMAP_MLOCK;
    const auto & tensor_split = params.tensor_split;

    // Place each set of weights once. Extra KV slots reuse the original layer and device.
    const int n_layer_all = nano_model_n_layer_offload(this);
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    if (ml.use_mmap && params.load_mode == NANO_LOAD_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                break;
            }
        }
    }

    // resolve AUTO on systems without mmap support (e.g. iGPUs): fall back to OFF unless mmap is in use; see #28160, #31943
    if (ml.lazy.mode == NANO_LAZY_MODE_AUTO && !ml.use_mmap) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.lazy.mode = NANO_LAZY_MODE_OFF;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == NANO_LOAD_MODE_AUTO
        ? nano_load_mode_name(ml.use_mmap ? NANO_LOAD_MODE_MMAP : NANO_LOAD_MODE_NONE)
        : nano_load_mode_name(params.load_mode);

    NANO_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: upstream issue #18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n_devices();
    }

    const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
    auto get_layer_buft_list = [&](int il) -> nano_model::impl::layer_dev {
        const bool is_swa = il < n_layer_all && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            NANO_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
        auto * dev = devices.at(layer_gpu).dev;
        NANO_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the repeating layers to the devices according to the splits
    pimpl->dev_layer.resize(hparams.n_layer_all);
    for (int il = 0; il < n_layer_all; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer_all);

    // assign the input layer
    // the CPU is fast enough for it, but with all the other layers offloaded this would be the only part of the graph on the CPU
    pimpl->dev_input = act_gpu_layers > n_layer_all ? pimpl->dev_layer[0] : nano_model::impl::layer_dev { cpu_dev, &pimpl->cpu_buft_list };

    const auto TENSOR_NOT_REQUIRED = nano_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert = hparams.n_expert;

        if (n_expert > 0 && hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(hparams.n_layer_all);

        // call the per-model loading function
        load_arch_tensors(ml);

        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            if (true) {
                layer.k_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_K, "k_scale", i), {1}, TENSOR_NOT_REQUIRED);
                layer.v_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_V, "v_scale", i), {1}, TENSOR_NOT_REQUIRED);

                if ((layer.k_cache_s && layer.k_cache_s->type != GGML_TYPE_F32) ||
                    (layer.v_cache_s && layer.v_cache_s->type != GGML_TYPE_F32)) {
                    throw std::runtime_error(format("KV cache scales for layer %d must be F32", i));
                }
            }
        }
        for (size_t i = 0; i < layer_reuse.size(); ++i) {
            layers[n_layer_all + i] = layers[layer_reuse[i]];
            pimpl->dev_layer[n_layer_all + i] = pimpl->dev_layer[layer_reuse[i]];
        }
    }

    ml.done_getting_tensors();

    if (per_layer_tok_embd && ml.lazy.has(per_layer_tok_embd)) {
        NANO_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, per_layer_tok_embd->name);

        can_prefetch.insert(per_layer_tok_embd);
    }

    // populate tensors_by_name
    bool has_host_exps = false;
    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        const bool is_host = ggml_backend_buft_is_host(ctx_key.buft);
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            const char * name = ggml_get_name(cur);
            tensors_by_name.emplace_back(name, cur);
            if (!has_host_exps && is_host && strstr(name, "exps.weight") != nullptr) {
                has_host_exps = true;
            }
        }
    }

    load_prec_policy(ml);

    // simple heuristic to disable prefetch when it is (probably) not helpful
    // if the model (without the lazy tensors, which are never prefetched) is larger than host RAM, then the first shards may be evicted before they are uploaded,
    // defeating the purpose of prefetching in the first place
    bool prefetch = true;
    if (ml.use_mmap && !use_mlock && act_gpu_layers > 0) {
        size_t free, total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        prefetch = !has_host_exps && (total == 0 || ml.n_bytes - ml.lazy.n_bytes() <= total);
    }
    ml.init_mappings(prefetch);
    pimpl->mappings.reserve(ml.mappings.size());

    // create the backend buffers
    // note: the buffers are owned by pimpl->ctxs_bufs, this is a raw-pointer view used to load the data
    std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> ctx_bufs;
    ctx_bufs.reserve(ml.ctx_map.size());

    // reserve hint: each context creates one buffer per file, or more when its tensors are spread
    //     across disjoint ranges of a file (see get_mapping_ranges)
    pimpl->ctxs_bufs.reserve(ml.ctx_map.size() * ml.files.size());

    auto lock_memory = [&](void * addr, size_t size) {
        pimpl->mlocks.emplace_back(new nano_mlock);
        pimpl->mlocks.back()->init   (addr);
        pimpl->mlocks.back()->grow_to(size);
    };

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        if (ctx_key.lazy) {
            pimpl->lazy_size += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
        }

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy or direct-I/O file-mapped context is mapped whatever the load mode, but the memory-fit pass maps nothing
        const bool is_lazy_mapped = (ctx_key.lazy || ctx_key.dio_mapped) && !ml.no_alloc;

        if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
            GGML_ASSERT(!ml.no_alloc);
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                if (!ml.mappings.at(idx)) {
                    continue;
                }
                // map only the mmap regions that contain the tensors of this context
                // so regions owned by other contexts (lazy tensors read on demand
                // from disk, MoE tensors kept on the CPU, etc) stay unmapped here
                void * addr = ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                    }
                    bufs.emplace_back(buf);

                    // locking a lazy or dio-mapped tensor would defeat on-demand/reclaimable paging
                    if (use_mlock && !ctx_key.lazy && !ctx_key.dio_mapped) {
                        lock_memory((char *) addr + range.first, range.last - range.first);
                    }
                }
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            // lock the buffers that hold the tensors: a multi_buffer has no base, and its parts are pageable memory when pinning fails
            if (use_mlock && !ml.no_alloc && ggml_backend_buffer_is_host(buf)) {
                std::vector<ggml_backend_buffer_t> lock_bufs;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->buffer != nullptr && std::find(lock_bufs.begin(), lock_bufs.end(), t->buffer) == lock_bufs.end()) {
                        lock_bufs.push_back(t->buffer);
                    }
                }
                for (ggml_backend_buffer_t lock_buf : lock_bufs) {
                    lock_memory(ggml_backend_buffer_get_base(lock_buf), ggml_backend_buffer_get_size(lock_buf));
                }
            }
            bufs.emplace_back(buf);
        }

        std::vector<ggml_backend_buffer_t> buf_ptrs;
        buf_ptrs.reserve(bufs.size());

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            buf_ptrs.emplace_back(buf.get());
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_bufs.emplace_back(ctx, std::move(buf_ptrs));
    }

    if (nano_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_all);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            NANO_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        NANO_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_all + 1;
        const int max_offloadable_layers       = n_layer_all + 1;

        NANO_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            NANO_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc) {
        return true;
    }

    // without mmap, load non-host buffers first: their tensors go through a staging buffer, which is cheapest while the fewest weights are resident
    if (!ml.use_mmap) {
        std::stable_partition(ctx_bufs.begin(), ctx_bufs.end(), [](const auto & x) {
            const auto & bufs = x.second;
            return !bufs.empty() && !ggml_backend_buffer_is_host(bufs[0]);
        });
    }

    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
        if (!ml.load_all_data(ctx, bufs, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }

    // For file-mapped per_layer_tok_embd, open a batched io_uring page-cache row reader so
    // row gathers run in a single syscall (parallel NVMe QD when cold, lockless page-cache
    // reads when hot) without private anonymous RAM allocation or mmap_lock/#PF overhead.
    // On single-GPU CUDA runs, also allocate a 32 KiB pinned mapped staging buffer so
    // decode-time PLE io_uring reads overlap layer 0 execution on the GPU.
    if (per_layer_tok_embd && (ml.is_dio_mapped(per_layer_tok_embd) || ml.lazy.has(per_layer_tok_embd))) {
        if (const auto * w = ml.get_weight(ggml_get_name(per_layer_tok_embd))) {
            auto reader = std::make_unique<nano_file_row_reader>(ml.files.at(w->idx)->path(), w->offs);
            if (reader->valid()) {
                bool async_ok = false;
                if (devices.size() == 1) {
                    auto * dev = devices[0].dev;
                    using mapped_buft_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t dev);
                    auto * mapped_buft_fn = (mapped_buft_t) ggml_backend_reg_get_proc_address(
                            ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_mapped_buffer_type");
                    if (mapped_buft_fn) {
                        if (auto * mbuft = mapped_buft_fn(dev)) {
                            ggml_backend_buffer_ptr mbuf(ggml_backend_buft_alloc_buffer(mbuft, nano_file_row_reader::ASYNC_BUF_BYTES));
                            if (mbuf && reader->init_async(ggml_backend_buffer_get_base(mbuf.get()), nano_file_row_reader::ASYNC_BUF_BYTES)) {
                                ple_async_buf = std::move(mbuf);
                                async_ok = true;
                            }
                        }
                    }
                }
                ple_reader = std::move(reader);
                NANO_LOG_INFO("%s: enabled io_uring page-cache row reader for '%s' (offset = %zu, size = %.2f MiB, async_overlap = %d)\n",
                        __func__, ggml_get_name(per_layer_tok_embd), w->offs,
                        ggml_nbytes(per_layer_tok_embd) / 1024.0 / 1024.0, async_ok ? 1 : 0);
            } else if (ml.is_dio_mapped(per_layer_tok_embd)) {
                can_prefetch.insert(per_layer_tok_embd);
            }
        }
    }

    if (use_mmap_buffer) {
        for (size_t idx = 0; idx < ml.mappings.size(); idx++) {
            if (!ml.mappings[idx]) {
                continue;
            }
            pimpl->mapping_paths.emplace_back(ml.files.at(idx)->path());
            pimpl->mappings.emplace_back(std::move(ml.mappings[idx]));
        }
    }

    if (per_layer_tok_embd_s) {
        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    return true;
}

ggml_tensor * nano_model::create_tensor(nano_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        // blocks that are not model layers (e.g. the blocks of a head) go with the output
        buft_list_layer = (size_t) tn.bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(tn.bid).buft_list : pimpl->dev_output.buft_list;
    }
    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags);

    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & nano_model_loader::TENSOR_NO_SCALE)) {
        return t;
    }
    const ggml_op op = llm_tensor_info_for(tn.tensor).op;
    if (op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) {
        return t;
    }
    if (t == nullptr && !(flags & nano_model_loader::TENSOR_SKIP)) {
        return t;
    }

    const int scale_flags = TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP | TENSOR_DUPLICATED));
    const std::pair<const char *, std::unordered_map<const ggml_tensor *, ggml_tensor *> *> scale_suffixes[] = {
        { "scale",       &w_scales.scale       },
        { "input_scale", &w_scales.input_scale },
    };
    for (const auto & [suffix, map] : scale_suffixes) {
        const LLM_TN_IMPL tn_s(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
        const std::string name = tn_s.str();
        const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
        const int64_t * ne = nullptr;
        if (meta != nullptr) {
            ne = meta->ne;
        } else {
            const int64_t tid = gguf_find_tensor(ml.metadata, name.c_str());
            if (tid == -1) {
                continue;
            }
            ne = gguf_get_tensor_ne(ml.metadata, tid);
        }
        ggml_tensor * s = ml.create_tensor(
            hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
            tn_s, {ne[0], ne[1], ne[2], ne[3]}, scale_flags);
        if (t != nullptr && s != nullptr) {
            if (s->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("scale tensor %s must be F32", s->name));
            }
            if (strcmp(suffix, "input_scale") == 0 && !ggml_is_scalar(s) &&
                    !(op == GGML_OP_MUL_MAT_ID && ggml_is_vector(s) && s->ne[0] == t->ne[2])) {
                throw std::runtime_error(format("input scale tensor %s must be scalar or have one value per expert", s->name));
            }
            (*map)[t] = s;
        }
    }

    return t;
}

std::string nano_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string nano_model::type_name() const {
    return llm_type_name(type);
}

std::string nano_model::desc() const {
    return pimpl->desc_str;
}

nano_ftype nano_model::ftype() const {
    return pimpl->ftype;
}

size_t nano_model::size() const {
    return pimpl->n_bytes;
}

size_t nano_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t nano_model::n_devices() const {
    return devices.size();
}

const float * nano_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t nano_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : nano_model_n_layer_offload(this) + 1;
}

nano_split_mode nano_model::split_mode() const {
    return params.split_mode;
}

nano_load_mode nano_model::load_mode() const {
    return params.load_mode;
}

std::vector<nano_model::mapping> nano_model::get_mappings() const {
    std::vector<mapping> res;
    for (size_t i = 0; i < pimpl->mappings.size(); i++) {
        res.push_back({ pimpl->mapping_paths[i], pimpl->mappings[i]->addr(), pimpl->mappings[i]->size() });
    }
    return res;
}

bool nano_model::no_alloc() const {
    return params.no_alloc;
}

bool nano_model::no_host() const {
    return params.no_host;
}

std::map<ggml_backend_buffer_type_t, size_t> nano_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (no_alloc()) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    return ret;
}

size_t nano_model::lazy_size() const {
    return pimpl->lazy_size;
}

uint64_t nano_model::n_elements() const {
    return pimpl->n_elements;
}

void nano_model::print_info() const {
    const std::string rope_scaling_type = nano_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    NANO_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    NANO_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    NANO_LOG_INFO("%s: no_alloc              = %d\n",     __func__, no_alloc());

    if (!hparams.vocab_only) {
        NANO_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        NANO_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        NANO_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        NANO_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        NANO_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        NANO_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        NANO_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        NANO_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        NANO_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        NANO_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        NANO_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        NANO_LOG_INFO("%s: non_causal_type       = %d\n",     __func__, hparams.non_causal_type);
        NANO_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        NANO_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        NANO_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        NANO_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        NANO_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        NANO_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        NANO_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        NANO_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        NANO_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        NANO_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        NANO_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        NANO_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        NANO_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        NANO_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        NANO_LOG_INFO("%s: n_expert_used         = %u\n",     __func__, hparams.n_expert_used());
        NANO_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        NANO_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        NANO_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        NANO_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        NANO_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        NANO_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        NANO_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != NANO_SWA_TYPE_NONE) {
            NANO_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            NANO_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            NANO_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            NANO_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            NANO_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        NANO_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        NANO_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        NANO_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            NANO_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != NANO_ROPE_SECTION_ORDER_TYXZ) {
            NANO_LOG_INFO("%s: rope section order    = %s\n", __func__, nano_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        NANO_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            NANO_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            NANO_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            NANO_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            NANO_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        NANO_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

    }

    vocab.print_info();
}

ggml_backend_dev_t nano_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_backend_dev_t nano_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

static bool gdn_f16_state_supported(ggml_backend_dev_t dev, int64_t S_v) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_tensor * q     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S_v, 1, 1, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S_v, 1, 1, 1);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S_v, 1, 1, 1);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, 1, 1, 1);
    ggml_tensor * beta  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, 1, 1, 1);
    ggml_tensor * state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, S_v, S_v, 1, 1);
    ggml_tensor * op    = ggml_gated_delta_net_ext(ctx.get(), q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);

    return ggml_backend_dev_supports_op(dev, op);
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t nano_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool nano_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * nano_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

nano_rope_params nano_model::get_rope_params(const nano_cparams & cparams, int il) const {
    nano_rope_params res;

    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.n_offs      = 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = get_rope_freq_base (cparams, il);
    res.freq_scale  = get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = get_rope_factors(cparams, il);

    return res;
}

nano_rope_params nano_model::get_rope_params_indexer(const nano_cparams & cparams, int il) const {
    nano_rope_params res = get_rope_params(cparams, il);

    res.n_offs     = 0;
    res.type       = NANO_ROPE_TYPE_NEOX;
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;
    res.factors    = nullptr;

    return res;
}

float nano_model::get_yarn_attn_factor(const nano_cparams & cparams) const {
    auto get_mscale = [](float scale, float mscale) {
        return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
    };

    if (cparams.yarn_ext_factor == 0.0f) {
        return cparams.yarn_attn_factor;
    }

    const float factor = 1.0f / cparams.rope_freq_scale;

    float yarn;
    if (hparams.rope_yarn_log_mul != 0.0f) {
        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        // note: we assume mscale == 1.0f
        // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
        const float mscale          = 1.0f;
        const float mscale_all_dims = hparams.rope_yarn_log_mul;

        yarn = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

        NANO_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                __func__, yarn, mscale, mscale_all_dims);
    } else {
        yarn = get_mscale(factor, 1.0f);
    }

    return yarn;
}

float nano_model::get_rope_freq_base (const nano_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float nano_model::get_rope_freq_scale(const nano_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * nano_model::get_rope_factors(const nano_cparams & /*cparams*/, int il) const {
    return layers[il].rope_freqs;
}

nano_memory_i * nano_model::create_memory(const nano_memory_params & params, const nano_cparams & cparams) const {
    memory_layers layers = get_memory_layers(params, cparams);

    if (!llm_arch_is_hybrid(arch)) {
        return create_memory_attn(params, cparams, layers);
    }

    // Gated DeltaNet defaults to F32 recurrent state for 400k lossless accuracy;
    // NANO_GDN_STATE_TYPE=f16 opts into F16 state when VRAM is tight.
    ggml_type gdn_state_type = GGML_TYPE_F32;
    if (cparams.offload_kqv && arch == LLM_ARCH_QWEN4EXP) {
        const char * env_st = std::getenv("NANO_GDN_STATE_TYPE");
        gdn_state_type = env_st && std::strcmp(env_st, "f16") == 0 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        for (uint32_t il = 0; il < hparams.n_layer() && gdn_state_type == GGML_TYPE_F16; ++il) {
            if (hparams.is_recr(il) && !gdn_f16_state_supported(dev_layer(il), hparams.ssm_d_state)) {
                gdn_state_type = GGML_TYPE_F32;
            }
        }
    }

    nano_memory_i::layer_filter_cb filter_attn_mmap = nullptr;
    if (arch == LLM_ARCH_QWEN4EXP) {
        filter_attn_mmap = [&](int32_t il) {
            return il >= 0 && (size_t) il < hparams.dsv4_compress_ratios.size() && hparams.dsv4_compress_ratios[il] > 0;
        };
    }

    return new nano_memory_hybrid(
        /* model             */ *this,
        /* no_alloc          */ params.no_alloc,
        /* attn_type_k       */ params.type_k,
        /* attn_type_v       */ params.type_v,
        /* attn_v_trans      */ !cparams.flash_attn,
        /* attn_kv_size      */ cparams.n_ctx_seq,
        /* attn_n_swa        */ hparams.n_swa,
        /* attn_swa_type     */ hparams.swa_type,
        /* recurrent_type_k  */ GGML_TYPE_F32,
        /* recurrent_type_v  */ gdn_state_type,
        /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
        /* n_seq_max         */ cparams.n_seq_max,
        /* n_rs_seq          */ cparams.n_rs_seq,
        /* rs_replay         */ cparams.rs_replay,
        /* offload           */ cparams.offload_kqv,
        /* unified           */ cparams.kv_unified,
        /* filter_attn       */ std::move(layers.attn),
        /* filter_recr       */ std::move(layers.recr),
        /* filter_idx        */ std::move(layers.idx),
        /* attn_mmap_dir     */ cparams.kv_offload_dir.empty() ? nullptr : cparams.kv_offload_dir.c_str(),
        /* filter_attn_mmap  */ std::move(filter_attn_mmap));
}

nano_model::memory_layers nano_model::get_memory_layers(const nano_memory_params & /*params*/, const nano_cparams & /*cparams*/) const {
    return {};
}

nano_memory_i * nano_model::create_memory_attn(const nano_memory_params & params, const nano_cparams & cparams, const memory_layers & layers) const {
    nano_kv_cache::layer_filter_cb filter = layers.attn;

    // don't filter when n_layer_nextn is repurposed for a router layer the trunk attends
    // or when a model is entirely n_layer_nextn layers and has no trunk
    if (hparams.n_layer_nextn > 0 && hparams.n_layer() > 0) {
        filter = [&](uint32_t il) { return il < hparams.n_layer(); };
    }

    if (hparams.swa_type != NANO_SWA_TYPE_NONE) {
        GGML_ASSERT(hparams.is_swa_any());

        return new nano_kv_cache_iswa(
                *this,
                params.no_alloc,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                params.swa_full,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                cparams.n_ubatch,
                layers.share ? nano_get_memory(cparams.ctx_other) : nullptr,
                filter,
                layers.reuse,
                layers.share);
    }

    GGML_ASSERT(!hparams.is_swa_any());

    return new nano_kv_cache(
            *this,
            params.no_alloc,
            hparams,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            cparams.offload_kqv,
            cparams.kv_unified,
            cparams.n_ctx_seq,
            cparams.n_seq_max,
            hparams.n_swa,
            hparams.swa_type,
            nullptr,
            filter,
            nullptr,
            nullptr);
}

nano_model::memory_layers nano_model::get_memory_layers_trunk() const {
    memory_layers res;

    res.attn = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    res.recr = [this](uint32_t il) { return il < hparams.n_layer() &&  hparams.is_recr(il); };

    return res;
}

ggml_cgraph * nano_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    llm->build_out_f32();

    // add the LM head (if the context outputs logits)
    llm->build_logits();

    // add backend sampling layers (if any)
    llm->build_sampling();

    llm->build_layer_inp_dev();

    llm->build_h_nextn_dev();

    llm->res->set_outputs(params);

    return llm->res->get_gf();
}

//
// interface implementation
//

nano_model_params nano_model_default_params() {
    nano_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ NANO_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ NANO_LOAD_MODE_AUTO,
        /*.lazy_mode                   =*/ NANO_LAZY_MODE_AUTO,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
    };

    return result;
}

const nano_vocab * nano_model_get_vocab(const nano_model * model) {
    return &model->vocab;
}

void nano_model_free(nano_model * model) {
    delete model;
}

int32_t nano_model_n_ctx_train(const nano_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t nano_model_n_embd(const nano_model * model) {
    return model->hparams.n_embd;
}

int32_t nano_model_n_layer(const nano_model * model) {
    return model->hparams.n_layer();
}

uint32_t nano_model_n_layer_offload(const nano_model * model) {
    return model->hparams.n_layer_all - model->layer_reuse.size();
}

int32_t nano_model_n_layer_swa(const nano_model * model) {
    int32_t n_layer_swa = 0;
    for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
        n_layer_swa += model->hparams.is_swa(il);
    }
    return n_layer_swa;
}

nano_dflash_variant nano_model_dflash_variant(const nano_model * model) {
    return dynamic_cast<const nano_model_dflash *>(model) != nullptr
        ? NANO_DFLASH_VARIANT_DFLASH2
        : NANO_DFLASH_VARIANT_NONE;
}

int32_t nano_model_dflash_selector_top_k(const nano_model * model) {
    return model->hparams.dflash_selector_top_k;
}

int32_t nano_model_n_swa(const nano_model * model) {
    return model->hparams.n_swa;
}

nano_rope_type nano_model_rope_type(const nano_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return NANO_ROPE_TYPE_MROPE;
            }
            return NANO_ROPE_TYPE_NEOX;

        case LLM_ARCH_QWEN4EXP:
            return NANO_ROPE_TYPE_IMROPE;

        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return NANO_ROPE_TYPE_NONE;
}

int32_t nano_model_meta_val_str(const nano_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

const char * nano_model_meta_key_str(nano_model_meta_key key) {
    switch (key) {
        case NANO_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case NANO_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case NANO_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case NANO_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case NANO_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case NANO_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case NANO_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case NANO_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case NANO_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case NANO_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case NANO_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case NANO_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

nano_ftype nano_model_ftype(const nano_model * model) {
    return model->ftype();
}

uint64_t nano_model_size(const nano_model * model) {
    return model->size();
}

const char * nano_model_chat_template(const nano_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        return nullptr;
    }

    return it->second.c_str();
}

uint64_t nano_model_n_params(const nano_model * model) {
    return model->n_elements();
}

bool nano_model_has_decoder(const nano_model * model) {
    switch (model->arch) {
        default:                 return true;
    }
}

bool nano_model_is_recurrent(const nano_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool nano_model_is_hybrid(const nano_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

ggml_tensor * nano_model::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void nano_model::create_tensor_gate_up_exps(nano_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,    "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        return;
    }

    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void nano_model::create_tensor_qkv(nano_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias",   bid), {n_embd_qkv},          skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", bid), {n_embd_, n_embd_q_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", bid), {n_embd_, n_embd_k_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", bid), {n_embd_, n_embd_v_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   bid), {n_embd_q_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   bid), {n_embd_k_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   bid), {n_embd_v_},           skip);
        return;
    }

    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
        if (!layer.wqkv_b) {
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
        }
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

nano_model::nextn_flags_t nano_model::nextn_flags(nano_model_loader & ml, llm_tensor trunk_probe) const {
    int trunk = 0;
    int mtp   = 0;

    // a file without the first trunk layer is MTP-only, a file without the first NextN layer is trunk-only
    if (hparams.n_layer_nextn > 0) {
        if (ml.get_weight(tn(trunk_probe, "weight", 0).str().c_str()) == nullptr) {
            trunk = TENSOR_NOT_REQUIRED;
        }
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", hparams.n_layer()).str().c_str()) == nullptr) {
            mtp = TENSOR_NOT_REQUIRED;
        }
    }

    mtp |= TENSOR_SKIP;

    return { trunk, mtp };
}

const int32_t * nano_model_target_layer_ids(const struct nano_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t nano_model_target_layer_ids_n(const struct nano_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

