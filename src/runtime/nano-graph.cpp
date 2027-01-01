#include "nano-graph.h"

#include "nano-impl.h"
#include "nano-model.h"
#include "nano-moe-cache.h"
#include "nano-batch.h"
#include "nano-cparams.h"
#include "nano-sampler.h"

#include "nano-kv-cache.h"
#include "nano-kv-cache-iswa.h"
#include "nano-memory-hybrid.h"
#include "nano-memory-recurrent.h"

#include <cassert>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const nano_kv_cache_context * mctx,
        const nano_ubatch & ubatch,
        const nano_cparams & cparams,
        bool force_f16 = false) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention and the lightning indexer require an f16 mask
    const auto type = (cparams.flash_attn || force_f16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const nano_kv_cache_context * mctx,
        const nano_ubatch & ubatch,
        const nano_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static bool can_reuse_attn_mask(
        const llm_attn_mask & attn_mask,
        const nano_kv_cache_context * mctx,
        const nano_ubatch & ubatch,
        const nano_cparams & cparams) {
    const uint32_t n_kv_rows = cparams.fused_kv_rows && cparams.kv_unified ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = nano_kv_cache::get_n_kv_slices(ubatch);
    const auto     n_tokens  = ubatch.n_tokens;

    // the current ubatch uses rows only when rows are enabled and it can split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    // the previous mask and the current ubatch must agree on the layout
    if (use_rows != (attn_mask.rows != nullptr)) {
        return false;
    }

    if (!use_rows) {
        return can_reuse_kq_mask(attn_mask.raw, mctx, ubatch, cparams);
    }

    bool res = true;
    res &= attn_mask.n_kv == mctx->get_n_kv();
    res &= attn_mask.rows->ne[0] == n_kv_rows;
    res &= attn_mask.rows->ne[1] == n_slices;
    res &= attn_mask.raw->ne[0] == n_kv_rows;
    res &= attn_mask.raw->ne[1] == n_tokens/n_slices;
    res &= attn_mask.raw->ne[3] == n_slices;

    return res;
}

// KQ mask over the cell lists of kv_rows, or over the whole cache if kv_rows is not used
static llm_attn_mask build_attn_inp_attn_mask(
        ggml_context * ctx,
        const nano_kv_cache_context * mctx,
        const nano_ubatch & ubatch,
        const nano_cparams & cparams) {
    llm_attn_mask attn_mask;

    attn_mask.n_kv = mctx->get_n_kv();

    const uint32_t n_kv_rows = cparams.fused_kv_rows && cparams.kv_unified ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = nullptr;
        attn_mask.raw = build_attn_inp_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = nano_kv_cache::get_n_kv_slices(ubatch);

        attn_mask.rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_rows, n_slices);
        ggml_set_input(attn_mask.rows);
        ggml_set_name(attn_mask.rows, "attn_inp_kv_rows");

        attn_mask.raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens/n_slices, 1, n_slices);
        ggml_set_input(attn_mask.raw);
        ggml_set_name(attn_mask.raw, "attn_inp_kq_mask");
    }

    return attn_mask;
}

// impl

void llm_graph_input_embd::set_input(const nano_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd_row && embd_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd_rows, ubatch->embd_row, 0, n_tokens*ggml_element_size(embd_rows));
    }

    if (ubatch->has_embd() && embd && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);
        ubatch->set_input_embd(embd);
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        ubatch->set_input_embd(mixed_embd);
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const nano_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.has_embd()) || (embd && embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    res &= (!params.ubatch.embd_row) || (embd_rows && embd_rows->ne[0] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_batch_idxs::set_input(const nano_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    int64_t * data = (int64_t *) idxs->data;
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[i] = ubatch->data->batch_idxs[i];
    }
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

void llm_graph_input_pos::set_input(const nano_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        const bool has_embd = ubatch->is_mixed() || ubatch->token == nullptr;
        if (rope_section_order == NANO_ROPE_SECTION_ORDER_TYXZ || !has_embd) {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
            return;
        }

        // input is always [t, y, x, z]
        // token entries are expanded by the batch to [p, p, p, 0]
        GGML_ASSERT(n_pos_per_embd == 4);

        // slot index per section, slots are t = 0, y = 1, x = 2, z = 3
        std::array<int64_t, 4> slot_of_section = { 0, 1, 2, 3 };
        switch (rope_section_order) {
            case NANO_ROPE_SECTION_ORDER_TYXZ: break;
            case NANO_ROPE_SECTION_ORDER_ZYXT: slot_of_section = { 3, 1, 2, 0 }; break;
            default: GGML_ABORT("unsupported rope section order");
        }

        std::vector<nano_pos> pos_data(n_tokens*n_pos_per_embd);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = ubatch->is_mixed() ? ubatch->type[i] != 0 : true;
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t slot = is_embd ? slot_of_section[s] : s;
                pos_data[s*n_tokens + i] = ubatch->pos[slot*n_tokens + i];
            }
        }
        ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_out_ids::set_input(const nano_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_moe_ids::set_input(const nano_ubatch * ubatch) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // seed from the position: new ids for each step, also when the graph is rebuilt
    std::mt19937 rng(ubatch->pos ? (uint32_t) ubatch->pos[0] : 0);

    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);

    int32_t * data = (int32_t *) ids->data;

    // partial Fisher-Yates: n_used distinct experts per token
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::swap(perm[j], perm[j + rng() % (n_expert - j)]);
            data[i*n_used + j] = perm[j];
        }
    }
}

bool llm_graph_input_moe_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= ids->ne[1] == params.ubatch.n_tokens;

    return res;
}

bool llm_graph_buffer_cpu_only(ggml_backend_buffer_t buf) {
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || !ggml_backend_dev_supports_buft(dev, buft);
}

uint32_t llm_graph_n_spans_max(const nano_cparams &) {
    // without pooling, only decision heads read spans
    return NANO_MAX_DECISION_SPANS;
}

void llm_graph_input_rs::set_input(const nano_ubatch * ubatch) {
    const int64_t n_rs = mctx->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }

    set_input_rep(mctx, ubatch);
}

void llm_graph_input_rs::set_input_rep(const nano_memory_recurrent_context * mctx, const nano_ubatch * ubatch) {
    if (!has_rep) {
        return;
    }

    const int64_t n_seqs = ubatch->n_seqs;

    int32_t * reps = (int32_t *) rep_n->data;
    int32_t * cols = (int32_t *) rep_cols->data;

    GGML_ASSERT(ggml_backend_buffer_is_host(rep_n->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(rep_cols->buffer));

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t n_rep = mctx->get_rs_rep(s);
        GGML_ASSERT(n_rep <= n_pend);

        reps[s] = n_rep*n_rep_stride;

        // the conv history is [window | pending]: the window after the kept tokens
        for (int64_t c = 0; c < n_conv; ++c) {
            cols[s*n_conv + c] = n_rep + c;
        }
    }
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const nano_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();
    res &= rs_in_place == mctx->get_rs_in_place();

    return res;
}

void llm_graph_input_attn_kv::set_input(const nano_ubatch * ubatch) {
    // the idxs are left unallocated when the KV cache is bypassed during training
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_v_idxs && self_v_idxs != self_k_idxs && self_v_idxs->buffer) {
        mctx->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const nano_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const nano_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs && self_v_idxs != self_k_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa && self_v_idxs_swa != self_k_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const nano_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_mem_hybrid::set_input(const nano_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    if (inp_attn->self_v_idxs && inp_attn->self_v_idxs != inp_attn->self_k_idxs) {
        mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    // kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp QSA)
    mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const nano_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.

void llm_graph_input_sampling::set_input(const nano_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<nano_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            nano_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        auto it = saved_inputs.find(seq_id);
        if (it != saved_inputs.end() && !it->second.empty()) {
            nano_sampler_backend_restore_inputs(sampler, it->second);
        }

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * NANO_GRAPH_RESULT_DEBUG = getenv("NANO_GRAPH_RESULT_DEBUG");
    debug = NANO_GRAPH_RESULT_DEBUG ? atoi(NANO_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_span   = nullptr;
    t_h_nextn     = nullptr;

    t_layer_inp.resize(NANO_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_sampled_2d   = nullptr;
    t_top_k_ids    = nullptr;
    t_top_k_logits = nullptr;
    t_sampling_all.clear();
    t_moe_ids.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();
    f32_inputs.clear();

    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size != buf_compute_meta_size) {
        // not make_unique: it would zero the whole reserve and make its pages resident
        buf_compute_meta.reset(new uint8_t[meta_size]);
        buf_compute_meta_size = meta_size;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta_size,
        /*.mem_buffer =*/ buf_compute_meta.get(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

bool llm_graph_needs_raw_logits(const nano_ubatch & ubatch, const std::map<nano_seq_id, nano_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            nano_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

void llm_graph_result::set_inputs(const nano_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    // if only the samplers of the graph read the logits, a backend can compute their result without all logits
    raw_logits = t_logits != nullptr && params.needs_raw_logits();
    if (raw_logits) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_span != nullptr) {
        ggml_set_output(t_embd_span);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
            if (embeddings_layer_inp[il]) {
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }
    }
    // the chains are read on the host after compute, so keep every one alive
    for (auto * tensor : t_sampling_all) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            NANO_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        NANO_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            NANO_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        NANO_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (model.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    prec_policy      (model.prec_policy),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    mctx             (params.mctx),
    cross            (params.cross),
    moe_cache        (params.moe_cache),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    w_scales         (params.w_scales),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
        ggml_set_compute_type(ctx0, cparams.act_type);

        // the MoE cache banks in the compute buffer must be the first tensors of the graph
        if (moe_cache) {
            moe_cache->build_borrow(*this, params.gtype != LLM_GRAPH_TYPE_ENCODER);
        }
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const nano_hparams & hparams, const nano_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors,
                rp.n_rot, sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::get_weight_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = nano_get_model(cparams.ctx_other)->w_scales.get(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::get_input_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get_input(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = nano_get_model(cparams.ctx_other)->w_scales.get_input(w);
    }
    return s;
}

// with BF16 activations, these matmuls keep F32 activations: F16 and F32 weights, float experts, and weights in host memory
// on CUDA, MMVF writes BF16 only for BF16 and FP8 weights, and MMF reads only F32 (float experts would take the slow sorted path)
// weights in host memory can be in a CPU extra buffer (repack), which supports only an F32 result
static bool llm_graph_f32_act(const ggml_tensor * w, bool experts) {
    if (w == nullptr) {
        return false;
    }
    const ggml_tensor * w_data = w->view_src ? w->view_src : w;
    return w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || (experts && w->type == GGML_TYPE_BF16) ||
           (w_data->buffer != nullptr && llm_graph_buffer_cpu_only(w_data->buffer));
}

// for the matmuls that read F32 activations, if the op before them cannot write F32 (a norm writes the type of its input)
ggml_tensor * llm_graph_context::build_f32_input(ggml_tensor * cur) const {
    if (cur->type != GGML_TYPE_BF16) {
        return cur;
    }
    const auto it = res->f32_inputs.find(cur);
    if (it != res->f32_inputs.end()) {
        return it->second;
    }
    ggml_tensor * x = ggml_cast(ctx0, cur, GGML_TYPE_F32);
    res->f32_inputs[cur] = x;
    return x;
}

static void llm_graph_bf16_first(ggml_tensor *& a, ggml_tensor *& b) {
    if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_BF16 && ggml_are_same_shape(a, b)) {
        std::swap(a, b);
    }
}

ggml_tensor * llm_graph_context::build_add_act(ggml_tensor * a, ggml_tensor * b) const {
    llm_graph_bf16_first(a, b);
    return ggml_add(ctx0, a, b);
}

ggml_tensor * llm_graph_context::build_mul_act(ggml_tensor * a, ggml_tensor * b) const {
    llm_graph_bf16_first(a, b);
    return ggml_mul(ctx0, a, b);
}

ggml_tensor * llm_graph_context::build_mm(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    ggml_tensor * cur_mm = cur;

    const bool f32_act = llm_graph_f32_act(w, false);
    if (f32_act) {
        cur_mm = build_f32_input(cur_mm);
    }

    ggml_tensor * res = ggml_mul_mat_ext(ctx0, w, cur_mm, get_weight_scale(w), get_input_scale(w));

    if (f32_act && res->type != GGML_TYPE_F32) {
        ggml_set_type(res, GGML_TYPE_F32);
    }

    prec_policy.apply(res, w);

    return res;
}

void llm_graph_context::set_prec_mm_id(ggml_tensor * res, const ggml_tensor * w) const {
    prec_policy.apply(res, w);
}

ggml_tensor * llm_graph_context::build_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * slots,
                 bool   cached,
                  int   il) const {
    ggml_tensor * w_s = get_weight_scale(w);
    ggml_tensor * x_s = get_input_scale(w);
    ggml_tensor * cur_mm = cur;

    const bool f32_act = llm_graph_f32_act(w, true);
    if (f32_act) {
        cur_mm = build_f32_input(cur_mm);
    }

    // the experts in the MoE cache are selected by their slots
    ggml_tensor * res = slots == nullptr ?
        ggml_mul_mat_id_ext(ctx0, w, cur_mm, ids, w_s, x_s) :
        ggml_mul_mat_id_ext(ctx0, cached ? moe_cache->get_experts(w, il) : w, cur_mm, slots,
            w_s ? (cached ? moe_cache->get_scales(w, NANO_MOE_CACHE_SCALE_WEIGHT, il) : w_s) : nullptr,
            x_s ? (cached ? moe_cache->get_scales(w, NANO_MOE_CACHE_SCALE_INPUT,  il) : x_s) : nullptr);

    if (f32_act && res->type != GGML_TYPE_F32) {
        ggml_set_type(res, GGML_TYPE_F32);
    }

    set_prec_mm_id(res, w);

    if (slots != nullptr && cached) {
        moe_cache->set_matmul_backend(*this, res, w, il);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    GGML_ASSERT(type == LLM_NORM_RMS);
    cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps);

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}

llm_graph_qkv llm_graph_context::build_qkv(
        const nano_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const nano_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_mm(layer.wqkv, cur);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_mm(layer.wq, cur);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_mm(layer.wk, cur);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_mm(layer.wv, cur);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}

ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * /*act_scales*/,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {

    GGML_ASSERT(type_op == LLM_FFN_SILU);

    // the GLU ops need one type for gate and up, and down reads their result: write F32 if one of the three needs F32 activations
    const ggml_type act_type = ggml_get_compute_type(ctx0);
    if (llm_graph_f32_act(gate, false) || llm_graph_f32_act(up, false) || llm_graph_f32_act(down, false)) {
        ggml_set_compute_type(ctx0, GGML_TYPE_F32);
    }

    ggml_tensor * tmp = up ? build_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        GGML_ASSERT(type_gate == LLM_FFN_PAR);
        cur = build_mm(gate, cur);
        cb(cur, "ffn_gate", il);

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        ggml_set_compute_type(ctx0, act_type);

        cur = ggml_swiglu_split(ctx0, cur, tmp);
        cb(cur, "ffn_swiglu", il);
    } else {
        cur = tmp;
        ggml_set_compute_type(ctx0, act_type);

        cur = ggml_silu(ctx0, cur);
        cb(cur, "ffn_silu", il);
    }

    if (down) {
        cur = build_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         nano_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * overlap) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps,
        overlap
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        nano_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * overlap) const {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_mm(gate_inp, cur); // [n_expert, n_tokens]
        // softmax, argsort and top-k read F32
        if (logits->type != GGML_TYPE_F32 && logits->op == GGML_OP_MUL_MAT) {
            ggml_set_type(logits, GGML_TYPE_F32);
        }
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case NANO_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case NANO_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case NANO_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case NANO_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);

    if (gating_op == NANO_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // Avoid division by zero, clamp to smallest number representable by F16
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // benchmark only: the expert GEMMs use random ids, the router above is not changed
    if (cparams.moe_random_routing && n_expert == hparams.n_expert && n_expert_used <= hparams.n_expert_used_max() && n_tokens <= ubatch.n_tokens) {
        // fused top-k kernels write the router ids together with the weights, so keep the ids alive until here
        // the empty get_rows is skipped by the backends, it only adds this dependency
        ggml_build_forward_expand(gf, ggml_get_rows(ctx0, weights, ggml_view_2d(ctx0, selected_experts, 0, n_tokens, selected_experts->nb[1], 0)));

        selected_experts = build_inp_moe_ids(n_expert_used, n_tokens);

        // host experts: compute the ids on the device, as the router ids are, because the MoE cache and the expert copy read them there
        if (down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
            selected_experts = ggml_cont(ctx0, selected_experts);
        }
    }

    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers may be read from the MoE cache (see nano_moe_cache::build_lookup)
    const nano_moe_cache_lookup cache = moe_cache == nullptr ? nano_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, up_exps_b || gate_exps_b || gate_up_exps_b }, selected_experts);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
    // ids are the selected experts, for the biases and scales
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {
        ggml_tensor * up = nullptr;

        // as in build_ffn: gate and up write F32 if gate, up or down needs F32 activations
        const ggml_type act_type = ggml_get_compute_type(ctx0);
        if (llm_graph_f32_act(gate_up_exps, true) || llm_graph_f32_act(gate_exps, true) || llm_graph_f32_act(up_exps, true) || llm_graph_f32_act(down_exps, true)) {
            ggml_set_compute_type(ctx0, GGML_TYPE_F32);
        }

        if (gate_up_exps) {
            // merged gate_up path: one mul_mat_id, then split into gate and up views
            ggml_tensor * gate_up = build_mm_id(gate_up_exps, cur, ids, mm_ids, cached, il); // [n_ff*2, n_expert_used, n_tokens]
            cb(gate_up, "ffn_moe_gate_up", il);

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, ids);
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
            cb(cur, "ffn_moe_gate", il);
            up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            // separate gate and up path
            up = build_mm_id(up_exps, cur, ids, mm_ids, cached, il); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, ids);
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_mm_id(gate_exps, cur, ids, mm_ids, cached, il); // [n_ff, n_expert_used, n_tokens]
                cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, ids);
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        ggml_set_compute_type(ctx0, act_type);

        const bool has_gate = gate_exps || gate_up_exps;

        GGML_ASSERT(type_op == LLM_FFN_SILU);
        if (has_gate) {
            cur = ggml_swiglu_split(ctx0, cur, up);
            cb(cur, "ffn_moe_swiglu", il);
        } else {
            cur = ggml_silu(ctx0, cur);
            cb(cur, "ffn_moe_silu", il);
        }

        ggml_tensor * experts = build_mm_id(down_exps, cur, ids, mm_ids, cached, il); // [n_embd, n_expert_used, n_tokens]
        cb(experts, "ffn_moe_down", il);

        return experts;
    };

    const uint32_t n_expert_used_il = hparams.n_expert_used(il);
    assert(n_expert_used > 0);

    auto build_reduce = [&](ggml_tensor * experts_in, ggml_tensor * w_in) {
        ggml_tensor * weighted = ggml_mul(ctx0, experts_in, w_in);
        cb(weighted, "ffn_moe_weighted", il);

        ggml_build_forward_expand(gf, weighted);

        ggml_tensor * cur_experts[NANO_MAX_EXPERTS] = { nullptr };

        // order the views before the adds
        // Use per-layer n_expert_used to bound the graph even during warmup (avoids
        // the large-add-nodes issue for uniform arches; for Puzzle the per-layer
        // value is correct). ref: upstream PR #14753
        for (uint32_t i = 0; i < n_expert_used_il; ++i) {
            cur_experts[i] = ggml_view_2d(ctx0, weighted, n_embd, n_tokens, weighted->nb[2], i*weighted->nb[1]);

            ggml_build_forward_expand(gf, cur_experts[i]);
        }

        // aggregate experts
        ggml_tensor * moe_out = cur_experts[0];

        for (uint32_t i = 1; i < n_expert_used_il; ++i) {
            moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

            ggml_build_forward_expand(gf, moe_out);
        }

        if (n_expert_used_il == 1) {
            // avoid returning a non-contiguous tensor
            moe_out = ggml_cont(ctx0, moe_out);
        }

        return moe_out;
    };

    const bool reduce_in_cache = cache.slots != nullptr && cache.host_ids != nullptr &&
        down_exps_b == nullptr && post_exp_norm == nullptr && n_expert_used_il > 1 && weights->type == GGML_TYPE_F32;

    ggml_tensor * moe_out = nullptr;
    if (reduce_in_cache) {
        struct build_pair {
            decltype(build_experts) & experts_fn;
            decltype(build_reduce)  & reduce_fn;
        } pair = { build_experts, build_reduce };

        moe_out = moe_cache->build_experts(*this, cache, cur, selected_experts,
                [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    return static_cast<build_pair *>(user_data)->experts_fn(cur, ids, mm_ids, cached);
                }, &pair, overlap, weights,
                [](ggml_tensor * experts_in, ggml_tensor * w_in, void * user_data) {
                    return static_cast<build_pair *>(user_data)->reduce_fn(experts_in, w_in);
                });
    } else {
        ggml_tensor * experts = cache.slots == nullptr ?
            build_experts(cur, selected_experts, nullptr, true) :
            moe_cache->build_experts(*this, cache, cur, selected_experts,
                    [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                        return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                    }, &build_experts, overlap);

        if (down_exps_b) {
            experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
            cb(experts, "ffn_moe_down_biased", il);
        }

        // an expert output can be scaled by a norm weight, then normalized, before the router weights apply
        // ergo: each expert has its own norm weight [n_embd, n_expert], applied after the norm
        if (post_exp_norm) {
            experts = ggml_mul(ctx0, experts, post_exp_norm);
            experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
            cb(experts, "ffn_moe_post_exp_norm", il);
        } else if (post_exp_norm) {
            GGML_ASSERT(post_exp_norm->ne[1] == n_expert);
            ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
            ids = ggml_reshape_1d(ctx0, ids, n_expert_used * n_tokens);
            ggml_tensor * norm_w = ggml_get_rows(ctx0, post_exp_norm, ids); // [n_embd, n_expert_used * n_tokens]
            norm_w = ggml_reshape_3d(ctx0, norm_w, experts->ne[0], n_expert_used, n_tokens);
            experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
            experts = ggml_mul(ctx0, experts, norm_w);
            cb(experts, "ffn_moe_post_exp_norm", il);
        }

        moe_out = build_reduce(experts, weights);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch);

    const int64_t n_tok_rows = has_mixed ? llm_graph_n_tok_rows(ubatch) : 0;

    ggml_backend_t backend_embd = nullptr;
    if (cparams.embeddings_input_dev && model.hparams.n_layer() > 0) {
        const auto dev = model.dev_layer(0);
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            auto * backend = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_get_device(backend) == dev && backend != backend_cpu) {
                backend_embd = backend;
                break;
            }
        }
    }

    // we have 3 standard paths to produce the input embeddings for the first layer:
    // - embd0: extract from the token embeddings weight (`tok_embd`) using the input token ids
    // - embd1: pass raw embeddings, skipping the `tok_embd`
    // - embd2: mixed path of both tokens ids + raw embeddings (if supported)
    ggml_tensor * embd0 = nullptr;
    ggml_tensor * embd1 = nullptr;
    ggml_tensor * embd2 = nullptr;

    // construct the input tensors
    {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);
        if (backend_embd) {
            ggml_backend_sched_set_tensor_backend(sched, inp->embd, backend_embd);
        }

        if (has_mixed) {
            inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
            cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
            ggml_set_input(inp->mixed_tokens);
        }
    }

    // the embeddings placeholders for the 3 paths
    // we use ggml_build_forward_order to make the GET_ROWS ops stick at the beginning of the compute graph
    // this way the embeddings remain in the host buffer, and the GET_ROWS run before any other computations
    {
        embd0 = ggml_get_rows(ctx0, tok_embd, inp->tokens);
        ggml_build_forward_order(gf, embd0);

        embd1 = inp->embd;

        if (has_mixed) {
            embd2 = ggml_get_rows(ctx0, tok_embd, inp->mixed_tokens);
            ggml_build_forward_order(gf, embd2);
        }
    }

    // false if the token path has matmuls, which may run on another backend
    bool tok_no_mm = true;

    // helper for extracting token embeddings with padding
    auto build_tok = [&](ggml_tensor * cur) {
        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: upstream PR #18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(embd0);

    // vector embeddings path
    inps[1] = embd1;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        ggml_tensor * embd_mixed = build_tok(embd2);
        if (backend_embd) {
            inps[2] = ggml_set_rows(ctx0, inp->mixed_embd, embd_mixed, inp->mixed_slots);
        }

        // find the backend that runs the GET_ROWS, same rule as the scheduler
        // note: is_host is not enough, device buffers can be host buffers too
        ggml_backend_t backend_tok = nullptr;
        if (tok_embd->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tok_embd->buffer);
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && !backend_tok; ++i) {
                ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_supports_buft(backend, buft) && ggml_backend_supports_op(backend, embd2)) {
                    backend_tok = backend;
                }
            }
        }

        // for device input, move the text rows to the embeddings
        if (backend_embd && ggml_backend_supports_op(backend_embd, inps[2])) {
            ggml_backend_sched_set_tensor_backend(sched, inp->mixed_embd, backend_embd);
            ggml_backend_sched_set_tensor_backend(sched, inps[2], backend_embd);
        } else {
            ggml_tensor * embd_dup = ggml_dup(ctx0, inp->mixed_embd);
            inps[2] = ggml_set_rows(ctx0, embd_dup, embd_mixed, inp->mixed_slots);
            if (tok_no_mm && backend_cpu && backend_tok == backend_cpu) {
                // keep the same splits as the token path to avoid a graph reallocation
                ggml_backend_sched_set_tensor_backend(sched, embd_dup, backend_cpu);
                ggml_backend_sched_set_tensor_backend(sched, inps[2], backend_cpu);
            }
        }

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    // keep the CPU -> GPU split for token lookup even when the batch only has embeddings
    if (backend_embd && tok_no_mm && tok_embd->buffer && !ggml_backend_supports_buft(backend_embd, ggml_backend_buffer_get_type(tok_embd->buffer))) {
        auto * tok = ggml_dup(ctx0, inps[0]);
        ggml_backend_sched_set_tensor_backend(sched, tok, backend_embd);
        ggml_build_forward_order(gf, tok);
    }

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale && hparams.f_embedding_scale != 1.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: upstream PR #18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: upstream PR #14275
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_moe_ids(int64_t n_used, int64_t n_rows) const {
    auto & ts = res->t_moe_ids;

    if (ts.empty()) {
        auto inp = std::make_unique<llm_graph_input_moe_ids>(hparams.n_expert);

        auto & cur = inp->ids;

        cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, hparams.n_expert_used_max(), n_tokens);
        ggml_set_input(cur);
        cb(cur, "inp_moe_ids", -1);

        ts.push_back(cur);

        res->add_input(std::move(inp));
    }

    // one tensor per shape: each distinct tensor is copied to the device on each ubatch
    for (auto * t : ts) {
        if (t->ne[0] == n_used && t->ne[1] == n_rows) {
            return t;
        }
    }

    ts.push_back(ggml_view_2d(ctx0, ts[0], n_used, n_rows, ts[0]->nb[1], 0));

    return ts.back();
}

// sort top_k cells ascending for deterministic attention summation order
static ggml_tensor * build_rows_in_cell_order(ggml_context * ctx, ggml_tensor * top_k, int64_t n_tokens) {
    const int64_t n_top = top_k->ne[0];

    ggml_tensor * rows  = ggml_reshape_2d(ctx, top_k, n_top, n_tokens);
    ggml_tensor * order = ggml_argsort(ctx, ggml_cast(ctx, rows, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);

    return ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, rows, 1, n_top, n_tokens), order), n_top, n_tokens);
}

// gather listed rows from file-backed K/V on CPU when smaller than the window
void llm_graph_context::build_attn_gather_file_kv(ggml_tensor *& k, ggml_tensor *& v, ggml_tensor *& kv_rows) const {
    if (kv_rows == nullptr || cparams.kv_offload_dir.empty() || ggml_backend_sched_get_n_backends(sched) <= 1 ||
            k->ne[3] != 1 || v->ne[3] != 1) {
        return;
    }

    const ggml_tensor * k_base = k->view_src ? k->view_src : k;
    const ggml_tensor * v_base = v->view_src ? v->view_src : v;
    const bool k_in_host = nano_kv_cache::tensor_in_file(k);
    const bool v_in_k    = v_base == k_base && v->type == k->type && v->nb[2] == k->nb[2] &&
                           v->view_offs >= k->view_offs && (v->view_offs - k->view_offs) < (size_t) k->nb[2];
    const bool v_in_host = v_in_k || nano_kv_cache::tensor_in_file(v);
    const size_t row_k   = ggml_row_size(k->type, k->ne[0]*k->ne[1]);
    const size_t row_v   = ggml_row_size(v->type, v->ne[0]*v->ne[1]);

    const bool rows_ok = row_k % sizeof(float) == 0 && (size_t) k->nb[2] == row_k &&
                         (v_in_k || (row_v % sizeof(float) == 0 && (size_t) v->nb[2] == row_v));
    if (!k_in_host || !v_in_host || !rows_ok || kv_rows->ne[0]*kv_rows->ne[1] >= k->ne[2]) {
        return;
    }

    const int64_t n_sel    = kv_rows->ne[0];
    const int64_t n_slices = kv_rows->ne[1];
    const int64_t n_rows   = n_sel*n_slices;

    // clamp -1 slots to 0 on CPU so store + gather stay in one split
    ggml_tensor * rows_f32 = ggml_cast(ctx0, ggml_reshape_1d(ctx0, kv_rows, n_rows), GGML_TYPE_F32);
    ggml_tensor * rows_clp = ggml_clamp(ctx0, rows_f32, 0.0f, (float) (k->ne[2] - 1));
    ggml_tensor * rows_i32 = ggml_cast(ctx0, rows_clp, GGML_TYPE_I32);
    ggml_backend_sched_set_tensor_backend(sched, rows_f32, backend_cpu);
    ggml_backend_sched_set_tensor_backend(sched, rows_clp, backend_cpu);
    ggml_backend_sched_set_tensor_backend(sched, rows_i32, backend_cpu);

    auto view_as = [&](ggml_tensor * t, ggml_type type, int64_t ne0, int64_t ne1) {
        ggml_tensor * r = ggml_new_tensor_2d(ctx0, type, ne0, ne1);
        GGML_ASSERT(r->nb[1] == t->nb[1]);
        r->view_src  = t->view_src ? t->view_src : t;
        r->view_offs = t->view_src ? t->view_offs : 0;
        r->op        = GGML_OP_VIEW;
        r->src[0]    = t;
        return r;
    };
    auto gather = [&](ggml_tensor * t, size_t row) {
        ggml_tensor * t2d = ggml_view_2d(ctx0, t, t->ne[0]*t->ne[1], t->ne[2], row, 0);
        ggml_tensor * g   = ggml_get_rows(ctx0, view_as(t2d, GGML_TYPE_F32, row/sizeof(float), t->ne[2]), rows_i32);
        ggml_backend_sched_set_tensor_backend(sched, g, backend_cpu);
        g = view_as(g, t->type, t->ne[0]*t->ne[1], n_rows);
        return ggml_reshape_4d(ctx0, g, t->ne[0], t->ne[1], n_sel, n_slices);
    };

    ggml_tensor * kg = gather(k, row_k);
    ggml_tensor * vg = v_in_k
        ? ggml_view_4d(ctx0, kg, v->ne[0], v->ne[1], n_sel, n_slices,
                kg->nb[1], kg->nb[2], kg->nb[3], v->view_offs - k->view_offs)
        : gather(v, row_v);
    k = kg;
    v = vg;
    kv_rows = nullptr;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * bias,
         ggml_tensor * bias_idxs,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor * k_scale,
         ggml_tensor * v_scale) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    const bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);

    if (use_flash_attn && !v_trans) {
        build_attn_gather_file_kv(k, v, kv_rows);
    }

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    if (use_flash_attn) {
        GGML_ASSERT(!bias || bias_idxs);

        if (k_scale) {
            q = ggml_mul(ctx0, q, k_scale);
        }

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        if (kv_rows) {
            cur = ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias,
                                           hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                      hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        }
        res->add_fused_node({kv_rows ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : LLM_FUSED_OP_FLASH_ATTN, cur, il});

        ggml_flash_attn_ext_set_bias(cur, bias, bias_idxs);
        ggml_flash_attn_ext_set_sinks(cur, sinks);
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        ggml_prec_set_acc(cur, GGML_PREC_F32);

        if (v_mla) {
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = build_mm(v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        if (v_scale) {
            cur = ggml_mul(ctx0, cur, v_scale);
        }
    } else {
        // KQ, the softmax and KQV stay F32
        const ggml_type act_type = ggml_get_compute_type(ctx0);
        ggml_set_compute_type(ctx0, GGML_TYPE_F32);

        // add the bias to the mask
        if (bias) {
            ggml_tensor * bias_dense = bias;
            if (bias_idxs) {
                // convert the indexed bias to dense
                ggml_tensor * bias_table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
                bias_dense = ggml_get_rows(ctx0, bias_table, bias_idxs);
                bias_dense = ggml_reshape_4d(ctx0, bias_dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
                bias_dense = ggml_permute(ctx0, bias_dense, 2, 0, 1, 3);
            }
            bias_dense = ggml_cast(ctx0, bias_dense, kq_mask->type);
            cb(bias_dense, "kq_bias", il);
            kq_mask = ggml_add(ctx0, bias_dense, kq_mask);
            cb(kq_mask, "kq_mask_bias", il);
        }
        // A cache without an exported scale uses a unit scale.
        if ((ggml_needs_scale(k->type) && !k_scale) || (ggml_needs_scale(v->type) && !v_scale)) {
            ggml_tensor * unit_scale = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 1.0f);
            if (ggml_needs_scale(k->type) && !k_scale) {
                k_scale = unit_scale;
            }
            if (ggml_needs_scale(v->type) && !v_scale) {
                v_scale = unit_scale;
            }
        }
        ggml_tensor * kq = ggml_mul_mat_ext(ctx0, k, q, k_scale, nullptr);
        cb(kq, "kq", il);

        ggml_prec_set_acc(kq, GGML_PREC_BF16);

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = build_mm(v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }

        ggml_set_compute_type(ctx0, act_type);
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const nano_ubatch & ubatch,
    const nano_hparams & hparams,
    const nano_cparams & cparams,
    const nano_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == NANO_SWA_TYPE_NONE && "Use nano_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->is_v_trans() ? mctx_cur->build_input_v_idxs(ctx0, ubatch) : inp->self_k_idxs;

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_k_rot();
    inp->self_v_rot = mctx_cur->get_v_rot();

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const nano_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

static void build_attn_scale_kv_inputs(
        ggml_context * ctx,
        const nano_kv_cache_context * mctx,
        ggml_tensor * & k,
        ggml_tensor * & v,
        int32_t il) {
    if (k) {
        if (ggml_tensor * scale = mctx->get_k_scale(il)) {
            k = ggml_div(ctx, k, scale);
        }
    }

    if (v) {
        if (ggml_tensor * scale = mctx->get_v_scale(il)) {
            v = ggml_div(ctx, v, scale);
        }
    }
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il,
        ggml_tensor * mask,
        ggml_tensor * top_k) const {
    GGML_ASSERT(v_mla == nullptr);

    if (top_k) {
        mask = mask ? mask : inp->self_attn_mask.raw;
    }

    if (inp->self_k_rot[il]) {
        q_cur = nano_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = nano_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = nano_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // the attention reads Q as F32: cast it right after the rope, so that the backend can fuse the two
    // the other build_attn overloads do not cast Q, an arch that uses them needs the same cast before it can use BF16
    if (q_cur->type == GGML_TYPE_BF16) {
        q_cur = ggml_cast(ctx0, q_cur, GGML_TYPE_F32);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_tensor * q = q_cur;
    ggml_tensor * k;
    ggml_tensor * v;

    ggml_tensor * kv_rows = inp->self_attn_mask.rows;

    {
        k = mctx_cur->get_k(ctx0, il);
        v = mctx_cur->get_v(ctx0, il);

        if (top_k) {
            const int64_t n_top = top_k->ne[0];
            const bool gather_host_kv =
                cparams.flash_attn && !cparams.kv_offload_dir.empty() &&
                ggml_backend_sched_get_n_backends(sched) > 1 &&
                k->ne[3] == 1 && nano_kv_cache::tensor_in_file(k) && nano_kv_cache::tensor_in_file(v) &&
                mask->ne[0] == k->ne[2] && mask->ne[1] == n_tokens && n_top*n_tokens < k->ne[2];

            if (gather_host_kv) {
                kv_rows = build_rows_in_cell_order(ctx0, top_k, n_tokens);
                ggml_tensor * sel_mask = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, mask, 1, mask->ne[0], n_tokens), kv_rows);
                mask = ggml_cast(ctx0, ggml_reshape_4d(ctx0, sel_mask, n_top, 1, 1, n_tokens), GGML_TYPE_F16);

                // finish selection before cpy_k so store + gather stay in one CPU split
                ggml_build_forward_expand(gf, kv_rows);
                ggml_build_forward_expand(gf, mask);
            } else {
                mask = build_top_k_mask(mask, top_k, il);
            }
        }

        {
            const auto & k_idxs = inp->get_k_idxs();
            const auto & v_idxs = inp->get_v_idxs();

            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
        }
    }

    auto * kq_mask = mask ? mask : inp->self_attn_mask.raw;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot[il]) {
        cur = nano_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    if (wo) {
        cur = build_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

// the iswa build_attn with the KQ mask and kv_rows given by the caller, which has to keep them in sync
static ggml_tensor * build_attn_iswa_impl(
        const llm_graph_context & gctx,
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * bias = nullptr,
        ggml_tensor * bias_idxs = nullptr) {
    ggml_context * ctx0 = gctx.ctx0;
    ggml_cgraph  * gf   = gctx.gf;

    const auto & hparams = gctx.hparams;

    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];
    auto * v_rot = is_swa ? inp->self_v_rot_swa[il] : inp->self_v_rot[il];

    if (k_rot) {
        q_cur = nano_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = nano_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = nano_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    // store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = gctx.build_attn_mha(q, k, v, kq_mask, kv_rows, bias, bias_idxs, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    gctx.cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = nano_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = gctx.build_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw  : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    return build_attn_iswa_impl(*this, inp, wo, wo_b, q_cur, k_cur, v_cur, kq_mask, kv_rows, sinks, v_mla, kq_scale, il, kq_b, nullptr);
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const nano_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->is_v_trans() ? mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch) : inp->self_k_idxs;

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != NANO_SWA_TYPE_NONE && "Use nano_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->is_v_trans() ? mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch) : inp->self_k_idxs_swa;

        inp->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();
    inp->self_v_rot = mctx_cur->get_base()->get_v_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();
    inp->self_v_rot_swa = mctx_cur->get_swa()->get_v_rot();

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   in_place,
               bool   from_cache) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states;
    if (get_state_rows) {
        output_states = get_state_rows(ctx0, states, state_copy_main);
    } else if (!from_cache) {
        // rollback snapshots: the states are never in place, so the readers read the gathered states directly
        output_states = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    } else {
        // move the gathered states into their cells, the readers then read them from the cache
        // when the states are already in place the gather and the move have no rows, so the graph only changes in size
        const int64_t n_move = in_place ? 0 : n_seqs;
        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_2d(ctx0, states_all, state_size, n_move, states_all->nb[1], 0),
                ggml_view_2d(ctx0, states,     state_size, n_move, states->nb[1],     rs_head*states->nb[1])));
        // view of the cache: all readers must run after the move and before the new states are stored over it
        output_states = ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_head*states->nb[1]);
    }
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const nano_ubatch & ubatch,
    const nano_hparams & hparams,
    const nano_cparams & cparams,
    const nano_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();

    inp->rs_in_place = mctx_cur->get_rs_in_place();
    inp->s_copy_rows = ggml_view_1d(ctx0, inp->s_copy, inp->rs_in_place ? 0 : n_rs, 0);

    inp->has_rep = mctx_cur->get_rs_replay();
    if (inp->has_rep) {
        // the widest conv window of the model: the delta-net conv, or the PLE n-gram conv (qwen4exp)
        const int64_t n_conv_r = hparams.ssm_d_conv - 1;
        const int64_t n_conv_p = hparams.ple_conv_state() > 0 ? (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size : 0;

        inp->n_conv = std::max(n_conv_r, n_conv_p);
        inp->n_pend = cparams.n_rs_seq + 1;
        inp->n_rep_stride = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;

        inp->rep_cols = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->n_conv, n_seqs);
        ggml_set_input(inp->rep_cols);
        ggml_set_name(inp->rep_cols, "rs_rep_cols");

        const auto win = [&](int64_t n) {
            return n == inp->n_conv ? inp->rep_cols : ggml_view_2d(ctx0, inp->rep_cols, n, n_seqs, inp->rep_cols->nb[1], 0);
        };

        inp->rep_cols_r = win(n_conv_r);
        inp->rep_cols_p = n_conv_p > 0 ? win(n_conv_p) : nullptr;

        inp->rep_n = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
        ggml_set_input(inp->rep_n);
        ggml_set_name(inp->rep_n, "rs_rep_n");
    }

    return inp;
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   gathered) const {
    const auto * kv_state = inp->mctx;

    const bool in_place = inp->rs_in_place && !get_state_rows && !gathered;

    // the snapshot mode is fixed per context, so the graph shape is stable
    const bool from_cache = !gathered && !kv_state->get_rs_snapshots();
    GGML_ASSERT(get_state_rows || !from_cache || s->type == GGML_TYPE_F32 || s->type == GGML_TYPE_F16 || s->type == GGML_TYPE_BF16); // the states are read from the cache

    // a custom getter reads the states of the ubatch straight from the cache, so the gather skips the first
    // state: it still holds the n_rs - n_seqs extra states and copies no state of a single sequence ubatch
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : from_cache ? inp->s_copy_rows : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows, in_place, from_cache);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const nano_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

void llm_graph_context::build_out_f32() const {
    if (cparams.act_type == GGML_TYPE_F32) {
        return;
    }

    ggml_set_compute_type(ctx0, GGML_TYPE_F32);

    // the models create the LM head last, so its result has no users yet and can change its type
    if (res->t_logits != nullptr && res->t_logits->type != GGML_TYPE_F32) {
        if (res->t_logits->op == GGML_OP_MUL_MAT) {
            ggml_set_type(res->t_logits, GGML_TYPE_F32);
        } else {
            res->t_logits = ggml_cast(ctx0, res->t_logits, GGML_TYPE_F32);
        }
    }

    auto to_f32 = [&](ggml_tensor * t) {
        return t != nullptr && t->type != GGML_TYPE_F32 ? ggml_cast(ctx0, t, GGML_TYPE_F32) : t;
    };

    ggml_tensor * t_embd = res->t_embd;
    res->t_embd = to_f32(res->t_embd);

    if (cparams.embeddings_nextn || h_nextn_dev != nullptr) {
        // the models can use one tensor for both
        res->t_h_nextn = res->t_h_nextn == t_embd ? res->t_embd : to_f32(res->t_h_nextn);
        if (res->t_h_nextn != nullptr) {
            ggml_build_forward_expand(gf, res->t_h_nextn);
        }
    }

    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (il < layer_inp_dev_written.size() && layer_inp_dev_written[il]) {
            continue;
        }
        if (cparams.embeddings_layer_inp[il] && res->t_layer_inp[il] != nullptr) {
            res->t_layer_inp[il] = to_f32(res->t_layer_inp[il]);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }
    }
}

void llm_graph_context::build_logits() const {
    if (cparams.embeddings) {
        GGML_ASSERT(res->t_embd != nullptr && "missing result_norm/result_embd tensor");
        ggml_build_forward_expand(gf, res->t_embd);
    } else if (res->t_logits == nullptr && res->t_embd != nullptr) {
        ggml_build_forward_expand(gf, res->t_embd);
    }

    // the models declare t_logits without expanding it, so the LM head is computed only when it is expanded here
    if (res->t_logits != nullptr) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

void llm_graph_context::build_layer_inp_dev_layer(int il) const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }
    if (il < 0 || (size_t) il >= cparams.embeddings_layer_inp.size() || !cparams.embeddings_layer_inp[il]) {
        return;
    }
    if (layer_inp_dev_written.empty()) {
        layer_inp_dev_written.assign(cparams.embeddings_layer_inp.size(), 0);
    }
    if (layer_inp_dev_written[il]) {
        return;
    }

    int64_t col = 0;
    for (int i = 0; i < il; ++i) {
        if (cparams.embeddings_layer_inp[i]) {
            col++;
        }
    }

    if (layer_inp_dev_idxs == nullptr) {
        auto inp = std::make_unique<llm_graph_input_batch_idxs>();
        inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
        ggml_set_input(inp->idxs);
        layer_inp_dev_idxs = inp->idxs;
        res->add_input(std::move(inp));
    }

    ggml_tensor * src = res->t_layer_inp[il];
    GGML_ASSERT(src != nullptr && "layer input tensor is null");
    GGML_ASSERT(src->ne[0] == n_embd);

    if (src->type != GGML_TYPE_F32) {
        src = ggml_cast(ctx0, src, GGML_TYPE_F32);
    }

    ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), layer_inp_dev_idxs));
    layer_inp_dev_written[il] = 1;
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }

    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (il < layer_inp_dev_written.size() && layer_inp_dev_written[il]) {
            col++;
            continue;
        }

        if (layer_inp_dev_idxs == nullptr) {
            auto inp = std::make_unique<llm_graph_input_batch_idxs>();
            inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
            ggml_set_input(inp->idxs);
            layer_inp_dev_idxs = inp->idxs;
            res->add_input(std::move(inp));
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_embd);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), layer_inp_dev_idxs));
        col++;
    }
    GGML_ASSERT(col*n_embd == layer_inp_dev->ne[0]);
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only enabled for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

// The k when the sequences of all rows use the same single sampler: 0 for greedy, k for top-k.
// Returns -1 when the rows need a node each.
static int32_t shared_top_k(
        const std::map<nano_seq_id, nano_sampler *> & samplers,
        const std::map<nano_seq_id, std::vector<uint32_t>> & sampling_rows) {
    int32_t res = -1;

    for (const auto & [seq_id, rows] : sampling_rows) {
        const auto it = samplers.find(seq_id);
        if (it == samplers.end() || nano_sampler_chain_n(it->second) != 1) {
            return -1;
        }
        const nano_sampler * sampler = nano_sampler_chain_get(it->second, 0);

        const int32_t k = nano_sampler_is_greedy(sampler) ? 0 : nano_sampler_get_top_k(sampler);
        if (k < 0 || (res >= 0 && k != res)) {
            return -1;
        }
        res = k;
    }

    return res;
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    auto * inp_sampling_ptr = inp_sampling.get();
    res->add_input(std::move(inp_sampling));

    std::map<nano_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // one node for all rows when every row uses the same argmax or top-k
    // the reserve marks fewer outputs than the logits have rows, so take the rows from the tensor
    const int64_t n_logits = res->t_logits->ne[1];
    const int32_t top_k    = shared_top_k(samplers, sampling_rows);
    if (top_k == 0) {
        res->t_sampled_2d = ggml_argmax(ctx0, res->t_logits);
        ggml_set_name(res->t_sampled_2d, "greedy_argmax_2d");
        ggml_build_forward_expand(gf, res->t_sampled_2d);
        res->t_sampling_all.push_back(res->t_sampled_2d);
        return;
    }
    if (top_k > 0 && top_k < res->t_logits->ne[0]) {
        res->t_top_k_ids = ggml_top_k(ctx0, res->t_logits, top_k);
        ggml_set_name(res->t_top_k_ids, "top_k_2d");
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_logits);
        res->t_top_k_logits = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, res->t_top_k_ids), top_k, n_logits);
        ggml_set_name(res->t_top_k_logits, "top_k_rows_2d");
        ggml_build_forward_expand(gf, res->t_top_k_ids);
        ggml_build_forward_expand(gf, res->t_top_k_logits);
        res->t_sampling_all.push_back(res->t_top_k_ids);
        res->t_sampling_all.push_back(res->t_top_k_logits);
        return;
    }

    // the padding row gives the chains without a row of the ubatch a valid input, even with no output at all
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> no_rows;

    // every sampler builds n_outputs_max_per_seq chains, like the reserve, so the graph keeps its topology
    // whatever rows the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const auto & rows = it != sampling_rows.end() ? it->second : no_rows;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < rows.size();
            const uint32_t row    = active ? rows[i] : 0;
            const int      i_out  = active ? 1       : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct nano_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled     != nullptr) { res->t_sampling_all.push_back(data.sampled);     }
            if (data.probs       != nullptr) { res->t_sampling_all.push_back(data.probs);       }
            if (data.logits      != nullptr) { res->t_sampling_all.push_back(data.logits);      }
            if (data.candidates  != nullptr) { res->t_sampling_all.push_back(data.candidates);  }

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[row] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[row] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[row] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[row] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    for (const auto & [seq_id, sampler] : samplers) {
        nano_sampler_backend_save_inputs(sampler, inp_sampling_ptr->saved_inputs[seq_id]);
    }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

