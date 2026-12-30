#include "common.h"

#include <algorithm>
#include <cstring>
#include <random>



// GGML_OP_SSM_CONV
struct test_ssm_conv : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool non_cont;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, non_cont);
    }

    test_ssm_conv(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_b = {3, 3, 1, 1},
            bool non_cont = false)
        : type(type), ne_a(ne_a), ne_b(ne_b), non_cont(non_cont) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (non_cont) {
            ggml_tensor * a_full = ggml_new_tensor_4d(ctx, type, ne_a[0], ne_a[1], 2 * ne_a[2], ne_a[3]);
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a_full->nb[1], 2 * a_full->nb[2], a_full->nb[2]);
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_tensor * b   = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_b.data());
        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);
        return out;
    }
};

// GGML_OP_SSM_SCAN
// xbc_graph: x, B and C are views of one tensor with rows [xbc_off | x | B | C | pad], as in the Mamba-2 graph.
// off: s, dt, A and ids start off elements into their tensors.

// GGML_OP_RWKV_WKV6

// GGML_OP_GATED_DELTA_NET
struct test_gated_delta_net : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    permuted;
    const bool    kda;
    const bool    correlated;
    const bool    padded_v;
    const bool    padded_q;
    const bool    permuted_k;
    // lower bound of the log-gate; a mild gate keeps the state alive over the whole sequence
    const float   g_min;

    const ggml_type type_qkv; // type of q, k and v

    std::string vars() override {
        std::string s = VARS_TO_STR12(type, head_count, head_size, n_seq_tokens, n_seqs, v_repeat, permuted, kda, correlated, padded_v, padded_q, permuted_k);
        if (g_min != -20.0f) {
            s += "," + VAR_TO_STR(g_min);
        }
        if (type_qkv != type) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 16, int64_t n_seq_tokens = 1, int64_t n_seqs = 1,
            int v_repeat = 1, bool permuted = false, bool kda = false, bool correlated = false, bool padded_v = false, bool padded_q = false, bool permuted_k = false, float g_min = -20.0f,
            ggml_type type_qkv = GGML_TYPE_F32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), permuted(permuted), kda(kda), correlated(correlated), padded_v(padded_v), padded_q(padded_q), permuted_k(permuted_k), g_min(g_min),
          type_qkv(type_qkv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (permuted) {
            // create with dims 1 and 2 swapped, then permute back to get non-contiguous layout
            // l2_norm below makes q and k contiguous again, so only v keeps this layout
            q = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, n_seq_tokens, head_count * v_repeat, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_permute(ctx, k, 0, 2, 1, 3);
            v = ggml_permute(ctx, v, 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, head_count * v_repeat, n_seq_tokens, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
        }
        if (padded_v) {
            v = ggml_view_4d(ctx, v, head_size, head_count * v_repeat, n_seq_tokens, n_seqs, v->nb[1], v->nb[2], v->nb[3], 0);
        }

        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, type, head_size, head_size, head_count * v_repeat, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(state, "state");
        // q/k are L2-normalised in qwen35/kimi-linear before delta_net
        q = ggml_scale(ctx, ggml_rms_norm(ctx, q, 1e-6f / (float) q->ne[0]), 1.0f / sqrtf((float) q->ne[0]));
        k = ggml_scale(ctx, ggml_rms_norm(ctx, k, 1e-6f / (float) k->ne[0]), 1.0f / sqrtf((float) k->ne[0]));
        if (type_qkv != type) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }
        // Set layouts after normalization, which produces contiguous tensors.
        if (padded_q) {
            ggml_tensor * q_padded = ggml_new_tensor_4d(ctx, type_qkv, head_size + 1, head_count, n_seq_tokens, n_seqs);
            q_padded = ggml_view_4d(ctx, q_padded, head_size, head_count, n_seq_tokens, n_seqs, q_padded->nb[1], q_padded->nb[2], q_padded->nb[3], 0);
            q = ggml_cpy(ctx, q, q_padded);
        }
        if (permuted_k) {
            ggml_tensor * k_permuted = ggml_new_tensor_4d(ctx, type_qkv, head_size, n_seq_tokens, head_count, n_seqs);
            k_permuted = ggml_permute(ctx, k_permuted, 0, 2, 1, 3);
            k = ggml_cpy(ctx, k, k_permuted);
        }
        ggml_tensor * out   = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, correlated ? -1e-4f : g_min, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, correlated ? 0.9f : 0.0f, correlated ? 0.9f : 1.0f);
            } else if (correlated && strcmp(t->name, "k") == 0) {
                // Identical unit keys and weak decay stress cancellation in the triangular solve.
                GGML_ASSERT(t->type == GGML_TYPE_F32);
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (size_t i = 0; i < data.size(); i += size_t(t->ne[0])) {
                    data[i] = 1.0f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET with a replay of pending tokens (ggml_gated_delta_net_replay)
struct test_gated_delta_net_replay : public test_case {
    const int64_t head_count; // k heads
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    kda;
    const int64_t n_pend;
    const bool    keep;

    const ggml_type type_qkv; // type of q, k and v, the other inputs are F32

    std::string vars() override {
        std::string s = VARS_TO_STR8(head_count, head_size, n_seq_tokens, n_seqs, v_repeat, kda, n_pend, keep);
        if (type_qkv != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net_replay(int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 4, int64_t n_seqs = 1,
            int v_repeat = 1, bool kda = false, int64_t n_pend = 4, bool keep = true, ggml_type type_qkv = GGML_TYPE_F32)
        : head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), kda(kda), n_pend(n_pend), keep(keep), type_qkv(type_qkv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S   = head_size;
        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t g0  = kda ? S : 1;

        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, type_qkv, S, H,   n_seq_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,  n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);
        // one spare token per seq in pend_k, so that its seq stride is not the dense one
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H_k, n_pend + 1, n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H,   n_pend,     n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,   2*n_pend,   n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(v,     "v");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");

        q = ggml_scale(ctx, ggml_rms_norm(ctx, q, 1e-6f / (float) q->ne[0]), 1.0f / sqrtf((float) q->ne[0]));
        k = ggml_scale(ctx, ggml_rms_norm(ctx, k, 1e-6f / (float) k->ne[0]), 1.0f / sqrtf((float) k->ne[0]));
        if (type_qkv != GGML_TYPE_F32) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }

        ggml_tensor * pk_tok = ggml_view_4d(ctx, pk, S, H_k, n_pend, n_seqs, pk->nb[1], pk->nb[2], pk->nb[3], 0);

        return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pk_tok, pv, pgb, n_rep, keep);
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t S  = head_size;
        const int64_t H  = head_count * v_repeat;
        const int64_t g0 = kda ? S : 1;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                // Keep the effect of replay visible in the first chunk.
                init_tensor_uniform(t, n_seq_tokens >= 64 ? -0.125f : -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = n_seq_tokens >= 64
                        ? (i % 2 == 0 ? n_pend : 0)
                        : std::uniform_int_distribution<int32_t>(0, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_v") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1] (element 0 of each gate group)
                // Gates down to -20 leave almost nothing of the state for the replayed
                // updates to depend on. Keep them mild with prefill sizes, like g.
                const float g_min = n_seq_tokens >= 64 ? -0.125f : -20.0f;
                std::vector<float> data(ggml_nelements(t), 0.0f);
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t s = 0; s < n_seqs; ++s) {
                    for (int64_t r = 0; r < 2*n_pend; ++r) {
                        float * row = data.data() + (s*2*n_pend + r)*g0*H;
                        for (int64_t h = 0; h < H; ++h) {
                            if (r < n_pend) {
                                for (int64_t j = 0; j < g0; ++j) { row[h*g0 + j] = g_min*u(rng) - 1e-4f; }
                            } else {
                                row[h*g0] = u(rng);
                            }
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET with an F32 or F16 state. store: + the CPY of the new state into the cache, as the models build it
struct test_gated_delta_net_state : public test_gated_delta_net_replay {
    // lives in recurrent.cpp, its fused cases too
    test_group group(ggml_tensor *) override { return TEST_GROUP_RECURRENT; }

    const ggml_type type_state;
    const bool      replay;
    const bool      store;

    ggml_tensor * out_node   = nullptr;
    ggml_tensor * state_node = nullptr;
    ggml_tensor * cache_node = nullptr; // store: the whole cache, to find writes outside the stored rows

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GATED_DELTA_NET_STATE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return test_gated_delta_net_replay::vars() + "," + VARS_TO_STR3(type_state, replay, store);
    }

    test_gated_delta_net_state(ggml_type type_state, int64_t head_count, int64_t head_size, int64_t n_seq_tokens, int64_t n_seqs,
            bool kda, bool replay, bool keep, bool store)
        : test_gated_delta_net_replay(head_count, head_size, n_seq_tokens, n_seqs, 1, kda, 4, keep),
          type_state(type_state), replay(replay), store(store) {}

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (store) {
            return { out_node, state_node, cache_node };
        }
        return { out_node, state_node };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S  = head_size;
        const int64_t H  = head_count;
        const int64_t D  = S*S*H;
        const int64_t g0 = kda ? S : 1;

        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_seq_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_seq_tokens, n_seqs);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_seq_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, type_state, S, S, H, n_seqs);
        ggml_set_name(v,    "v");
        ggml_set_name(g,    "g");
        ggml_set_name(beta, "beta");

        q = ggml_scale(ctx, ggml_rms_norm(ctx, q, 1e-6f / (float) q->ne[0]), 1.0f / sqrtf((float) q->ne[0]));
        k = ggml_scale(ctx, ggml_rms_norm(ctx, k, 1e-6f / (float) k->ne[0]), 1.0f / sqrtf((float) k->ne[0]));

        ggml_tensor * pk    = nullptr;
        ggml_tensor * pv    = nullptr;
        ggml_tensor * pgb   = nullptr;
        ggml_tensor * n_rep = nullptr;
        if (replay) {
            pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H, n_pend,   n_seqs);
            pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H, n_pend,   n_seqs);
            pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H, 2*n_pend, n_seqs);
            n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(pk,    "pend_k");
            ggml_set_name(pv,    "pend_v");
            ggml_set_name(pgb,   "pend_gb");
            ggml_set_name(n_rep, "n_rep");
        }

        ggml_tensor * gdn = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pk, pv, pgb, n_rep, keep);

        const int64_t n_attn = S*H*n_seq_tokens*n_seqs;
        state_node = ggml_view_2d(ctx, gdn, D, n_seqs, D*sizeof(float), n_attn*sizeof(float));
        if (store) {
            ggml_tensor * cache = ggml_new_tensor_2d(ctx, type_state, D, n_seqs + 2); // one row before and one after the stored rows
            state_node = ggml_cpy(ctx, state_node, ggml_view_2d(ctx, cache, D, n_seqs, cache->nb[1], cache->nb[1]));
            cache_node = ggml_view_2d(ctx, cache, D, n_seqs + 2, cache->nb[1], 0);
        } else {
            state_node = ggml_scale(ctx, state_node, 2.0f);
        }
        ggml_build_forward_expand(gf, state_node);
        if (store) {
            ggml_build_forward_expand(gf, cache_node);
        }

        out_node = ggml_scale(ctx, ggml_view_1d(ctx, gdn, n_attn, 0), 2.0f);
        return out_node;
    }
};

// GGML_OP_GATED_LINEAR_ATTN

// GGML_OP_RWKV_WKV7

void add_eval_cases_recurrent(std::vector<std::unique_ptr<test_case>> & test_cases) {

    for (int64_t d_conv : {2, 3, 4, 7, 9}) {
        for (int64_t d_inner: {1024, 1536, 2048}) {
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
            // long token (n_t > 32, exercises the long_token kernel path)
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
        }
    }

    // BF16 input and result: short and long token kernels
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}));
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {4 - 1 + 64, 1024, 2, 1}, {4, 1024, 1, 1}));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));
    // BF16 q, k, v: one token at a time and the chunked kernel (both with a strided v), KDA, replay (KDA too) with both
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 65, 1, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, false, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, true, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 65, 1, 2, false, 4, false, GGML_TYPE_BF16));
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  4, 1, 1, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  2, 3, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 4, 1, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 8, 2, 3, false, 8, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  1, 2, 2, false, 3, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  3, 2, 1, true,  4, keep));
    }
    for (ggml_type type_state : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (bool store : { false, true }) {
            // few and many heads, one token, the chunked kernels, KDA, replay
            test_cases.emplace_back(new test_gated_delta_net_state(type_state,  4,  64,  4, 2, false, false, false, store));
            test_cases.emplace_back(new test_gated_delta_net_state(type_state, 32, 128,  1, 1, false, false, false, store));
            test_cases.emplace_back(new test_gated_delta_net_state(type_state, 16, 128, 65, 2, false, false, false, store));
            test_cases.emplace_back(new test_gated_delta_net_state(type_state, 32, 128,  4, 1, true,  false, false, store));
            for (bool keep : { true, false }) {
                test_cases.emplace_back(new test_gated_delta_net_state(type_state,  4,  64, 3, 2, true,  true, keep, store));
                test_cases.emplace_back(new test_gated_delta_net_state(type_state, 32, 128, 1, 1, false, true, keep, store));
            }
        }
    }
    // Prefill sized to exercise chunked kernels that support replay.
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   65, 1, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  257, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  513, 2, 2, false, 8, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 2048, 1, 3, false, 4, false));
    // Also exercise >= 4096 tokens for the chunked kernel.
    test_cases.emplace_back(new test_gated_delta_net_replay( 4, 128, 4097, 2, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1, 1, true));
    // KDA (vector gate)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32, 4, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 4, 2, 1, true,  true));
    // chunked path: multi-chunk and non-multiple-of-chunk-size (chunk_size=64 GDN, 16 KDA)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  65, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 200, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  33, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1, 1, false, true));

    // KDA at D=128: decode, prefill, tails, strides, and snapshots.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128,   1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 2, 2, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 1, 1, false, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, true,  true, true, true));

    // MMA-eligible GDN shapes: whole heads, value slices, tails, and prefill threshold.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 3, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   64, 1, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  257, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2047, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4097, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 2, 2));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 257, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 129, 1, 1, false, false, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4095, 1, 2));

    // Correlated keys, high beta, and weak decay stress the chunked triangular solve.
    for (int64_t n_tokens : {64, 65, 257}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1, 1, false, false, true));
    }

    // Odd V strides require element loads instead of aligned matrix loads.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 65, 1, 1, false, false, false, true));

    // Q and K can have different strides in both scalar and chunked paths.
    for (int64_t n_tokens : {4, 65}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, false, true));
    }
    // mild decay keeps the state alive across the sequence; qwen35 prefill layout
    for (int64_t n : { 5, 300, 2048 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3, false, false, false, false, false, false, /*g_min=*/-0.05f));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 300, 2, 2, true,  false, false, false, false, false, /*g_min=*/-0.05f));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4,  64, 200, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
    // a backend may pick its kernel by head count: few and many heads, per head size, plain and KDA
    for (int64_t s : { 16, 32, 64, 128 }) {
        for (int64_t h : { 4 * 128 / s, 64 * 128 / s }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, true,  false, false, false, false, /*g_min=*/-0.05f));
        }
    }
}

void add_perf_cases_recurrent(std::vector<std::unique_ptr<test_case>> & test_cases) {

    // Examples from granite-4.0-h-1b/ggml-model-Q8_0.gguf
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {937, 8192, 1, 1}, {4, 8192, 1, 1})); // prefill



    // GATED_DELTA_NET: realistic model configurations
    // TG: n_seq_tokens=1 (autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));   // Qwen3.5-like: 32 heads, d=128
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64,  1, 1));   // smaller model
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1, 1, false, true)); // KDA
    // Qwen3.8 27B decode and MTP verify: 16 q/k heads, 48 v heads, d=128
    for (int n : { 1, 2, 4 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3));
    }
    // PP: n_seq_tokens=64,256 (prompt processing)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1));  // PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 256, 1)); // PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 512, 1)); // PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1024, 1)); // PP-1024
    // MMA-eligible prefill sweep (16 heads, d=128, K=1)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 128, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 512, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 1024, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 4096, 1));
    // Small model configs (fewer heads = less GPU occupancy for autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1));   // 4h PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 1));  // 4h PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 512, 1));  // 4h PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1)); // 4h PP-1024
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1, 1, false, true)); // KDA PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1, 1, false, true));
    // GDN model shapes: 35B (v_repeat=2), 27B (v_repeat=3), batch sweep
    for (int T : { 2048, 4096, 8192, 16384, 32768 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 2));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 3));
    }

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4096, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 8192, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 1536, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 2048, 1));
    // GDN replay of pending tokens (27B shape): decode, MTP verify (keep), prefill
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   1, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   4, 1, 3, false, 4, true));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 512, 1, 3, false, 4, false));
}
