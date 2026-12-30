#pragma once

#include "models.h"
#include "nano-impl.h"
#include "nano-memory-hybrid.h"
#include "nano-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <numeric>

// BF16 activations: the hc residual, the hc mixers and the blocks run in the activation type
// the gates and the state of the gated delta net, the QSA selection and PLE run in F32
// sets the type of the matmul results for a part of the graph
struct qwen4exp_compute_type {
    ggml_context * ctx;
    ggml_type      prev;

    qwen4exp_compute_type(ggml_context * ctx, ggml_type type) : ctx(ctx), prev(ggml_get_compute_type(ctx)) {
        ggml_set_compute_type(ctx, type);
    }
    ~qwen4exp_compute_type() {
        ggml_set_compute_type(ctx, prev);
    }
};

// the hc ops take one type for all their activation inputs
static inline ggml_tensor * qwen4exp_to_type(ggml_context * ctx, ggml_tensor * x, ggml_type type) {
    return x->type == type ? x : ggml_cast(ctx, x, type);
}
