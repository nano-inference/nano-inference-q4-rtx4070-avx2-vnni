#pragma once

#ifndef __cplusplus
#error "This header is for C++ only"
#endif

// staging public API for Nano Inference extensions (C++ linkage)

#include "nano.h"

#include <cstddef>
#include <cstdint>

// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a nano_batch_ext_add() error code or -4 (allocation failed)
NANO_API int32_t nano_batch_ext_add_embd_tensor(
        nano_batch_ext * batch,
        nano_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
NANO_API bool nano_uses_kv_rows(const struct nano_context * ctx);

// Make the layer inputs enabled with nano_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
NANO_API bool nano_set_embeddings_layer_inp_attn(struct nano_context * ctx, bool value);

// Keep the input of the output layer, so that nano_get_all_logits_ith() also works for the outputs of a backend sampler.
// Returns false if the output layer of the model is more than one matrix product.
NANO_API bool nano_set_logits_on_demand(struct nano_context * ctx, bool value);

// The logits of all tokens for the ith output. A backend sampler leaves most of them on the device, then they are computed again, which costs about as much as the output layer. Returns NULL if they are not available.
NANO_API const float * nano_get_all_logits_ith(struct nano_context * ctx, int32_t i);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
NANO_API size_t nano_get_memory_available();

// Useful for testing purposes.
struct nano_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

NANO_API nano_test_moe_cache_borrow_info nano_test_get_moe_cache_borrow_info(const struct nano_context * ctx, ggml_backend_dev_t dev);
