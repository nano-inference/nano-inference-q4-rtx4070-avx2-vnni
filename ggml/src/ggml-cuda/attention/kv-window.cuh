#pragma once

#include "common-context.cuh"

// K and V of the sparse attention are in pinned host memory, and the VRAM holds only the cells that were read last.
// Blocks of KV_WINDOW_CELLS cells, set-associative, the block of a set that was not read for the longest time is replaced.
// All the steps run on the device, so that CUDA graphs can capture them.
#define KV_WINDOW_CELLS    4
#define KV_WINDOW_SETS     512
#define KV_WINDOW_WAYS     16
#define KV_WINDOW_OVERFLOW 5120 // blocks of one attention that find no place in their set

// the window of one K/V buffer
struct ggml_cuda_kv_window;

ggml_cuda_kv_window * ggml_cuda_kv_window_new(int device);
void ggml_cuda_kv_window_free(ggml_cuda_kv_window * win);

// a new tensor of the buffer, K and V of a layer one after the other
void ggml_cuda_kv_window_add(ggml_cuda_kv_window * win, const ggml_tensor * t);

// the content of the buffer changed
void ggml_cuda_kv_window_clear(ggml_cuda_kv_window * win, cudaStream_t stream);

// a node wrote to the buffer
void ggml_cuda_kv_window_written(ggml_cuda_kv_window * win, ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// the window of the buffer that holds t, nullptr if t is in the VRAM
ggml_cuda_kv_window * ggml_cuda_kv_window_of(const ggml_tensor * t);

// true if the overflow slots have room for all the cells that dst (FLASH_ATTN_EXT) can list
bool ggml_cuda_kv_window_supports(const ggml_tensor * dst);

// load the listed cells: K, V and rows get the data of the window, rows->data has room for all the entries of dst->src[5]
void ggml_cuda_kv_window_load(ggml_cuda_kv_window * win, ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        ggml_tensor * K, ggml_tensor * V, ggml_tensor * rows);
