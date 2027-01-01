#pragma once

// CUDA graph capture and concurrent stream state, only needed by ggml-cuda.cu and fusion.cu

#include "common-context.cuh"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

struct ggml_cuda_graph_instance {
    cudaGraphExec_t handle = nullptr;

    operator cudaGraphExec_t() const { return handle; }
};

struct ggml_cuda_graph {
    ~ggml_cuda_graph() {
        for (cudaGraphExec_t instance : instances) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
    }
    // the ggml graph is captured as a series of CUDA graphs, so the GPU can run one chunk while the next is enqueued
    std::vector<ggml_cuda_graph_instance> instances;
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    bool has_compute_done_event = false;
    uint64_t uid = 0;
    int64_t last_used_time = 0;
    std::vector<std::pair<uintptr_t, uintptr_t>> deferred_ranges; // [lo, hi) of fill/book targets open at graph end
    struct node_properties {
        ggml_tensor node;
        void *   node_src_data_ptrs[GGML_MAX_SRC];
        int64_t  node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
        size_t   node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
        void *   extra_data;
    };
    std::vector<node_properties> node_props;

    bool is_enabled() const {
        return !(disable_due_to_gpu_arch || ggml_cuda_pool_debug_enabled());
    }
};
