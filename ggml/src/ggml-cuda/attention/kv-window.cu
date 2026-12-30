#include "kv-window.cuh"
#include "common-launch.cuh"

#include <vector>

struct kv_window_layer {
    const char * K;
    const char * V;
    int64_t row_K;
    int64_t row_V;

    int32_t n_per_set; // blocks of the cache that share a set
    int32_t n_words;   // words of the bit set of a set
    int32_t base;      // first slot of this layer
    int32_t ovf;       // first overflow slot, the layers share them

    int32_t  * map;    // [sets][n_per_set] block -> slot, -1 if not loaded
    int32_t  * tag;    // [sets][ways] slot -> block of the set, -1 if empty
    int32_t  * stamp;  // [sets][ways] last call that used the slot
    uint32_t * bits;   // [sets][n_words] blocks that this call needs
    int32_t  * miss;   // [KV_WINDOW_OVERFLOW][2] block, slot
    int32_t  * count;  // misses of this call, overflow blocks of this call, calls
};

struct ggml_cuda_kv_window {
    int device;
    std::vector<const ggml_tensor *> tensors;
    std::vector<kv_window_layer> layers; // made by the first attention
    std::vector<void *> allocs;
    char * K = nullptr;
    char * V = nullptr;

    template <typename T> T * alloc(size_t n) {
        void * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, n*sizeof(T)));
        allocs.push_back(p);
        CUDA_CHECK(cudaMemsetAsync(p, 0, n*sizeof(T), cudaStreamPerThread));
        return (T *) p;
    }

    void init();
};

// blocks b, b + sets, b + 2*sets ... are neighbors in the tables
static __device__ __forceinline__ int block_id(const int b, const int n_per_set) {
    return (b % KV_WINDOW_SETS)*n_per_set + b/KV_WINDOW_SETS;
}

// too many blocks for the overflow slots: these then hold one cell for each entry of the list
static __device__ __forceinline__ bool is_full(const kv_window_layer & w) {
    return w.count[0] > KV_WINDOW_OVERFLOW || w.count[1] > KV_WINDOW_OVERFLOW;
}

static __global__ void kv_window_mark(const int32_t * rows, const int n, const kv_window_layer w) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i == 0) {
        w.count[0] = 0;
        w.count[1] = 0;
        w.count[2]++;
    }
    if (i >= n || rows[i] < 0) {
        return;
    }
    const int b   = rows[i]/KV_WINDOW_CELLS;
    const int k   = b/KV_WINDOW_SETS;
    uint32_t * p  = w.bits + (b % KV_WINDOW_SETS)*w.n_words + k/32;
    const uint32_t bit = 1u << (k % 32);
    if (!(*p & bit)) {
        atomicOr(p, bit);
    }
}

// one thread per set
static __global__ void kv_window_assign(const kv_window_layer w) {
    const int s = blockIdx.x*blockDim.x + threadIdx.x;
    if (s >= KV_WINDOW_SETS) {
        return;
    }
    const int now = w.count[2];
    int32_t * map   = w.map   + s*w.n_per_set;
    int32_t * tag   = w.tag   + s*KV_WINDOW_WAYS;
    int32_t * stamp = w.stamp + s*KV_WINDOW_WAYS;
    uint32_t * bits = w.bits  + s*w.n_words;

    // the hits first, so that a miss does not replace them
    for (int i = 0; i < w.n_words; ++i) {
        uint32_t left = bits[i];
        for (uint32_t m = left; m; m &= m - 1) {
            const int k    = 32*i + __ffs(m) - 1;
            const int slot = map[k];
            if (slot >= 0 && slot < w.ovf) {
                stamp[slot - w.base - s*KV_WINDOW_WAYS] = now;
                left &= ~(m & -m);
            }
        }
        bits[i] = left;
    }
    for (int i = 0; i < w.n_words; ++i) {
        for (uint32_t m = bits[i]; m; m &= m - 1) {
            const int k = 32*i + __ffs(m) - 1;
            int way = 0;
            for (int j = 1; j < KV_WINDOW_WAYS; ++j) {
                if (stamp[j] < stamp[way]) {
                    way = j;
                }
            }
            const int j = atomicAdd(&w.count[0], 1);
            if (j >= KV_WINDOW_OVERFLOW) {
                map[k] = -1;
                continue;
            }
            int slot;
            if (stamp[way] == now) {
                slot = w.ovf + atomicAdd(&w.count[1], 1);
            } else {
                if (tag[way] >= 0) {
                    map[tag[way]] = -1;
                }
                tag[way]   = k;
                stamp[way] = now;
                slot = w.base + s*KV_WINDOW_WAYS + way;
            }
            map[k] = slot;
            w.miss[2*j]     = k*KV_WINDOW_SETS + s;
            w.miss[2*j + 1] = slot;
        }
        bits[i] = 0;
    }
}

// copy n rows, the threads of a block share them
static __device__ __forceinline__ void copy_rows(char * dst, const char * src, const int64_t n_bytes) {
    for (int i = threadIdx.x; i < int(n_bytes/sizeof(int2)); i += blockDim.x) {
        ((int2 *) dst)[i] = ((const int2 *) src)[i];
    }
}

static __global__ void kv_window_copy(const int32_t * rows, const int n, const kv_window_layer w, char * dst_K, char * dst_V) {
    const bool full   = is_full(w);
    const int  n_miss = min(w.count[0], KV_WINDOW_OVERFLOW);
    for (int j = blockIdx.x; j < n_miss; j += gridDim.x) {
        const int64_t src = int64_t(w.miss[2*j])*KV_WINDOW_CELLS;
        const int64_t dst = int64_t(w.miss[2*j + 1])*KV_WINDOW_CELLS;
        if (full && w.miss[2*j + 1] >= w.ovf) {
            continue;
        }
        copy_rows(dst_K + dst*w.row_K, w.K + src*w.row_K, KV_WINDOW_CELLS*w.row_K);
        copy_rows(dst_V + dst*w.row_V, w.V + src*w.row_V, KV_WINDOW_CELLS*w.row_V);
    }
    if (!full) {
        return;
    }
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int64_t dst = int64_t(w.ovf)*KV_WINDOW_CELLS + i;
        if (rows[i] >= 0) {
            copy_rows(dst_K + dst*w.row_K, w.K + rows[i]*w.row_K, w.row_K);
            copy_rows(dst_V + dst*w.row_V, w.V + rows[i]*w.row_V, w.row_V);
        }
    }
}

static __global__ void kv_window_rows(const int32_t * rows, int32_t * out, const int n, const kv_window_layer w) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int r = rows[i];
    if (is_full(w)) {
        out[i] = r < 0 ? -1 : w.ovf*KV_WINDOW_CELLS + i;
        return;
    }
    out[i] = r < 0 ? -1 : w.map[block_id(r/KV_WINDOW_CELLS, w.n_per_set)]*KV_WINDOW_CELLS + r % KV_WINDOW_CELLS;
}

static __global__ void kv_window_drop(const int64_t * cells, const int n, const kv_window_layer w) {
    const int i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i >= n) {
        return;
    }
    const int b    = (int) (cells[i]/KV_WINDOW_CELLS);
    const int id   = block_id(b, w.n_per_set);
    const int slot = w.map[id];
    if (slot >= 0 && slot < w.ovf) {
        w.tag  [slot - w.base] = -1;
        w.stamp[slot - w.base] = 0;
    }
    w.map[id] = -1;
}

void ggml_cuda_kv_window::init() {
    const int n_layer = tensors.size()/2;
    GGML_ASSERT(n_layer > 0 && tensors.size() % 2 == 0);
    const size_t row_K = tensors[0]->nb[1];
    const size_t row_V = tensors[1]->nb[1];
    const int32_t ovf  = n_layer*KV_WINDOW_SETS*KV_WINDOW_WAYS;
    GGML_ASSERT(row_K % sizeof(int2) == 0 && row_V % sizeof(int2) == 0);

    const size_t n_rows = size_t(ovf + KV_WINDOW_OVERFLOW)*KV_WINDOW_CELLS;
    K = alloc<char>(n_rows*row_K);
    V = alloc<char>(n_rows*row_V);

    // the layers run one after the other
    int32_t * miss = alloc<int32_t>(2*KV_WINDOW_OVERFLOW);

    for (int i = 0; i < n_layer; ++i) {
        const ggml_tensor * k = tensors[2*i];
        const ggml_tensor * v = tensors[2*i + 1];
        GGML_ASSERT(k->nb[1] == row_K && v->nb[1] == row_V && k->ne[1] == v->ne[1]);

        kv_window_layer w = {};
        w.K         = (const char *) k->data;
        w.V         = (const char *) v->data;
        w.row_K     = row_K;
        w.row_V     = row_V;
        w.n_per_set = (k->ne[1]/KV_WINDOW_CELLS + KV_WINDOW_SETS)/KV_WINDOW_SETS;
        w.n_words   = (w.n_per_set + 31)/32;
        w.base      = i*KV_WINDOW_SETS*KV_WINDOW_WAYS;
        w.ovf       = ovf;
        w.map       = alloc<int32_t>(KV_WINDOW_SETS*w.n_per_set);
        w.tag       = alloc<int32_t>(KV_WINDOW_SETS*KV_WINDOW_WAYS);
        w.stamp     = alloc<int32_t>(KV_WINDOW_SETS*KV_WINDOW_WAYS);
        w.bits      = alloc<uint32_t>(KV_WINDOW_SETS*w.n_words);
        w.miss      = miss;
        w.count     = alloc<int32_t>(3);
        layers.push_back(w);
    }
    GGML_LOG_INFO("%s: %d layers, %.2f MiB of the K/V in the VRAM\n", __func__, n_layer, n_rows*(row_K + row_V)/1024.0/1024.0);
}

ggml_cuda_kv_window * ggml_cuda_kv_window_new(int device) {
    auto * win = new ggml_cuda_kv_window;
    win->device = device;
    return win;
}

void ggml_cuda_kv_window_free(ggml_cuda_kv_window * win) {
    for (void * p : win->allocs) {
        CUDA_CHECK(cudaFree(p));
    }
    delete win;
}

void ggml_cuda_kv_window_add(ggml_cuda_kv_window * win, const ggml_tensor * t) {
    win->tensors.push_back(t);
}

void ggml_cuda_kv_window_clear(ggml_cuda_kv_window * win, cudaStream_t stream) {
    for (const kv_window_layer & w : win->layers) {
        CUDA_CHECK(cudaMemsetAsync(w.map,   0xff, sizeof(int32_t)*KV_WINDOW_SETS*w.n_per_set,    stream));
        CUDA_CHECK(cudaMemsetAsync(w.tag,   0xff, sizeof(int32_t)*KV_WINDOW_SETS*KV_WINDOW_WAYS, stream));
        CUDA_CHECK(cudaMemsetAsync(w.stamp, 0,    sizeof(int32_t)*KV_WINDOW_SETS*KV_WINDOW_WAYS, stream));
    }
}

void ggml_cuda_kv_window_written(ggml_cuda_kv_window * win, ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    const ggml_tensor * cells = node->op == GGML_OP_SET_ROWS ? node->src[1] : nullptr;
    if (cells == nullptr || cells->type != GGML_TYPE_I64 || !ggml_is_contiguous(cells)) {
        ggml_cuda_kv_window_clear(win, ctx.stream());
        return;
    }
    for (const kv_window_layer & w : win->layers) {
        if (w.K == node->data || w.V == node->data) {
            const int n = ggml_nelements(cells);
            const ggml_cuda_kernel_launch_params lp(dim3((n + 31)/32), dim3(32), 0, ctx.stream());
            ggml_cuda_kernel_launch(kv_window_drop, lp, (const int64_t *) cells->data, n, w);
        }
    }
}

bool ggml_cuda_kv_window_supports(const ggml_tensor * dst) {
    const ggml_tensor * rows = dst->src[5];
    return rows != nullptr && ggml_is_contiguous(rows) && ggml_nelements(rows) <= KV_WINDOW_OVERFLOW*KV_WINDOW_CELLS;
}

void ggml_cuda_kv_window_load(ggml_cuda_kv_window * win, ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        ggml_tensor * K, ggml_tensor * V, ggml_tensor * rows) {
    if (win->layers.empty()) {
        win->init();
        // outside of the stream of the graph, that can be in capture: the first load must find the tables ready
        ggml_cuda_kv_window_clear(win, cudaStreamPerThread);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    const kv_window_layer * w = nullptr;
    for (const kv_window_layer & l : win->layers) {
        if (l.K == dst->src[1]->data && l.V == dst->src[2]->data) {
            w = &l;
        }
    }
    GGML_ASSERT(w != nullptr);

    const int32_t * cells = (const int32_t *) dst->src[5]->data;
    const int       n     = ggml_nelements(dst->src[5]);
    cudaStream_t stream = ctx.stream();

    const ggml_cuda_kernel_launch_params lp_rows(dim3((n + 255)/256), dim3(256), 0, stream);
    const ggml_cuda_kernel_launch_params lp_sets(dim3(KV_WINDOW_SETS/32), dim3(32), 0, stream);
    const ggml_cuda_kernel_launch_params lp_copy(dim3(8*ggml_cuda_info().devices[win->device].nsm), dim3(128), 0, stream);
    ggml_cuda_kernel_launch(kv_window_mark,   lp_rows, cells, n, *w);
    ggml_cuda_kernel_launch(kv_window_assign, lp_sets, *w);
    ggml_cuda_kernel_launch(kv_window_copy,   lp_copy, cells, n, *w, win->K, win->V);
    ggml_cuda_kernel_launch(kv_window_rows,   lp_rows, cells, (int32_t *) rows->data, n, *w);

    K->data = win->K;
    V->data = win->V;
}
