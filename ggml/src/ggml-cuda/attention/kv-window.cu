#include "kv-window.cuh"
#include "common-launch.cuh"

#include <vector>

static_assert(KV_WINDOW_CELLS == 4 && KV_WINDOW_SETS == 512 && KV_WINDOW_WAYS == 16,
    "bit-shift indexing expects 4 cells, 512 sets, and 16 ways");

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
    uint32_t * sieve;  // [sets] bits 0..15 visited, bits 16..31 occupied
    uint8_t  * hand;   // [sets] SIEVE clock hand 0..15
    uint32_t * bits;   // [sets][n_words] blocks that this call needs
    int32_t  * miss;   // [KV_WINDOW_OVERFLOW][2] block, slot
    int32_t  * count;  // misses of this call, overflow blocks of this call, calls
};

struct kv_window_drop_state {
    uint64_t            eval_id = 0;
    const ggml_tensor * tensor  = nullptr;
    const void        * cells   = nullptr;
    int                 n       = 0;
};

struct ggml_cuda_kv_window {
    int device;
    std::vector<const ggml_tensor *> tensors;
    std::vector<kv_window_layer> layers; // made by the first attention
    std::vector<kv_window_drop_state> drop_states;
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
    if (i >= n) {
        return;
    }
    const int r = rows[i];
    if (r < 0) {
        return;
    }
    const uint32_t b   = uint32_t(r) >> 2;
    const uint32_t set = b & (KV_WINDOW_SETS - 1);
    const uint32_t k   = b >> 9;
    uint32_t * p       = w.bits + set*w.n_words + (k >> 5);
    const uint32_t bit = 1u << (k & 31);
    if (!(*p & bit)) {
        atomicOr(p, bit);
    }
}

// one thread per set across 16 CTAs x 32 threads, scan-resistant SIEVE replacement
static __global__ void kv_window_assign(const kv_window_layer w) {
    const int s = blockIdx.x*blockDim.x + threadIdx.x;
    if (s >= KV_WINDOW_SETS) {
        return;
    }
    uint32_t * bits = w.bits + s*w.n_words;
    uint32_t any_bits = 0;
    for (int i = 0; i < w.n_words; ++i) {
        any_bits |= bits[i];
    }
    if (!any_bits) {
        return;
    }

    int32_t * map = w.map + s*w.n_per_set;
    int32_t * tag = w.tag + s*KV_WINDOW_WAYS;

    const uint32_t state0 = w.sieve[s];
    uint32_t visited  = state0 & 0xFFFFu;
    uint32_t occupied = (state0 >> 16) & 0xFFFFu;
    uint32_t used_now = 0;
    uint32_t any_miss = 0;

    // mark hits first so a miss in the same call cannot evict them
    for (int i = 0; i < w.n_words; ++i) {
        const uint32_t orig = bits[i];
        if (!orig) {
            continue;
        }
        uint32_t left = orig;
        for (uint32_t m = left; m; m &= m - 1) {
            const int k    = 32*i + __ffs(m) - 1;
            const int slot = map[k];
            if (slot >= 0 && slot < w.ovf) {
                const int way = slot - w.base - s*KV_WINDOW_WAYS;
                const uint32_t wbit = 1u << way;
                visited  |= wbit;
                used_now |= wbit;
                left &= ~(m & -m);
            }
        }
        bits[i] = left;
        any_miss |= left;
    }

    bool hand_changed = false;
    uint32_t hand = 0;
    if (any_miss) {
        hand = w.hand[s] & 15u;
        for (int i = 0; i < w.n_words; ++i) {
            uint32_t m = bits[i];
            if (!m) {
                continue;
            }
            for (; m; m &= m - 1) {
                const int k = 32*i + __ffs(m) - 1;
                const int j = atomicAdd(&w.count[0], 1);
                if (j >= KV_WINDOW_OVERFLOW) {
                    map[k] = -1;
                    continue;
                }
                int slot;
                const uint32_t avail = (~occupied) & 0xFFFFu;
                if (avail) {
                    const int way = __ffs(avail) - 1;
                    const uint32_t wbit = 1u << way;
                    tag[way] = k;
                    occupied |= wbit;
                    used_now |= wbit;
                    visited  &= ~wbit;
                    slot = w.base + s*KV_WINDOW_WAYS + way;
                } else if (used_now == 0xFFFFu) {
                    slot = w.ovf + atomicAdd(&w.count[1], 1);
                } else {
                    int way = 0;
                    for (;;) {
                        const uint32_t hbit = 1u << hand;
                        if (!(used_now & hbit)) {
                            if (!(visited & hbit)) {
                                way = int(hand);
                                hand = (hand + 1u) & 15u;
                                hand_changed = true;
                                break;
                            }
                            visited &= ~hbit;
                        }
                        hand = (hand + 1u) & 15u;
                        hand_changed = true;
                    }
                    if (tag[way] >= 0) {
                        map[tag[way]] = -1;
                    }
                    tag[way] = k;
                    const uint32_t wbit = 1u << way;
                    occupied |= wbit;
                    used_now |= wbit;
                    visited  &= ~wbit;
                    slot = w.base + s*KV_WINDOW_WAYS + way;
                }
                map[k] = slot;
                w.miss[2*j]     = k*KV_WINDOW_SETS + s;
                w.miss[2*j + 1] = slot;
            }
            bits[i] = 0;
        }
    }
    const uint32_t state1 = (occupied << 16) | visited;
    if (state1 != state0) {
        w.sieve[s] = state1;
    }
    if (hand_changed) {
        w.hand[s] = (uint8_t) hand;
    }
}

// copy n rows, the threads of a block share them
static __device__ __forceinline__ void copy_rows(char * dst, const char * src, const int64_t n_bytes) {
    for (int i = threadIdx.x; i < int(n_bytes/sizeof(int2)); i += blockDim.x) {
        ((int2 *) dst)[i] = ((const int2 *) src)[i];
    }
}

static __device__ __forceinline__ void copy_rows_vec4(char * dst, const char * src, const int64_t n_bytes) {
    if ((((uintptr_t) dst | (uintptr_t) src | (uintptr_t) n_bytes) & 15) == 0) {
        const int n4 = int(n_bytes/sizeof(int4));
        int4 * d4 = (int4 *) dst;
        const int4 * s4 = (const int4 *) src;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
        return;
    }
    copy_rows(dst, src, n_bytes);
}

// overlapped 128-bit K+V row copy (no streaming cs hints per DEF-044)
static __device__ __forceinline__ void copy_kv_rows(
        char * dst_K, const char * src_K, const int64_t n_bytes_K,
        char * dst_V, const char * src_V, const int64_t n_bytes_V) {
    if (n_bytes_K == n_bytes_V &&
            (((uintptr_t) dst_K | (uintptr_t) src_K | (uintptr_t) dst_V | (uintptr_t) src_V | (uintptr_t) n_bytes_K) & 15) == 0) {
        const int n4 = int(n_bytes_K/sizeof(int4));
        int4 * dk4 = (int4 *) dst_K;
        int4 * dv4 = (int4 *) dst_V;
        const int4 * sk4 = (const int4 *) src_K;
        const int4 * sv4 = (const int4 *) src_V;
        for (int base = 0; base < n4; base += 2*blockDim.x) {
            const int i0 = base + threadIdx.x;
            const int i1 = i0 + blockDim.x;
            if (i1 < n4) {
                const int4 k0 = sk4[i0];
                const int4 v0 = sv4[i0];
                const int4 k1 = sk4[i1];
                const int4 v1 = sv4[i1];
                dk4[i0] = k0;
                dv4[i0] = v0;
                dk4[i1] = k1;
                dv4[i1] = v1;
            } else if (i0 < n4) {
                const int4 k0 = sk4[i0];
                const int4 v0 = sv4[i0];
                dk4[i0] = k0;
                dv4[i0] = v0;
            }
        }
        return;
    }
    copy_rows_vec4(dst_K, src_K, n_bytes_K);
    copy_rows_vec4(dst_V, src_V, n_bytes_V);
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
        copy_kv_rows(
            dst_K + dst*w.row_K, w.K + src*w.row_K, KV_WINDOW_CELLS*w.row_K,
            dst_V + dst*w.row_V, w.V + src*w.row_V, KV_WINDOW_CELLS*w.row_V);
    }
    if (!full) {
        return;
    }
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int64_t dst = int64_t(w.ovf)*KV_WINDOW_CELLS + i;
        if (rows[i] >= 0) {
            copy_kv_rows(
                dst_K + dst*w.row_K, w.K + rows[i]*w.row_K, w.row_K,
                dst_V + dst*w.row_V, w.V + rows[i]*w.row_V, w.row_V);
        }
    }
}

static __global__ void kv_window_rows(const int32_t * rows, int32_t * out, const int n, const kv_window_layer w) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int r = rows[i];
    if (r < 0) {
        out[i] = -1;
        return;
    }
    if (is_full(w)) {
        out[i] = w.ovf*KV_WINDOW_CELLS + i;
        return;
    }
    const uint32_t b   = uint32_t(r) >> 2;
    const uint32_t set = b & (KV_WINDOW_SETS - 1);
    const uint32_t k   = b >> 9;
    out[i] = w.map[set*w.n_per_set + k]*KV_WINDOW_CELLS + (r & 3);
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
        const int idx = slot - w.base;
        const int set = idx >> 4;
        const int way = idx & 15;
        w.tag[idx] = -1;
        atomicAnd(&w.sieve[set], ~((1u << way) | (1u << (16 + way))));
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
        w.sieve     = alloc<uint32_t>(KV_WINDOW_SETS);
        w.hand      = alloc<uint8_t>(KV_WINDOW_SETS);
        w.bits      = alloc<uint32_t>(KV_WINDOW_SETS*w.n_words);
        w.miss      = miss;
        w.count     = alloc<int32_t>(3);
        layers.push_back(w);
    }
    drop_states.assign(n_layer, {});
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
    for (size_t i = 0; i < win->layers.size(); ++i) {
        const kv_window_layer & w = win->layers[i];
        CUDA_CHECK(cudaMemsetAsync(w.map,   0xff, sizeof(int32_t)*KV_WINDOW_SETS*w.n_per_set,    stream));
        CUDA_CHECK(cudaMemsetAsync(w.tag,   0xff, sizeof(int32_t)*KV_WINDOW_SETS*KV_WINDOW_WAYS, stream));
        CUDA_CHECK(cudaMemsetAsync(w.sieve, 0,    sizeof(uint32_t)*KV_WINDOW_SETS,               stream));
        CUDA_CHECK(cudaMemsetAsync(w.hand,  0,    sizeof(uint8_t)*KV_WINDOW_SETS,                stream));
        win->drop_states[i] = {};
    }
}

void ggml_cuda_kv_window_written(ggml_cuda_kv_window * win, ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    const ggml_tensor * cells = node->op == GGML_OP_SET_ROWS ? node->src[1] : nullptr;
    if (cells == nullptr || cells->type != GGML_TYPE_I64 || !ggml_is_contiguous(cells)) {
        ggml_cuda_kv_window_clear(win, ctx.stream());
        return;
    }
    const bool immutable_leaf = (cells->op == GGML_OP_NONE && cells->view_src == nullptr);
    for (size_t idx = 0; idx < win->layers.size(); ++idx) {
        const kv_window_layer & w = win->layers[idx];
        if (w.K == node->data || w.V == node->data) {
            const int n = ggml_nelements(cells);
            if (immutable_leaf) {
                const kv_window_drop_state & st = win->drop_states[idx];
                if (st.eval_id != 0 && st.eval_id == ctx.kv_drop_eval_id &&
                        st.tensor == cells && st.cells == cells->data && st.n == n) {
                    continue;
                }
            }
            const ggml_cuda_kernel_launch_params lp(dim3((n + 31)/32), dim3(32), 0, ctx.stream());
            ggml_cuda_kernel_launch(kv_window_drop, lp, (const int64_t *) cells->data, n, w);
            if (immutable_leaf) {
                win->drop_states[idx] = { ctx.kv_drop_eval_id, cells, cells->data, n };
            } else {
                win->drop_states[idx] = {};
            }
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
    for (size_t idx = 0; idx < win->layers.size(); ++idx) {
        const kv_window_layer & l = win->layers[idx];
        if (l.K == dst->src[1]->data && l.V == dst->src[2]->data) {
            w = &l;
            win->drop_states[idx] = {};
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
