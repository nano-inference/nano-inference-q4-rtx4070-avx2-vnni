#include "cache-ops.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"

#include <algorithm>
#include <cfloat>

void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host

#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_MAX_SMEM (32*1024)
#define CUDA_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share


struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer
// with the minimum hyperbolic score (cn > 0 ? cn/(age+1) : -(age+1)), where cn = crf * decay(age)
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const uint3 n_expert_fd, const int il, const int32_t * s_slot, const int lane) {
    int32_t s       = -1;
    float   score_f = FLT_MAX;
    bool    empty   = false;
    if (lane < st.n_class) {
        uint2 dm = make_uint2(0, 0);
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0) {
                break;
            }
            dm = fast_div_modulo((uint32_t) key, n_expert_fd);
            if ((int) dm.x != il || s_slot[dm.y] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                const int64_t age = st.clock[dm.x] - st.last_use[key];
                const float   dec = (age >= 0 && age < st.n_decay) ? st.decay[age] : 0.0f;
                const float   cn  = st.crf[key] * dec;
                score_f = cn > 0.0f ? cn / (float) (age + 1) : -(float) (age + 1);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // lower class wins ties
    int src = lane;
    const int red_start = st.n_class <= 8 ? 4 : (st.n_class <= 16 ? 8 : WARP_SIZE / 2);
    for (int offset = red_start; offset > 0; offset >>= 1) {
        const float score_o = __shfl_xor_sync(0xffffffff, score_f, offset, WARP_SIZE);
        const int   src_o   = __shfl_xor_sync(0xffffffff, src,     offset, WARP_SIZE);
        if (score_o < score_f || (score_o == score_f && src_o < src)) {
            score_f = score_o;
            src     = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score_f == FLT_MAX ? -1 : s;
}

// Phase 2 PTX sm_89 helpers for cache_assign (DEF-051; ballot/popc/ld_nc_s32 live in cache-ops.cuh).
static __device__ __forceinline__ uint32_t cache_ptx_ctz(const uint32_t x) {
    uint32_t r;
    asm("{ .reg .b32 rev; brev.b32 rev, %1; bfind.u32 %0, rev; }" : "=r"(r) : "r"(x));
    return 31u - r;
}

static __device__ __forceinline__ uint32_t cache_ptx_float_to_ord(const float f) {
    const uint32_t u = __float_as_uint(f);
    uint32_t mask;
    asm("shr.s32 %0, %1, 31; lop3.b32 %0, %0, 0x80000000, 0, 0xFC;" : "=r"(mask) : "r"(u));
    return u ^ mask;
}

static __device__ __forceinline__ float cache_ptx_ld_nc_f32(const float * p) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ int64_t cache_ptx_ld_nc_s64(const int64_t * p) {
    int64_t v;
    asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ void cache_ptx_warp_bitonic_sort32_u64(uint32_t & hi, uint32_t & lo, const int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t hi_o, lo_o;
            asm("shfl.sync.bfly.b32 %0, %2, %4, 31, 0xffffffff;\n\t"
                "shfl.sync.bfly.b32 %1, %3, %4, 31, 0xffffffff;"
                : "=r"(hi_o), "=r"(lo_o) : "r"(hi), "r"(lo), "r"(j));
            const bool upper   = ((lane & j) != 0);
            const bool want_hi = (asc == upper);
            const bool gt      = (hi > hi_o) || (hi == hi_o && lo > lo_o);
            if ((gt != want_hi) && !(hi == hi_o && lo == lo_o)) {
                hi = hi_o;
                lo = lo_o;
            }
        }
    }
}

static __device__ __forceinline__ void cache_ptx_warp_bitonic_sort32_u32(uint32_t & v, const int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t vo;
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(vo) : "r"(v), "r"(j));
            const bool upper   = ((lane & j) != 0);
            const bool want_hi = (asc == upper);
            if ((v != vo) && ((v > vo) != want_hi)) {
                v = vo;
            }
        }
    }
}

/*
// Original baseline + Phase 1 high-level CUDA C++ cache_assign (DEF-051):
// Measured on RTX 4070 (sm_89, bench_cache_host, n_ids=64, n_slots=5800, bit-exact eq=1):
//   all-hit (0 misses):  base 6.79 us | Phase 1 C++ 2.82 us (2.41x) | Phase 2 PTX 2.79 us (2.44x)
//   light   (4 misses):  base 14.30 us | Phase 1 C++ 6.85 us (2.09x) | Phase 2 PTX 6.89 us (2.07x)
//   heavy  (20 misses):  base 47.91 us | Phase 1 C++ 14.41 us (3.32x) | Phase 2 PTX 13.46 us (3.56x, 1.07x vs P1)
//
// Phase 1 high-level C++ extended the all-hit fast path to n_ids <= 64, replaced the 93 KB blind L1
// prefetch and serial dedup/partition/token_zero loops with parallel SMEM atomicMin + ballot/popc +
// SMEM CRF cache + per-expert token bitmask, and advanced only the winning lane in cache_victim.
// Phase 2 PTX sm_89 (active below) adds 64-thread 2-warp launch, vectorized int4 SMEM init,
// PTX vote.sync.ballot/popc/brev+bfind/ld.global.nc, and 32-lane PTX shfl.sync.bfly bitonic sort.
*/

// Phase 2 PTX sm_89 cache_assign: 2-warp (64 threads) fast path for n_ids <= 64, general fallback for n_ids > 64.
static __global__ void cache_assign_ptx(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const uint3 n_expert_fd, const int il, const int n_ids, const int n_tokens,
        const uint32_t share_q, const int n_zero) {
    const int32_t * __restrict__ ids = ids_ptr;
    int32_t       * __restrict__ dst = dst_ptr;

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int      n_uniq;
    __shared__ int      n_miss;
    __shared__ int      n_host;
    __shared__ uint32_t s_warp_miss[2];
    __shared__ uint32_t s_warp_cnt[2];
    __shared__ uint32_t s_tok_mask[64];
    __shared__ float    s_crf_cache[64];
    __shared__ float    s_decay_cls[WARP_SIZE];
    __shared__ int64_t  s_clock_il;
    __shared__ uint64_t token_zero[CUDA_CACHE_SHARE_MAX_TOKENS];
    __shared__ int32_t  s_v_next;
    __shared__ int      s_v_win;

    int32_t * map = st.map + (int64_t) il*st.n_expert;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (n_ids <= 64) {
        const bool valid = tid < n_ids;
        int32_t e = -1;
        int32_t s = 0;
        if (valid) {
            e = cache_ptx_ld_nc_s32(ids + tid);
            s = map[e];
            s_ids[tid] = e;
            s_first[e] = 64;
        }
        if (wid < 2) {
            const uint32_t mm = cache_ptx_ballot(valid && s < 0);
            if (lane == 0) {
                s_warp_miss[wid] = mm;
            }
        }
        __syncthreads();

        if ((s_warp_miss[0] | s_warp_miss[1]) == 0) {
            if (valid) {
                atomicMin(&s_first[e], tid);
                dst[0*n_ids + tid] = s;
                dst[1*n_ids + tid] = -1;
                dst[2*n_ids + tid] = s;
                dst[3*n_ids + tid] = -1;
                if (carry != nullptr) {
                    dst[4*n_ids + tid] = -1;
                }
            }
            __syncthreads();
            if (wid < 2) {
                const bool is_first = valid && (s_first[e] == tid);
                const uint32_t fm = cache_ptx_ballot(is_first);
                if (lane == 0) {
                    s_warp_cnt[wid] = cache_ptx_popc(fm);
                }
                __syncthreads();
                const int base_k = wid == 0 ? 0 : (int) s_warp_cnt[0];
                if (is_first) {
                    const int k = base_k + (int) cache_ptx_popc(fm & ((1u << lane) - 1u));
                    st.log[3 + 2*k + 0] = e;
                    st.log[3 + 2*k + 1] = s;
                }
                if (tid == 0) {
                    st.log[0] = (int) (s_warp_cnt[0] + s_warp_cnt[1]);
                    st.log[1] = 0;
                    st.log[2] = n_tokens;
                }
            }
            return;
        }

        // Miss path for n_ids <= 64: vectorized int4 init of s_slot (zero blind L1 prefetch).
        for (int x = tid; x < (st.n_expert >> 2); x += blockDim.x) {
            ((int4 *) s_slot)[x] = make_int4(-2, -2, -2, -2);
        }
        for (int x = (st.n_expert & ~3) + tid; x < st.n_expert; x += blockDim.x) {
            s_slot[x] = -2;
        }
        if (tid < st.n_class) {
            s_decay_cls[tid] = cache_ptx_ld_nc_f32(st.decay + st.n_decay + tid);
        }
        if (tid == 0) {
            s_clock_il = cache_ptx_ld_nc_s64(st.clock + il);
        }
        __syncthreads();

        if (valid) {
            s_slot[e] = s;
            atomicMin(&s_first[e], tid);
            dst[n_ids + tid] = -1;
            s_tok_mask[tid] = 0;
        }
        __syncthreads();

        if (wid < 2) {
            const bool is_first = valid && (s_first[e] == tid);
            const uint32_t fm = cache_ptx_ballot(is_first);
            if (lane == 0) {
                s_warp_cnt[wid] = cache_ptx_popc(fm);
            }
            __syncthreads();
            const int base_k = wid == 0 ? 0 : (int) s_warp_cnt[0];
            if (is_first) {
                const int k = base_k + (int) cache_ptx_popc(fm & ((1u << lane) - 1u));
                s_uniq[k]  = e;
                s_pos[k]   = tid;
                s_first[e] = k + 1;
            }
            if (tid == 0) {
                n_uniq = (int) (s_warp_cnt[0] + s_warp_cnt[1]);
            }
        }
        __syncthreads();

        if (valid && carry != nullptr) {
            const int u   = s_first[e] - 1;
            const int tok = tid / (n_ids / n_tokens);
            atomicOr(&s_tok_mask[u], 1u << tok);
        }
        const int nu = n_uniq;
        if (tid < nu) {
            const int32_t ue = s_uniq[tid];
            const int32_t us = s_slot[ue];
            if (us < 0) {
                const int32_t key     = il*st.n_expert + ue;
                const int64_t d       = s_clock_il - st.last_use[key];
                const float   dec     = d < st.n_decay ? cache_ptx_ld_nc_f32(st.decay + d) : 0.0f;
                const float   new_crf = fmaf(st.crf[key], dec, 1.0f);
                st.crf[key]      = new_crf;
                st.last_use[key] = s_clock_il;
                s_crf_cache[tid] = new_crf;
            }
        }
        __syncthreads();

        if (wid < 2) {
            const bool    uvalid  = tid < nu;
            const int32_t ue      = uvalid ? s_uniq[tid] : 0;
            const int32_t us      = uvalid ? s_slot[ue]  : 0;
            const bool    is_miss = uvalid && (us < 0);
            const bool    is_hit  = uvalid && (us >= 0);
            const uint32_t mm = cache_ptx_ballot(is_miss);
            const uint32_t hm = cache_ptx_ballot(is_hit);
            if (lane == 0) {
                s_warp_miss[wid] = cache_ptx_popc(mm);
                s_warp_cnt[wid]  = cache_ptx_popc(hm);
            }
            __syncthreads();
            if (is_miss) {
                const int idx = (wid == 0 ? 0 : (int) s_warp_miss[0]) + (int) cache_ptx_popc(mm & ((1u << lane) - 1u));
                s_miss[idx] = tid;
            } else if (is_hit) {
                const int idx = (wid == 0 ? 0 : (int) s_warp_cnt[0]) + (int) cache_ptx_popc(hm & ((1u << lane) - 1u));
                st.log[3 + 2*idx + 0] = ue;
                st.log[3 + 2*idx + 1] = us;
            }
            if (tid == 0) {
                n_miss = (int) (s_warp_miss[0] + s_warp_miss[1]);
            }
        }
        __syncthreads();

        // Warp 0 executes share carry, PTX bitonic sort, token_zero, copied sort, and incremental victim search.
        if (wid == 0) {
            const int n = n_miss;
            int n_keep = 0;
            if (lane == 0) {
                if (carry != nullptr) {
                    const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
                    carry[il] = (int32_t) (acc & 0xffff);
                    n_keep    = (int) min(acc >> 16, (uint64_t) n);
                }
                n_host = n_keep;
            }
            asm("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;" : "=r"(n_keep) : "r"(n_keep));

            if (n_keep > 0) {
                if (n > 6 && n <= 32 && st.n_expert <= (1 << 24)) {
                    uint32_t hi = 0xffffffffu, lo = 0xffffffffu;
                    if (lane < n) {
                        const int32_t k = s_miss[lane];
                        uint32_t mult = cache_ptx_popc(s_tok_mask[k]);
                        if (mult == 0) { mult = 1; }
                        hi = cache_ptx_float_to_ord(s_crf_cache[k] * (float) mult);
                        lo = ((uint32_t) s_uniq[k] << 8) | (uint32_t) k;
                    }
                    cache_ptx_warp_bitonic_sort32_u64(hi, lo, lane);
                    if (lane < n) {
                        s_miss[lane] = (int32_t) (lo & 0xffu);
                    }
                    __syncwarp();
                } else if (lane == 0) {
                    for (int i = 1; i < n; ++i) {
                        const int32_t k    = s_miss[i];
                        uint32_t      mult = cache_ptx_popc(s_tok_mask[k]);
                        if (mult == 0) { mult = 1; }
                        const float   c    = s_crf_cache[k] * (float) mult;
                        const int32_t ue   = s_uniq[k];
                        int j = i;
                        for (; j > 0; --j) {
                            const int32_t kj     = s_miss[j - 1];
                            uint32_t      mult_j = cache_ptx_popc(s_tok_mask[kj]);
                            if (mult_j == 0) { mult_j = 1; }
                            const float   cj     = s_crf_cache[kj] * (float) mult_j;
                            if (!(cj > c || (cj == c && s_uniq[kj] > ue))) {
                                break;
                            }
                            s_miss[j] = kj;
                        }
                        s_miss[j] = k;
                    }
                }
                __syncwarp();
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < CUDA_CACHE_SHARE_MAX_TOKENS; ++t) {
                        token_zero[t] = 0;
                    }
                    for (int i = 0; i < n_keep; ) {
                        const int32_t  k  = s_miss[i];
                        const int32_t  ue = s_uniq[k];
                        const uint32_t tm = s_tok_mask[k];
                        uint64_t used = 0;
                        for (uint32_t m = tm; m; m &= m - 1) {
                            used |= token_zero[cache_ptx_ctz(m)];
                        }
                        const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                        if (z >= n_zero) {
                            n_keep--;
                            const int32_t tmp = s_miss[i];
                            s_miss[i]         = s_miss[n_keep];
                            s_miss[n_keep]    = tmp;
                            continue;
                        }
                        const uint64_t bit = 1ull << z;
                        for (uint32_t m = tm; m; m &= m - 1) {
                            token_zero[cache_ptx_ctz(m)] |= bit;
                        }
                        s_slot[ue] = st.n_slots + z;
                        i++;
                    }
                    n_host = n_keep;
                }
                asm("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;" : "=r"(n_keep) : "r"(n_keep));
                __syncwarp();
            }

            const int n_copy = n - n_keep;
            if (n_copy > 1) {
                if (n_copy > 6 && n_copy <= 32 && st.n_expert <= (1 << 24)) {
                    uint32_t v = 0xffffffffu;
                    if (lane < n_copy) {
                        const int32_t k = s_miss[n_keep + lane];
                        v = ((uint32_t) s_uniq[k] << 8) | (uint32_t) k;
                    }
                    cache_ptx_warp_bitonic_sort32_u32(v, lane);
                    if (lane < n_copy) {
                        s_miss[n_keep + lane] = (int32_t) (v & 0xffu);
                    }
                    __syncwarp();
                } else if (lane == 0) {
                    for (int i = n_keep + 1; i < n; ++i) {
                        const int32_t k  = s_miss[i];
                        const int32_t ue = s_uniq[k];
                        int j = i;
                        for (; j > n_keep && s_uniq[s_miss[j - 1]] > ue; --j) {
                            s_miss[j] = s_miss[j - 1];
                        }
                        s_miss[j] = k;
                    }
                }
                __syncwarp();
            }

            if (n_copy > 0) {
                int32_t s_cur   = -1;
                float   score_f = FLT_MAX;
                bool    empty   = false;
                auto scan_from = [&](int32_t start) {
                    s_cur   = -1;
                    score_f = FLT_MAX;
                    empty   = false;
                    for (int32_t x = start; x >= 0; x = st.next[x]) {
                        const int32_t key = st.key_of[x];
                        if (key < 0) {
                            s_cur = x;
                            empty = true;
                            return;
                        }
                        const uint2 dm = fast_div_modulo((uint32_t) key, n_expert_fd);
                        if ((int) dm.x != il || s_slot[dm.y] == -2) {
                            s_cur = x;
                            const int64_t age = cache_ptx_ld_nc_s64(st.clock + dm.x) - st.last_use[key];
                            const float   dec = (age >= 0 && age < st.n_decay) ? cache_ptx_ld_nc_f32(st.decay + age) : 0.0f;
                            const float   cn  = st.crf[key] * dec;
                            score_f = cn > 0.0f ? cn / (float) (age + 1) : -(float) (age + 1);
                            return;
                        }
                    }
                };
                if (lane < st.n_class) {
                    scan_from(st.head[lane]);
                }
                const int red_start = st.n_class <= 8 ? 4 : (st.n_class <= 16 ? 8 : WARP_SIZE / 2);
                for (int i = n_keep; i < n; ++i) {
                    int32_t v        = -1;
                    int     win_lane = -1;
                    const uint32_t m = cache_ptx_ballot(empty);
                    if (m != 0) {
                        win_lane = (int) cache_ptx_ctz(m);
                        asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(v) : "r"(s_cur), "r"(win_lane));
                    } else {
                        float sc  = score_f;
                        int   src = lane;
                        for (int offset = red_start; offset > 0; offset >>= 1) {
                            uint32_t sc_bits = __float_as_uint(sc);
                            uint32_t sc_o_bits;
                            int src_o;
                            asm("shfl.sync.bfly.b32 %0, %2, %4, 31, 0xffffffff;\n\t"
                                "shfl.sync.bfly.b32 %1, %3, %4, 31, 0xffffffff;"
                                : "=r"(sc_o_bits), "=r"(src_o)
                                : "r"(sc_bits), "r"(src), "r"(offset));
                            const float sc_o = __uint_as_float(sc_o_bits);
                            if (sc_o < sc || (sc_o == sc && src_o < src)) {
                                sc  = sc_o;
                                src = src_o;
                            }
                        }
                        uint32_t b_bits;
                        asm("shfl.sync.idx.b32 %0, %2, 0, 31, 0xffffffff;\n\t"
                            "shfl.sync.idx.b32 %1, %3, 0, 31, 0xffffffff;"
                            : "=r"(win_lane), "=r"(b_bits)
                            : "r"(src), "r"(__float_as_uint(sc)));
                        const float best_sc = __uint_as_float(b_bits);
                        if (best_sc == FLT_MAX) {
                            v        = -1;
                            win_lane = -1;
                        } else {
                            asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(v) : "r"(s_cur), "r"(win_lane));
                        }
                    }
                    if (lane == 0 && v >= 0) {
                        s_v_next = st.next[v];
                        s_v_win  = win_lane;
                        const int32_t k  = s_miss[i];
                        const int32_t ue = s_uniq[k];
                        if (st.key_of[v] >= 0) {
                            st.map[st.key_of[v]] = -1;
                        } else {
                            (*st.n_filled)++;
                        }
                        st.key_of[v] = il*st.n_expert + ue;
                        map[ue]      = v;
                        s_slot[ue]   = v;
                        const float crf_v = s_crf_cache[k];
                        int c = 0;
                        for (int ci = 1; ci < st.n_class; ++ci) {
                            c += crf_v >= s_decay_cls[ci];
                        }
                        cache_move(st, v, c);
                        dst[n_ids + s_pos[k]] = ue;
                        st.log[3 + 2*(nu - n + i - n_keep) + 0] = ue;
                        st.log[3 + 2*(nu - n + i - n_keep) + 1] = v;
                    }
                    __syncwarp();
                    if (v >= 0 && i + 1 < n && lane == s_v_win) {
                        scan_from(s_v_next);
                    }
                }
            }
        }
        __syncthreads();

        if (valid) {
            const int32_t sl     = s_slot[e];
            const bool    host   = sl >= st.n_slots;
            const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
            dst[tid]         = sl;
            dst[2*n_ids + tid] = copied || host ? -1 : sl;
            if (carry != nullptr) {
                dst[3*n_ids + tid] = -1;
                dst[4*n_ids + tid] = host || copied ? e : -1;
            } else {
                dst[3*n_ids + tid] = copied ? sl : -1;
            }
        }
        if (tid == 0) {
            st.log[0] = nu - n_miss;
            st.log[1] = n_miss - n_host;
            st.log[2] = n_tokens;
        }
        return;
    }

    // General fallback for n_ids > 64.
    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        int n_keep = 0;
        if (carry != nullptr) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
        }
        if (n_keep > 0) {
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            const int n_used = n_ids/n_tokens;
            auto expert_score = [&](int32_t e) {
                uint64_t tmask = 0;
                for (int idx = 0; idx < n_ids; ++idx) {
                    if (s_ids[idx] == e) {
                        tmask |= 1ull << (idx / n_used);
                    }
                }
                const int m = __popcll(tmask);
                return crf[e] * (float) (m > 0 ? m : 1);
            };
            for (int i = 1; i < n; ++i) {
                const int32_t k   = s_miss[i];
                const int32_t e   = s_uniq[k];
                const float   s_e = expert_score(e);
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j   = s_uniq[s_miss[j - 1]];
                    const float   s_ej  = expert_score(e_j);
                    if (!(s_ej > s_e || (s_ej == s_e && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
#pragma unroll
            for (int t = 0; t < CUDA_CACHE_SHARE_MAX_TOKENS; ++t) {
                token_zero[t] = 0;
            }
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane0 = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, n_expert_fd, il, s_slot, lane0);
            if (lane0 == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        if (carry != nullptr) {
            dst[3*n_ids + i] = -1;
            dst[4*n_ids + i] = host || copied ? e : -1;
        } else {
            dst[3*n_ids + i] = copied ? s : -1;
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// the copied misses are left to the host too: they are -1 in the plane of the copied slots and the last plane has them,
// so that no node of this ubatch reads their slots and the copies can end at any time before the next lookup
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != st.n_layer ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > CUDA_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    const ggml_tensor * carry = dst->src[7];
    const int32_t       il    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);
    const uint3 n_expert_fd = init_fastdiv_values((uint32_t) st.n_expert);

    const int n_ids = (int) ggml_nelements(ids);
    const int n_threads = n_ids <= 64 ? 64 : CUDA_CACHE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(n_threads), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign_ptx, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, n_expert_fd, il,
        n_ids, (int) ggml_nrows(ids),
        (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4]);
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * __restrict__ fills = fills_ptr;
    const char    * __restrict__ host  = host_ptr;
    char          * __restrict__ dst   = dst_ptr;

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several streaming loads in flight (avoid polluting L2 with host PCIe lines)
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = __ldcs(s4 + i + 0*di);
                const int4 a1 = __ldcs(s4 + i + 1*di);
                const int4 a2 = __ldcs(s4 + i + 2*di);
                const int4 a3 = __ldcs(s4 + i + 3*di);
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = __ldcs(s4 + i);
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// true if the device reads and writes the host memory at its host address
bool ggml_cuda_internal_host_mapped(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
}

bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    return host == nullptr || ggml_cuda_internal_host_mapped(host);
}


// stream dst waits for the work that stream src got so far
void ggml_cuda_internal_cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

cudaStream_t ggml_cuda_internal_cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        if (i == CUDA_CACHE_FILL_STREAMS + 1) {
            int low_prio = 0, high_prio = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
            CUDA_CHECK(cudaStreamCreateWithPriority(&as.streams[i], cudaStreamNonBlocking, high_prio));
        } else {
            CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
        }
    }
    return as.streams[i];
}

void ggml_cuda_internal_cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        ggml_cuda_internal_cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    cudaStream_t side = ggml_cuda_internal_cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    ggml_cuda_internal_cache_stream_wait(as, side, ctx.stream());

    // a copy to the rows of an open copy runs after it, on the side streams: the stream of the graph does not wait
    // (the copies of a lookup that leaves its copied misses to the host stay open until the next lookup)
    for (size_t i = 0; i < as.fills.size(); ++i) {
        cudaStream_t open = as.streams[i % CUDA_CACHE_FILL_STREAMS];
        if (open != side && ggml_cuda_internal_cache_overlap(as.fills[i]->src[1], rows)) {
            ggml_cuda_internal_cache_stream_wait(as, side, open);
        }
    }
    as.fills.push_back(dst);

    // the result is the list, in place
    const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_fill, launch_params,
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], (int64_t) rows->nb[dim]);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = ggml_cuda_internal_cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    ggml_cuda_internal_cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

bool ggml_cuda_internal_cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
bool ggml_cuda_internal_cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (ggml_cuda_internal_cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}
