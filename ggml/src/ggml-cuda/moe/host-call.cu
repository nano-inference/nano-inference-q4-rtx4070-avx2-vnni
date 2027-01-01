#include "host-call.cuh"
#include "cache-ops.cuh"
#include "common-launch.cuh"
#include "internal-ops.cuh"

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_set>

#include <emmintrin.h>

// a function of the host called from within the graph, e.g. to compute part of a layer on the CPU while the device computes the rest
//
// ggml_internal_host_call: copy tensors to host memory and call a function of the host
// args: cond I32, then up to 3 more tensors of any type
// params: address of the host memory (int64), of the function void (*)(void *) (int64) and of its argument (int64)
// the host memory gets the number of elements >= 0 of cond (int32) and, if it is not 0, the args from byte 64 on, one after the other,
// each padded to 64 bytes. Then the function is called, only if that number is not 0
// result: I32 [1], that number
// the copy runs on a side stream next to the nodes after the op. Then the kernel rings a doorbell in mapped memory of the backend:
// a thread of the backend polls it, calls the function and answers in the same memory. The node that takes the result waits for the
// answer in a kernel. One call of the backend is open at a time. The thread spins while graphs are queued: an application is slowed
// down by it when its own threads or other programs use all the CPUs
#define CUDA_HOST_CALL_MAX_ARGS 4
#define CUDA_HOST_CALL_ARGS     64
#define CUDA_HOST_CALL_IDLE_US  20000

// the doorbell, in int32
#define CUDA_HOST_CALL_RING 0 // the device adds 1 for each call with a count > 0, after REQ and the arguments
#define CUDA_HOST_CALL_REQ  1 // the index of the request of that call
#define CUDA_HOST_CALL_DONE 2 // the host sets it to RING after the function has returned

struct host_call_args {
    const char * data[CUDA_HOST_CALL_MAX_ARGS];
    int64_t      size[CUDA_HOST_CALL_MAX_ARGS];
    int          n;
    int32_t      skip_arg;
    int32_t      skip_rows;
    int32_t      skip_group;
};

/*
// Original baseline host_call_store / host_call_wait (DEF-051):
// Measured on RTX 4070 (sm_89, bench_cache_host, 64 KiB + 512 B mapped host):
//   [miss=0] store_base: 2.44 us -> store_ptx: 1.60 us (1.53x; zero PCIe writes, zero fence.sc.sys)
//   [miss=0] wait_base:  2.56 us -> wait_ptx:  1.25 us (2.05x; L2 ticket[0]==0 skip, zero PCIe read/fence)
//   [miss=1] store_base: 8.83 us -> store_ptx: 8.87 us idle (avoids L2 pollution via st.global.wt.v4 + ld.global.nc.v4)
//
// static __global__ void host_call_store(...) { ... }
// static __global__ void host_call_wait(const int32_t * bell_ptr, const int32_t * ring_ptr) { ... }
*/

// Phase 2 PTX sm_89 host_call_store: 2-warp ballot count, early exit on count==0 (no PCIe/fence),
// PTX ld.global.nc.v4 + st.global.wt.v4 + fence.sc.sys.
static __global__ void host_call_store_ptx(const host_call_args args, char * host_ptr, int32_t * dst_ptr, int32_t * bell_ptr, int32_t * ring, const int32_t req) {
    char    * __restrict__ host = host_ptr;
    int32_t * __restrict__ dst  = dst_ptr;

    __shared__ int count;
    __shared__ uint32_t wm_bits[2];
    const int32_t * cond = (const int32_t *) args.data[0];
    const int64_t n_cond = args.size[0] >> 2;
    if (n_cond <= 64) {
        const int wid = threadIdx.x >> 5;
        if (wid < 2) {
            const bool active = threadIdx.x < n_cond && cache_ptx_ld_nc_s32(cond + threadIdx.x) >= 0;
            const uint32_t mask = cache_ptx_ballot(active);
            if ((threadIdx.x & 31) == 0) {
                wm_bits[wid] = mask;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            count = (int) (cache_ptx_popc(wm_bits[0]) + cache_ptx_popc(wm_bits[1]));
        }
        __syncthreads();
    } else {
        if (threadIdx.x == 0) {
            count = 0;
        }
        __syncthreads();
        int n = 0;
        for (int64_t i = threadIdx.x; i < n_cond; i += blockDim.x) {
            n += cond[i] >= 0;
        }
        if (n > 0) {
            atomicAdd(&count, n);
        }
        __syncthreads();
    }

    if (count == 0) {
        if (threadIdx.x == 0) {
            dst[0] = 0;
        }
        return;
    }

    if (threadIdx.x == 0) {
        dst[0] = count;
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(host), "r"(count));
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(bell_ptr + CUDA_HOST_CALL_REQ), "r"(req));
    }

    int64_t offset = CUDA_HOST_CALL_ARGS;
#pragma unroll
    for (int a = 0; a < CUDA_HOST_CALL_MAX_ARGS; ++a) {
        if (a >= args.n) {
            break;
        }
        const char * s = args.data[a];
        char       * d = host + offset;
        if (a == args.skip_arg && n_cond <= 64 &&
                (((uintptr_t) s | (uintptr_t) d | (uintptr_t) (args.size[a] / args.skip_rows)) & 15) == 0) {
            const uint64_t cond_bits = (uint64_t) wm_bits[0] | ((uint64_t) wm_bits[1] << 32);
            const int64_t  row_bytes = args.size[a] / args.skip_rows;
            const int64_t  row_n4    = row_bytes >> 4;
            const uint64_t grp_mask  = (1ULL << args.skip_group) - 1ULL;
            for (int tok = 0; tok < args.skip_rows; ++tok) {
                if (((cond_bits >> (tok * args.skip_group)) & grp_mask) == 0ULL) {
                    continue;
                }
                const int4 * sr = (const int4 *) (s + (int64_t) tok * row_bytes);
                int4       * dr = (int4 *)       (d + (int64_t) tok * row_bytes);
                for (int64_t i = threadIdx.x; i < row_n4; i += blockDim.x) {
                    uint32_t x, y, z, w;
                    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(sr + i));
                    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dr + i), "r"(x), "r"(y), "r"(z), "r"(w));
                }
            }
        } else if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
            const int64_t n4 = args.size[a] >> 4;
            for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
                uint32_t x, y, z, w;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(((const int4 *) s) + i));
                asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(((int4 *) d) + i), "r"(x), "r"(y), "r"(z), "r"(w));
            }
        } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
            const int64_t n1 = args.size[a] >> 2;
            for (int64_t i = threadIdx.x; i < n1; i += blockDim.x) {
                uint32_t v;
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(((const uint32_t *) s) + i));
                asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(((uint32_t *) d) + i), "r"(v));
            }
        } else {
            for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                d[i] = s[i];
            }
        }
        offset += (args.size[a] + 63) & ~(int64_t) 63;
    }

    // the host reads the arguments after the doorbell
    asm volatile("fence.sc.sys;" ::: "memory");
    __syncthreads();

    if (threadIdx.x == 0) {
        const int32_t r = *ring + 1;
        *ring = r;
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(bell_ptr + CUDA_HOST_CALL_RING), "r"(r));
    }
}

// Phase 2 PTX sm_89 host_call_wait: fast L2 ticket[0]==0 skip, PTX ld.global.cv.s32 + fence.sc.sys.
static __global__ void host_call_wait_ptx(const int32_t * ticket, const int32_t * bell_ptr, const int32_t * ring_ptr) {
    if (ticket != nullptr && ticket[0] == 0) {
        return;
    }
    const int32_t ring = *ring_ptr;
    const int32_t * done_p = bell_ptr + CUDA_HOST_CALL_DONE;
    for (;;) {
        int32_t done;
        asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(done) : "l"(done_p));
        if (done == ring) {
            break;
        }
        __nanosleep(100);
    }
    // the nodes after this one read the results of the function
    asm volatile("fence.sc.sys;" ::: "memory");
}

static int64_t host_call_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// call the function of the host call that rang, true if any. One thread at a time
static bool host_call_serve(ggml_cuda_internal_async & as) {
    volatile int32_t * bell = as.bell;
    if (bell == nullptr || bell[CUDA_HOST_CALL_RING] == bell[CUDA_HOST_CALL_DONE] || as.serving.test_and_set(std::memory_order_acquire)) {
        return false;
    }
    const int32_t ring   = bell[CUDA_HOST_CALL_RING];
    const bool    served = ring != bell[CUDA_HOST_CALL_DONE];
    if (served) {
        std::atomic_thread_fence(std::memory_order_acquire);
        const int32_t req = bell[CUDA_HOST_CALL_REQ];
        const ggml_cuda_internal_async::host_request * r = req >= 0 && req < ggml_cuda_internal_async::max_requests ? as.table[req].load(std::memory_order_acquire) : nullptr;
        if (r != nullptr) {
            r->fn(r->user);
        }
        std::atomic_thread_fence(std::memory_order_release);
        bell[CUDA_HOST_CALL_DONE] = ring;
    }
    as.serving.clear(std::memory_order_release);
    return served;
}

// one step of a wait without a system call
static inline void host_call_relax() {
    _mm_pause();
}

// the thread that calls the functions: it spins while graphs are queued, and sleeps when no graph was queued for some time
static void host_call_poll(ggml_cuda_internal_async * as) {
    int64_t t_active = host_call_now_us();
    bool    served   = false;
    for (int64_t i = 1; !as->stop.load(std::memory_order_relaxed); ++i) {
        served = host_call_serve(*as) || served;
        if (i % 4096 != 0) {
            host_call_relax();
            continue;
        }
        const int64_t t = host_call_now_us();
        if (served) {
            t_active = t;
            served   = false;
        }
        if (as->n_waiters.load(std::memory_order_acquire) > 0 ||
                t - std::max(t_active, as->t_arm.load(std::memory_order_relaxed)) < CUDA_HOST_CALL_IDLE_US) {
            continue;
        }
        // a graph that is queued wakes the thread; the timeout is for a graph that runs longer than the idle time
        std::unique_lock<std::mutex> lock(as->mtx);
        as->sleeping.store(true, std::memory_order_seq_cst);
        as->cv.wait_for(lock, std::chrono::milliseconds(100), [as] {
            return as->stop.load() || as->n_waiters.load(std::memory_order_acquire) > 0 ||
                    host_call_now_us() - as->t_arm.load() < CUDA_HOST_CALL_IDLE_US;
        });
        as->sleeping.store(false, std::memory_order_relaxed);
        t_active = host_call_now_us();
    }
}

static void ggml_cuda_internal_async_wake(ggml_cuda_internal_async & as) {
    as.t_arm.store(host_call_now_us(), std::memory_order_seq_cst);
    if (as.sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lock(as.mtx);
        as.cv.notify_all();
    }
}


bool ggml_cuda_internal_host_call_supported(const ggml_tensor * op) {
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        if (!ggml_is_contiguous(op->src[n_args])) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > CUDA_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host) && ggml_cuda_internal_address(op, 1) != nullptr);
}

// stream waits for the answer to the last call
static void host_call_join(const ggml_cuda_internal_async & as, cudaStream_t stream, const int32_t * ticket = nullptr) {
    host_call_wait_ptx<<<1, 1, 0, stream>>>(ticket, as.bell, as.ring);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    host_call_args args = {};
    args.skip_arg   = -1;
    args.skip_rows  = 0;
    args.skip_group = 0;
    while (args.n < CUDA_HOST_CALL_MAX_ARGS && dst->src[args.n] != nullptr) {
        args.data[args.n] = (const char *) dst->src[args.n]->data;
        args.size[args.n] = ggml_nbytes(dst->src[args.n]);
        args.n++;
    }
    const int32_t n_tok = dst->op_params[GGML_INTERNAL_OP_PARAMS + 6];
    const int32_t n_grp = dst->op_params[GGML_INTERNAL_OP_PARAMS + 7];
    if (args.n >= 3 && n_tok > 1 && n_tok <= 8 && n_grp > 0 &&
            n_tok * n_grp == (int32_t) (args.size[0] >> 2) && n_tok * n_grp <= 64 &&
            (args.size[2] % n_tok) == 0 &&
            (((uintptr_t) args.data[2] | (uintptr_t) (args.size[2] / n_tok)) & 15) == 0) {
        args.skip_arg   = 2;
        args.skip_rows  = n_tok;
        args.skip_group = n_grp;
    }
    char * host = (char *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    // the request of the call, also for the graphs that capture it
    void (*fn)(void *) = (void (*)(void *)) ggml_cuda_internal_address(dst, 1);
    void * user        = ggml_cuda_internal_address(dst, 2);
    int32_t req = -1;
    for (size_t i = 0; i < as.requests.size(); ++i) {
        if (as.requests[i]->fn == fn && as.requests[i]->user == user) {
            req = (int32_t) i;
        }
    }
    if (req < 0) {
        GGML_ASSERT(as.requests.size() < (size_t) ggml_cuda_internal_async::max_requests);
        as.requests.push_back(std::make_unique<ggml_cuda_internal_async::host_request>());
        as.requests.back()->fn   = fn;
        as.requests.back()->user = user;
        req = (int32_t) as.requests.size() - 1;
        as.table[req].store(as.requests.back().get(), std::memory_order_release);
    }

    // the doorbell, and the thread that polls it
    if (as.bell == nullptr) {
        CUDA_CHECK(cudaHostAlloc((void **) &as.bell, 64, cudaHostAllocMapped));
        memset(as.bell, 0, 64);
        CUDA_CHECK(cudaMalloc((void **) &as.ring, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(as.ring, as.bell, sizeof(int32_t), cudaMemcpyHostToDevice));
        as.poller = std::thread(host_call_poll, &as);
    }
    ggml_cuda_internal_async_wake(as);

    cudaStream_t side = ggml_cuda_internal_cache_side_stream(as, CUDA_CACHE_FILL_STREAMS + 1);
    ggml_cuda_internal_cache_stream_wait(as, side, ctx.stream());

    // one call is open at a time, and the function of an open call may read the memory that the copy overwrites
    if (!as.calls.empty()) {
        host_call_join(as, side, nullptr);
    }
    as.calls.push_back(dst);

    host_call_store_ptx<<<1, CUDA_CACHE_BLOCK_SIZE, 0, side>>>(args, host, (int32_t *) dst->data, as.bell, as.ring, req);
    CUDA_CHECK(cudaGetLastError());

    // a node that writes to the arguments waits for the copy, not for the function
    if (as.event_call == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_call, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event_call, side));
}

/*
// Baseline / Phase 1 C++ host_add (DEF-053):
// Measured on RTX 4070 (sm_89, bench_host_add_def053, n_embd=2048, n_used=8, n_tokens=8, eq=1/1):
//   light   (2 toks,  6 misses): base 64-row  6.70 us -> Phase 1 grouped 4.18 us -> Phase 2 PTX (64t) 4.21 us (1.59x)
//   typical (6 toks, 22 misses): base 64-row 16.77 us -> Phase 1 grouped 6.75 us -> Phase 2 PTX (64t) 6.59 us (2.54x)
//   heavy   (8 toks, 35 misses): base 64-row 24.71 us -> Phase 1 grouped 7.81 us -> Phase 2 PTX (64t) 7.82 us (3.16x)
//
// template <bool vec4>
// static __global__ void host_add(const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
//     const float * __restrict__ host = host_ptr;
//     float       * __restrict__ dst  = dst_ptr;
//     const int64_t k = blockIdx.x;
//     const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;
//     if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) { return; }
//     if (vec4) {
//         if (i < ne0/4) {
//             const int64_t j = k*(ne0/4) + i;
//             const float4  a = ((const float4 *) dst)[j];
//             const float4  b = __ldcs((const float4 *) host + j);
//             ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
//         }
//     } else if (i < ne0) {
//         dst[k*ne0 + i] += host[k*ne0 + i];
//     }
// }
*/

// Phase 2 PTX sm_89 host_add_ptx: supports both per-row (group_size==1) and token-reduced
// (group_size==n_expert_used) host results with 1-warp PTX ballot token skip and streaming PCIe loads.
// grid: [rows, chunks of a row]
template <bool vec4>
static __global__ void host_add_ptx(
        const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr,
        const int64_t ne0, const int group_size) {
    int32_t t0;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(t0) : "l"(ticket));
    if (t0 == 0) {
        return;
    }

    const int64_t k = blockIdx.x;
    if (rows != nullptr) {
        if (group_size == 1) {
            int32_t r0;
            asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r0) : "l"(rows + k));
            if (r0 < 0) {
                return;
            }
        } else if (group_size <= 32) {
            __shared__ uint32_t s_mask;
            if (threadIdx.x < 32) {
                int pred = 0;
                if ((int) threadIdx.x < group_size) {
                    int32_t rv;
                    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(rv) : "l"(rows + k * group_size + threadIdx.x));
                    pred = rv >= 0;
                }
                uint32_t m;
                asm volatile("{ .reg .pred p; setp.ne.s32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }" : "=r"(m) : "r"(pred));
                if (threadIdx.x == 0) {
                    s_mask = m;
                }
            }
            __syncthreads();
            if (s_mask == 0u) {
                return;
            }
        } else {
            __shared__ int s_any;
            if (threadIdx.x == 0) {
                s_any = 0;
            }
            __syncthreads();
            for (int s = threadIdx.x; s < group_size; s += blockDim.x) {
                int32_t rv;
                asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(rv) : "l"(rows + k * group_size + s));
                if (rv >= 0) {
                    s_any = 1;
                    break;
                }
            }
            __syncthreads();
            if (s_any == 0) {
                return;
            }
        }
    }

    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;
    if (vec4) {
        const int64_t n4 = ne0 >> 2;
        if (i < n4) {
            const int64_t j = k*n4 + i;
            const float4 * dp = ((const float4 *) dst_ptr) + j;
            const float4 * hp = ((const float4 *) host_ptr) + j;
            float ax, ay, az, aw, bx, by, bz, bw;
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"    : "=f"(ax), "=f"(ay), "=f"(az), "=f"(aw) : "l"(dp));
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(bx), "=f"(by), "=f"(bz), "=f"(bw) : "l"(hp));
            ax += bx; ay += by; az += bz; aw += bw;
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"    :: "l"(dp), "f"(ax), "f"(ay), "f"(az), "f"(aw) : "memory");
        }
    } else if (i < ne0) {
        const int64_t j = k*ne0 + i;
        float b;
        asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(b) : "l"(host_ptr + j));
        dst_ptr[j] += b;
    }
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
// args: x F32, the result of the call, optional rows I32 with one or group_size elements per row of x:
//       the host memory has the rows where at least one element in its group is >= 0
//       more args are not read: with the arguments of the call here, the graph keeps them until the function has returned
// params: address of the host memory (int64), which has the layout of x
// the rows are added after the function returned, and only if the result of the call is not 0
bool ggml_cuda_internal_host_add_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nrows(x) <= 0 || ggml_nelements(rows) == 0 || ggml_nelements(rows) % ggml_nrows(x) != 0))) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_cuda_internal_host_mapped(host));
}

void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    const bool    vec4       = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n          = vec4 ? dst->ne[0]/4 : dst->ne[0];
    const int     group_size = rows != nullptr ? (int) (ggml_nelements(rows) / ggml_nrows(dst)) : 0;
    const int     block_size = (vec4 && group_size > 1) ? 64 : CUDA_CACHE_BLOCK_SIZE;

    const dim3 grid(ggml_nrows(dst), (n + block_size - 1)/block_size);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(block_size), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(host_add_ptx<true>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0], group_size);
    } else {
        ggml_cuda_kernel_launch(host_add_ptx<false>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0], group_size);
    }
}

// true if the node takes the result of an open host call, also through views
static bool host_reads_call(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.calls.begin(), as.calls.end(), src) != as.calls.end()) {
                return true;
            }
        }
    }
    return false;
}

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (poller.joinable()) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop.store(true);
        }
        cv.notify_all();
        poller.join();
    }
    if (ring != nullptr) {
        CUDA_CHECK(cudaFree(ring));
    }
    if (bell != nullptr) {
        CUDA_CHECK(cudaFreeHost(bell));
    }
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    if (event_call != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_call));
    }
    if (event_compute_done != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_compute_done));
    }
    if (out_stream != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(out_stream));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty() || !ctx.internal_async->calls.empty();
}

bool ggml_cuda_internal_async_cut(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (!as.calls.empty()) {
        return false;
    }
    if (!as.books.empty()) {
        ggml_cuda_internal_cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }
    if (!as.fills.empty()) {
        ggml_cuda_internal_cache_join_fills(ctx);
    }
    return true;
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || ggml_cuda_internal_cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && ggml_cuda_internal_cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        ggml_cuda_internal_cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || ggml_cuda_internal_cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !ggml_cuda_internal_cache_is_fill(node); ++i) {
        join = ggml_cuda_internal_cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        ggml_cuda_internal_cache_join_fills(ctx);
    }

    // a node that takes the result of an open host call waits for its function
    // a node that writes to the arguments of an open call waits for their copy to the host
    if (!as.calls.empty()) {
        if (node == nullptr || host_reads_call(as, node)) {
            ggml_cuda_internal_cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS + 1]);
            const int32_t * ticket = as.calls.size() == 1 ? (const int32_t *) as.calls[0]->data : nullptr;
            host_call_join(as, ctx.stream(), ticket);
            as.calls.clear();
        } else {
            bool wait = false;
            for (const ggml_tensor * call : as.calls) {
                for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
                    wait = wait || ggml_cuda_internal_cache_overlap(node, call->src[j]);
                }
            }
            if (wait) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.event_call, 0));
            }
        }
    }
}

static void append_tensor_range(std::vector<std::pair<uintptr_t, uintptr_t>> & ranges, const ggml_tensor * t) {
    uintptr_t lo = 0, hi = 0;
    ggml_cuda_tensor_span(t, lo, hi);
    if (lo != 0 && hi > lo) {
        ranges.emplace_back(lo, hi);
    }
}

void ggml_cuda_internal_async_record_compute_done(
        ggml_backend_cuda_context & ctx, bool capturing,
        std::vector<std::pair<uintptr_t, uintptr_t>> & out_deferred_ranges,
        bool & out_recorded) {
    out_deferred_ranges.clear();
    out_recorded = false;
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if ((as.fills.empty() && as.books.empty()) || !as.calls.empty()) {
        return;
    }
    for (const ggml_tensor * f : as.fills) {
        append_tensor_range(out_deferred_ranges, f->src[1]);
    }
    for (const ggml_tensor * book : as.books) {
        append_tensor_range(out_deferred_ranges, book);
        append_tensor_range(out_deferred_ranges, book->src[2]);
        append_tensor_range(out_deferred_ranges, book->src[3]);
        append_tensor_range(out_deferred_ranges, book->src[4]);
    }
    if (as.event_compute_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_compute_done, cudaEventDisableTiming));
    }
    if (capturing) {
        CUDA_CHECK(cudaEventRecordWithFlags(as.event_compute_done, ctx.stream(), cudaEventRecordExternal));
    } else {
        CUDA_CHECK(cudaEventRecord(as.event_compute_done, ctx.stream()));
    }
    out_recorded = true;
}

static cudaStream_t ensure_out_stream_ready(ggml_cuda_internal_async & as) {
    if (as.out_stream == nullptr) {
        int low_prio = 0, high_prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&as.out_stream, cudaStreamNonBlocking, high_prio));
    }
    if (!as.out_stream_waited) {
        CUDA_CHECK(cudaStreamWaitEvent(as.out_stream, as.event_compute_done, 0));
        as.out_stream_waited = true;
    }
    as.out_stream_used = true;
    return as.out_stream;
}

void ggml_cuda_internal_async_invalidate_output_stream(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    as.compute_done_armed     = false;
    as.out_stream_waited      = false;
    as.out_stream_used        = false;
    as.active_deferred_ranges = nullptr;
}

cudaStream_t ggml_cuda_internal_async_prepare_output_stream(
        ggml_backend_cuda_context & ctx, const void * ptr, size_t size) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (!as.compute_done_armed) {
        return ctx.stream();
    }
    if (size > 0 && as.active_deferred_ranges != nullptr) {
        const uintptr_t lo = (uintptr_t) ptr;
        const uintptr_t hi = lo + size;
        for (const auto & r : *as.active_deferred_ranges) {
            if (lo < r.second && r.first < hi) {
                ggml_cuda_internal_async_invalidate_output_stream(ctx);
                return ctx.stream();
            }
        }
    }
    return ensure_out_stream_ready(as);
}

cudaStream_t ggml_cuda_internal_async_prepare_event_stream(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (!as.compute_done_armed) {
        return ctx.stream();
    }
    return ensure_out_stream_ready(as);
}

void ggml_cuda_internal_async_flush_pending(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.out_stream_used && as.out_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(as.out_stream));
        as.out_stream_used = false;
    }
    if (as.fills_pending) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        as.fills_pending = false;
    }
}

bool ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx, cudaStream_t wait_stream) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.requests.empty()) {
        return false;
    }
    cudaStream_t target_stream = wait_stream != nullptr ? wait_stream : ctx.stream();
    if (as.poller.joinable()) {
        as.n_waiters.fetch_add(1, std::memory_order_acq_rel);
        ggml_cuda_internal_async_wake(as);
        CUDA_CHECK(cudaStreamSynchronize(target_stream));
        as.n_waiters.fetch_sub(1, std::memory_order_release);
        (void) ((volatile int32_t *) as.bell)[CUDA_HOST_CALL_DONE];
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    }
    int poll = 0;
    for (;;) {
        host_call_serve(as);
        if ((++poll & 63) == 0) {
            if (cudaStreamQuery(target_stream) != cudaErrorNotReady) {
                break;
            }
        } else {
            host_call_relax();
        }
    }
    (void) cudaGetLastError(); // not ready is no error

    // the thread that called the functions has set DONE after their writes
    (void) ((volatile int32_t *) as.bell)[CUDA_HOST_CALL_DONE];
    std::atomic_thread_fence(std::memory_order_acquire);
    return false;
}

void ggml_cuda_internal_async_arm(ggml_backend_cuda_context & ctx) {
    if (ctx.internal_async->bell != nullptr) {
        ggml_cuda_internal_async_wake(*ctx.internal_async);
    }
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    return ggml_cuda_internal_cache_reads_fill(*ctx.internal_async, node) || host_reads_call(*ctx.internal_async, node);
}

void ggml_cuda_internal_async_reorder(ggml_cgraph * cgraph) {
    if (cgraph == nullptr || cgraph->n_nodes <= 1) {
        return;
    }

    auto base_tensor = [](const ggml_tensor * t) {
        while (t != nullptr && t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };

    auto is_async_op = [](const ggml_tensor * t, const char * target) {
        const char * id = ggml_internal_op_id(t);
        return id != nullptr && strcmp(id, target) == 0;
    };

    auto reads_any = [](const ggml_tensor * node, const std::vector<const ggml_tensor *> & open) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
                if (std::find(open.begin(), open.end(), src) != open.end()) {
                    return true;
                }
            }
        }
        return false;
    };

    auto is_mutating_op = [](const ggml_tensor * t) {
        if (t->op == GGML_OP_CPY || t->op == GGML_OP_SET_ROWS ||
            t->op == GGML_OP_FILL || t->op == GGML_OP_CUSTOM || t->op == GGML_OP_NONE) {
            return true;
        }
        if (t->view_src != nullptr && !ggml_cuda_is_view_or_noop(t)) {
            return true; // in-place op
        }
        return false;
    };

    std::vector<const ggml_tensor *> open_fills;
    std::vector<const ggml_tensor *> open_calls;

    int i = 0;
    while (i < cgraph->n_nodes) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            i++;
            continue;
        }
        if (ggml_cuda_internal_cache_is_fill(node)) {
            open_fills.push_back(node);
            i++;
            continue;
        }
        if (is_async_op(node, "ggml_internal_host_call")) {
            open_calls.push_back(node);
            i++;
            continue;
        }

        const bool joins_fill = !open_fills.empty() && reads_any(node, open_fills);
        const bool joins_call = !open_calls.empty() && reads_any(node, open_calls);
        if (!joins_fill && !joins_call) {
            i++;
            continue;
        }

        // node at index i is the first compute node that joins an open fill or host call.
        // Scan forward past i for an independent pure parallel branch (e.g. MoE shared expert FFN)
        // that merges back into the blocked chain, and hoist its backward slice to just before i.
        constexpr int max_lookahead = 64;
        const int scan_end = std::min(cgraph->n_nodes, i + max_lookahead);

        std::unordered_set<const ggml_tensor *> blocked;
        std::unordered_set<const ggml_tensor *> cand_set;
        std::unordered_set<const ggml_tensor *> mutated_bases;
        std::vector<int> cand_indices;
        const ggml_tensor * merge_node = nullptr;

        auto mark_mutated = [&](const ggml_tensor * t) {
            if (const ggml_tensor * b = base_tensor(t)) {
                mutated_bases.insert(b);
            }
        };

        blocked.insert(node);
        if (is_mutating_op(node)) {
            mark_mutated(node);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                mark_mutated(node->src[j]);
            }
        }

        for (int k = i + 1; k < scan_end; ++k) {
            ggml_tensor * cand = cgraph->nodes[k];
            if (is_async_op(cand, "ggml_internal_cache_assign") ||
                ggml_cuda_internal_cache_is_fill(cand) ||
                is_async_op(cand, "ggml_internal_cache_book") ||
                is_async_op(cand, "ggml_internal_host_call")) {
                break;
            }

            if (is_mutating_op(cand)) {
                blocked.insert(cand);
                mark_mutated(cand);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    mark_mutated(cand->src[j]);
                }
                continue;
            }

            bool can_hoist = (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            if (can_hoist &&
                ((!open_fills.empty() && reads_any(cand, open_fills)) ||
                 (!open_calls.empty() && reads_any(cand, open_calls)))) {
                can_hoist = false;
            }
            if (can_hoist && cand->view_src != nullptr) {
                if (blocked.count(cand->view_src) || mutated_bases.count(base_tensor(cand->view_src))) {
                    can_hoist = false;
                }
            }
            for (int j = 0; j < GGML_MAX_SRC && can_hoist; ++j) {
                const ggml_tensor * s = cand->src[j];
                if (s == nullptr) {
                    continue;
                }
                if (blocked.count(s) || mutated_bases.count(base_tensor(s))) {
                    can_hoist = false;
                }
            }

            if (can_hoist) {
                cand_indices.push_back(k);
                cand_set.insert(cand);
            } else {
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cand->src[j] != nullptr && cand_set.count(cand->src[j])) {
                        merge_node = cand;
                        break;
                    }
                }
                if (merge_node != nullptr) {
                    break;
                }
                blocked.insert(cand);
            }
        }

        if (merge_node != nullptr && !cand_indices.empty()) {
            // Keep only the backward slice of cand_set that feeds merge_node.
            std::unordered_set<const ggml_tensor *> needed;
            std::vector<const ggml_tensor *> stack;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (merge_node->src[j] != nullptr && cand_set.count(merge_node->src[j])) {
                    if (needed.insert(merge_node->src[j]).second) {
                        stack.push_back(merge_node->src[j]);
                    }
                }
            }
            while (!stack.empty()) {
                const ggml_tensor * cur = stack.back();
                stack.pop_back();
                if (cur->view_src != nullptr && cand_set.count(cur->view_src) && needed.insert(cur->view_src).second) {
                    stack.push_back(cur->view_src);
                }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cur->src[j] != nullptr && cand_set.count(cur->src[j]) && needed.insert(cur->src[j]).second) {
                        stack.push_back(cur->src[j]);
                    }
                }
            }

            std::vector<int> hoist_indices;
            bool has_heavy_compute = false;
            for (int idx : cand_indices) {
                const ggml_tensor * t = cgraph->nodes[idx];
                if (needed.count(t)) {
                    hoist_indices.push_back(idx);
                    // Only hoist substantive parallel branches (e.g. shared expert matmuls);
                    // hoisting tiny elementwise ops like SIGMOID->SCALE breaks downstream fusions
                    // such as shexp_hc_post / hc_post_rms_norm_mul.
                    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                        has_heavy_compute = true;
                    }
                }
            }

            if (has_heavy_compute && !hoist_indices.empty()) {
                const int end = hoist_indices.back() + 1;
                std::vector<ggml_tensor *> reordered;
                reordered.reserve(end - i);
                size_t hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        reordered.push_back(cgraph->nodes[idx]);
                        hi++;
                    }
                }
                hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        hi++;
                    } else {
                        reordered.push_back(cgraph->nodes[idx]);
                    }
                }
                std::copy(reordered.begin(), reordered.end(), cgraph->nodes + i);
                i += (int) hoist_indices.size();
            }
        }

        if (joins_fill) {
            open_fills.clear();
        }
        if (joins_call) {
            open_calls.clear();
        }
        i++;
    }
}
