#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "quants.h"
#include "vec.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <immintrin.h>
#    include "moe-fast-x86.h"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

// CPU backend - backend (stream)

struct ggml_backend_cpu_context {
    int                 n_threads;
    ggml_threadpool_t   threadpool;

    uint8_t *           work_data;
    size_t              work_size;

    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    bool                use_ref;  // use reference implementation
};

static const char * ggml_backend_cpu_get_name(ggml_backend_t backend) {
    return "CPU";

    GGML_UNUSED(backend);
}

static void ggml_backend_cpu_free(ggml_backend_t backend) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;
    delete[] cpu_ctx->work_data;
    delete cpu_ctx;
    delete backend;
}

struct ggml_backend_plan_cpu {
    struct ggml_cplan cplan;
    struct ggml_cgraph cgraph;
};

static ggml_backend_graph_plan_t ggml_backend_cpu_graph_plan_create(ggml_backend_t backend, const struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    struct ggml_backend_plan_cpu * cpu_plan = new ggml_backend_plan_cpu;

    cpu_plan->cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
    cpu_plan->cgraph = *cgraph; // FIXME: deep copy

    if (cpu_plan->cplan.work_size > 0) {
        cpu_plan->cplan.work_data = new uint8_t[cpu_plan->cplan.work_size];
        if (cpu_plan->cplan.work_data == NULL) {
            delete cpu_plan;
            return NULL;
        }
    }

    cpu_plan->cplan.abort_callback      = cpu_ctx->abort_callback;
    cpu_plan->cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cpu_plan->cplan.use_ref             = cpu_ctx->use_ref;

    return cpu_plan;
}

static void ggml_backend_cpu_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    delete[] cpu_plan->cplan.work_data;
    delete cpu_plan;

    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_cpu_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    return ggml_graph_compute(&cpu_plan->cgraph, &cpu_plan->cplan);

    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_cpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    struct ggml_cplan cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);

    if (cpu_ctx->work_size < cplan.work_size) {
        delete[] cpu_ctx->work_data;
        cpu_ctx->work_data = new uint8_t[cplan.work_size];
        if (cpu_ctx->work_data == NULL) {
            cpu_ctx->work_size = 0;
            return GGML_STATUS_ALLOC_FAILED;
        }
        cpu_ctx->work_size = cplan.work_size;
    }
    cplan.work_data = (uint8_t *)cpu_ctx->work_data;

    cplan.abort_callback      = cpu_ctx->abort_callback;
    cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cplan.use_ref             = cpu_ctx->use_ref;

    return ggml_graph_compute(cgraph, &cplan);
}

static const struct ggml_backend_i ggml_backend_cpu_i = {
    /* .get_name                = */ ggml_backend_cpu_get_name,
    /* .free                    = */ ggml_backend_cpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ ggml_backend_cpu_graph_plan_create,
    /* .graph_plan_free         = */ ggml_backend_cpu_graph_plan_free,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ ggml_backend_cpu_graph_plan_compute,
    /* .graph_compute           = */ ggml_backend_cpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_cpu_guid(void) {
    static ggml_guid guid = { 0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc, 0xfc, 0x89 };
    return &guid;
}

ggml_backend_t ggml_backend_cpu_init(void) {
    // initialize CPU backend now to avoid slowing the first graph computation
    ggml_cpu_init();

    struct ggml_backend_cpu_context * ctx = new ggml_backend_cpu_context;
    if (ctx == NULL) {
        return NULL;
    }

    ctx->n_threads           = GGML_DEFAULT_N_THREADS;
    ctx->threadpool          = NULL;
    ctx->work_data           = NULL;
    ctx->work_size           = 0;
    ctx->abort_callback      = NULL;
    ctx->abort_callback_data = NULL;
    ctx->use_ref             = false;

    ggml_backend_t cpu_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cpu_guid(),
        /* .iface   = */ ggml_backend_cpu_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ ctx,
    };

    if (cpu_backend == NULL) {
        delete ctx;
        return NULL;
    }

    return cpu_backend;
}

static bool ggml_backend_is_cpu(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cpu_guid());
}

void ggml_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->n_threads = n_threads;
}

void ggml_backend_cpu_set_threadpool(ggml_backend_t backend_cpu, ggml_threadpool_t threadpool) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;

    if (ctx->threadpool && ctx->threadpool != threadpool) {
        // already had a different threadpool, pause/suspend it before switching
        ggml_threadpool_pause(ctx->threadpool);
    }
    ctx->threadpool = threadpool;
}

void ggml_backend_cpu_set_abort_callback(ggml_backend_t backend_cpu, ggml_abort_callback abort_callback, void * abort_callback_data) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void ggml_backend_cpu_set_use_ref(ggml_backend_t backend_cpu, bool use_ref) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->use_ref = use_ref;
}

// CPU backend - device

struct ggml_backend_cpu_device_context {
    std::string description = "CPU";

    ggml_backend_cpu_device_context() {
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), f)) {
                if (strncmp(buf, "model name", 10) == 0) {
                    char * p = strchr(buf, ':');
                    if (p) {
                        p++;
                        while (std::isspace(*p)) {
                            p++;
                        }
                        while (std::isspace(p[strlen(p) - 1])) {
                            p[strlen(p) - 1] = '\0';
                        }
                        description = p;
                        break;
                    }
                }
            }
            fclose(f);
        }
    }
};

static const char * ggml_backend_cpu_device_get_name(ggml_backend_dev_t dev) {
    return "CPU";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_cpu_device_get_description(ggml_backend_dev_t dev) {
    struct ggml_backend_cpu_device_context * ctx = (struct ggml_backend_cpu_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_cpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    *total = pages * page_size;

    // "free" system memory is ill-defined, for practical purposes assume that all of it is free:
    *free = *total;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_cpu_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_cpu_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_cpu_device_get_name(dev);
    props->description = ggml_backend_cpu_device_get_description(dev);
    props->type        = ggml_backend_cpu_device_get_type(dev);
    ggml_backend_cpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_cpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_cpu_init();

    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_cpu_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);

    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_cpu_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F64:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
            return true;
        default:
            return false;
    }
}

static bool ggml_backend_cpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {
        return true;
    }

    if (!ggml_cpu_type_supported(op->type)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
        if (!ggml_cpu_type_supported(op->src[i]->type)) {
            return false;
        }
    }

    switch (op->op) {
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && (!ggml_flash_attn_ext_has_bias(op) || ggml_flash_attn_ext_bias_is_indexed(op));
        case GGML_OP_CUSTOM: {
            const char * id = ggml_internal_op_id(op);
            return id == NULL || ggml_cpu_internal_op_supported(id);
        }
        case GGML_OP_CPY:
        case GGML_OP_SET_ROWS:
            return ggml_get_type_traits_cpu(op->type)->from_float != NULL || op->type == src0->type;
        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            if (ggml_get_type_traits_cpu(src0->type)->vec_dot == NULL) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
                // the hinted matmul is an FWHT of src1 for every src0 type, which reads F32 or F16 only;
                // with use_ref it takes the general path instead, so src1 has to pass the check below too
                return false;
            }
            // F16 in src1 is widened into the F32 work buffer, BF16 is widened or converted to vec_dot_type
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type ||
                   (src1->type == GGML_TYPE_F16 && ggml_get_type_traits_cpu(src0->type)->vec_dot_type == GGML_TYPE_F32);
        case GGML_OP_MUL_MAT_ID:
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            if (ggml_get_type_traits_cpu(src0->type)->vec_dot == NULL) {
                return false;
            }
            // src1 is converted to vec_dot_type from F32 or BF16 only
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type;
        case GGML_OP_CONV_2D_DW:
            // the kernel is F32, F16 or BF16, the input is read as F32
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_IM2COL:
            // the result type picks the kernel, and only the F16 one reads an F16 input
            return (op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) ||
                   (op->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16)) ||
                   (op->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            // a BF16 src1 only with a BF16 src0 and result (no F32 + BF16 kernel yet, e.g. for a residual add)
            return src1->type != GGML_TYPE_BF16 || (src0->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16);
        case GGML_OP_RMS_NORM:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && op->type == src0->type;
        case GGML_OP_SSM_CONV:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && op->type == src0->type &&
                   src1->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_ARGMAX:
        case GGML_OP_PAD:
            // the kernels take an F32 src0 only
            return src0->type == GGML_TYPE_F32;
        case GGML_OP_ADD_ID:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32;
        default:
            return true;
    }
}

static bool ggml_backend_cpu_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);
    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_cpu_device_i = {
    /* .get_name             = */ ggml_backend_cpu_device_get_name,
    /* .get_description      = */ ggml_backend_cpu_device_get_description,
    /* .get_memory           = */ ggml_backend_cpu_device_get_memory,
    /* .get_type             = */ ggml_backend_cpu_device_get_type,
    /* .get_props            = */ ggml_backend_cpu_device_get_props,
    /* .init_backend         = */ ggml_backend_cpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_cpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_cpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_cpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_cpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// CPU backend - backend (reg)

static const char * ggml_backend_cpu_reg_get_name(ggml_backend_reg_t reg) {
    return "CPU";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_cpu_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_cpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_cpu_device_context ctx;
    static ggml_backend_device ggml_backend_cpu_device = {
        /* .iface   = */ ggml_backend_cpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ &ctx,
    };

    return &ggml_backend_cpu_device;
}

// This is intended to replace the the ggml_cpu_has_* functions when loading the CPU backend dynamically,
// and additionally to allow other backends to expose their own list of features that applications can query using the same API
static ggml_backend_feature * ggml_backend_cpu_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        ggml_cpu_init();

        std::vector<ggml_backend_feature> features;
        if (ggml_cpu_has_sse3()) {
            features.push_back({ "SSE3", "1" });
        }
        if (ggml_cpu_has_ssse3()) {
            features.push_back({ "SSSE3", "1" });
        }
        if (ggml_cpu_has_avx()) {
            features.push_back({ "AVX", "1" });
        }
        if (ggml_cpu_has_avx_vnni()) {
            features.push_back({ "AVX_VNNI", "1" });
        }
        if (ggml_cpu_has_avx2()) {
            features.push_back({ "AVX2", "1" });
        }
        if (ggml_cpu_has_f16c()) {
            features.push_back({ "F16C", "1" });
        }
        if (ggml_cpu_has_fma()) {
            features.push_back({ "FMA", "1" });
        }
        if (ggml_cpu_has_bmi2()) {
            features.push_back({ "BMI2", "1" });
        }
        features.push_back({ "OPENMP", "1" });

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static constexpr int MOE_FAST_MAX_TOKENS = 8;
static constexpr int MOE_FAST_MAX_ITEMS  = 64;     // (token, expert) pairs of one call
static constexpr int MOE_FAST_SPIN       = 100000; // polls before a worker sleeps
static constexpr int MOE_FAST_SWIGLU_N   = 8;      // the SIMD width of ggml_vec_swiglu_f32
static constexpr int MOE_FAST_CHUNK      = 64*1024; // bytes of weights that a thread takes at a time

static inline void moe_fast_relax() {
    _mm_pause();
}

struct moe_fast_topology {
    std::vector<std::vector<int>> cores; // the CPUs of each fast core
};

static moe_fast_topology moe_fast_detect_topology() {
    moe_fast_topology topo;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::vector<int> allowed;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &mask)) {
                allowed.push_back(c);
            }
        }
    }
    if (allowed.empty()) {
        return topo;
    }
    struct core_info {
        int primary = -1;
        long max_freq = 0;
        std::vector<int> cpus;
    };
    std::vector<core_info> cores;
    for (int c : allowed) {
        int first_sib = c;
        {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            int v = -1;
            if (f >> v) {
                first_sib = v;
            }
        }
        long freq = 0;
        {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq");
            f >> freq;
        }
        auto it = std::find_if(cores.begin(), cores.end(), [&](const core_info & ci) { return ci.primary == first_sib; });
        if (it == cores.end()) {
            cores.push_back({ first_sib, freq, { c } });
        } else {
            it->cpus.push_back(c);
            if (freq > it->max_freq) {
                it->max_freq = freq;
            }
        }
    }
    std::stable_sort(cores.begin(), cores.end(), [](const core_info & a, const core_info & b) {
        return a.max_freq > b.max_freq;
    });
    const auto is_slow = [&](const core_info & ci) { return ci.max_freq*10 < cores[0].max_freq*9; };
    // the slow cores too, each worker free to use all of them: 26.28 ms per round instead of 25.49 at 190k tokens,
    // better on a free machine, worse when other programs run (i5-12600K, see docs/defects/DEF-032.md)
    // std::vector<int> slow;
    // for (const auto & ci : cores) {
    //     if (is_slow(ci)) {
    //         slow.insert(slow.end(), ci.cpus.begin(), ci.cpus.end());
    //     }
    // }
    // for (const auto & ci : cores) {
    //     topo.cores.push_back(is_slow(ci) ? slow : ci.cpus);
    // }
    for (const auto & ci : cores) {
        if (!is_slow(ci)) {
            topo.cores.push_back(ci.cpus);
        }
    }
    return topo;
}

// workers that take the chunks of a job one after another, the caller too
// a job ends when its chunks are done: a worker that another program keeps from its CPU does not stop the others, unless it has a chunk
struct ggml_cpu_moe_fast {
    using job_fn_t = void (*)(int chunk, const void * arg);

    int req_threads = 0;
    bool topo_ready = false;
    moe_fast_topology topo_cached;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<uint64_t> gen{0};       // odd while a job is open
    alignas(64) std::atomic<int>      n_inside{0};  // workers that may read the job
    alignas(64) std::atomic<int>      next{0};      // the next chunk
    alignas(64) std::atomic<int>      n_done{0};    // finished chunks
    alignas(64) std::atomic<int>      sleeping{0};
    std::atomic<bool>                 stop{false};
    std::mutex                        mtx;
    std::condition_variable           cv;

    job_fn_t     job_fn   = nullptr;
    const void * job_arg  = nullptr;
    int          n_chunks = 0;

    std::vector<uint8_t> in_vec;
    std::vector<float>   hid_f32;
    std::vector<uint8_t> hid_vec;
    std::vector<float>   out_f32;

    ~ggml_cpu_moe_fast() {
        shutdown();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true);
        }
        cv.notify_all();
        for (auto & w : workers) {
            w.join();
        }
        workers.clear();
        req_threads = 0;
        stop.store(false);
    }

    void resize(int n_threads) {
        if (n_threads == req_threads) {
            return;
        }
        if (!topo_ready) {
            topo_cached = moe_fast_detect_topology();
            topo_ready  = true;
        }
        // one worker per fast core, the caller is one more
        const int target_workers = topo_cached.cores.empty()
            ? std::max(0, n_threads - 1)
            : std::min<int>(n_threads, (int) topo_cached.cores.size());
        if (req_threads > 0 && target_workers == (int) workers.size()) {
            req_threads = n_threads;
            return;
        }
        shutdown();
        req_threads = n_threads;
        for (int t = 0; t < target_workers; ++t) {
            workers.emplace_back(&ggml_cpu_moe_fast::work, this,
                topo_cached.cores.empty() ? std::vector<int>() : topo_cached.cores[t]);
        }
    }

    void take_chunks() {
        for (int c; (c = next.fetch_add(1, std::memory_order_relaxed)) < n_chunks; ) {
            job_fn(c, job_arg);
            n_done.fetch_add(1, std::memory_order_release);
        }
    }

    void work(std::vector<int> cpus) {
        if (!cpus.empty()) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            for (int c : cpus) {
                CPU_SET(c, &cs);
            }
            pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
        uint64_t seen = 0;
        const auto is_new = [&]() {
            const uint64_t g = gen.load(std::memory_order_acquire);
            return (g & 1u) != 0 && g != seen;
        };
        while (!stop.load(std::memory_order_relaxed)) {
            bool found = false;
            for (int spin = 0; spin < MOE_FAST_SPIN && !stop.load(std::memory_order_relaxed); ++spin) {
                if (is_new()) {
                    found = true;
                    break;
                }
                moe_fast_relax();
            }
            if (!found) {
                std::unique_lock<std::mutex> lk(mtx);
                sleeping.fetch_add(1, std::memory_order_seq_cst);
                cv.wait(lk, [&]() { return stop.load(std::memory_order_relaxed) || is_new(); });
                sleeping.fetch_sub(1, std::memory_order_seq_cst);
                continue;
            }
            // the job stays open for a worker that is inside and has seen it open after that
            n_inside.fetch_add(1, std::memory_order_seq_cst);
            const uint64_t g = gen.load(std::memory_order_seq_cst);
            if ((g & 1u) != 0 && g != seen) {
                seen = g;
                take_chunks();
            }
            n_inside.fetch_sub(1, std::memory_order_seq_cst);
        }
    }

    void run(job_fn_t fn, int n, const void * arg) {
        job_fn   = fn;
        job_arg  = arg;
        n_chunks = n;
        next.store(0);
        n_done.store(0);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        }
        take_chunks();
        while (n_done.load(std::memory_order_acquire) < n) {
            moe_fast_relax();
        }
        gen.fetch_add(1, std::memory_order_seq_cst);
        while (n_inside.load(std::memory_order_seq_cst) > 0) {
            moe_fast_relax();
        }
    }
};

// the rows of the weights read the inputs in the vec_dot type of the weights: in_vec per token, hid_vec per item
struct ggml_cpu_moe_fast_job {
    const uint8_t * w_gate;
    const uint8_t * w_up;
    const uint8_t * w_down;
    size_t gate_nb1, gate_nb2;
    size_t up_nb1, up_nb2;
    size_t down_nb1, down_nb2;
    const uint8_t * in_vec;
    size_t in_vec_row;
    float * hid_f32;
    const uint8_t * hid_vec;
    size_t hid_vec_row;
    const float * weights;
    float * out_compact;
    float * out;
    int n_used;
    int n_embd;
    int n_ff;
    int n_active;
    struct item {
        int slot;
        int tok;
        int exp;
    } items[MOE_FAST_MAX_ITEMS];
    // the items of an expert are next to each other: [first[g], first[g + 1])
    int first[MOE_FAST_MAX_ITEMS + 1];
    int n_groups;
    // when weights != nullptr, active tokens and their item indices sorted by slot
    int n_active_toks;
    int active_tok[MOE_FAST_MAX_TOKENS];
    int tok_first[MOE_FAST_MAX_TOKENS + 1];
    int tok_order[MOE_FAST_MAX_ITEMS];
    int red_chunks_per_tok;
    int rows_ff;   // rows of a chunk of gate and up
    int rows_embd; // rows of a chunk of down
    ggml_type gate_type;
    ggml_type up_type;
    ggml_type down_type;
    ggml_from_float_t hid_from_float;
    uint8_t * hid_vec_mut;
    ggml_vec_dot_t dot_gate;
    ggml_vec_dot_t dot_up;
    ggml_vec_dot_t dot_down;
};

// one equal part of all the rows per thread, each (token, expert) pair apart: 26.85 ms per round instead of 25.58 at 190k tokens,
// a thread that lost its CPU stopped the layer, and an expert of two tokens was read twice (see docs/defects/DEF-032.md)
// template <typename F>
// static void moe_fast_for_rows(int ith, int nth, int n_active, int n_rows, F && f) {
//     const int total = n_active * n_rows;
//     const int end   = ((ith + 1) * total) / nth;
//     for (int idx = (ith * total) / nth; idx < end;) {
//         const int a = idx / n_rows;
//         const int r = idx % n_rows;
//         const int n = std::min(end - idx, n_rows - r);
//         f(a, r, n);
//         idx += n;
//     }
// }

// rows of a chunk
static int moe_fast_chunk_rows(size_t row_bytes) {
    return std::max<int>(1, MOE_FAST_CHUNK/row_bytes/MOE_FAST_SWIGLU_N)*MOE_FAST_SWIGLU_N;
}

static int moe_fast_chunks(int n_rows, int chunk_rows) {
    return (n_rows + chunk_rows - 1)/chunk_rows;
}

// each row of the weights is read once for all the tokens that use its expert
static void moe_fast_phase1(int chunk, const void * ptr) {
    const auto * j = (const ggml_cpu_moe_fast_job *) ptr;
    const int n_per_g = moe_fast_chunks(j->n_ff, j->rows_ff);
    const int g = chunk / n_per_g;
    const int r = chunk % n_per_g * j->rows_ff;
    const int n = std::min(j->rows_ff, j->n_ff - r);
    const int e  = j->items[j->first[g]].exp;
    const int a0 = j->first[g];
    const int na = j->first[g + 1] - a0;
    const uint8_t * wg = j->w_gate + (size_t) e * j->gate_nb2 + (size_t) r * j->gate_nb1;
    const uint8_t * wu = j->w_up   + (size_t) e * j->up_nb2   + (size_t) r * j->up_nb1;
    if (moe_fast_is_k_quant(j->gate_type) && moe_fast_is_k_quant(j->up_type) && j->n_embd % QK_K == 0) {
        const block_q8_K * ys[MOE_FAST_MAX_TOKENS];
        for (int a = 0; a < na; ++a) {
            ys[a] = (const block_q8_K *) (j->in_vec + (size_t) j->items[a0 + a].tok * j->in_vec_row);
        }
        const bool same_type = j->gate_type == j->up_type;
        for (int k = 0; k < n; k += MOE_FAST_SWIGLU_N) {
            const int n_k = std::min(MOE_FAST_SWIGLU_N, n - k);
            float gv[MOE_FAST_MAX_TOKENS][MOE_FAST_SWIGLU_N], uv[MOE_FAST_MAX_TOKENS][MOE_FAST_SWIGLU_N];
            if (na == 1 && same_type) {
                for (int c = 0; c < n_k; ++c) {
                    const uint8_t * rg = wg + (size_t) (k + c) * j->gate_nb1;
                    const uint8_t * ru = wu + (size_t) (k + c) * j->up_nb1;
                    moe_fast_dot2_row_k(j->gate_type, j->n_embd, rg, ru, ys[0], &gv[0][c], &uv[0][c]);
                }
            } else {
                float * g_dsts[MOE_FAST_MAX_TOKENS], * u_dsts[MOE_FAST_MAX_TOKENS];
                for (int a = 0; a < na; ++a) {
                    g_dsts[a] = gv[a];
                    u_dsts[a] = uv[a];
                }
                moe_fast_dot_rows_k(j->gate_type, j->n_embd, n_k, wg + (size_t) k * j->gate_nb1, j->gate_nb1, ys, na, g_dsts);
                moe_fast_dot_rows_k(j->up_type,   j->n_embd, n_k, wu + (size_t) k * j->up_nb1,   j->up_nb1,   ys, na, u_dsts);
            }
            for (int a = 0; a < na; ++a) {
                ggml_vec_swiglu_f32(n_k, j->hid_f32 + (size_t) (a0 + a) * j->n_ff + r + k, gv[a], uv[a]);
            }
        }
        return;
    }
    for (int k = 0; k < n; k += MOE_FAST_SWIGLU_N) {
        const int n_k = std::min(MOE_FAST_SWIGLU_N, n - k);
        float gv[MOE_FAST_MAX_TOKENS][MOE_FAST_SWIGLU_N], uv[MOE_FAST_MAX_TOKENS][MOE_FAST_SWIGLU_N];
        for (int c = 0; c < n_k; ++c) {
            for (int a = 0; a < na; ++a) {
                const uint8_t * x = j->in_vec + (size_t) j->items[a0 + a].tok * j->in_vec_row;
                j->dot_gate(j->n_embd, &gv[a][c], 0, wg + (size_t) (k + c) * j->gate_nb1, 0, x, 0, 1);
                j->dot_up  (j->n_embd, &uv[a][c], 0, wu + (size_t) (k + c) * j->up_nb1,   0, x, 0, 1);
            }
        }
        for (int a = 0; a < na; ++a) {
            ggml_vec_swiglu_f32(n_k, j->hid_f32 + (size_t) (a0 + a) * j->n_ff + r + k, gv[a], uv[a]);
        }
    }
}

static void moe_fast_phase2(int chunk, const void * ptr) {
    const auto * j = (const ggml_cpu_moe_fast_job *) ptr;
    const int n_per_g = moe_fast_chunks(j->n_embd, j->rows_embd);
    const int g = chunk / n_per_g;
    const int r = chunk % n_per_g * j->rows_embd;
    const int n = std::min(j->rows_embd, j->n_embd - r);
    const int a0 = j->first[g];
    const int na = j->first[g + 1] - a0;
    const uint8_t * wd = j->w_down + (size_t) j->items[a0].exp * j->down_nb2 + (size_t) r * j->down_nb1;
    const bool compact = j->weights != nullptr;
    if (moe_fast_is_k_quant(j->down_type) && j->n_ff % QK_K == 0) {
        const block_q8_K * ys[MOE_FAST_MAX_TOKENS];
        float * dsts[MOE_FAST_MAX_TOKENS];
        for (int a = 0; a < na; ++a) {
            ys[a] = (const block_q8_K *) (j->hid_vec + (size_t) (a0 + a) * j->hid_vec_row);
            if (compact) {
                dsts[a] = j->out_compact + (size_t) (a0 + a) * j->n_embd + r;
            } else {
                const int row = j->items[a0 + a].tok * j->n_used + j->items[a0 + a].slot;
                dsts[a] = j->out + (size_t) row * j->n_embd + r;
            }
        }
        if ((j->down_type == GGML_TYPE_Q5_K || j->down_type == GGML_TYPE_Q6_K) && j->n_ff <= 2 * QK_K) {
            moe_fast_dot_rows_k_seq_pf(j->down_type, j->n_ff, n, wd, j->down_nb1, ys, na, dsts, 6);
        } else {
            moe_fast_dot_rows_k(j->down_type, j->n_ff, n, wd, j->down_nb1, ys, na, dsts);
        }
        return;
    }
    for (int k = 0; k < n; ++k) {
        for (int a = a0; a < a0 + na; ++a) {
            float * dst_p = compact
                ? j->out_compact + (size_t) a * j->n_embd + r + k
                : j->out + (size_t) (j->items[a].tok * j->n_used + j->items[a].slot) * j->n_embd + r + k;
            j->dot_down(j->n_ff, dst_p, 0, wd + (size_t) k * j->down_nb1, 0, j->hid_vec + (size_t) a * j->hid_vec_row, 0, 1);
        }
    }
}

static void moe_fast_phase3_reduce(int chunk, const void * ptr) {
    const auto * j = (const ggml_cpu_moe_fast_job *) ptr;
    const int c_per_tok = j->red_chunks_per_tok;
    const int ti = chunk / c_per_tok;
    const int c  = chunk % c_per_tok;
    const int tok = j->active_tok[ti];
    int step = (j->n_embd + c_per_tok - 1) / c_per_tok;
    if (c_per_tok > 1) {
        step = (step + 31) & ~31;
    }
    const int r = c * step;
    const int n = std::min(step, j->n_embd - r);
    if (n <= 0) {
        return;
    }
    const int beg = j->tok_first[ti];
    const int end = j->tok_first[ti + 1];
    const int cnt = end - beg;
    const float * srcs[MOE_FAST_MAX_ITEMS];
    float ws[MOE_FAST_MAX_ITEMS];
    for (int m = 0; m < cnt; ++m) {
        const int a = j->tok_order[beg + m];
        srcs[m] = j->out_compact + (size_t) a * j->n_embd + r;
        ws[m]   = j->weights[tok * j->n_used + j->items[a].slot];
    }
    float * dst = j->out + (size_t) tok * j->n_embd + r;
    moe_fast_weighted_reduce_avx2(dst, srcs, ws, cnt, n);
}

static void moe_fast_quant_hid(int chunk, const void * ptr) {
    const auto * j = (const ggml_cpu_moe_fast_job *) ptr;
    const int i0 = chunk * 4;
    const int i1 = std::min(i0 + 4, j->n_active);
    j->hid_from_float(j->hid_f32 + (size_t) i0 * j->n_ff, j->hid_vec_mut + (size_t) i0 * j->hid_vec_row, (int64_t) (i1 - i0) * j->n_ff);
}

// the rows of src (n values each) in type: src itself for F32, else converted into buf; used selects the rows, nullptr for all
static const uint8_t * moe_fast_vec_rows(ggml_type type, const float * src, int n_rows, int n, const bool * used,
        std::vector<uint8_t> & buf, size_t & row_size) {
    if (type == GGML_TYPE_F32) {
        row_size = (size_t) n * sizeof(float);
        return (const uint8_t *) src;
    }
    row_size = ggml_row_size(type, n);
    if (buf.size() < (size_t) n_rows * row_size) {
        buf.resize((size_t) n_rows * row_size);
    }
    const auto from_float = ggml_get_type_traits_cpu(type)->from_float;
    if (used == nullptr) {
        from_float(src, buf.data(), (int64_t) n_rows * n);
        return buf.data();
    }
    for (int i = 0; i < n_rows; ++i) {
        if (used[i]) {
            from_float(src + (size_t) i * n, buf.data() + (size_t) i * row_size, n);
        }
    }
    return buf.data();
}

static void * ggml_backend_cpu_moe_fast_init(int n_threads) {
    ggml_cpu_init();
    auto * pool = new ggml_cpu_moe_fast();
    pool->resize(n_threads);
    return pool;
}

static void ggml_backend_cpu_moe_fast_free(void * handle) {
    delete (ggml_cpu_moe_fast *) handle;
}

static bool ggml_backend_cpu_moe_fast_run_impl(
        void * handle, int n_threads,
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        const float * input, const int32_t * host_ids, const float * weights, int n_used, int n_tokens, float * out) {
    if (handle == nullptr || w_gate == nullptr || w_up == nullptr || w_down == nullptr || n_tokens <= 0 || n_tokens > MOE_FAST_MAX_TOKENS) {
        return false;
    }
    const auto * tr_gate = ggml_get_type_traits_cpu(w_gate->type);
    const auto * tr_up   = ggml_get_type_traits_cpu(w_up->type);
    const auto * tr_down = ggml_get_type_traits_cpu(w_down->type);
    if (tr_gate->vec_dot == nullptr || tr_up->vec_dot == nullptr || tr_down->vec_dot == nullptr ||
            tr_gate->vec_dot_type != tr_up->vec_dot_type) {
        return false;
    }
    const ggml_type in_qtype  = tr_gate->vec_dot_type;
    const ggml_type hid_qtype = tr_down->vec_dot_type;
    const auto * tr_in  = ggml_get_type_traits_cpu(in_qtype);
    const auto * tr_hid = ggml_get_type_traits_cpu(hid_qtype);
    if ((in_qtype != GGML_TYPE_F32 && tr_in->from_float == nullptr) ||
            (hid_qtype != GGML_TYPE_F32 && tr_hid->from_float == nullptr)) {
        return false;
    }
    const int n_embd = (int) w_gate->ne[0];
    const int n_ff   = (int) w_gate->ne[1];
    if (w_up->ne[0] != n_embd || w_up->ne[1] != n_ff || w_down->ne[0] != n_ff || w_down->ne[1] != n_embd ||
            w_gate->nb[0] != ggml_type_size(w_gate->type) ||
            w_up->nb[0]   != ggml_type_size(w_up->type)   ||
            w_down->nb[0] != ggml_type_size(w_down->type)) {
        return false;
    }

    ggml_cpu_moe_fast_job job{};
    bool tok_used[MOE_FAST_MAX_TOKENS] = { false };
    for (int tok = 0; tok < n_tokens; ++tok) {
        for (int slot = 0; slot < n_used; ++slot) {
            const int32_t e = host_ids[tok * n_used + slot];
            if (e >= 0) {
                if (job.n_active >= MOE_FAST_MAX_ITEMS) {
                    return false;
                }
                job.items[job.n_active++] = { slot, tok, e };
                tok_used[tok] = true;
            }
        }
    }
    if (job.n_active == 0) {
        return true;
    }
    // the items of one expert read its weights one after another
    std::sort(job.items, job.items + job.n_active, [](const ggml_cpu_moe_fast_job::item & a, const ggml_cpu_moe_fast_job::item & b) {
        return a.exp < b.exp;
    });

    for (int a = 0; a < job.n_active; ++a) {
        // a token has an expert once, so a group has at most MOE_FAST_MAX_TOKENS items
        if (a == 0 || job.items[a].exp != job.items[a - 1].exp || a - job.first[job.n_groups - 1] == MOE_FAST_MAX_TOKENS) {
            job.first[job.n_groups++] = a;
        }
    }
    job.first[job.n_groups] = job.n_active;

    auto * pool = (ggml_cpu_moe_fast *) handle;
    pool->resize(n_threads);
    if (pool->hid_f32.size() < (size_t) job.n_active * n_ff) {
        pool->hid_f32.resize((size_t) job.n_active * n_ff);
    }
    if (weights != nullptr) {
        if (pool->out_f32.size() < (size_t) job.n_active * n_embd) {
            pool->out_f32.resize((size_t) job.n_active * n_embd);
        }
        job.weights     = weights;
        job.out_compact = pool->out_f32.data();
        int cursor = 0;
        for (int tok = 0; tok < n_tokens; ++tok) {
            if (!tok_used[tok]) {
                continue;
            }
            const int ti = job.n_active_toks++;
            job.active_tok[ti] = tok;
            job.tok_first[ti]  = cursor;
            for (int a = 0; a < job.n_active; ++a) {
                if (job.items[a].tok == tok) {
                    job.tok_order[cursor++] = a;
                }
            }
            // preserve ascending router slot order for deterministic F32 weighted sum
            std::sort(job.tok_order + job.tok_first[ti], job.tok_order + cursor, [&](int a, int b) {
                return job.items[a].slot < job.items[b].slot;
            });
        }
        job.tok_first[job.n_active_toks] = cursor;
        job.red_chunks_per_tok = (job.n_active_toks >= 4 || n_embd < 256) ? 1 : 4;
    }

    job.w_gate   = (const uint8_t *) w_gate->data;
    job.w_up     = (const uint8_t *) w_up->data;
    job.w_down   = (const uint8_t *) w_down->data;
    job.gate_nb1 = w_gate->nb[1]; job.gate_nb2 = w_gate->nb[2];
    job.up_nb1   = w_up->nb[1];   job.up_nb2   = w_up->nb[2];
    job.down_nb1 = w_down->nb[1]; job.down_nb2 = w_down->nb[2];
    job.in_vec   = moe_fast_vec_rows(in_qtype, input, n_tokens, n_embd, tok_used, pool->in_vec, job.in_vec_row);
    job.hid_f32  = pool->hid_f32.data();
    job.out      = out;
    job.n_used   = n_used;
    job.n_embd    = n_embd;
    job.n_ff      = n_ff;
    job.gate_type = w_gate->type;
    job.up_type   = w_up->type;
    job.down_type = w_down->type;
    job.dot_gate  = tr_gate->vec_dot;
    job.dot_up    = tr_up->vec_dot;
    job.dot_down  = tr_down->vec_dot;

    job.rows_ff   = moe_fast_chunk_rows(job.gate_nb1 + job.up_nb1);
    job.rows_embd = moe_fast_chunk_rows(job.down_nb1);

    pool->run(moe_fast_phase1, job.n_groups*moe_fast_chunks(n_ff, job.rows_ff), &job);
    if (hid_qtype != GGML_TYPE_F32 && job.n_active >= 16) {
        job.hid_vec_row = ggml_row_size(hid_qtype, n_ff);
        if (pool->hid_vec.size() < (size_t) job.n_active * job.hid_vec_row) {
            pool->hid_vec.resize((size_t) job.n_active * job.hid_vec_row);
        }
        job.hid_from_float = tr_hid->from_float;
        job.hid_vec_mut    = pool->hid_vec.data();
        job.hid_vec        = pool->hid_vec.data();
        pool->run(moe_fast_quant_hid, (job.n_active + 3) / 4, &job);
    } else {
        job.hid_vec = moe_fast_vec_rows(hid_qtype, job.hid_f32, job.n_active, n_ff, nullptr, pool->hid_vec, job.hid_vec_row);
    }
    pool->run(moe_fast_phase2, job.n_groups*moe_fast_chunks(n_embd, job.rows_embd), &job);
    if (weights != nullptr) {
        pool->run(moe_fast_phase3_reduce, job.n_active_toks * job.red_chunks_per_tok, &job);
    }
    return true;
}

static bool ggml_backend_cpu_moe_fast_run(
        void * handle, int n_threads,
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        const float * input, const int32_t * host_ids, int n_used, int n_tokens, float * out) {
    return ggml_backend_cpu_moe_fast_run_impl(handle, n_threads, w_gate, w_up, w_down, input, host_ids, nullptr, n_used, n_tokens, out);
}

static bool ggml_backend_cpu_moe_fast_run_weighted(
        void * handle, int n_threads,
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        const float * input, const int32_t * host_ids, const float * weights, int n_used, int n_tokens, float * out) {
    return ggml_backend_cpu_moe_fast_run_impl(handle, n_threads, w_gate, w_up, w_down, input, host_ids, weights, n_used, n_tokens, out);
}

static void * ggml_backend_cpu_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_set_n_threads") == 0) {
        ggml_backend_set_n_threads_t fct = ggml_backend_cpu_set_n_threads;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cpu_get_features;
    }
    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) {
        return (void *)ggml_backend_cpu_set_abort_callback;
    }
    if (strcmp(name, "ggml_backend_cpu_numa_init") == 0) {
        return (void *)ggml_numa_init;
    }
    if (strcmp(name, "ggml_backend_cpu_is_numa") == 0) {
        return (void *)ggml_is_numa;
    }
    if (strcmp(name, "ggml_backend_cpu_set_use_ref") == 0) {
        return (void *)ggml_backend_cpu_set_use_ref;
    }

    // threadpool - TODO:  move to ggml-base
    if (strcmp(name, "ggml_threadpool_new") == 0) {
        return (void *)ggml_threadpool_new;
    }
    if (strcmp(name, "ggml_threadpool_free") == 0) {
        return (void *)ggml_threadpool_free;
    }
    if (strcmp(name, "ggml_threadpool_pause") == 0) {
        return (void *)ggml_threadpool_pause;
    }
    if (strcmp(name, "ggml_backend_cpu_set_threadpool") == 0) {
        return (void *)ggml_backend_cpu_set_threadpool;
    }
    if (strcmp(name, "ggml_backend_cpu_moe_fast_init") == 0) {
        return (void *)ggml_backend_cpu_moe_fast_init;
    }
    if (strcmp(name, "ggml_backend_cpu_moe_fast_free") == 0) {
        return (void *)ggml_backend_cpu_moe_fast_free;
    }
    if (strcmp(name, "ggml_backend_cpu_moe_fast_run") == 0) {
        return (void *)ggml_backend_cpu_moe_fast_run;
    }
    if (strcmp(name, "ggml_backend_cpu_moe_fast_run_weighted") == 0) {
        return (void *)ggml_backend_cpu_moe_fast_run_weighted;
    }

    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_cpu_reg_i = {
    /* .get_name         = */ ggml_backend_cpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_cpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_cpu_reg_get_device,
    /* .get_proc_address = */ ggml_backend_cpu_get_proc_address,
};

ggml_backend_reg_t ggml_backend_cpu_reg(void) {
    // init CPU feature detection
    ggml_cpu_init();

    static struct ggml_backend_reg ggml_backend_cpu_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_cpu_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_cpu_reg;
}
