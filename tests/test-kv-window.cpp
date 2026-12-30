// the sparse attention with K and V in host memory (ggml-cuda/kv-window.cu) must give the bits that it gives with K and V in the VRAM
// the same script of stores, host writes and attentions runs on both buffer types

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static constexpr int64_t HEAD    = 128;
static constexpr int64_t N_KV    = 4;     // K/V heads
static constexpr int64_t N_HEAD  = 32;
static constexpr int64_t N_CELLS = 70000;
static constexpr int64_t N_LIST  = 2304;
static constexpr int     N_LAYER = 3;
static constexpr int     N_SETS  = 512;   // of the window
static constexpr int     N_STEPS = 48;

static std::vector<float> random_f32(std::mt19937 & gen, int64_t n) {
    std::normal_distribution<float> dis;
    std::vector<float> res(n);
    std::generate(res.begin(), res.end(), [&]() { return dis(gen); });
    return res;
}

// blocks of 4 cells: recent ones, or all of one set of the window, more than it has ways
// or cells of any block, more blocks than the window can load
static std::vector<int32_t> random_rows(std::mt19937 & gen, int step, int64_t n_tokens) {
    std::vector<int32_t> rows(N_LIST*n_tokens, -1);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> blocks(N_CELLS/4);
        std::iota(blocks.begin(), blocks.end(), 0);
        if (step % 3 == 0) {
            blocks.resize(700);
        } else if (step % 3 == 1) {
            const int set = gen() % N_SETS;
            blocks.erase(std::remove_if(blocks.begin(), blocks.end(), [&](int32_t b) { return b % N_SETS != set; }), blocks.end());
        }
        std::shuffle(blocks.begin(), blocks.end(), gen);
        const size_t n = std::min<size_t>(blocks.size(), N_LIST/4 - t);
        for (size_t i = 0; i < 4*n; ++i) {
            rows[t*N_LIST + i] = step % 3 == 2 ? 4*blocks[i] + gen() % 4 : 4*blocks[i/4] + i % 4;
        }
    }
    return rows;
}

static std::vector<float> run(ggml_backend_t backend, ggml_backend_buffer_type_t buft_kv) {
    std::mt19937 gen(1234);
    std::vector<float> res;

    ggml_context_ptr ctx_kv(ggml_init({ 2*N_LAYER*ggml_tensor_overhead(), nullptr, true }));
    std::vector<ggml_tensor *> kv;
    for (int i = 0; i < 2*N_LAYER; ++i) {
        kv.push_back(ggml_new_tensor_2d(ctx_kv.get(), GGML_TYPE_Q8_0, HEAD*N_KV, N_CELLS));
    }
    ggml_backend_buffer_ptr buf_kv(ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv.get(), buft_kv));
    GGML_ASSERT(buf_kv);
    ggml_backend_buffer_clear(buf_kv.get(), 0);

    auto random_q8_0 = [&](int64_t n_rows) {
        std::vector<float>   f = random_f32(gen, HEAD*N_KV*n_rows);
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_0, HEAD*N_KV)*n_rows);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, n_rows, HEAD*N_KV, nullptr);
        return q;
    };
    for (ggml_tensor * t : kv) {
        const std::vector<uint8_t> data = random_q8_0(N_CELLS);
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }

    for (int step = 0; step < N_STEPS; ++step) {
        // cells that the window can hold change without a graph
        if (step % 7 == 6) {
            const std::vector<uint8_t> data = random_q8_0(300);
            ggml_backend_tensor_set(kv[step % kv.size()], data.data(), (step % 3)*100*kv[0]->nb[1], data.size());
        }

        const int64_t n_tokens = 1 + step % 8;
        ggml_context_ptr ctx(ggml_init({ 64*N_LAYER*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        ggml_cgraph * gf = ggml_new_graph(ctx.get());

        ggml_tensor * q     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, HEAD, 1, N_HEAD, n_tokens);
        ggml_tensor * mask  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, N_LIST, 1, 1, n_tokens);
        ggml_tensor * rows  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_LIST, n_tokens);
        ggml_tensor * cur   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, HEAD*N_KV, n_tokens);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, n_tokens);
        std::vector<ggml_tensor *> outs;
        for (int il = 0; il < N_LAYER; ++il) {
            ggml_tensor * k = kv[2*il];
            ggml_tensor * v = kv[2*il + 1];
            ggml_build_forward_expand(gf, ggml_set_rows(ctx.get(), k, cur, cells));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx.get(), v, cur, cells));
            auto heads = [&](ggml_tensor * t) {
                return ggml_permute(ctx.get(), ggml_view_3d(ctx.get(), t, HEAD, N_KV, N_CELLS, t->nb[1]/N_KV, t->nb[1], 0), 0, 2, 1, 3);
            };
            outs.push_back(ggml_flash_attn_ext_rows(ctx.get(), q, heads(k), heads(v), mask, rows, 1.0f/std::sqrt((float) HEAD), 0.0f, 0.0f));
            ggml_build_forward_expand(gf, outs.back());
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        GGML_ASSERT(buf);

        const std::vector<int32_t> r = random_rows(gen, step, n_tokens);
        std::vector<float> m(r.size());
        std::transform(r.begin(), r.end(), m.begin(), [](int32_t c) { return c < 0 ? -INFINITY : 0.0f; });
        std::vector<ggml_fp16_t> m16(m.size());
        ggml_fp32_to_fp16_row(m.data(), m16.data(), m.size());
        std::vector<int64_t> c(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            c[i] = r[i*N_LIST + 2] + i; // a listed cell, so the window has its block after the first steps
        }
        const std::vector<float> f_q   = random_f32(gen, ggml_nelements(q));
        const std::vector<float> f_cur = random_f32(gen, ggml_nelements(cur));
        ggml_backend_tensor_set(rows,  r.data(),     0, ggml_nbytes(rows));
        ggml_backend_tensor_set(mask,  m16.data(),   0, ggml_nbytes(mask));
        ggml_backend_tensor_set(cells, c.data(),     0, ggml_nbytes(cells));
        ggml_backend_tensor_set(q,     f_q.data(),   0, ggml_nbytes(q));
        ggml_backend_tensor_set(cur,   f_cur.data(), 0, ggml_nbytes(cur));

        // the second run finds all the blocks loaded but those of the stored cells
        for (int i = 0; i < 2; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            for (ggml_tensor * out : outs) {
                const size_t n = res.size();
                res.resize(n + ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data() + n, 0, ggml_nbytes(out));
            }
        }
    }
    return res;
}

int main() {
    ggml_backend_load_all();

    using kv_buft_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t dev, int64_t n_cells);
    int n_tested = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        auto * kv_buft_fn = (kv_buft_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_kv_buffer_type");
        if (!kv_buft_fn) {
            continue;
        }
        GGML_ASSERT(kv_buft_fn(dev, 1024) == nullptr);
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        const std::vector<float> ref = run(backend.get(), ggml_backend_dev_buffer_type(dev));
        const std::vector<float> res = run(backend.get(), kv_buft_fn(dev, N_CELLS));
        GGML_ASSERT(ref.size() == res.size());
        const bool finite = std::all_of(ref.begin(), ref.end(), [](float x) { return std::isfinite(x); });
        size_t n_diff = 0;
        for (size_t j = 0; j < ref.size(); ++j) {
            n_diff += std::memcmp(&ref[j], &res[j], sizeof(float)) != 0;
        }
        printf("%s: %zu values, %zu differ, finite: %d\n", ggml_backend_dev_name(dev), ref.size(), n_diff, finite);
        if (n_diff > 0 || !finite) {
            return 1;
        }
        n_tested++;
    }
    printf("%d devices tested\n", n_tested);
    return 0;
}
