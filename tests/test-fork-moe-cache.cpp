// CPU/hybrid cache boundary: the provider is simulated, but the graph, four workers,
// scaling, BF16 writes and all fallback computations use the real ggml CPU backend.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace {
struct mock_state {
    int ordinary = 0, fused = 0, collected = 0, ended = 0;
    bool fail_collect = false;
};
mock_state state;
int ordinary_node, fused_node;

static ggml_moe_cache_api make_provider() {
    ggml_moe_cache_api provider{};
    provider.begin = [](const char *, const void *, size_t, int64_t, int64_t, int, int64_t, int64_t) -> void * {
        ++state.ordinary;
        return &ordinary_node;
    };
    provider.plan = [](void *, const int32_t *, int n, int32_t * slots) {
        for (int i = 0; i < n; ++i) {
            slots[i] = i;
        }
        return n;
    };
    provider.dispatch = [](void *, int, int64_t, int64_t, int, const int32_t *, const float * const *) {
        return 1;
    };
    provider.collect = [](void * node, int n, float * const * rows, int64_t width) {
        ++state.collected;
        if (state.fail_collect) {
            return 0;
        }
        // Every dot product is 32 * (1/32) * 1. For the fused op both lanes are 1.
        const float value = node == &fused_node ? 1.f/(1.f + std::exp(-1.f)) : 1.f;
        for (int i = 0; i < n; ++i) {
            std::fill_n(rows[i], width, value);
        }
        return 1;
    };
    provider.end = [](void *) { ++state.ended; };
    provider.fused_begin = [](const ggml_moe_cache_tensor_desc *, const ggml_moe_cache_tensor_desc *,
            int, float, float, float, float, const int32_t *, int n, int64_t,
            const float * const *, uint64_t * hits) -> void * {
        ++state.fused;
        *hits = (UINT64_C(1) << n) - 1;
        return &fused_node;
    };
    return provider;
}

struct test_case {
    const char * name;
    bool bf16, glu, scaled, fail_collect;
    int expected_ordinary, expected_fused;
};

static bool run(ggml_backend_t backend, const test_case & test) {
    auto * ctx = ggml_init({1 << 21, nullptr, true});
    auto * up_weight   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 8, 2);
    auto * gate_weight = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 8, 2);
    auto * x           = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 1);
    auto * ids         = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    auto * scale       = test.scaled ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2) : nullptr;
    ggml_set_compute_type(ctx, test.bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32);
    auto * up = ggml_mul_mat_id_ext(ctx, up_weight, x, ids, scale, nullptr);
    auto * out = up;
    if (test.glu) {
        auto * gate = ggml_mul_mat_id_ext(ctx, gate_weight, x, ids, scale, nullptr);
        out = ggml_swiglu_split(ctx, gate, up);
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::array<float, 512> w;
    std::array<float, 32> xval;
    w.fill(1.f/32.f);
    xval.fill(1.f);
    const int32_t indices[] = {0, 1};
    const float scales[] = {2.f, 3.f};
    ggml_backend_tensor_set(up_weight, w.data(), 0, sizeof(w));
    ggml_backend_tensor_set(gate_weight, w.data(), 0, sizeof(w));
    ggml_backend_tensor_set(x, xval.data(), 0, sizeof(xval));
    ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    if (scale) {
        ggml_backend_tensor_set(scale, scales, 0, sizeof(scales));
    }

    state = {};
    state.fail_collect = test.fail_collect;
    const auto previous_provider = ggml_moe_cache;
    ggml_moe_cache = make_provider();
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    ggml_moe_cache = previous_provider;
    if (ok) {
        std::array<float, 16> result;
        if (test.bf16) {
            std::array<ggml_bf16_t, 16> storage;
            ggml_backend_tensor_get(out, storage.data(), 0, sizeof(storage));
            ggml_bf16_to_fp32_row(storage.data(), result.data(), storage.size());
        } else {
            ggml_backend_tensor_get(out, result.data(), 0, sizeof(result));
        }
        for (size_t i = 0; i < result.size(); ++i) {
            const float raw = test.scaled ? scales[i/8] : 1.f;
            const float expected = test.glu ? raw*raw/(1.f + std::exp(-raw)) : raw;
            ok &= std::abs(expected - result[i]) <= (test.bf16 ? 0.009f : 1e-5f);
        }
    }

    ok &= state.ordinary == test.expected_ordinary && state.fused == test.expected_fused &&
          state.collected == state.fused + state.ordinary && state.ended == state.collected;
    std::printf("%s: ordinary=%d fused=%d collect=%d end=%d %s\n", test.name, state.ordinary,
            state.fused, state.collected, state.ended, ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}
} // namespace

int main() {
    ggml_backend_load_all();
    auto * backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(backend);
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    GGML_ASSERT(set_threads);
    set_threads(backend, 4);
    const test_case cases[] = {
        {"cache hit",               false, false, false, false, 1, 0},
        {"failed collect",          false, false, false, true,  1, 0},
        {"BF16 output bypass",      true,  false, false, false, 0, 0},
        {"scale each lane first",   false, true,  true,  false, 2, 0},
        {"fused hit",               false, true,  false, false, 0, 1},
        {"failed fused collect",    false, true,  false, true,  2, 1},
    };
    bool ok = true;
    for (const auto & t : cases) {
        ok &= run(backend, t);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
