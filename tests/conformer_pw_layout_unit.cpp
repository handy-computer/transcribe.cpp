// conformer_pw_layout_unit.cpp - conv_module() with 2-D pointwise kernels.
//
// A pointwise kernel stored 2-D ([in, out], the layout the quantizer
// classifies as Linear) has no k axis for im2col, so conv_module() must
// route it to the direct mul_mat path even when the backend policy asks
// for im2col. Runs on the CPU backend with policy.direct_pw = false:
//
//   - [1, in, out] F32 kernels (im2col): reference output.
//   - [in, out] F32 kernels, same values: matches the reference.
//   - [in, out] Q8_0 kernels: close to the reference.

#include "conformer/conformer.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define REQUIRE(cond)                                                                  \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "SETUP FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return EXIT_FAILURE;                                                       \
        }                                                                              \
    } while (0)

constexpr int64_t kDModel = 64;
constexpr int64_t kFrames = 12;
constexpr int     kKernel = 9;

std::vector<float> wave(size_t n, float scale, float phase) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = scale * std::sin(0.37f * static_cast<float>(i) + phase);
    }
    return v;
}

std::vector<float> read(ggml_tensor * t) {
    std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

void set_q8_0(ggml_tensor * t, const std::vector<float> & src, int64_t n_per_row, int64_t n_rows) {
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_0, n_per_row) * n_rows);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), q.data(), 0, n_rows, n_per_row, nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

}  // namespace

int main() {
    using namespace transcribe::conformer;

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "SKIP: could not init CPU backend\n");
        return 77;
    }

    ggml_init_params init_params{};
    init_params.mem_size = 4 * 1024 * 1024;
    init_params.no_alloc = true;
    ggml_context * ctx   = ggml_init(init_params);
    REQUIRE(ctx != nullptr);

    const int64_t d        = kDModel;
    ggml_tensor * x        = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, kFrames, 1);
    ggml_tensor * pw1_3d   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, d, 2 * d);
    ggml_tensor * pw2_3d   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, d, d);
    ggml_tensor * pw1_2d   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 2 * d);
    ggml_tensor * pw2_2d   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, d);
    ggml_tensor * pw1_q    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, d, 2 * d);
    ggml_tensor * pw2_q    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, d, d);
    ggml_tensor * dw       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kKernel, 1, d);
    ggml_tensor * bn_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
    ggml_tensor * bn_bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);

    BlockParams bp{};
    bp.d_model          = static_cast<int>(d);
    bp.n_head           = 1;
    bp.conv_kernel      = kKernel;
    bp.use_flash        = false;
    bp.policy.direct_pw = false;

    BlockView v3{};
    v3.conv_pw1_w          = pw1_3d;
    v3.conv_pw2_w          = pw2_3d;
    v3.conv_dw_w           = dw;
    v3.conv_bn_fused_scale = bn_scale;
    v3.conv_bn_fused_bias  = bn_bias;
    BlockView v2           = v3;
    v2.conv_pw1_w          = pw1_2d;
    v2.conv_pw2_w          = pw2_2d;
    BlockView vq           = v3;
    vq.conv_pw1_w          = pw1_q;
    vq.conv_pw2_w          = pw2_q;

    ggml_tensor * y3 = conv_module(ctx, x, v3, bp);
    ggml_tensor * y2 = conv_module(ctx, x, v2, bp);
    ggml_tensor * yq = conv_module(ctx, x, vq, bp);
    REQUIRE(y3 != nullptr && y2 != nullptr && yq != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y3);
    ggml_build_forward_expand(graph, y2);
    ggml_build_forward_expand(graph, yq);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    // A [1, in, out] kernel and an [in, out] kernel share one memory order,
    // so both layouts get the same values.
    const std::vector<float> xs    = wave(static_cast<size_t>(d * kFrames), 1.0f, 0.1f);
    const std::vector<float> w1    = wave(static_cast<size_t>(2 * d * d), 0.15f, 0.7f);
    const std::vector<float> w2    = wave(static_cast<size_t>(d * d), 0.15f, 1.9f);
    const std::vector<float> wd    = wave(static_cast<size_t>(kKernel * d), 0.3f, 2.3f);
    const std::vector<float> scale = wave(static_cast<size_t>(d), 0.2f, 0.4f);
    const std::vector<float> bias  = wave(static_cast<size_t>(d), 0.1f, 1.1f);
    std::vector<float>       scale_one(scale.size());
    for (size_t i = 0; i < scale.size(); ++i) {
        scale_one[i] = 1.0f + scale[i];
    }
    ggml_backend_tensor_set(x, xs.data(), 0, xs.size() * sizeof(float));
    ggml_backend_tensor_set(pw1_3d, w1.data(), 0, w1.size() * sizeof(float));
    ggml_backend_tensor_set(pw2_3d, w2.data(), 0, w2.size() * sizeof(float));
    ggml_backend_tensor_set(pw1_2d, w1.data(), 0, w1.size() * sizeof(float));
    ggml_backend_tensor_set(pw2_2d, w2.data(), 0, w2.size() * sizeof(float));
    set_q8_0(pw1_q, w1, d, 2 * d);
    set_q8_0(pw2_q, w2, d, d);
    ggml_backend_tensor_set(dw, wd.data(), 0, wd.size() * sizeof(float));
    ggml_backend_tensor_set(bn_scale, scale_one.data(), 0, scale_one.size() * sizeof(float));
    ggml_backend_tensor_set(bn_bias, bias.data(), 0, bias.size() * sizeof(float));

    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    CHECK(ggml_are_same_shape(y2, y3));
    CHECK(ggml_are_same_shape(yq, y3));

    if (ggml_are_same_shape(y2, y3) && ggml_are_same_shape(yq, y3)) {
        const std::vector<float> r3 = read(y3);
        const std::vector<float> r2 = read(y2);
        const std::vector<float> rq = read(yq);

        double max_abs_2d = 0.0;
        double err_q      = 0.0;
        double ref        = 0.0;
        for (size_t i = 0; i < r3.size(); ++i) {
            max_abs_2d = std::fmax(max_abs_2d, std::fabs(static_cast<double>(r2[i]) - r3[i]));
            err_q += (static_cast<double>(rq[i]) - r3[i]) * (static_cast<double>(rq[i]) - r3[i]);
            ref += static_cast<double>(r3[i]) * r3[i];
        }
        CHECK(ref > 0.0);
        CHECK(max_abs_2d < 1e-4);
        CHECK(std::sqrt(err_q / ref) < 2e-2);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);

    if (g_failures > 0) {
        std::fprintf(stderr, "\n%d assertion(s) FAILED\n", g_failures);
    }

    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
