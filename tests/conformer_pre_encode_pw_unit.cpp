// conformer_pre_encode_pw_unit.cpp - build_pre_encode() pointwise dispatch.
//
// conv3 / conv6 run as permute + mul_mat (policy.direct_pw) or as
// im2col + mul_mat. Both must give the same output, for one utterance and for
// a batch, with F16 and F32 activations. Runs on the CPU backend.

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

constexpr int64_t kFrames   = 40;
constexpr int64_t kMels     = 16;
constexpr int64_t kChannels = 8;
constexpr int64_t kDModel   = 12;

void set_wave(ggml_tensor * t, float scale, float phase) {
    std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = scale * std::sin(0.37f * static_cast<float>(i) + phase);
    }
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

std::vector<float> read(ggml_tensor * t) {
    std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

void check_paths_match(ggml_backend_t backend, int64_t n_batch, bool f32_pointwise) {
    using namespace transcribe::conformer;

    ggml_init_params init_params{};
    init_params.mem_size = 4 * 1024 * 1024;
    init_params.no_alloc = true;
    ggml_context * ctx   = ggml_init(init_params);
    CHECK(ctx != nullptr);
    if (ctx == nullptr) {
        return;
    }

    const int64_t C   = kChannels;
    ggml_tensor * mel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kFrames, kMels, 1, n_batch);

    PreEncodeView pe{};
    pe.conv0_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, C);
    pe.conv2_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, C);
    pe.conv3_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, C, C);
    pe.conv5_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, C);
    pe.conv6_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, C, C);
    pe.out_w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C * (kMels / 8), kDModel);

    ConvPolicy policy{};
    policy.pre_encode_f32_pointwise = f32_pointwise;

    policy.direct_pw       = false;
    ggml_tensor * y_im2col = build_pre_encode(ctx, pe, mel, policy, "im2col.", "test", nullptr);
    policy.direct_pw       = true;
    ggml_tensor * y_direct = build_pre_encode(ctx, pe, mel, policy, "direct.", "test", nullptr);
    CHECK(y_im2col != nullptr && y_direct != nullptr);

    if (y_im2col != nullptr && y_direct != nullptr) {
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y_im2col);
        ggml_build_forward_expand(graph, y_direct);

        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buffer != nullptr);
        if (buffer != nullptr) {
            set_wave(mel, 1.0f, 0.1f);
            set_wave(pe.conv0_w, 0.5f, 0.7f);
            set_wave(pe.conv2_w, 0.5f, 1.9f);
            set_wave(pe.conv3_w, 0.5f, 2.3f);
            set_wave(pe.conv5_w, 0.5f, 0.4f);
            set_wave(pe.conv6_w, 0.5f, 1.1f);
            set_wave(pe.out_w, 0.5f, 2.9f);

            CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            CHECK(ggml_are_same_shape(y_im2col, y_direct));

            const std::vector<float> r_im2col = read(y_im2col);
            double                   ref      = 0.0;
            for (const float v : r_im2col) {
                ref += std::fabs(static_cast<double>(v));
            }
            CHECK(ref > 0.0);
            CHECK(r_im2col == read(y_direct));
            ggml_backend_buffer_free(buffer);
        }
    }

    ggml_free(ctx);
}

}  // namespace

int main() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "SKIP: could not init CPU backend\n");
        return 77;
    }

    for (const int64_t n_batch : { 1, 3 }) {
        for (const bool f32_pointwise : { false, true }) {
            check_paths_match(backend, n_batch, f32_pointwise);
        }
    }

    ggml_backend_free(backend);

    if (g_failures > 0) {
        std::fprintf(stderr, "\n%d assertion(s) FAILED\n", g_failures);
    }

    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
