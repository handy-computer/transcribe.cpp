// granite_rope_scaling_unit.cpp - decoder RoPE scaling (YaRN) defaults and
// plumbing, without model weights.
//
// Covers:
//   1. GGUF KVs absent  -> identity scaling (the historical unscaled path).
//   2. GGUF KVs present -> values parsed into GraniteHParams.
//   3. The default mapping builds a rope op bit-identical to the literal
//      pre-5.0 ggml_rope_ext call (4.1 GGUFs must not change).
//   4. The granite-speech-5.0-2b mapping matches transformers' YaRN
//      (_compute_yarn_parameters + YarnRotaryEmbedding attention_scaling):
//      freq_scale = 1/factor, ext_factor = 1, n_ctx_orig = 4096, beta 32/1,
//      mscale = 1 + 0.1*ln(factor).

#include "arch/granite/granite.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

using transcribe::granite::DecRopeParams;
using transcribe::granite::GraniteHParams;

constexpr int    kHeadDim = 128;
constexpr int    kHalf    = kHeadDim / 2;
constexpr double kPi      = 3.14159265358979323846;  // M_PI is not portable (MSVC)

// transformers v5.8.1 _compute_yarn_parameters with truncate=true (its
// default), then the YarnRotaryEmbedding cos/sin times attention_scaling.
// Returns cos/sin for pair j at one position.
void yarn_reference(int      position,
                    float    theta,
                    float    factor,
                    int32_t  n_ctx_orig,
                    float    beta_fast,
                    float    beta_slow,
                    double * cos_out,
                    double * sin_out) {
    const double dim            = kHeadDim;
    const double base           = theta;
    auto         correction_dim = [&](double n_rot) {
        return dim * std::log(n_ctx_orig / (n_rot * 2.0 * kPi)) / (2.0 * std::log(base));
    };
    double low          = std::floor(correction_dim(beta_fast));
    double high         = std::ceil(correction_dim(beta_slow));
    low                 = std::fmax(low, 0.0);
    high                = std::fmin(high, dim - 1.0);
    const double mscale = 0.1 * std::log(static_cast<double>(factor)) + 1.0;

    for (int j = 0; j < kHalf; ++j) {
        const double pos_freq = std::pow(base, (2.0 * j) / dim);
        const double extra    = 1.0 / pos_freq;
        const double interp   = extra / factor;
        double       ramp     = (j - low) / std::fmax(high - low, 0.001);
        ramp                  = std::fmin(1.0, std::fmax(0.0, ramp));
        const double ef       = 1.0 - ramp;  // extrapolation weight
        const double freq     = interp * (1.0 - ef) + extra * ef;
        const double angle    = position * freq;
        cos_out[j]            = std::cos(angle) * mscale;
        sin_out[j]            = std::sin(angle) * mscale;
    }
}

void plain_reference(int position, float theta, double * cos_out, double * sin_out) {
    for (int j = 0; j < kHalf; ++j) {
        const double freq  = std::pow(static_cast<double>(theta), (-2.0 * j) / kHeadDim);
        const double angle = position * freq;
        cos_out[j]         = std::cos(angle);
        sin_out[j]         = std::sin(angle);
    }
}

// Run a rope op over `positions`; input rows are e_j-like (1 in the first
// half, 0 in the second) so the output is (cos_j, sin_j) directly.
// A null rope issues the literal 4.x ggml_rope_ext argument list instead.
bool run_rope(ggml_backend_t           backend,
              const DecRopeParams *    rope,
              const std::vector<int> & positions,
              std::vector<float> &     out) {
    const int        T = static_cast<int>(positions.size());
    ggml_init_params params{};
    params.mem_size    = 4 * 1024 * 1024;
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kHeadDim, 1, T, 1);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * y   = rope != nullptr ? transcribe::granite::build_dec_rope(ctx, x, pos, kHeadDim, *rope) :
                                          ggml_rope_ext(ctx, x, pos, nullptr, kHeadDim, GGML_ROPE_TYPE_NEOX, 4096,
                                                        10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer == nullptr) {
        ggml_free(ctx);
        return false;
    }

    std::vector<float> input(static_cast<size_t>(kHeadDim) * T);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < kHeadDim; ++d) {
            input[static_cast<size_t>(t) * kHeadDim + d] = d < kHalf ? 1.0f : 0.0f;
        }
    }
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(pos, positions.data(), 0, positions.size() * sizeof(int32_t));

    const bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    out.assign(static_cast<size_t>(kHeadDim) * T, 0.0f);
    if (ok) {
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

}  // namespace

int main() {
    // ---- 1. Defaults when the KVs are absent (pre-5.0 GGUFs). ----
    GraniteHParams defaults;
    defaults.dec_max_position_embeddings = 4096;
    defaults.dec_rope_theta              = 10000.0f;

    gguf_context * gguf = gguf_init_empty();
    CHECK(gguf != nullptr);
    CHECK(transcribe::granite::read_granite_rope_scaling(gguf, defaults) == TRANSCRIBE_OK);
    CHECK(defaults.dec_rope_freq_scale == 1.0f);
    CHECK(defaults.dec_rope_ext_factor == 0.0f);
    CHECK(defaults.dec_rope_attn_factor == 1.0f);
    CHECK(defaults.dec_rope_beta_fast == 32.0f);
    CHECK(defaults.dec_rope_beta_slow == 1.0f);
    CHECK(defaults.dec_rope_n_ctx_orig == 0);

    const DecRopeParams identity = transcribe::granite::dec_rope_params(defaults);
    CHECK(identity.n_ctx_orig == 4096);
    CHECK(identity.theta == 10000.0f);
    CHECK(identity.freq_scale == 1.0f);
    CHECK(identity.ext_factor == 0.0f);
    CHECK(identity.attn_factor == 1.0f);

    // ---- 2. Explicit YaRN KVs (granite-speech-5.0-2b). ----
    GraniteHParams yarn_hp;
    yarn_hp.dec_max_position_embeddings = 16384;
    yarn_hp.dec_rope_theta              = 10000.0f;

    gguf_set_val_f32(gguf, "stt.granite.decoder.rope_freq_scale", 0.25f);
    gguf_set_val_f32(gguf, "stt.granite.decoder.rope_ext_factor", 1.0f);
    gguf_set_val_f32(gguf, "stt.granite.decoder.rope_attn_factor", 1.0f);
    gguf_set_val_f32(gguf, "stt.granite.decoder.rope_beta_fast", 32.0f);
    gguf_set_val_f32(gguf, "stt.granite.decoder.rope_beta_slow", 1.0f);
    gguf_set_val_u32(gguf, "stt.granite.decoder.rope_n_ctx_orig", 4096);

    CHECK(transcribe::granite::read_granite_rope_scaling(gguf, yarn_hp) == TRANSCRIBE_OK);
    CHECK(yarn_hp.dec_rope_freq_scale == 0.25f);
    CHECK(yarn_hp.dec_rope_ext_factor == 1.0f);
    CHECK(yarn_hp.dec_rope_attn_factor == 1.0f);
    CHECK(yarn_hp.dec_rope_n_ctx_orig == 4096);

    const DecRopeParams yarn = transcribe::granite::dec_rope_params(yarn_hp);
    CHECK(yarn.n_ctx_orig == 4096);
    CHECK(yarn.freq_scale == 0.25f);
    CHECK(yarn.ext_factor == 1.0f);

    // ---- 2b. Out-of-range or inconsistent KVs are rejected. ----
    auto status_with = [](const char * key, float value) {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_f32(g, key, value);
        GraniteHParams hp;
        hp.dec_max_position_embeddings = 16384;
        const transcribe_status st     = transcribe::granite::read_granite_rope_scaling(g, hp);
        gguf_free(g);
        return st;
    };
    CHECK(status_with("stt.granite.decoder.rope_freq_scale", 0.25f) == TRANSCRIBE_OK);
    CHECK(status_with("stt.granite.decoder.rope_freq_scale", std::numeric_limits<float>::infinity()) ==
          TRANSCRIBE_ERR_GGUF);
    CHECK(status_with("stt.granite.decoder.rope_ext_factor", std::numeric_limits<float>::quiet_NaN()) ==
          TRANSCRIBE_ERR_GGUF);
    CHECK(status_with("stt.granite.decoder.rope_attn_factor", 0.0f) == TRANSCRIBE_ERR_GGUF);
    CHECK(status_with("stt.granite.decoder.rope_beta_fast", -1.0f) == TRANSCRIBE_ERR_GGUF);
    CHECK(status_with("stt.granite.decoder.rope_n_ctx_orig", 4096.0f) == TRANSCRIBE_ERR_GGUF);  // f32, not u32
    // YaRN on without the pretrained window.
    CHECK(status_with("stt.granite.decoder.rope_ext_factor", 1.0f) == TRANSCRIBE_ERR_GGUF);

    // Pretrained window beyond the context.
    GraniteHParams small;
    small.dec_max_position_embeddings = 2048;
    CHECK(transcribe::granite::read_granite_rope_scaling(gguf, small) == TRANSCRIBE_ERR_GGUF);
    gguf_free(gguf);

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "SKIP: could not initialize CPU backend\n");
        return 77;
    }

    const std::vector<int> positions = { 0, 1, 17, 511, 4095, 8191, 16383 };

    // ---- 3. Identity path is bit-identical to the historical call. ----
    std::vector<float> got;
    std::vector<float> legacy;
    CHECK(run_rope(backend, &identity, positions, got));
    CHECK(run_rope(backend, nullptr, positions, legacy));
    CHECK(got.size() == legacy.size());
    CHECK(std::memcmp(got.data(), legacy.data(), got.size() * sizeof(float)) == 0);

    // ---- 4. YaRN path matches the transformers reference. ----
    std::vector<float> yarn_out;
    CHECK(run_rope(backend, &yarn, positions, yarn_out));
    for (size_t t = 0; t < positions.size(); ++t) {
        // ggml evaluates the angle in float, so the acceptable gap to the
        // double-precision reference grows with the position. A wrong
        // mscale/freq_scale is orders of magnitude larger than this.
        const float tol = 1e-5f + 3e-7f * static_cast<float>(positions[t]);
        double      ref_cos[kHalf];
        double      ref_sin[kHalf];
        yarn_reference(positions[t], 10000.0f, 4.0f, 4096, 32.0f, 1.0f, ref_cos, ref_sin);
        for (int j = 0; j < kHalf; ++j) {
            const float c = yarn_out[t * kHeadDim + j];
            const float s = yarn_out[t * kHeadDim + kHalf + j];
            CHECK(std::fabs(c - static_cast<float>(ref_cos[j])) < tol);
            CHECK(std::fabs(s - static_cast<float>(ref_sin[j])) < tol);
        }
    }

    // A sanity check on the reference itself: the identity mapping must also
    // match the plain RoPE formula (catches a reference/model mismatch).
    for (size_t t = 0; t < positions.size(); ++t) {
        const float tol = 1e-5f + 3e-7f * static_cast<float>(positions[t]);
        double      ref_cos[kHalf];
        double      ref_sin[kHalf];
        plain_reference(positions[t], 10000.0f, ref_cos, ref_sin);
        for (int j = 0; j < kHalf; ++j) {
            CHECK(std::fabs(got[t * kHeadDim + j] - static_cast<float>(ref_cos[j])) < tol);
            CHECK(std::fabs(got[t * kHeadDim + kHalf + j] - static_cast<float>(ref_sin[j])) < tol);
        }
    }

    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::fprintf(stderr, "granite_rope_scaling_unit: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "granite_rope_scaling_unit: ok\n");
    return EXIT_SUCCESS;
}
