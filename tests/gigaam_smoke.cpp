// gigaam_smoke.cpp - hermetic GigaAM-v4 (Zapformer + RNN-T) loader smoke.
//
// Loads a tiny but complete three-stage Zapformer GGUF through the public C
// ABI, checks arch, variant, the stage hparams and representative tensor
// shapes, runs one second of silence through the encoder graph and RNN-T
// decoder, then loads one mutant per stage-geometry rejection in
// read_gigaam_hparams and asserts each is refused with TRANSCRIBE_ERR_GGUF.
// Fixtures come from tests/fixtures/make_gguf_fixtures.py (GIGAAM_V4_HP,
// GIGAAM_V4_MUTANTS).

#include "arch/gigaam/gigaam.h"
#include "ggml.h"
#include "transcribe.h"

#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_TEST_FIXTURES_DIR
#    error "TRANSCRIBE_TEST_FIXTURES_DIR must be defined by the build system"
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CHECK_EQ(actual, expected)                                                                               \
    do {                                                                                                         \
        const long long _a = static_cast<long long>(actual);                                                     \
        const long long _e = static_cast<long long>(expected);                                                   \
        if (_a != _e) {                                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s = %lld, expected %lld\n", __FILE__, __LINE__, #actual, _a, _e); \
            ++g_failures;                                                                                        \
        }                                                                                                        \
    } while (0)

bool file_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

std::string fixture_path(const char * name) {
    return std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/" + name;
}

transcribe_status load_cpu(const std::string & path, transcribe_model ** out) {
    transcribe_model_load_params load_params;
    transcribe_model_load_params_init(&load_params);
    load_params.backend = TRANSCRIBE_BACKEND_CPU;
    return transcribe_model_load_file(path.c_str(), &load_params, out);
}

void check_valid_model(const transcribe_model * model) {
    CHECK(std::strcmp(transcribe_model_arch_string(model), "gigaam") == 0);
    CHECK(std::strcmp(transcribe_model_variant_string(model), "gigaam-v4-toy-rnnt") == 0);

    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    CHECK_EQ(caps.native_sample_rate, 16000);
    CHECK(!caps.supports_translate);

    const auto * gm = static_cast<const transcribe::gigaam::GigaamModel *>(model);
    const auto & hp = gm->hparams;
    CHECK(hp.encoder_kind == transcribe::gigaam::EncoderKind::Zapformer);
    CHECK(hp.head_kind == transcribe::gigaam::HeadKind::RNNT);
    CHECK(hp.zap_causal_frontend);
    CHECK_EQ(hp.enc_d_model, 8);
    CHECK_EQ(hp.zap_max_downsampling, 2);
    CHECK_EQ(hp.zap_stages.size(), 3);
    if (hp.zap_stages.size() == 3) {
        const int dims[3] = { 8, 12, 8 };
        const int conv[3] = { 3, 0, 3 };
        const int ds[3]   = { 1, 2, 1 };
        for (size_t s = 0; s < 3; ++s) {
            CHECK_EQ(hp.zap_stages[s].dim, dims[s]);
            CHECK_EQ(hp.zap_stages[s].qdim, 4);
            CHECK_EQ(hp.zap_stages[s].conv_kernel, conv[s]);
            CHECK_EQ(hp.zap_stages[s].downsampling, ds[s]);
            CHECK_EQ(hp.zap_stages[s].residual_scales.size(), 2);
        }
    }
    CHECK_EQ(hp.pred_vocab, 16);
    CHECK_EQ(hp.joint_n_classes, 16);

    // The converter carries cfg.streaming.contexts into the GGUF; the loader
    // keeps them for the streaming graph.
    CHECK(hp.has_streaming());
    CHECK_EQ(hp.stream_frame_ms, 8);
    CHECK_EQ(hp.stream_future_context_ms.size(), 3);
    CHECK_EQ(hp.stream_left_context.size(), 3);
    if (hp.stream_future_context_ms.size() == 3 && hp.stream_left_context.size() == 3) {
        const int future[3] = { 160, 320, 640 };
        for (size_t i = 0; i < 3; ++i) {
            CHECK_EQ(hp.stream_future_context_ms[i], future[i]);
            CHECK_EQ(hp.stream_left_context[i], 32);
        }
    }

    const auto & zw = gm->weights.zapformer;
    CHECK(zw.frontend.out_w != nullptr);
    if (zw.frontend.out_w != nullptr) {
        // c2 * f_out = 4 * 1 -> d_model.
        CHECK_EQ(zw.frontend.out_w->ne[0], 4);
        CHECK_EQ(zw.frontend.out_w->ne[1], 8);
    }
    CHECK_EQ(zw.stages.size(), 3);
    if (zw.stages.size() == 3) {
        // Stage 1 groups 2 frames: proj [2 * d_model, dim].
        CHECK(zw.stages[1].proj_w != nullptr && zw.stages[1].proj_w->ne[0] == 16 && zw.stages[1].proj_w->ne[1] == 12);
        CHECK_EQ(zw.stages[1].layers.size(), 1);
        if (zw.stages[1].layers.size() == 1) {
            // conv_kernel 0: no conv module and no second feed-forward.
            CHECK(zw.stages[1].layers[0].conv_dw_w == nullptr);
            CHECK(zw.stages[1].layers[0].ff2_in_w == nullptr);
        }
        CHECK_EQ(zw.stages[0].layers.size(), 1);
        if (zw.stages[0].layers.size() == 1) {
            const ggml_tensor * dw = zw.stages[0].layers[0].conv_dw_w;
            CHECK(dw != nullptr && dw->ne[0] == 3 && dw->ne[2] == 8);
        }
    }
}

// One second of silence through the encoder graph and RNN-T decoder: the
// tiny geometry must build and run, whatever the (meaningless) text is.
void check_silent_run(transcribe_model * model,
                      const char *       language = nullptr,
                      transcribe_status  expected = TRANSCRIBE_OK) {
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    transcribe_session *    session = nullptr;
    const transcribe_status st      = transcribe_session_init(model, &sp, &session);
    CHECK(st == TRANSCRIBE_OK);
    if (st != TRANSCRIBE_OK || session == nullptr) {
        return;
    }
    const std::vector<float> pcm(16000, 0.0f);
    transcribe_run_params    rp;
    transcribe_run_params_init(&rp);
    rp.language                    = language;
    const transcribe_status run_st = transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), &rp);
    if (run_st != expected) {
        std::fprintf(stderr, "FAIL silent run (language %s): %s\n", language ? language : "null",
                     transcribe_status_string(run_st));
        ++g_failures;
    }
    if (expected == TRANSCRIBE_OK) {
        CHECK(transcribe_full_text(session) != nullptr);
    }
    transcribe_session_free(session);
}

}  // namespace

int main() {
    const char * mutants[] = {
        "arch_gigaam_multilingual_v2_duplicate.gguf",
        "arch_gigaam_v4_bad_odd_qdim.gguf",
        "arch_gigaam_v4_bad_even_conv_kernel.gguf",
        "arch_gigaam_v4_bad_zero_downsampling.gguf",
        "arch_gigaam_v4_bad_intermediate_downsampling.gguf",
        "arch_gigaam_v4_bad_mixed_qdim.gguf",
        "arch_gigaam_v4_bad_symmetric_frontend.gguf",
        "arch_gigaam_v4_bad_short_stage_array.gguf",
        "arch_gigaam_v4_bad_squeezeformer.gguf",
    };

    const std::string valid = fixture_path("arch_gigaam_v4_minimal.gguf");
    if (!file_exists(valid)) {
        std::fprintf(stderr, "gigaam_smoke: fixture not found: %s\n", valid.c_str());
        return 77;
    }
    for (const char * name : mutants) {
        if (!file_exists(fixture_path(name))) {
            std::fprintf(stderr, "gigaam_smoke: fixture not found: %s\n", fixture_path(name).c_str());
            return 77;
        }
    }

    transcribe_model *      model = nullptr;
    const transcribe_status st    = load_cpu(valid, &model);
    if (st != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "FAIL load %s: %s\n", valid.c_str(), transcribe_status_string(st));
        return EXIT_FAILURE;
    }
    check_valid_model(model);
    // GGUFs without stt.gigaam.rnnt.max_symbols keep the v3/v4 limit.
    CHECK(static_cast<const transcribe::gigaam::GigaamModel *>(model)->hparams.rnnt_max_symbols == 10);
    check_silent_run(model);
    transcribe_model_free(model);

    model = nullptr;
    if (load_cpu(fixture_path("arch_gigaam_multilingual_v2_minimal.gguf"), &model) != TRANSCRIBE_OK || !model) {
        return EXIT_FAILURE;
    }
    const auto & hp = static_cast<const transcribe::gigaam::GigaamModel *>(model)->hparams;
    CHECK(hp.zap_swish);
    CHECK(hp.language_codes == std::vector<std::string>({ "kk", "hy" }));
    CHECK(hp.rnnt_max_symbols == 3);
    check_silent_run(model);
    check_silent_run(model, "hy");
    check_silent_run(model, "auto");
    check_silent_run(model, "ru", TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);
    transcribe_model_free(model);

    for (const char * name : mutants) {
        transcribe_model *      bad    = nullptr;
        const transcribe_status bad_st = load_cpu(fixture_path(name), &bad);
        if (bad_st != TRANSCRIBE_ERR_GGUF) {
            std::fprintf(stderr, "FAIL %s: load returned %s, expected TRANSCRIBE_ERR_GGUF\n", name,
                         transcribe_status_string(bad_st));
            ++g_failures;
        }
        if (bad != nullptr) {
            std::fprintf(stderr, "FAIL %s: model pointer is not NULL after a refused load\n", name);
            ++g_failures;
            transcribe_model_free(bad);
        }
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "gigaam_smoke: ok\n");
    return EXIT_SUCCESS;
}
