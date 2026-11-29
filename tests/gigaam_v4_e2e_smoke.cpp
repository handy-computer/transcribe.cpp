// gigaam_v4_e2e_smoke.cpp - real-model, public-C-ABI transcript smoke for
// GigaAM-v4 (Zapformer encoder + RNN-T).
//
// Set TRANSCRIBE_GIGAAM_V4_GGUF to a gigaam-v4-e2e-rnnt GGUF (any quant).
// The test runs CPU inference on samples/ru.wav, whose encoder length is odd
// (T_enc = 113) so the padded-tail masks are exercised, and on
// samples/fleurs-en.wav, then runs both clips as one transcribe_run_batch
// call (the per-utterance Zapformer batch path) and checks that each batch
// result matches its single run.

#include "transcribe.h"
#include "wav.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_TEST_SAMPLES_DIR
#    define TRANSCRIBE_TEST_SAMPLES_DIR "samples"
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

bool file_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

// Byte-level edit distance; a Cyrillic letter is two bytes, so the budget
// below allows about one wrong letter in the Russian clip.
int edit_distance(const std::string & a, const std::string & b) {
    std::vector<int> prev(b.size() + 1);
    std::vector<int> curr(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) {
        prev[j] = static_cast<int>(j);
    }
    for (size_t i = 1; i <= a.size(); ++i) {
        curr[0] = static_cast<int>(i);
        for (size_t j = 1; j <= b.size(); ++j) {
            const int cost = a[i - 1] == b[j - 1] ? 0 : 1;
            curr[j]        = std::min({ prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost });
        }
        prev.swap(curr);
    }
    return prev[b.size()];
}

struct Case {
    const char * wav;
    const char * reference;  // PyTorch GigaAMDualASR e2e transcript (F32, CPU)
};

const Case kCases[] = {
    { "ru.wav",        "Важно различать глаголы и дополнения."                                                },
    { "fleurs-en.wav",
     "However, due to the slow communication channels styles in the West could lag behind by 25 to 30 years." },
};

}  // namespace

int main() {
    const char * model_env = std::getenv("TRANSCRIBE_GIGAAM_V4_GGUF");
    if (model_env == nullptr || model_env[0] == '\0' || !file_exists(model_env)) {
        std::fprintf(stderr, "gigaam_v4_e2e_smoke: TRANSCRIBE_GIGAAM_V4_GGUF is unset or missing; skipping\n");
        return 77;
    }

    const auto                   start = std::chrono::steady_clock::now();
    transcribe_model_load_params load_params;
    transcribe_model_load_params_init(&load_params);
    load_params.backend      = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    transcribe_status  st    = transcribe_model_load_file(model_env, &load_params, &model);
    if (st != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "FAIL load: %s\n", transcribe_status_string(st));
        return EXIT_FAILURE;
    }

    CHECK(std::strcmp(transcribe_model_arch_string(model), "gigaam") == 0);
    CHECK(std::strcmp(transcribe_model_variant_string(model), "gigaam-v4-e2e-rnnt") == 0);

    transcribe_session_params session_params;
    transcribe_session_params_init(&session_params);
    transcribe_session * session = nullptr;
    st                           = transcribe_session_init(model, &session_params, &session);
    if (st != TRANSCRIBE_OK || session == nullptr) {
        std::fprintf(stderr, "FAIL session init: %s\n", transcribe_status_string(st));
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    transcribe_run_params run_params;
    transcribe_run_params_init(&run_params);
    run_params.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;

    std::vector<std::vector<float>> pcms;
    std::vector<std::string>        singles;
    for (const Case & c : kCases) {
        const std::string  path = std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/" + c.wav;
        std::vector<float> pcm;
        std::string        wav_error;
        if (!transcribe_cli::load_wav_mono_16k(path, pcm, wav_error)) {
            std::fprintf(stderr, "FAIL audio load %s: %s\n", path.c_str(), wav_error.c_str());
            ++g_failures;
            continue;
        }
        st = transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), &run_params);
        CHECK(st == TRANSCRIBE_OK);
        const std::string actual   = st == TRANSCRIBE_OK ? transcribe_full_text(session) : "";
        const int         distance = edit_distance(actual, c.reference);
        std::fprintf(stderr, "gigaam_v4_e2e_smoke: %s text=\"%s\" edit_distance=%d\n", c.wav, actual.c_str(), distance);
        CHECK(!actual.empty());
        CHECK(distance <= 2);
        CHECK(transcribe_n_tokens(session) > 0);

        transcribe_timings timings;
        transcribe_timings_init(&timings);
        CHECK(transcribe_get_timings(session, &timings) == TRANSCRIBE_OK);
        CHECK(timings.mel_ms > 0.0f);
        CHECK(timings.encode_ms > 0.0f);

        pcms.push_back(std::move(pcm));
        singles.push_back(actual);
    }

    if (pcms.size() == std::size(kCases)) {
        std::vector<const float *> ptrs;
        std::vector<int>           lens;
        for (const auto & p : pcms) {
            ptrs.push_back(p.data());
            lens.push_back(static_cast<int>(p.size()));
        }
        st = transcribe_run_batch(session, ptrs.data(), lens.data(), static_cast<int>(ptrs.size()), &run_params);
        CHECK(st == TRANSCRIBE_OK);
        CHECK(transcribe_batch_n_results(session) == static_cast<int>(ptrs.size()));
        for (int i = 0; st == TRANSCRIBE_OK && i < static_cast<int>(ptrs.size()); ++i) {
            CHECK(transcribe_batch_status(session, i) == TRANSCRIBE_OK);
            const char * text = transcribe_batch_full_text(session, i);
            CHECK(text != nullptr && singles[static_cast<size_t>(i)] == text);
        }
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    CHECK(wall_ms < 120000.0);

    transcribe_session_free(session);
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_v4_e2e_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "gigaam_v4_e2e_smoke: ok\n");
    return EXIT_SUCCESS;
}
