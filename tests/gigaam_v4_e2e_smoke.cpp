// gigaam_v4_e2e_smoke.cpp - real-model, public-C-ABI transcript smoke for
// GigaAM-v4 (Zapformer encoder + RNN-T).
//
// Set TRANSCRIBE_GIGAAM_V4_GGUF to a gigaam-v4-e2e-rnnt GGUF (any quant).
// The test transcribes
//   - samples/ru.wav, whose encoder length is odd (T_enc = 113), so the
//     padded-tail masks are exercised;
//   - samples/fleurs-en.wav;
//   - samples/dots.wav (35 s, T_enc = 883), encoded in two windows whose
//     second one would start on odd frame 391: its transcript is the PyTorch
//     reference run on the same windows, started on even frame 390 as
//     model.cpp does. Starting on 391 instead changes "future you" to
//     "future. You". Checked exactly for F32, F16 and Q8_0 (the K-quants drop
//     a comma there) and skipped for other quants;
// then runs the clips as one transcribe_run_batch call (the per-utterance
// Zapformer batch path) and checks that each batch result matches its single
// run. All of it runs on CPU and, when a GPU backend is available, again on
// it (Zapformer attention takes the flash-attention path there).

#include "gguf.h"
#include "transcribe.h"
#include "wav.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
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
    const char * reference;     // PyTorch GigaAMDualASR e2e transcript (F32, CPU)
    int          max_distance;  // byte edit distance allowed
    bool         exact_quants;  // only checked on F32, F16 and Q8_0 files
};

const Case kCases[] = {
    { "ru.wav",        "Важно различать глаголы и дополнения.",                                                2, false },
    { "fleurs-en.wav",
     "However, due to the slow communication channels styles in the West could lag behind by 25 to 30 years.", 2,
     false                                                                                                              },
    { "dots.wav",
     "Of course, it was impossible to connect the dots looking forward when I was in college, but it was very, very "
      "clear looking backwards 10 years later again, you can't connect the dots looking forward, you can only connect "
      "them looking backwards so you have to trust that the dots will somehow connect in your future you have to trust "
      "in something your gut, destiny, life, karma, whatever because believing that the dots will connect down the "
      "road will give you the confidence to follow your heart even when it leads you off the well-worn path, and that "
      "will make all the difference.",                                                                         0, true  },
};

// general.file_type (u32, not exposed by transcribe_model_meta_val_str):
// 0 = F32, 1 = F16, 7 = Q8_0.
bool is_exact_quant(const char * model_path) {
    gguf_init_params gp{};
    gp.no_alloc       = true;
    gguf_context * gg = gguf_init_from_file(model_path, gp);
    if (gg == nullptr) {
        return false;
    }
    const int64_t key = gguf_find_key(gg, "general.file_type");
    const bool    exact =
        key >= 0 && gguf_get_kv_type(gg, key) == GGUF_TYPE_UINT32 &&
        (gguf_get_val_u32(gg, key) == 0 || gguf_get_val_u32(gg, key) == 1 || gguf_get_val_u32(gg, key) == 7);
    gguf_free(gg);
    return exact;
}

// Load the model on `backend`, transcribe every case singly and as one batch.
// Returns false when the model does not load on that backend.
bool run_suite(const char * model_path, transcribe_backend_request backend, const char * label) {
    transcribe_model_load_params load_params;
    transcribe_model_load_params_init(&load_params);
    load_params.backend      = backend;
    transcribe_model * model = nullptr;
    transcribe_status  st    = transcribe_model_load_file(model_path, &load_params, &model);
    if (st != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "FAIL load (%s): %s\n", label, transcribe_status_string(st));
        ++g_failures;
        return false;
    }
    const char * bound = transcribe_model_backend(model);
    std::fprintf(stderr, "gigaam_v4_e2e_smoke: [%s] backend %s\n", label, bound != nullptr ? bound : "(null)");

    CHECK(std::strcmp(transcribe_model_arch_string(model), "gigaam") == 0);
    CHECK(std::strcmp(transcribe_model_variant_string(model), "gigaam-v4-e2e-rnnt") == 0);
    const bool exact = is_exact_quant(model_path);

    transcribe_session_params session_params;
    transcribe_session_params_init(&session_params);
    transcribe_session * session = nullptr;
    st                           = transcribe_session_init(model, &session_params, &session);
    if (st != TRANSCRIBE_OK || session == nullptr) {
        std::fprintf(stderr, "FAIL session init (%s): %s\n", label, transcribe_status_string(st));
        ++g_failures;
        transcribe_model_free(model);
        return true;
    }

    transcribe_run_params run_params;
    transcribe_run_params_init(&run_params);
    run_params.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;

    std::vector<std::vector<float>> pcms;
    std::vector<std::string>        singles;
    std::vector<const char *>       names;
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
        std::fprintf(stderr, "gigaam_v4_e2e_smoke: [%s] %s text=\"%s\" edit_distance=%d\n", label, c.wav,
                     actual.c_str(), distance);
        CHECK(!actual.empty());
        if (c.exact_quants && !exact) {
            std::fprintf(stderr, "gigaam_v4_e2e_smoke: [%s] %s transcript not checked for this quant\n", label, c.wav);
        } else if (distance > c.max_distance) {
            std::fprintf(stderr, "FAIL [%s] %s: edit_distance=%d > %d\n  expected \"%s\"\n", label, c.wav, distance,
                         c.max_distance, c.reference);
            ++g_failures;
        }
        CHECK(transcribe_n_tokens(session) > 0);

        transcribe_timings timings;
        transcribe_timings_init(&timings);
        CHECK(transcribe_get_timings(session, &timings) == TRANSCRIBE_OK);
        CHECK(timings.mel_ms > 0.0f);
        CHECK(timings.encode_ms > 0.0f);

        pcms.push_back(std::move(pcm));
        singles.push_back(actual);
        names.push_back(c.wav);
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
            if (text == nullptr || singles[static_cast<size_t>(i)] != text) {
                std::fprintf(stderr, "FAIL [%s] batch %s: batch=\"%s\" single=\"%s\"\n", label,
                             names[static_cast<size_t>(i)], text != nullptr ? text : "(null)",
                             singles[static_cast<size_t>(i)].c_str());
                ++g_failures;
            }
        }
    }

    transcribe_session_free(session);
    transcribe_model_free(model);
    return true;
}

}  // namespace

int main() {
    const char * model_env = std::getenv("TRANSCRIBE_GIGAAM_V4_GGUF");
    if (model_env == nullptr || model_env[0] == '\0' || !file_exists(model_env)) {
        std::fprintf(stderr, "gigaam_v4_e2e_smoke: TRANSCRIBE_GIGAAM_V4_GGUF is unset or missing; skipping\n");
        return 77;
    }

    const auto start = std::chrono::steady_clock::now();
    run_suite(model_env, TRANSCRIBE_BACKEND_CPU, "cpu");

    const transcribe_backend_request gpus[] = { TRANSCRIBE_BACKEND_METAL, TRANSCRIBE_BACKEND_VULKAN,
                                                TRANSCRIBE_BACKEND_CUDA, TRANSCRIBE_BACKEND_ROCM };
    for (const transcribe_backend_request gpu : gpus) {
        if (transcribe_backend_available(gpu)) {
            run_suite(model_env, gpu, "gpu");
            break;
        }
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    CHECK(wall_ms < 240000.0);

    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_v4_e2e_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "gigaam_v4_e2e_smoke: ok\n");
    return EXIT_SUCCESS;
}
