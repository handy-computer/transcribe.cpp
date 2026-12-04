// gigaam_stream_real_smoke.cpp - real-model golden parity for GigaAM-v4
// streaming.
//
// Set TRANSCRIBE_GIGAAM_V4_GGUF to a GigaAM-v4 GGUF converted from the pinned
// checkpoint with its streaming config. The expected transcripts below are
// `GigaAMStreaming` from `modeling_gigaam.py` at the pinned revision, run on
// samples/jfk.wav with 100 ms packets at each advertised future context. The
// test drives the same audio through the public stream API with 100 ms feeds
// and requires an exact match.
//
// The expectation is pinned for the F32 conversion; other quantizations may
// differ in punctuation.

#include "transcribe.h"
#include "wav.h"

#include <sys/stat.h>

#include <algorithm>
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

bool set_env(const char * name, const char * value) {
#if defined(_WIN32)
    return _putenv_s(name, value) == 0;
#else
    return ::setenv(name, value, 1) == 0;
#endif
}

// Context preset and its reference transcript on samples/jfk.wav.
struct Case {
    const char * context_ms;
    const char * text;
};

constexpr Case kCases[] = {
    { "160",
     "And so my fellow Americans, ask not what your country can do for you ask what you can do for your country." },
    { "320",
     "And so my fellow Americans ask not what your country can do for you ask what you can do for your country."  },
    { "640",
     "And so my fellow Americans, ask not what your country can do for you ask what you can do for your country." },
};

constexpr int kFeedMs     = 100;
constexpr int kSampleRate = 16000;

std::string stream_once(transcribe_model * model, const std::vector<float> & pcm) {
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    transcribe_session * session = nullptr;
    if (const transcribe_status st = transcribe_session_init(model, &sp, &session); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "stream: session init failed: %s\n", transcribe_status_string(st));
        ++g_failures;
        return {};
    }
    transcribe_run_params    rp;
    transcribe_stream_params stream_params;
    transcribe_run_params_init(&rp);
    transcribe_stream_params_init(&stream_params);
    if (const transcribe_status st = transcribe_stream_begin(session, &rp, &stream_params); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "stream: begin failed: %s\n", transcribe_status_string(st));
        ++g_failures;
        transcribe_session_free(session);
        return {};
    }

    const size_t feed_samples = static_cast<size_t>(kFeedMs) * kSampleRate / 1000;
    for (size_t pos = 0; pos < pcm.size(); pos += feed_samples) {
        const size_t             take = std::min(feed_samples, pcm.size() - pos);
        transcribe_stream_update update;
        transcribe_stream_update_init(&update);
        if (const transcribe_status st =
                transcribe_stream_feed(session, pcm.data() + pos, static_cast<int>(take), &update);
            st != TRANSCRIBE_OK) {
            std::fprintf(stderr, "stream: feed failed: %s\n", transcribe_status_string(st));
            ++g_failures;
            break;
        }
    }
    transcribe_stream_update final_update;
    transcribe_stream_update_init(&final_update);
    if (const transcribe_status st = transcribe_stream_finalize(session, &final_update); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "stream: finalize failed: %s\n", transcribe_status_string(st));
        ++g_failures;
    }
    const char * text = transcribe_full_text(session);
    std::string  out  = text != nullptr ? text : "";
    transcribe_session_free(session);
    return out;
}

}  // namespace

int main() {
    const char * model_env = std::getenv("TRANSCRIBE_GIGAAM_V4_GGUF");
    if (model_env == nullptr || model_env[0] == '\0' || !file_exists(model_env)) {
        std::fprintf(stderr, "gigaam_stream_real_smoke: TRANSCRIBE_GIGAAM_V4_GGUF is unset or missing; skipping\n");
        return 77;
    }
    const std::string  wav_path = std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav";
    std::vector<float> pcm;
    std::string        wav_error;
    if (!transcribe_cli::load_wav_mono_16k(wav_path, pcm, wav_error) || pcm.empty()) {
        std::fprintf(stderr, "gigaam_stream_real_smoke: %s\n", wav_error.c_str());
        return EXIT_FAILURE;
    }

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    transcribe_model * model = nullptr;
    if (const transcribe_status st = transcribe_model_load_file(model_env, &mp, &model); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "gigaam_stream_real_smoke: load failed: %s\n", transcribe_status_string(st));
        return EXIT_FAILURE;
    }

    for (const Case & c : kCases) {
        if (!set_env("TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS", c.context_ms)) {
            std::fprintf(stderr, "gigaam_stream_real_smoke: cannot set the context preset\n");
            ++g_failures;
            continue;
        }
        const std::string text = stream_once(model, pcm);
        if (text != c.text) {
            std::fprintf(stderr, "FAIL %s ms:\n  got:  %s\n  want: %s\n", c.context_ms, text.c_str(), c.text);
            ++g_failures;
        }
    }

    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_stream_real_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "gigaam_stream_real_smoke: ok\n");
    return EXIT_SUCCESS;
}
