// tinyasr_e2e_smoke.cpp - real-model public-ABI transcript smoke.
//
// Set TRANSCRIBE_TINYASR_GGUF to a TinyASR GGUF. Runs CPU inference on
// samples/jfk.wav through the public C ABI and checks the JFK transcript,
// language hint handling, word/token result accessors, and timings.

#include "transcribe.h"
#include "wav.h"

#include <sys/stat.h>

#include <algorithm>
#include <cctype>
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

const char * const kReference =
    "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.";

void check_stream(transcribe_session * session, const std::vector<float> & pcm, const std::string & offline_text) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = "en";
    transcribe_stream_params stream_params;
    transcribe_stream_params_init(&stream_params);
    stream_params.commit_policy = TRANSCRIBE_STREAM_COMMIT_ON_FINALIZE;
    CHECK(transcribe_stream_begin(session, &params, &stream_params) == TRANSCRIBE_OK);
    transcribe_stream_update update;
    transcribe_stream_update_init(&update);
    bool saw_partial = false;
    for (int pos = 0; pos < static_cast<int>(pcm.size()); pos += 1280) {
        const int count = std::min(1280, static_cast<int>(pcm.size()) - pos);
        CHECK(transcribe_stream_feed(session, pcm.data() + pos, count, &update) == TRANSCRIBE_OK);
        CHECK_EQ(update.input_received_ms, (pos + count) / 16);
        CHECK(!update.is_final);
        if (update.result_changed && transcribe_full_text(session) != nullptr &&
            transcribe_full_text(session)[0] != '\0') {
            saw_partial = true;
        }
    }
    CHECK(saw_partial);
    CHECK(transcribe_stream_finalize(session, &update) == TRANSCRIBE_OK);
    CHECK(update.is_final);
    CHECK_EQ(update.input_received_ms, static_cast<int64_t>(pcm.size()) / 16);
    CHECK_EQ(update.audio_committed_ms, update.input_received_ms);
    CHECK_EQ(update.buffered_ms, 0);
    CHECK(std::strcmp(transcribe_full_text(session), offline_text.c_str()) == 0);
    CHECK_EQ(transcribe_stream_n_committed_tokens(session), transcribe_n_tokens(session));
    CHECK_EQ(transcribe_stream_n_committed_segments(session), 1);
    transcribe_stream_text text;
    transcribe_stream_text_init(&text);
    CHECK(transcribe_stream_get_text(session, &text) == TRANSCRIBE_OK);
    CHECK(text.full_text != nullptr && std::strcmp(text.full_text, offline_text.c_str()) == 0);
    CHECK(text.committed_text != nullptr && std::strcmp(text.committed_text, offline_text.c_str()) == 0);
    CHECK_EQ(text.tentative_text_bytes, 0);
    transcribe_stream_reset(session);
    CHECK(transcribe_stream_get_state(session) == TRANSCRIBE_STREAM_IDLE);
}

// Streams past the 30 s offline cap keep the live transcript. The clip ends in
// speech, so its last word only appears once finalize flushes the final chunk.
std::string stream_long(transcribe_session * session, const std::vector<float> & pcm, int packet) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = "en";
    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    for (int pos = 0; pos < static_cast<int>(pcm.size()); pos += packet) {
        const int count = std::min(packet, static_cast<int>(pcm.size()) - pos);
        CHECK(transcribe_stream_feed(session, pcm.data() + pos, count, nullptr) == TRANSCRIBE_OK);
    }
    transcribe_stream_update update;
    transcribe_stream_update_init(&update);
    CHECK(transcribe_stream_finalize(session, &update) == TRANSCRIBE_OK);
    CHECK_EQ(update.audio_committed_ms, static_cast<int64_t>(pcm.size()) / 16);
    const std::string text = transcribe_full_text(session);
    transcribe_stream_reset(session);
    return text;
}

void check_long_stream(transcribe_session * session, const std::vector<float> & pcm) {
    // Cut 0.24 s of trailing silence so the clip stops right after "country".
    std::vector<float> audio;
    for (int i = 0; i < 4; ++i) {
        audio.insert(audio.end(), pcm.begin(), pcm.end());
    }
    audio.resize(audio.size() - 3840);
    const std::string text = stream_long(session, audio, 1280);
    CHECK(text == stream_long(session, audio, static_cast<int>(audio.size())));
    int countries = 0;
    for (size_t at = text.find("country"); at != std::string::npos; at = text.find("country", at + 1)) {
        ++countries;
    }
    CHECK_EQ(countries, 8);
}

void check_stream_abort(transcribe_session * session, const std::vector<float> & pcm) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = "en";
    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_stream_feed(session, pcm.data(), std::min(32000, static_cast<int>(pcm.size())), nullptr) ==
          TRANSCRIBE_OK);
    const std::string prefix = transcribe_full_text(session);
    CHECK(!prefix.empty());
    transcribe_stream_reset(session);

    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    transcribe_set_abort_callback(session, [](void *) { return true; }, nullptr);
    CHECK(transcribe_stream_feed(session, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_was_aborted(session));
    transcribe_set_abort_callback(session, nullptr, nullptr);
    transcribe_stream_reset(session);
}

}  // namespace

int main() {
    const char * model_env = std::getenv("TRANSCRIBE_TINYASR_GGUF");
    if (model_env == nullptr || model_env[0] == '\0' || !file_exists(model_env)) {
        std::fprintf(stderr, "tinyasr_e2e_smoke: TRANSCRIBE_TINYASR_GGUF is unset or missing; skipping\n");
        return 77;
    }

    const char *      audio_env  = std::getenv("TRANSCRIBE_TEST_AUDIO");
    const std::string audio_path = audio_env != nullptr && audio_env[0] != '\0' ?
                                       audio_env :
                                       std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav";
    if (!file_exists(audio_path)) {
        std::fprintf(stderr, "tinyasr_e2e_smoke: audio not found: %s\n", audio_path.c_str());
        return EXIT_FAILURE;
    }

    transcribe_model_load_params load_params;
    transcribe_model_load_params_init(&load_params);
    load_params.backend      = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    transcribe_status  st    = transcribe_model_load_file(model_env, &load_params, &model);
    if (st != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "FAIL load: %s\n", transcribe_status_string(st));
        return EXIT_FAILURE;
    }

    CHECK(std::strcmp(transcribe_model_arch_string(model), "audiocpp") == 0);
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    CHECK_EQ(caps.max_timestamp_kind, TRANSCRIBE_TIMESTAMPS_TOKEN);
    CHECK(caps.supports_streaming);
    CHECK(!caps.supports_language_detect);

    std::vector<float> pcm;
    std::string        wav_error;
    if (!transcribe_cli::load_wav_mono_16k(audio_path, pcm, wav_error)) {
        std::fprintf(stderr, "FAIL audio load: %s\n", wav_error.c_str());
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    transcribe_session_params session_params;
    transcribe_session_params_init(&session_params);
    transcribe_session * session = nullptr;
    st                           = transcribe_session_init(model, &session_params, &session);
    if (st != TRANSCRIBE_OK || session == nullptr) {
        std::fprintf(stderr, "FAIL session init: %s\n", transcribe_status_string(st));
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    const auto            start = std::chrono::steady_clock::now();
    transcribe_run_params run_params;
    transcribe_run_params_init(&run_params);
    run_params.language = "en";
    st                  = transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), &run_params);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL run explicit language: %s\n", transcribe_status_string(st));
        transcribe_session_free(session);
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }
    const std::string explicit_text = transcribe_full_text(session);
    const int         distance      = edit_distance(explicit_text, std::string(kReference));
    std::fprintf(stderr, "tinyasr_e2e_smoke: text=\"%s\" edit_distance=%d\n", explicit_text.c_str(), distance);
    CHECK(!explicit_text.empty());
    CHECK(distance <= 2);
    CHECK(explicit_text.find("And so") == 0);
    CHECK(explicit_text.back() == '.');
    CHECK_EQ(transcribe_n_segments(session), 1);
    CHECK_EQ(transcribe_n_words(session), 22);
    CHECK_EQ(transcribe_n_tokens(session), 33);
    CHECK_EQ(transcribe_returned_timestamp_kind(session), TRANSCRIBE_TIMESTAMPS_TOKEN);

    transcribe_segment segment;
    transcribe_segment_init(&segment);
    CHECK(transcribe_get_segment(session, 0, &segment) == TRANSCRIBE_OK);
    CHECK(segment.n_words == 22);
    CHECK(segment.n_tokens == 33);

    transcribe_timings timings;
    transcribe_timings_init(&timings);
    CHECK(transcribe_get_timings(session, &timings) == TRANSCRIBE_OK);
    CHECK(timings.load_ms > 0.0f);
    CHECK(timings.mel_ms > 0.0f);
    CHECK(timings.encode_ms > 0.0f);
    CHECK(timings.decode_ms > 0.0f);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    CHECK(wall_ms < 120000.0);

    // Auto/no language hint uses the pack's first language and must produce
    // the same transcript.
    transcribe_run_params auto_params;
    transcribe_run_params_init(&auto_params);
    st = transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), &auto_params);
    CHECK(st == TRANSCRIBE_OK);
    CHECK(std::strcmp(transcribe_full_text(session), explicit_text.c_str()) == 0);
    CHECK_EQ(transcribe_n_words(session), 22);
    CHECK_EQ(transcribe_n_tokens(session), 33);

    check_stream(session, pcm, explicit_text);
    check_stream_abort(session, pcm);
    check_long_stream(session, pcm);

    // Hard input cap: 30 s (480000 samples) is accepted by the family; one
    // sample past it must be rejected before decode.
    std::vector<float>    too_long(480001, 0.0f);
    transcribe_run_params long_params;
    transcribe_run_params_init(&long_params);
    long_params.language = "en";
    CHECK(transcribe_run(session, too_long.data(), static_cast<int>(too_long.size()), &long_params) ==
          TRANSCRIBE_ERR_INPUT_TOO_LONG);

    transcribe_session_free(session);
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "tinyasr_e2e_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "tinyasr_e2e_smoke: ok\n");
    return EXIT_SUCCESS;
}
