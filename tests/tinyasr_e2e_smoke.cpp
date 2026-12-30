// Public ABI only. Expected text and token counts from the F32 CPU reference.
#include "transcribe.h"
#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

struct Sample {
    const char * file;
    const char * language;
    int          tokens;
    const char * text;
};

constexpr Sample samples[] = {
    { "jfk.wav",       nullptr, 32,
     "And so, my fellow Americans ask not what your country can do for you, ask what you can do for your country." },
    { "fleurs-en.wav", "en",    42,
     "However, due to the slow communication channels, styles in the West could lag behind by 25 to 30 years."     },
    { "fleurs-ru.wav", "ru",    52,
     "В различных местах Рима были установлены большие телевизионные экраны, с помощью которых люди могли "
      "наблюдать за церемонией."                                                                                   },
    { "uk-short.wav",  "uk",    51,
     "Управління надзвичайними ситуаціями північних морянських островів інформувало, що в Україні не було "
      "повідомлення про жодні шкоди."                                                                              },
};

void check_sample(transcribe_session * session, const Sample & sample, const float * pcm, int n) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = sample.language;
    const auto st   = transcribe_run(session, pcm, n, &params);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: %s\n", sample.file, transcribe_status_string(st));
        ++failures;
        return;
    }
    const char * text = transcribe_full_text(session);
    std::fprintf(stderr, "%s: %s\n", sample.file, text);
    CHECK(std::strcmp(text, sample.text) == 0);
    CHECK(!transcribe_was_truncated(session));
    CHECK(transcribe_returned_timestamp_kind(session) == TRANSCRIBE_TIMESTAMPS_NONE);
    CHECK(transcribe_n_segments(session) == 1);
    CHECK(transcribe_n_words(session) == 0);
    CHECK(transcribe_n_tokens(session) == sample.tokens);
    transcribe_token token;
    transcribe_token_init(&token);
    CHECK(transcribe_get_token(session, sample.tokens - 1, &token) == TRANSCRIBE_OK);
    CHECK(token.id == 12);  // End-of-utterance marker is not rendered.
    CHECK(std::isnan(token.p));
    transcribe_segment segment;
    transcribe_segment_init(&segment);
    CHECK(transcribe_get_segment(session, 0, &segment) == TRANSCRIBE_OK);
    CHECK(segment.text && std::strcmp(segment.text, sample.text) == 0);
    CHECK(segment.n_tokens == sample.tokens && segment.n_words == 0);
    transcribe_timings timings;
    transcribe_timings_init(&timings);
    CHECK(transcribe_get_timings(session, &timings) == TRANSCRIBE_OK);
    CHECK(timings.load_ms > 0 && timings.mel_ms > 0 && timings.encode_ms > 0 && timings.decode_ms > 0);
}

void check_stream(transcribe_session * session, const std::vector<float> & audio, int packet) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = "ru";
    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    transcribe_stream_update update;
    transcribe_stream_update_init(&update);
    std::string partial;
    for (int pos = 0; pos < static_cast<int>(audio.size()); pos += packet) {
        const int count = std::min(packet, static_cast<int>(audio.size()) - pos);
        CHECK(transcribe_stream_feed(session, audio.data() + pos, count, &update) == TRANSCRIBE_OK);
        CHECK(update.input_received_ms == (pos + count) / 16);
        CHECK(!update.is_final && update.audio_committed_ms <= update.input_received_ms);
        if (update.result_changed) {
            std::string text = transcribe_full_text(session);
            CHECK(text.compare(0, partial.size(), partial) == 0);
            transcribe_stream_text progress;
            transcribe_stream_text_init(&progress);
            CHECK(transcribe_stream_get_text(session, &progress) == TRANSCRIBE_OK);
            CHECK(progress.committed_text && text == progress.committed_text);
            partial = text;
        }
    }
    CHECK(!partial.empty());
    CHECK(transcribe_stream_finalize(session, &update) == TRANSCRIBE_OK);
    CHECK(update.is_final && update.buffered_ms == 0 && update.audio_committed_ms == update.input_received_ms);
    CHECK(transcribe_stream_n_committed_tokens(session) == transcribe_n_tokens(session));
    CHECK(transcribe_stream_n_committed_segments(session) == 1);
    // Greedy streaming has different punctuation from the full-context pass.
    const char * expected =
        "В различных местах Рима были установлены большие телевизионные экраны с помощью которых "
        "люди могли наблюдать за церемонией.";
    CHECK(std::strcmp(transcribe_full_text(session), expected) == 0);
    transcribe_stream_text text;
    transcribe_stream_text_init(&text);
    CHECK(transcribe_stream_get_text(session, &text) == TRANSCRIBE_OK);
    CHECK(text.committed_text && std::strcmp(text.committed_text, expected) == 0);
    CHECK(text.tentative_text_bytes == 0);
}

void check_stream_abort(transcribe_session * session, const std::vector<float> & audio) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = "ru";
    // Count polls for a known prefix, then cancel at the next chunk
    // boundary inside a single larger feed.
    int polls       = 0;
    transcribe_set_abort_callback(
        session,
        [](void * p) {
            ++*static_cast<int *>(p);
            return false;
        },
        &polls);
    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_stream_feed(session, audio.data(), 32000, nullptr) == TRANSCRIBE_OK);
    const std::string prefix = transcribe_full_text(session);
    CHECK(!prefix.empty());
    transcribe_stream_reset(session);

    transcribe_set_abort_callback(session, [](void * p) { return (*static_cast<int *>(p))-- == 0; }, &polls);
    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_stream_feed(session, audio.data(), static_cast<int>(audio.size()), nullptr) ==
          TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_was_aborted(session));
    CHECK(prefix == transcribe_full_text(session));
    transcribe_stream_text text;
    transcribe_stream_text_init(&text);
    CHECK(transcribe_stream_get_text(session, &text) == TRANSCRIBE_OK);
    CHECK(text.tentative_text && prefix == text.tentative_text);
    transcribe_stream_reset(session);
    transcribe_set_abort_callback(session, nullptr, nullptr);
}

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_TINYASR_GGUF");
    if (!path || !*path || !std::filesystem::exists(path)) {
        std::fprintf(stderr, "TRANSCRIBE_TINYASR_GGUF unset or missing; skipping\n");
        return 77;
    }
    transcribe_model_load_params load;
    transcribe_model_load_params_init(&load);
    load.backend = TRANSCRIBE_BACKEND_CPU;
    transcribe_session_params config;
    transcribe_session_params_init(&config);
    config.n_ctx                 = 1;  // A fixed recurrent predictor has no decoder context window.
    transcribe_session * session = nullptr;
    const auto           st      = transcribe_open(path, &load, &config, &session);
    if (st != TRANSCRIBE_OK || !session) {
        std::fprintf(stderr, "FAIL open: %s\n", transcribe_status_string(st));
        return EXIT_FAILURE;
    }
    // An explicit CPU remains selected under AUTO. A contradictory request
    // must fail as a parameter error even when Metal is unavailable.
    load.device = transcribe_model_device(transcribe_get_model(session));
    CHECK(load.device != nullptr);
    load.backend                = TRANSCRIBE_BACKEND_METAL;
    transcribe_model * selected = nullptr;
    CHECK(transcribe_model_load_file(path, &load, &selected) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(selected == nullptr);
    transcribe_model_free(selected);
    load.backend = TRANSCRIBE_BACKEND_AUTO;
    CHECK(transcribe_model_load_file(path, &load, &selected) == TRANSCRIBE_OK);
    CHECK(transcribe_model_device(selected) == load.device);
    transcribe_model_free(selected);

    std::vector<float> audio[4];
    for (int i = 0; i < 4; ++i) {
        const auto &      sample = samples[i];
        const std::string file   = std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/" + sample.file;
        std::string       error;
        if (!transcribe_cli::load_wav_mono_16k(file, audio[i], error)) {
            std::fprintf(stderr, "FAIL %s: %s\n", sample.file, error.c_str());
            transcribe_session_free(session);
            return EXIT_FAILURE;
        }
        check_sample(session, sample, audio[i].data(), static_cast<int>(audio[i].size()));
    }

    // Both requests must fail before the previous result is cleared.
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    const float * pcm[] = { audio[0].data(), audio[1].data() };
    const int     n[]   = { static_cast<int>(audio[0].size()), static_cast<int>(audio[1].size()) };
    params.language     = "de";
    CHECK(transcribe_run(session, pcm[0], n[0], &params) == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);
    params.language   = "en";
    params.timestamps = TRANSCRIBE_TIMESTAMPS_SEGMENT;
    CHECK(transcribe_run(session, pcm[0], n[0], &params) == TRANSCRIBE_ERR_UNSUPPORTED_TIMESTAMPS);
    CHECK(std::strcmp(transcribe_full_text(session), samples[3].text) == 0);

    // A shared English hint must match the no-hint JFK run and explicit English on FLEURS.
    params.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
    CHECK(transcribe_run_batch(session, pcm, n, 2, &params) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_n_results(session) == 2);
    for (int i = 0; i < 2; ++i) {
        CHECK(transcribe_batch_status(session, i) == TRANSCRIBE_OK);
        CHECK(std::strcmp(transcribe_batch_full_text(session, i), samples[i].text) == 0);
    }
    // Invalid inputs affect their own slots. A valid, very short clip
    // exercises the one-frame encoder and overlapping convolution edges.
    std::vector<float> silence(1360);
    const float *      mixed[]   = { silence.data(), nullptr, silence.data() };
    const int          lengths[] = { 1360, 1360, 1359 };
    CHECK(transcribe_run_batch(session, mixed, lengths, 3, &params) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_status(session, 0) == TRANSCRIBE_OK);
    CHECK(std::strcmp(transcribe_batch_full_text(session, 0), "") == 0);
    CHECK(transcribe_batch_status(session, 1) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_batch_status(session, 2) == TRANSCRIBE_ERR_INPUT_TOO_SHORT);
    check_stream(session, audio[2], 1280);
    check_stream(session, audio[2], 7999);
    check_stream_abort(session, audio[2]);
    CHECK(transcribe_stream_begin(session, nullptr, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_stream_feed(session, pcm[0], 7320, nullptr) == TRANSCRIBE_OK);
    transcribe_stream_reset(session);
    CHECK(transcribe_stream_begin(session, nullptr, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_stream_finalize(session, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_n_tokens(session) == 0);
    transcribe_set_abort_callback(session, [](void *) { return true; }, nullptr);
    CHECK(transcribe_stream_begin(session, nullptr, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_stream_feed(session, pcm[0], n[0], nullptr) == TRANSCRIBE_ERR_ABORTED);
    transcribe_stream_reset(session);
    CHECK(transcribe_run(session, pcm[0], n[0], &params) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_run_batch(session, pcm, n, 2, &params) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_batch_status(session, 1) == TRANSCRIBE_ERR_ABORTED);
    transcribe_session_free(session);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
