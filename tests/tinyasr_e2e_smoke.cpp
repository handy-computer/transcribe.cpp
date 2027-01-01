// Public ABI only. Expected text and token counts from the INT4-derived F32 CPU reference.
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
    { "jfk.wav",       nullptr, 33,
     "And so, my fellow Americans ask not what your country can do for you. Ask what you can do for your country." },
    { "fleurs-en.wav", "en",    41,
     "However, due to the slow communication channels, styles in the West could lag behind by 25-30 years."        },
    { "fleurs-ru.wav", "ru",    52,
     "В различных местах Рима были установлены большие телевизионные экраны, с помощью которых люди могли "
      "наблюдать за церемонией."                                                                                   },
    { "uk-short.wav",  "uk",    51,
     "Управління надзвичайними ситуаціями північних морянських островів інформувало, що в Україні не було "
      "повідомлення про жодні шкоди."                                                                              },
};

struct Span {
    int64_t t0;
    int64_t t1;
};

std::vector<Span> word_spans(const transcribe_session * session) {
    std::vector<Span> spans;
    for (int i = 0; i < transcribe_n_words(session); ++i) {
        transcribe_word word;
        transcribe_word_init(&word);
        CHECK(transcribe_get_word(session, i, &word) == TRANSCRIBE_OK);
        spans.push_back({ word.t0_ms, word.t1_ms });
    }
    return spans;
}

bool same_spans(const std::vector<Span> & a, const std::vector<Span> & b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const Span & x, const Span & y) { return x.t0 == y.t0 && x.t1 == y.t1; });
}

// Word and token times are greedy emission frames of a TDT pack: ordered, not
// overlapping, inside the audio, and the words spell the text.
void check_times(const transcribe_session * session, int n_samples) {
    const int64_t audio_ms = (n_samples + 8) / 16;
    const int     n_words  = transcribe_n_words(session);
    const int     n_tokens = transcribe_n_tokens(session);
    CHECK(transcribe_returned_timestamp_kind(session) == TRANSCRIBE_TIMESTAMPS_TOKEN);
    CHECK(n_words > 0 && n_tokens >= n_words);

    int64_t previous = 0;
    for (int i = 0; i < n_tokens; ++i) {
        transcribe_token token;
        transcribe_token_init(&token);
        CHECK(transcribe_get_token(session, i, &token) == TRANSCRIBE_OK);
        CHECK(token.t0_ms >= previous && token.t1_ms >= token.t0_ms && token.t1_ms <= audio_ms);
        CHECK(token.word_index >= -1 && token.word_index < n_words);
        previous = token.t1_ms;
    }

    std::string joined;
    previous = 0;
    for (int i = 0; i < n_words; ++i) {
        transcribe_word word;
        transcribe_word_init(&word);
        CHECK(transcribe_get_word(session, i, &word) == TRANSCRIBE_OK);
        CHECK(word.t0_ms >= previous && word.t1_ms >= word.t0_ms && word.t1_ms <= audio_ms);
        CHECK(word.text && word.text[0] != '\0');
        CHECK(word.n_tokens > 0 && word.first_token >= 0 && word.first_token + word.n_tokens <= n_tokens);
        transcribe_token first;
        transcribe_token_init(&first);
        CHECK(transcribe_get_token(session, word.first_token, &first) == TRANSCRIBE_OK);
        CHECK(first.word_index == i && first.t0_ms == word.t0_ms);
        transcribe_token last;
        transcribe_token_init(&last);
        CHECK(transcribe_get_token(session, word.first_token + word.n_tokens - 1, &last) == TRANSCRIBE_OK);
        CHECK(last.word_index == i && last.t1_ms == word.t1_ms);
        previous = word.t1_ms;
        joined += (i ? " " : "") + std::string(word.text ? word.text : "");
    }
    CHECK(joined == transcribe_full_text(session));

    const std::vector<Span> words = word_spans(session);
    transcribe_segment      segment;
    transcribe_segment_init(&segment);
    CHECK(transcribe_get_segment(session, 0, &segment) == TRANSCRIBE_OK);
    CHECK(segment.n_words == n_words && segment.first_word == 0 && segment.n_tokens == n_tokens);
    CHECK(!words.empty() && segment.t0_ms == words.front().t0 && segment.t1_ms == words.back().t1);
    // Not collapsed to a point: the speech fills more than half of the clip.
    CHECK(!words.empty() && words.back().t1 - words.front().t0 > audio_ms / 2);
}

// A coarser request keeps the text and the same times, and drops finer rows.
void check_granularities(transcribe_session * session, const float * pcm, int n) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    CHECK(transcribe_run(session, pcm, n, &params) == TRANSCRIBE_OK);
    const std::string       text  = transcribe_full_text(session);
    const std::vector<Span> words = word_spans(session);
    CHECK(!words.empty());
    if (words.empty()) {
        return;
    }
    for (const auto kind : { TRANSCRIBE_TIMESTAMPS_NONE, TRANSCRIBE_TIMESTAMPS_SEGMENT, TRANSCRIBE_TIMESTAMPS_WORD }) {
        params.timestamps = kind;
        CHECK(transcribe_run(session, pcm, n, &params) == TRANSCRIBE_OK);
        CHECK(transcribe_returned_timestamp_kind(session) == kind);
        CHECK(text == transcribe_full_text(session));
        CHECK(transcribe_n_tokens(session) == 0);
        transcribe_segment segment;
        transcribe_segment_init(&segment);
        CHECK(transcribe_get_segment(session, 0, &segment) == TRANSCRIBE_OK);
        CHECK(segment.n_tokens == 0);
        if (kind == TRANSCRIBE_TIMESTAMPS_NONE) {
            CHECK(transcribe_n_words(session) == 0 && segment.t0_ms == 0);
        } else {
            CHECK(segment.t0_ms == words.front().t0 && segment.t1_ms == words.back().t1);
        }
        if (kind == TRANSCRIBE_TIMESTAMPS_SEGMENT) {
            CHECK(transcribe_n_words(session) == 0);
        }
        if (kind == TRANSCRIBE_TIMESTAMPS_WORD) {
            CHECK(same_spans(word_spans(session), words));
        }
    }
}

// Streams keep their token rows for the commit boundary at every granularity.
void check_stream_granularities(transcribe_session * session, const std::vector<float> & audio) {
    for (const auto kind : { TRANSCRIBE_TIMESTAMPS_NONE, TRANSCRIBE_TIMESTAMPS_SEGMENT, TRANSCRIBE_TIMESTAMPS_WORD }) {
        transcribe_run_params params;
        transcribe_run_params_init(&params);
        params.language   = "ru";
        params.timestamps = kind;
        CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
        CHECK(transcribe_stream_feed(session, audio.data(), static_cast<int>(audio.size()), nullptr) == TRANSCRIBE_OK);
        CHECK(transcribe_stream_finalize(session, nullptr) == TRANSCRIBE_OK);
        CHECK(transcribe_returned_timestamp_kind(session) == kind);
        CHECK(transcribe_n_tokens(session) > 0);
        CHECK((transcribe_n_words(session) > 0) == (kind == TRANSCRIBE_TIMESTAMPS_WORD));
        for (int i = 0; i < transcribe_n_tokens(session); ++i) {
            transcribe_token token;
            transcribe_token_init(&token);
            CHECK(transcribe_get_token(session, i, &token) == TRANSCRIBE_OK);
            CHECK(token.t0_ms == 0 && token.t1_ms == 0);
        }
        transcribe_segment segment;
        transcribe_segment_init(&segment);
        CHECK(transcribe_get_segment(session, 0, &segment) == TRANSCRIBE_OK);
        CHECK((segment.t0_ms > 0) == (kind != TRANSCRIBE_TIMESTAMPS_NONE));
        transcribe_stream_reset(session);
    }
}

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
    CHECK(transcribe_n_segments(session) == 1);
    CHECK(transcribe_n_tokens(session) == sample.tokens);
    check_times(session, n);
    transcribe_token token;
    transcribe_token_init(&token);
    CHECK(transcribe_get_token(session, sample.tokens - 1, &token) == TRANSCRIBE_OK);
    CHECK(token.id == 12);  // End-of-utterance marker is not rendered.
    CHECK(std::isnan(token.p));
    transcribe_segment segment;
    transcribe_segment_init(&segment);
    CHECK(transcribe_get_segment(session, 0, &segment) == TRANSCRIBE_OK);
    CHECK(segment.text && std::strcmp(segment.text, sample.text) == 0);
    CHECK(segment.n_tokens == sample.tokens);
    transcribe_timings timings;
    transcribe_timings_init(&timings);
    CHECK(transcribe_get_timings(session, &timings) == TRANSCRIBE_OK);
    CHECK(timings.load_ms > 0 && timings.mel_ms > 0 && timings.encode_ms > 0 && timings.decode_ms > 0);
}

// EXPERIMENTAL offline beam search, selected by an environment variable.
void set_beam(const char * width) {
#ifdef _WIN32
    _putenv_s("TRANSCRIBE_TINYASR_BEAM", width);  // empty removes it
#else
    if (*width) {
        setenv("TRANSCRIBE_TINYASR_BEAM", width, 1);
    } else {
        unsetenv("TRANSCRIBE_TINYASR_BEAM");
    }
#endif
}

// Width 1 reproduces greedy search on these clips, times included; width 4
// keeps the times ordered and inside the audio, and batch equals serial.
void check_beam(transcribe_session * session, const std::vector<float> (&audio)[4]) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    for (int i = 0; i < 4; ++i) {
        const int n     = static_cast<int>(audio[i].size());
        params.language = samples[i].language;
        CHECK(transcribe_run(session, audio[i].data(), n, &params) == TRANSCRIBE_OK);
        const std::string       greedy = transcribe_full_text(session);
        const std::vector<Span> words  = word_spans(session);
        set_beam("1");
        CHECK(transcribe_run(session, audio[i].data(), n, &params) == TRANSCRIBE_OK);
        CHECK(greedy == transcribe_full_text(session));
        CHECK(transcribe_n_tokens(session) == samples[i].tokens);
        CHECK(same_spans(words, word_spans(session)));
        set_beam("4");
        CHECK(transcribe_run(session, audio[i].data(), n, &params) == TRANSCRIBE_OK);
        std::fprintf(stderr, "%s (beam 4): %s\n", samples[i].file, transcribe_full_text(session));
        check_times(session, n);
        set_beam("");
    }

    params.language     = "en";
    const float * pcm[] = { audio[0].data(), audio[1].data() };
    const int     n[]   = { static_cast<int>(audio[0].size()), static_cast<int>(audio[1].size()) };
    set_beam("4");
    std::string serial[2];
    for (int i = 0; i < 2; ++i) {
        CHECK(transcribe_run(session, pcm[i], n[i], &params) == TRANSCRIBE_OK);
        serial[i] = transcribe_full_text(session);
    }
    CHECK(transcribe_run_batch(session, pcm, n, 2, &params) == TRANSCRIBE_OK);
    for (int i = 0; i < 2; ++i) {
        CHECK(serial[i] == transcribe_batch_full_text(session, i));
    }
    set_beam("");
}

void check_stream(transcribe_session * session, const std::vector<float> & audio, int packet) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language = "ru";
    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    transcribe_stream_update update;
    transcribe_stream_update_init(&update);
    std::string       partial;
    std::vector<Span> published;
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
            CHECK(transcribe_stream_n_committed_words(session) == 0);
            for (int i = 0; i < transcribe_n_tokens(session); ++i) {
                transcribe_token token;
                transcribe_token_init(&token);
                CHECK(transcribe_get_token(session, i, &token) == TRANSCRIBE_OK);
                CHECK(token.t1_ms <= update.input_received_ms);
                if (i < static_cast<int>(published.size())) {
                    CHECK(token.t0_ms == published[i].t0 && token.t1_ms == published[i].t1);
                } else {
                    published.push_back({ token.t0_ms, token.t1_ms });
                }
            }
        }
    }
    CHECK(!partial.empty());
    CHECK(transcribe_stream_finalize(session, &update) == TRANSCRIBE_OK);
    CHECK(update.is_final && update.buffered_ms == 0 && update.audio_committed_ms == update.input_received_ms);
    CHECK(transcribe_stream_n_committed_tokens(session) == transcribe_n_tokens(session));
    CHECK(transcribe_stream_n_committed_segments(session) == 1);
    CHECK(transcribe_stream_n_committed_words(session) == transcribe_n_words(session));
    check_times(session, static_cast<int>(audio.size()));
    // Greedy streaming has different punctuation from the full-context pass.
    const char * expected =
        "В различных местах Рима были установлены большие телевизионные экраны, с помощью которых "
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

void check_long_offline(transcribe_session *       session,
                        transcribe_model *         model,
                        const std::vector<float> & short_audio,
                        int                        sample_index,
                        const char *               language) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language       = language;
    const std::string ref = samples[sample_index].text;

    // Exactly 35.0 s stays on the full-context path.
    const std::vector<float> exact(35 * 16000);
    CHECK(transcribe_run(session, exact.data(), static_cast<int>(exact.size()), &params) == TRANSCRIBE_OK);

    // Just past 35 s takes the long-form segmented path: cut at pauses into
    // <=30 s pieces, each decoded full-context, token ids joined and rendered
    // once. The result must be deterministic and free of stream bookkeeping.
    std::vector<float> over = exact;
    over.push_back(0.0f);
    CHECK(transcribe_run(session, over.data(), static_cast<int>(over.size()), &params) == TRANSCRIBE_OK);
    const std::string long_text = transcribe_full_text(session);
    CHECK(transcribe_stream_get_state(session) == TRANSCRIBE_STREAM_IDLE);
    CHECK(transcribe_stream_revision(session) == 0);
    CHECK(transcribe_stream_n_committed_tokens(session) == 0);
    CHECK(transcribe_run(session, over.data(), static_cast<int>(over.size()), &params) == TRANSCRIBE_OK);
    CHECK(long_text == transcribe_full_text(session));

    // The same audio built by repeating the clip decodes without loss and is
    // deterministic too.
    std::vector<float> repeated;
    while (repeated.size() < static_cast<size_t>(16 * 40000)) {
        repeated.insert(repeated.end(), short_audio.begin(), short_audio.end());
    }
    CHECK(transcribe_run(session, repeated.data(), static_cast<int>(repeated.size()), &params) == TRANSCRIBE_OK);
    const std::string repeat_text = transcribe_full_text(session);
    CHECK(!repeat_text.empty());
    check_times(session, static_cast<int>(repeated.size()));
    const std::vector<Span> repeat_words = word_spans(session);
    CHECK(!repeat_words.empty() && repeat_words.back().t0 > 30000);

    // Streaming past the segmentation threshold resets encoder/decoder state
    // at pauses; already committed text (the returned full text) must only
    // ever grow as a prefix across updates.
    CHECK(transcribe_stream_begin(session, &params, nullptr) == TRANSCRIBE_OK);
    {
        std::string              seen;
        transcribe_stream_update update;
        transcribe_stream_update_init(&update);
        for (int pos = 0; pos < static_cast<int>(repeated.size()); pos += 1280) {
            const int take = std::min(1280, static_cast<int>(repeated.size()) - pos);
            CHECK(transcribe_stream_feed(session, repeated.data() + pos, take, &update) == TRANSCRIBE_OK);
            if (update.result_changed) {
                const std::string now = transcribe_full_text(session);
                CHECK(now.compare(0, seen.size(), seen) == 0);
                seen = now;
            }
        }
        CHECK(transcribe_stream_finalize(session, nullptr) == TRANSCRIBE_OK);
        CHECK(transcribe_full_text(session) != nullptr && transcribe_full_text(session)[0] != '\0');
        check_times(session, static_cast<int>(repeated.size()));
        const std::vector<Span> words = word_spans(session);
        CHECK(!words.empty() && words.back().t0 > 30000);
    }
    transcribe_stream_reset(session);

    // A short run after a long run matches a fresh session's result.
    transcribe_session *      fresh = nullptr;
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    CHECK(transcribe_session_init(model, &sp, &fresh) == TRANSCRIBE_OK);
    CHECK(transcribe_run(fresh, short_audio.data(), static_cast<int>(short_audio.size()), &params) == TRANSCRIBE_OK);
    const std::string fresh_text = transcribe_full_text(fresh);
    CHECK(fresh_text == ref);
    CHECK(transcribe_run(session, short_audio.data(), static_cast<int>(short_audio.size()), &params) == TRANSCRIBE_OK);
    CHECK(fresh_text == transcribe_full_text(session));
    transcribe_session_free(fresh);

    // Cancellation on the long path.
    int polls = 0;
    transcribe_set_abort_callback(session, [](void * p) { return ++*static_cast<int *>(p) > 4; }, &polls);
    CHECK(transcribe_run(session, repeated.data(), static_cast<int>(repeated.size()), &params) ==
          TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_was_aborted(session));
    transcribe_set_abort_callback(session, nullptr, nullptr);
    CHECK(transcribe_run(session, short_audio.data(), static_cast<int>(short_audio.size()), &params) == TRANSCRIBE_OK);
    CHECK(fresh_text == transcribe_full_text(session));

    // Mixed short and long batch items.
    const float * batch_pcm[]  = { short_audio.data(), repeated.data(), short_audio.data() };
    const int     batch_lens[] = { static_cast<int>(short_audio.size()), static_cast<int>(repeated.size()),
                                   static_cast<int>(short_audio.size()) };
    CHECK(transcribe_run_batch(session, batch_pcm, batch_lens, 3, &params) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_n_results(session) == 3);
    for (int i = 0; i < 3; ++i) {
        CHECK(transcribe_batch_status(session, i) == TRANSCRIBE_OK);
    }
    CHECK(fresh_text == transcribe_batch_full_text(session, 0));
    CHECK(repeat_text == transcribe_batch_full_text(session, 1));
    CHECK(fresh_text == transcribe_batch_full_text(session, 2));
    CHECK(transcribe_batch_returned_timestamp_kind(session, 1) == TRANSCRIBE_TIMESTAMPS_TOKEN);
    CHECK(transcribe_batch_n_words(session, 1) == static_cast<int>(repeat_words.size()));
    for (int i = 0; i < transcribe_batch_n_words(session, 1) && i < static_cast<int>(repeat_words.size()); ++i) {
        transcribe_word word;
        transcribe_word_init(&word);
        CHECK(transcribe_batch_get_word(session, 1, i, &word) == TRANSCRIBE_OK);
        CHECK(word.t0_ms == repeat_words[i].t0 && word.t1_ms == repeat_words[i].t1);
    }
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
    transcribe_model *   model =
        session != nullptr ? const_cast<transcribe_model *>(transcribe_get_model(session)) : nullptr;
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
        if (i == 0) {
            // Ties the times to the recording: after a pause, "ask not" is
            // spoken from 3.3 s to 4.3 s. Catches a wrong frame period.
            const std::vector<Span> words = word_spans(session);
            CHECK(words.size() == 22 && words[5].t0 >= 3280 && words[5].t0 <= 4320);
        }
    }

    check_beam(session, audio);
    check_granularities(session, audio[0].data(), static_cast<int>(audio[0].size()));
    check_sample(session, samples[3], audio[3].data(), static_cast<int>(audio[3].size()));

    // The request must fail before the previous result is cleared.
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    const float * pcm[] = { audio[0].data(), audio[1].data() };
    const int     n[]   = { static_cast<int>(audio[0].size()), static_cast<int>(audio[1].size()) };
    params.language     = "de";
    CHECK(transcribe_run(session, pcm[0], n[0], &params) == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);
    params.language = "en";
    CHECK(std::strcmp(transcribe_full_text(session), samples[3].text) == 0);

    CHECK(transcribe_run_batch(session, pcm, n, 2, &params) == TRANSCRIBE_OK);
    for (int i = 0; i < 2; ++i) {
        CHECK(transcribe_batch_returned_timestamp_kind(session, i) == TRANSCRIBE_TIMESTAMPS_TOKEN);
        CHECK(transcribe_batch_n_words(session, i) > 0);
    }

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
    check_stream_granularities(session, audio[2]);
    check_stream_abort(session, audio[2]);
    check_long_offline(session, model, audio[2], 2, "ru");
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
