// Fixed-geometry sparse TinyASR model and independent header/weight failures.
#include "transcribe.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

transcribe_model * load(const char * file, bool metadata_only, transcribe_status expected) {
    const std::string            path = std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/" + file;
    transcribe_model_load_params params;
    transcribe_model_load_params_init(&params);
    params.backend           = TRANSCRIBE_BACKEND_CPU;
    params.metadata_only     = metadata_only;
    transcribe_model * model = nullptr;
    const auto         st    = transcribe_model_load_file(path.c_str(), &params, &model);
    if (st != expected) {
        std::fprintf(stderr, "FAIL %s: %s, expected %s\n", file, transcribe_status_string(st),
                     transcribe_status_string(expected));
        ++failures;
    }
    CHECK((model != nullptr) == (expected == TRANSCRIBE_OK));
    return model;
}

// An aborted feed keeps the chunks it completed readable. The fixtures emit one
// token per frame, and 9000 samples hold exactly one chunk.
void check_stream_abort(transcribe_session * session) {
    const std::vector<float> audio(48000);
    int                      polls = 0;
    transcribe_set_abort_callback(
        session,
        [](void * p) {
            ++*static_cast<int *>(p);
            return false;
        },
        &polls);
    CHECK(transcribe_stream_begin(session, nullptr, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_stream_feed(session, audio.data(), 9000, nullptr) == TRANSCRIBE_OK);
    const std::string prefix = transcribe_full_text(session);
    CHECK(!prefix.empty());
    transcribe_stream_reset(session);

    // Abort at the first poll after chunk one, then two polls later, when the
    // next chunk has already decoded tokens.
    for (int extra : { 0, 2 }) {
        int remaining = polls + extra;
        transcribe_set_abort_callback(session, [](void * p) { return (*static_cast<int *>(p))-- == 0; }, &remaining);
        CHECK(transcribe_stream_begin(session, nullptr, nullptr) == TRANSCRIBE_OK);
        CHECK(transcribe_stream_feed(session, audio.data(), static_cast<int>(audio.size()), nullptr) ==
              TRANSCRIBE_ERR_ABORTED);
        CHECK(transcribe_was_aborted(session));
        CHECK(prefix == transcribe_full_text(session));
        CHECK(transcribe_stream_revision(session) == 1);
        transcribe_stream_text text;
        transcribe_stream_text_init(&text);
        CHECK(transcribe_stream_get_text(session, &text) == TRANSCRIBE_OK);
        CHECK(text.tentative_text && prefix == text.tentative_text);
        transcribe_stream_reset(session);
    }
    transcribe_set_abort_callback(session, nullptr, nullptr);
}

}  // namespace

int main() {
    transcribe_model * model = load("arch_tinyasr.gguf", false, TRANSCRIBE_OK);
    if (!model) {
        return EXIT_FAILURE;
    }
    CHECK(std::strcmp(transcribe_model_arch_string(model), "tinyasr") == 0);
    CHECK(std::strcmp(transcribe_model_variant_string(model), "tinyasr-en-ru-uk") == 0);
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    CHECK(caps.native_sample_rate == 16000);
    CHECK(caps.max_audio_ms == 0);  // long offline audio is cut into <=30 s full-context segments
    CHECK(caps.max_timestamp_kind == TRANSCRIBE_TIMESTAMPS_TOKEN);
    CHECK(!caps.supports_translate && caps.supports_streaming && !caps.supports_language_detect);
    CHECK(transcribe_model_supports(model, TRANSCRIBE_FEATURE_LONG_FORM));
    CHECK(transcribe_model_supports(model, TRANSCRIBE_FEATURE_CANCELLATION));
    CHECK(caps.n_languages == 3 && caps.languages);
    if (caps.n_languages == 3 && caps.languages) {
        CHECK(std::strcmp(caps.languages[0], "en") == 0);
        CHECK(std::strcmp(caps.languages[1], "ru") == 0);
        CHECK(std::strcmp(caps.languages[2], "uk") == 0);
    }

    transcribe_session * session = nullptr;
    CHECK(transcribe_session_init(model, nullptr, &session) == TRANSCRIBE_OK);
    if (session) {
        transcribe_session_limits limits;
        transcribe_session_limits_init(&limits);
        CHECK(transcribe_session_get_limits(session, &limits) == TRANSCRIBE_OK);
        CHECK(limits.effective_n_ctx == 0 && limits.effective_max_audio_ms == 0);

        // Exactly 35.0 s stays on the full-context path; one sample more takes
        // the segmented long-form path. Neither is rejected for length.
        const std::vector<float> exact(35 * 16000);
        const std::vector<float> over(35 * 16000 + 1);
        CHECK(transcribe_run(session, exact.data(), 1359, nullptr) == TRANSCRIBE_ERR_INPUT_TOO_SHORT);
        CHECK(transcribe_run(session, exact.data(), static_cast<int>(exact.size()), nullptr) == TRANSCRIBE_OK);
        CHECK(transcribe_run(session, over.data(), static_cast<int>(over.size()), nullptr) == TRANSCRIBE_OK);
        // Long-form offline runs leave no streaming bookkeeping on the result.
        CHECK(transcribe_stream_get_state(session) == TRANSCRIBE_STREAM_IDLE);
        CHECK(transcribe_stream_revision(session) == 0);
        CHECK(transcribe_stream_n_committed_tokens(session) == 0);
        // A short run after a long run is unaffected.
        CHECK(transcribe_run(session, exact.data(), 1359, nullptr) == TRANSCRIBE_ERR_INPUT_TOO_SHORT);
        // Cancellation on the long path.
        int polls = 0;
        transcribe_set_abort_callback(session, [](void * p) { return ++*static_cast<int *>(p) > 4; }, &polls);
        CHECK(transcribe_run(session, over.data(), static_cast<int>(over.size()), nullptr) == TRANSCRIBE_ERR_ABORTED);
        CHECK(transcribe_was_aborted(session));
        transcribe_set_abort_callback(session, nullptr, nullptr);
        // A mixed short/long batch runs both through their own paths.
        const std::vector<float> short_clip(16000);
        const float *            batch_pcm[] = { short_clip.data(), over.data(), exact.data() };
        const int batch_lens[]               = { 16000, static_cast<int>(over.size()), static_cast<int>(exact.size()) };
        CHECK(transcribe_run_batch(session, batch_pcm, batch_lens, 3, nullptr) == TRANSCRIBE_OK);
        CHECK(transcribe_batch_n_results(session) == 3);
        for (int i = 0; i < 3; ++i) {
            CHECK(transcribe_batch_status(session, i) == TRANSCRIBE_OK);
        }
        check_stream_abort(session);
        transcribe_session_free(session);
    }
    transcribe_model_free(model);

    transcribe_model * zap = load("arch_tinyasr_zapformer.gguf", false, TRANSCRIBE_OK);
    if (zap) {
        CHECK(std::strcmp(transcribe_model_arch_string(zap), "tinyasr") == 0);
        CHECK(std::strcmp(transcribe_model_variant_string(zap), "tinyasr-am") == 0);
        transcribe_capabilities zcaps;
        transcribe_capabilities_init(&zcaps);
        CHECK(transcribe_model_get_capabilities(zap, &zcaps) == TRANSCRIBE_OK);
        CHECK(zcaps.n_languages == 1 && zcaps.languages);
        if (zcaps.n_languages == 1 && zcaps.languages) {
            CHECK(std::strcmp(zcaps.languages[0], "am") == 0);
        }
        CHECK(zcaps.supports_streaming && !zcaps.supports_translate && !zcaps.supports_language_detect);
        CHECK(zcaps.max_audio_ms == 0 && transcribe_model_supports(zap, TRANSCRIBE_FEATURE_LONG_FORM));
        transcribe_session * zsession = nullptr;
        CHECK(transcribe_session_init(zap, nullptr, &zsession) == TRANSCRIBE_OK);
        if (zsession) {
            check_stream_abort(zsession);
            transcribe_session_free(zsession);
        }
    }
    transcribe_model_free(zap);

    transcribe_model_free(load("arch_tinyasr_bad_languages.gguf", true, TRANSCRIBE_ERR_GGUF));
    transcribe_model_free(load("arch_tinyasr_bad_blank.gguf", true, TRANSCRIBE_ERR_GGUF));
    transcribe_model_free(load("arch_tinyasr_bad_shape.gguf", true, TRANSCRIBE_OK));
    transcribe_model_free(load("arch_tinyasr_bad_shape.gguf", false, TRANSCRIBE_ERR_GGUF));
    for (const char * file : { "arch_tinyasr_bad_zap_context.gguf", "arch_tinyasr_bad_zap_downsampling.gguf",
                               "arch_tinyasr_bad_zap_decoder_dim.gguf", "arch_tinyasr_bad_zap_langs.gguf",
                               "arch_tinyasr_bad_zap_freqs.gguf", "arch_tinyasr_bad_zap_encoder_dim.gguf",
                               "arch_tinyasr_bad_zap_odd_factor.gguf", "arch_tinyasr_bad_zap_uneven_factor.gguf",
                               "arch_tinyasr_bad_zap_chunk.gguf" }) {
        transcribe_model_free(load(file, true, TRANSCRIBE_ERR_GGUF));
    }
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
