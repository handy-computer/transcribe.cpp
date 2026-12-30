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
    CHECK(caps.max_audio_ms == 35000);
    CHECK(caps.max_timestamp_kind == TRANSCRIBE_TIMESTAMPS_NONE);
    CHECK(!caps.supports_translate && caps.supports_streaming && !caps.supports_language_detect);
    CHECK(caps.n_languages == 3 && caps.languages);
    if (caps.n_languages == 3 && caps.languages) {
        CHECK(std::strcmp(caps.languages[0], "en") == 0);
        CHECK(std::strcmp(caps.languages[1], "ru") == 0);
        CHECK(std::strcmp(caps.languages[2], "uk") == 0);
    }

    transcribe_session * session = nullptr;
    CHECK(transcribe_session_init(model, nullptr, &session) == TRANSCRIBE_OK);
    if (session) {
        const std::vector<float> pcm(35 * 16000 + 1);
        CHECK(transcribe_run(session, pcm.data(), 1359, nullptr) == TRANSCRIBE_ERR_INPUT_TOO_SHORT);
        CHECK(transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), nullptr) ==
              TRANSCRIBE_ERR_INPUT_TOO_LONG);
        CHECK(transcribe_stream_begin(session, nullptr, nullptr) == TRANSCRIBE_OK);
        transcribe_stream_reset(session);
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
        transcribe_session * zsession = nullptr;
        CHECK(transcribe_session_init(zap, nullptr, &zsession) == TRANSCRIBE_OK);
        if (zsession) {
            CHECK(transcribe_stream_begin(zsession, nullptr, nullptr) == TRANSCRIBE_OK);
            transcribe_stream_reset(zsession);
            transcribe_session_free(zsession);
        }
    }
    transcribe_model_free(zap);

    transcribe_model_free(load("arch_tinyasr_bad_languages.gguf", true, TRANSCRIBE_ERR_GGUF));
    transcribe_model_free(load("arch_tinyasr_bad_blank.gguf", true, TRANSCRIBE_ERR_GGUF));
    transcribe_model_free(load("arch_tinyasr_bad_shape.gguf", true, TRANSCRIBE_OK));
    transcribe_model_free(load("arch_tinyasr_bad_shape.gguf", false, TRANSCRIBE_ERR_GGUF));
    for (const char * file : { "arch_tinyasr_bad_zap_context.gguf", "arch_tinyasr_bad_zap_downsampling.gguf",
                               "arch_tinyasr_bad_zap_decoder_dim.gguf", "arch_tinyasr_bad_zap_langs.gguf" }) {
        transcribe_model_free(load(file, true, TRANSCRIBE_ERR_GGUF));
    }
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
