// parakeet_prompt_language_unit.cpp - source-language gate on a
// prompt-conditioned parakeet model (nemotron-3.5 / nemotron-labs-unified
// style one-hot language prompt).
//
// The fixture advertises {"en", "es"} and carries a prompt dictionary
// {en-US:0, en:0, English:0, es-ES:1, es:2, auto:3}, auto_id 3. Pins:
//
//   1. caps.languages stays the advertised set (aliases are not listed).
//   2. The generic gate in validate_run_params_common accepts the family's
//      unadvertised aliases: region/long forms on an advertised slot
//      ("en-US", "English") and "auto" (the auto slot, same as NULL), on
//      transcribe_run and transcribe_run_batch.
//   3. It rejects with UNSUPPORTED_LANGUAGE a dictionary key on a slot no
//      advertised language selects ("es-ES"), an unknown code ("zz") and
//      the empty string.
//
// Accepted hints are checked as "not UNSUPPORTED_LANGUAGE": the toy
// weights make the transcript meaningless, only the gate is under test.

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

transcribe_status run_with(transcribe_session * ctx, const char * lang) {
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = lang;
    std::vector<float> pcm(16000, 0.0f);
    return transcribe_run(ctx, pcm.data(), static_cast<int>(pcm.size()), &rp);
}

transcribe_status run_batch_with(transcribe_session * ctx, const char * lang) {
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = lang;
    std::vector<float> a(16000, 0.0f);
    std::vector<float> b(8000, 0.0f);
    const float *      pcm[2] = { a.data(), b.data() };
    const int          n[2]   = { static_cast<int>(a.size()), static_cast<int>(b.size()) };
    return transcribe_run_batch(ctx, pcm, n, 2, &rp);
}

}  // namespace

int main() {
    const std::string path = std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/tokenizer_minimal_prompt.gguf";
    struct stat       st{};
    if (::stat(path.c_str(), &st) != 0) {
        std::fprintf(stderr, "parakeet_prompt_language_unit: fixture not found: %s\n", path.c_str());
        return EXIT_FAILURE;
    }

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model  = nullptr;
    if (transcribe_model_load_file(path.c_str(), &mp, &model) != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "parakeet_prompt_language_unit: load failed\n");
        return EXIT_FAILURE;
    }
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads              = 1;
    transcribe_session * ctx  = nullptr;
    if (transcribe_session_init(model, &sp, &ctx) != TRANSCRIBE_OK || ctx == nullptr) {
        std::fprintf(stderr, "parakeet_prompt_language_unit: session init failed\n");
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    CHECK(caps.n_languages == 2);
    if (caps.n_languages == 2 && caps.languages != nullptr) {
        CHECK(std::strcmp(caps.languages[0], "en") == 0);
        CHECK(std::strcmp(caps.languages[1], "es") == 0);
    }

    for (const char * ok : { "en", "es", "en-US", "English", "auto" }) {
        const transcribe_status s = run_with(ctx, ok);
        if (s == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE) {
            std::fprintf(stderr, "FAIL: run rejected accepted hint \"%s\"\n", ok);
            ++g_failures;
        }
    }
    CHECK(run_with(ctx, nullptr) != TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);
    for (const char * bad : { "es-ES", "zz", "" }) {
        if (run_with(ctx, bad) != TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE) {
            std::fprintf(stderr, "FAIL: run accepted unsupported hint \"%s\"\n", bad);
            ++g_failures;
        }
    }

    CHECK(run_batch_with(ctx, "auto") != TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);
    CHECK(run_batch_with(ctx, "en-US") != TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);
    CHECK(run_batch_with(ctx, "es-ES") == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);

    transcribe_session_free(ctx);
    transcribe_model_free(model);

    if (g_failures > 0) {
        std::fprintf(stderr, "parakeet_prompt_language_unit: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "parakeet_prompt_language_unit: ok\n");
    return EXIT_SUCCESS;
}
