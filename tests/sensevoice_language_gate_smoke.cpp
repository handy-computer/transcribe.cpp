// sensevoice_language_gate_smoke.cpp - SenseVoice's unadvertised "auto"
// language alias at the generic source-language gate.
//
// SenseVoice declares "auto" (the <|auto|> prefix row, the same row a null
// hint selects) via set_language_aliases. Pins: caps.languages does not list
// it; transcribe_run accepts "auto" and an advertised code; an unknown code
// and the empty string return UNSUPPORTED_LANGUAGE; "auto" and a null hint
// give the same transcript.
//
// Gated on TRANSCRIBE_SENSEVOICE_GGUF; exits 77 when unset.

#include "transcribe.h"
#include "wav.h"

#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

bool file_exists(const char * path) {
    struct stat st{};
    return ::stat(path, &st) == 0;
}

transcribe_status run_with(transcribe_session *       ctx,
                           const std::vector<float> & pcm,
                           const char *               lang,
                           std::string *              text) {
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language                = lang;
    const transcribe_status st = transcribe_run(ctx, pcm.data(), static_cast<int>(pcm.size()), &rp);
    if (text != nullptr) {
        const char * t = transcribe_full_text(ctx);
        *text          = t != nullptr ? t : "";
    }
    return st;
}

}  // namespace

int main() {
    const char * model_path = std::getenv("TRANSCRIBE_SENSEVOICE_GGUF");
    if (model_path == nullptr || *model_path == '\0' || !file_exists(model_path)) {
        std::fprintf(stderr, "skipping: TRANSCRIBE_SENSEVOICE_GGUF unset or missing\n");
        return 77;
    }
    std::vector<float> pcm;
    std::string        error;
    if (!transcribe_cli::load_wav_mono_16k(std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav", pcm, error)) {
        std::fprintf(stderr, "failed to load jfk.wav: %s\n", error.c_str());
        return 1;
    }
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    transcribe_model *   model = nullptr;
    transcribe_session * ctx   = nullptr;
    if (transcribe_model_load_file(model_path, &mp, &model) != TRANSCRIBE_OK ||
        transcribe_session_init(model, &sp, &ctx) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "failed to initialize model/session\n");
        transcribe_model_free(model);
        return 1;
    }

    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    for (int i = 0; i < caps.n_languages && caps.languages != nullptr; ++i) {
        CHECK(caps.languages[i] == nullptr || std::strcmp(caps.languages[i], "auto") != 0);
    }

    std::string auto_text, null_text;
    CHECK(run_with(ctx, pcm, "auto", &auto_text) == TRANSCRIBE_OK);
    CHECK(run_with(ctx, pcm, nullptr, &null_text) == TRANSCRIBE_OK);
    CHECK(!auto_text.empty());
    CHECK(auto_text == null_text);
    CHECK(run_with(ctx, pcm, "en", nullptr) == TRANSCRIBE_OK);
    CHECK(run_with(ctx, pcm, "zz", nullptr) == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);
    CHECK(run_with(ctx, pcm, "", nullptr) == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE);

    transcribe_session_free(ctx);
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "sensevoice_language_gate_smoke: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "sensevoice_language_gate_smoke: ok\n");
    return 0;
}
