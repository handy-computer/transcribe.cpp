// Public-ABI smoke for the F32 Multilingual-v2 E2E RNN-T checkpoint.
#include "transcribe.h"
#include "wav.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
bool check_transcripts(transcribe_session * session, const std::vector<float> & pcm) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.timestamps      = TRANSCRIBE_TIMESTAMPS_NONE;
    const float * inputs[] = { pcm.data(), pcm.data() };
    const int     sizes[]  = { static_cast<int>(pcm.size()), static_cast<int>(pcm.size()) };
    params.language        = "zz";
    if (transcribe_run(session, inputs[0], sizes[0], &params) != TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE) {
        return false;
    }
    // "auto" is an alias for the omitted hint: same slot, same transcript.
    const char * hints[] = { "ru", nullptr, "auto" };
    std::string  omitted;
    for (const char * hint : hints) {
        params.language = hint;
        if (transcribe_run(session, inputs[0], sizes[0], &params) != TRANSCRIBE_OK) {
            return false;
        }
        const char * result = transcribe_full_text(session);
        if (!result || !*result) {
            return false;
        }
        const std::string single(result);
        if (hint && std::strcmp(hint, "ru") == 0 && single != u8"Важно различать глаголы и дополнения.") {
            std::fprintf(stderr, "Unexpected ru.wav transcript: %s\n", result);
            return false;
        }
        if (!hint) {
            omitted = single;
        } else if (std::strcmp(hint, "auto") == 0 && single != omitted) {
            std::fprintf(stderr, "auto transcript differs from the omitted hint: %s\n", result);
            return false;
        }
        if (transcribe_run_batch(session, inputs, sizes, 2, &params) != TRANSCRIBE_OK ||
            transcribe_batch_n_results(session) != 2) {
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            const char * batch = transcribe_batch_full_text(session, i);
            if (transcribe_batch_status(session, i) != TRANSCRIBE_OK || !batch || single != batch) {
                return false;
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_GIGAAM_MULTILINGUAL_V2_GGUF");
    if (!path || !*path) {
        return 77;
    }
    std::vector<float> pcm;
    std::string        error;
    if (!transcribe_cli::load_wav_mono_16k(std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/ru.wav", pcm, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    transcribe_model_load_params load;
    transcribe_model_load_params_init(&load);
    load.backend             = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    if (transcribe_model_load_file(path, &load, &model) != TRANSCRIBE_OK) {
        return EXIT_FAILURE;
    }
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    bool ok = transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK && caps.n_languages == 21 &&
              !caps.supports_language_detect && caps.languages &&
              std::any_of(caps.languages, caps.languages + caps.n_languages,
                          [](const char * code) { return std::strcmp(code, "kk") == 0; });
    transcribe_session_params params;
    transcribe_session_params_init(&params);
    transcribe_session * session = nullptr;
    if (ok && transcribe_session_init(model, &params, &session) == TRANSCRIBE_OK) {
        ok = check_transcripts(session, pcm);
        transcribe_session_free(session);
    } else {
        ok = false;
    }
    transcribe_model_free(model);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
