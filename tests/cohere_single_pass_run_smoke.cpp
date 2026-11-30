// cohere_single_pass_run_smoke.cpp - fixture-level check that the cohere
// single-pass window gate runs before the encoder (issue #128).
//
// Loads arch_cohere_minimal.gguf (toy dims) and feeds 51 s of silence:
// run() must return TRANSCRIBE_ERR_INPUT_TOO_LONG and run_batch() must
// carry the same per-utterance status while the batch call itself is OK.
// The fixture's encoder pos-emb bound is far below 50 s, so this also
// proves the decoder-window gate is hit before the encoder-length gate.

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

const std::string g_fixtures_dir = TRANSCRIBE_TEST_FIXTURES_DIR;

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

}  // namespace

int main() {
    const std::string fixture = g_fixtures_dir + "/arch_cohere_minimal.gguf";
    if (!file_exists(fixture)) {
        std::fprintf(stderr,
                     "cohere_single_pass_run_smoke: fixture not found: %s\n"
                     "regenerate with:\n"
                     "  cmake --build build --target fixtures\n",
                     fixture.c_str());
        return 77;  // CTest "skipped"
    }

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                      = TRANSCRIBE_BACKEND_CPU;
    struct transcribe_model * model = nullptr;
    CHECK(transcribe_model_load_file(fixture.c_str(), &mp, &model) == TRANSCRIBE_OK);
    CHECK(model != nullptr);
    if (model == nullptr) {
        return EXIT_FAILURE;
    }

    struct transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    struct transcribe_session * session = nullptr;
    CHECK(transcribe_session_init(model, &sp, &session) == TRANSCRIBE_OK);
    if (session == nullptr) {
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    // 51 s > the 50 s single-pass window.
    std::vector<float> pcm(51 * 16000, 0.0f);
    const int          n = static_cast<int>(pcm.size());

    CHECK(transcribe_run(session, pcm.data(), n, nullptr) == TRANSCRIBE_ERR_INPUT_TOO_LONG);
    CHECK(!transcribe_was_truncated(session));

    const float * batch_pcm[1] = { pcm.data() };
    const int     batch_n[1]   = { n };
    CHECK(transcribe_run_batch(session, batch_pcm, batch_n, 1, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_n_results(session) == 1);
    CHECK(transcribe_batch_status(session, 0) == TRANSCRIBE_ERR_INPUT_TOO_LONG);

    transcribe_session_free(session);
    transcribe_model_free(model);

    if (g_failures == 0) {
        std::printf("cohere single-pass run smoke: OK\n");
    }
    return g_failures == 0 ? 0 : 1;
}
