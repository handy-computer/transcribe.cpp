
#include "transcribe.h"
#include "wav.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

bool check(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "Kroko e2e: %s\n", message);
    }
    return condition;
}

bool abort_run(void *) {
    return true;
}

constexpr const char * expected =
    "and so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_KROKO_GGUF");
    if (path == nullptr || *path == '\0') {
        return 77;
    }

    transcribe_model_load_params load_params;
    transcribe_model_load_params_init(&load_params);
    load_params.backend              = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * loaded        = nullptr;
    const auto         loaded_status = transcribe_model_load_file(path, &load_params, &loaded);
    std::unique_ptr<transcribe_model, decltype(&transcribe_model_free)> model(loaded, transcribe_model_free);
    if (!check(loaded_status == TRANSCRIBE_OK && model != nullptr, transcribe_status_string(loaded_status))) {
        return EXIT_FAILURE;
    }

    load_params.backend            = TRANSCRIBE_BACKEND_CPU_ACCEL;
    transcribe_model * accel_model = nullptr;
    bool ok = check(transcribe_model_load_file(path, &load_params, &accel_model) == TRANSCRIBE_ERR_BACKEND &&
                        accel_model == nullptr,
                    "CPU_ACCEL rejected explicitly");

    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    ok &= check(std::strcmp(transcribe_model_arch_string(model.get()), "kroko") == 0, "architecture") &&
          check(transcribe_model_get_capabilities(model.get(), &caps) == TRANSCRIBE_OK && !caps.supports_streaming &&
                    !caps.supports_translate && caps.max_timestamp_kind == TRANSCRIBE_TIMESTAMPS_NONE,
                "capabilities");

    std::vector<float> pcm;
    std::string        error;
    const std::string  wav = std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav";
    if (!check(transcribe_cli::load_wav_mono_16k(wav, pcm, error), error.c_str())) {
        return EXIT_FAILURE;
    }
    transcribe_session_params session_params;
    transcribe_session_params_init(&session_params);
    session_params.n_threads         = 4;
    transcribe_session * created     = nullptr;
    const auto           initialized = transcribe_session_init(model.get(), &session_params, &created);
    std::unique_ptr<transcribe_session, decltype(&transcribe_session_free)> session(created, transcribe_session_free);
    if (!check(initialized == TRANSCRIBE_OK && session != nullptr, transcribe_status_string(initialized))) {
        return EXIT_FAILURE;
    }

    transcribe_run_params params;
    transcribe_run_params_init(&params);
    const int frames = static_cast<int>(pcm.size());
    ok &= check(transcribe_run(session.get(), pcm.data(), frames, &params) == TRANSCRIBE_OK &&
                    std::strcmp(transcribe_full_text(session.get()), expected) == 0 &&
                    transcribe_n_tokens(session.get()) > 0,
                "exact JFK transcript and token IDs");

    transcribe_timings timings;
    transcribe_timings_init(&timings);
    ok &= check(transcribe_get_timings(session.get(), &timings) == TRANSCRIBE_OK && timings.load_ms > 0.0f &&
                    timings.mel_ms > 0.0f && timings.encode_ms > 0.0f && timings.decode_ms > 0.0f,
                "all inference stage timings");

    const float * const clips[]   = { pcm.data(), pcm.data(), pcm.data() };
    const int           lengths[] = { frames, 1359, frames };
    ok &= check(transcribe_run_batch(session.get(), clips, lengths, 3, &params) == TRANSCRIBE_OK &&
                    transcribe_batch_n_results(session.get()) == 3,
                "batch dispatch");
    ok &= check(transcribe_batch_status(session.get(), 0) == TRANSCRIBE_OK &&
                    transcribe_batch_status(session.get(), 1) == TRANSCRIBE_ERR_INPUT_TOO_SHORT &&
                    transcribe_batch_status(session.get(), 2) == TRANSCRIBE_OK &&
                    std::strcmp(transcribe_batch_full_text(session.get(), 0), expected) == 0 &&
                    std::strcmp(transcribe_batch_full_text(session.get(), 2), expected) == 0,
                "batch results");

    const std::vector<float> oversized(60000 * 16 + 1, 0.0F);
    ok &= check(transcribe_run(session.get(), oversized.data(), static_cast<int>(oversized.size()), &params) ==
                    TRANSCRIBE_ERR_INPUT_TOO_LONG,
                "input length limit");

    transcribe_set_abort_callback(session.get(), abort_run, nullptr);
    ok &= check(transcribe_run(session.get(), pcm.data(), frames, &params) == TRANSCRIBE_ERR_ABORTED, "cancellation");
    transcribe_set_abort_callback(session.get(), nullptr, nullptr);
    const std::vector<float> minimum_clip(1360, 0.0f);
    ok &= check(transcribe_run(session.get(), minimum_clip.data(), static_cast<int>(minimum_clip.size()), &params) ==
                    TRANSCRIBE_OK,
                "minimum input succeeds after cancellation");

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
