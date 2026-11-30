
#include "transcribe.h"
#include "wav.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <windows.h>
#else
#    include <unistd.h>
#endif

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

bool parse_gpu_backend(const char * name, transcribe_backend_request * out) {
    if (std::strcmp(name, "vulkan") == 0) {
        *out = TRANSCRIBE_BACKEND_VULKAN;
        return true;
    }
    if (std::strcmp(name, "cuda") == 0) {
        *out = TRANSCRIBE_BACKEND_CUDA;
        return true;
    }
    if (std::strcmp(name, "metal") == 0) {
        *out = TRANSCRIBE_BACKEND_METAL;
        return true;
    }
    if (std::strcmp(name, "rocm") == 0) {
        *out = TRANSCRIBE_BACKEND_ROCM;
        return true;
    }
    return false;
}

void set_test_env(const char * name, const char * value) {
#ifdef _WIN32
    SetEnvironmentVariableA(name, value);
#else
    setenv(name, value, 1);
#endif
}

constexpr const char * expected =
    "and so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_KROKO_GGUF");
    if (path == nullptr || *path == '\0') {
        return 77;
    }
    const char * decode_mode = std::getenv("TRANSCRIBE_KROKO_E2E_DECODE");
    if (decode_mode != nullptr && *decode_mode != '\0') {
        set_test_env("TRANSCRIBE_KROKO_DECODE", decode_mode);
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

    load_params.backend             = TRANSCRIBE_BACKEND_CPU_ACCEL;
    transcribe_model * accel_model  = nullptr;
    const auto         accel_status = transcribe_model_load_file(path, &load_params, &accel_model);
    const std::unique_ptr<transcribe_model, decltype(&transcribe_model_free)> accel(accel_model, transcribe_model_free);
    bool ok = check(accel_status == TRANSCRIBE_OK && accel != nullptr, "CPU_ACCEL load");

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

    transcribe_session * accel_created     = nullptr;
    const auto           accel_initialized = transcribe_session_init(accel.get(), &session_params, &accel_created);
    std::unique_ptr<transcribe_session, decltype(&transcribe_session_free)> accel_session(accel_created,
                                                                                          transcribe_session_free);
    ok &= check(accel_initialized == TRANSCRIBE_OK && accel_session != nullptr, "CPU_ACCEL session") &&
          check(transcribe_run(accel_session.get(), pcm.data(), frames, &params) == TRANSCRIBE_OK &&
                    std::strcmp(transcribe_full_text(accel_session.get()), expected) == 0,
                "CPU_ACCEL exact JFK transcript");

    const char * gpu_name = std::getenv("TRANSCRIBE_KROKO_GPU_BACKEND");
    if (gpu_name != nullptr && *gpu_name != '\0') {
        transcribe_backend_request gpu_backend = TRANSCRIBE_BACKEND_AUTO;
        if (!check(parse_gpu_backend(gpu_name, &gpu_backend), "GPU backend name")) {
            return EXIT_FAILURE;
        }
        load_params.backend           = gpu_backend;
        transcribe_model * gpu_model  = nullptr;
        const auto         gpu_status = transcribe_model_load_file(path, &load_params, &gpu_model);
        const std::unique_ptr<transcribe_model, decltype(&transcribe_model_free)> gpu(gpu_model, transcribe_model_free);
        ok &= check(gpu_status == TRANSCRIBE_OK && gpu_model != nullptr, "GPU model load");
        if (gpu_model != nullptr) {
            transcribe_session * gpu_created     = nullptr;
            const auto           gpu_initialized = transcribe_session_init(gpu.get(), &session_params, &gpu_created);
            std::unique_ptr<transcribe_session, decltype(&transcribe_session_free)> gpu_session(
                gpu_created, transcribe_session_free);
            ok &= check(gpu_initialized == TRANSCRIBE_OK && gpu_session != nullptr, "GPU session") &&
                  check(transcribe_run(gpu_session.get(), pcm.data(), frames, &params) == TRANSCRIBE_OK &&
                            std::strcmp(transcribe_full_text(gpu_session.get()), expected) == 0,
                        "GPU exact JFK transcript");
        }
    }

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
