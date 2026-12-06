// moss_real_smoke.cpp - input-length contract on a real MOSS-Transcribe-Diarize
// GGUF (docs/input-limits.md: moss is a hard-context-cap family).
//
//   - transcribe_capabilities::max_audio_ms is finite (> 0), and a
//     metadata-only load reports the same value;
//   - transcribe_session_get_limits at the default n_ctx reports exactly
//     max_audio_ms, and at a lowered n_ctx (4096, or the model's context if
//     smaller) a bound that is > 0 and no larger.
//
// Gated: TRANSCRIBE_MOSS_GGUF points at the GGUF; unset exits 77 (CTest
// "skipped"). Built only when TRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON.

#include "transcribe.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

transcribe_model * load(const char * path, bool metadata_only) {
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                    = TRANSCRIBE_BACKEND_CPU;
    mp.metadata_only              = metadata_only;
    transcribe_model *      model = nullptr;
    const transcribe_status st    = transcribe_model_load_file(path, &mp, &model);
    CHECK(st == TRANSCRIBE_OK);
    return st == TRANSCRIBE_OK ? model : nullptr;
}

int64_t max_audio_ms(const transcribe_model * model) {
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    return caps.max_audio_ms;
}

transcribe_session_limits limits(transcribe_model * model, int32_t n_ctx) {
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_ctx                    = n_ctx;
    transcribe_session *      s = nullptr;
    transcribe_session_limits lim;
    transcribe_session_limits_init(&lim);
    CHECK(transcribe_session_init(model, &sp, &s) == TRANSCRIBE_OK);
    if (s != nullptr) {
        CHECK(transcribe_session_get_limits(s, &lim) == TRANSCRIBE_OK);
        transcribe_session_free(s);
    }
    return lim;
}

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_MOSS_GGUF");
    if (path == nullptr || *path == '\0') {
        std::fprintf(stderr, "moss_real_smoke: TRANSCRIBE_MOSS_GGUF not set, skipping\n");
        return 77;
    }
    transcribe_model * model = load(path, false);
    if (model == nullptr) {
        return 1;
    }
    const int64_t cap = max_audio_ms(model);
    CHECK(cap > 0);

    transcribe_model * meta = load(path, true);
    if (meta != nullptr) {
        CHECK(max_audio_ms(meta) == cap);
        transcribe_model_free(meta);
    }

    const transcribe_session_limits def = limits(model, 0);
    CHECK(def.effective_n_ctx > 0);
    CHECK(def.effective_max_audio_ms == cap);

    // A lowered n_ctx: 4096, or the model's own context if that is smaller
    // (the knob only narrows).
    const int32_t                   n_low = std::min<int32_t>(4096, def.effective_n_ctx);
    const transcribe_session_limits low   = limits(model, n_low);
    CHECK(low.effective_n_ctx == n_low);
    CHECK(low.effective_max_audio_ms > 0);
    CHECK(low.effective_max_audio_ms <= cap);

    std::printf("moss_real_smoke: max_audio_ms %lld, at n_ctx %d %lld\n", static_cast<long long>(cap), n_low,
                static_cast<long long>(low.effective_max_audio_ms));
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "moss_real_smoke: %d failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
