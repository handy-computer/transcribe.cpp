// parakeet_unified_gate_unit.cpp - unified (chunked_limited_with_rc +
// language prompt) parakeet gates on a toy fixture
// (tokenizer_minimal_prompt_buffered.gguf: advertises {"en", "es"}, prompt
// dictionary {en-US:0, en:0, English:0, es-ES:1, es:2, auto:3}).
//
//   1. transcribe_stream_begin's language gate: "zz" and "es-ES" (a slot no
//      advertised language selects) return UNSUPPORTED_LANGUAGE before any
//      state change (the session stays IDLE); "auto" and an advertised code
//      are accepted.
//   2. The offline full-attention switch (kOfflineFullAttentionMaxSeconds):
//      parse_full_attention_max_seconds accepts only a whole non-negative
//      number and falls back to the default otherwise; offline_runs_windowed
//      switches past the limit, never below the [256, 256] band span, and
//      never for a non-unified model.
//
// The toy encoder (subsampling 2) cannot run compute, so batch == serial past
// the switch and feeding an off-menu buffered tuple are covered by the
// real-model parakeet_unified_real_smoke.

#include "arch/parakeet/parakeet.h"
#include "arch/parakeet/weights.h"
#include "test-env.h"
#include "transcribe-model.h"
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

const char * kEnv = "TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S";

transcribe_model * load(const char * name) {
    const std::string path = std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/" + name;
    struct stat       st{};
    if (::stat(path.c_str(), &st) != 0) {
        std::fprintf(stderr, "parakeet_unified_gate_unit: fixture not found: %s\n", path.c_str());
        ++g_failures;
        return nullptr;
    }
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend               = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    if (transcribe_model_load_file(path.c_str(), &mp, &model) != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "parakeet_unified_gate_unit: load failed: %s\n", name);
        ++g_failures;
        return nullptr;
    }
    return model;
}

transcribe_session * session(transcribe_model * model) {
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads             = 1;
    transcribe_session * ctx = nullptr;
    if (transcribe_session_init(model, &sp, &ctx) != TRANSCRIBE_OK) {
        return nullptr;
    }
    return ctx;
}

void test_stream_begin_language(transcribe_model * model) {
    for (const char * bad : { "zz", "es-ES" }) {
        transcribe_session * ctx = session(model);
        CHECK(ctx != nullptr);
        if (ctx == nullptr) {
            return;
        }
        transcribe_run_params rp;
        transcribe_run_params_init(&rp);
        rp.language                = bad;
        const transcribe_status st = transcribe_stream_begin(ctx, &rp, nullptr);
        if (st != TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE) {
            std::fprintf(stderr, "FAIL: stream_begin(\"%s\") returned %s\n", bad, transcribe_status_string(st));
            ++g_failures;
        }
        CHECK(transcribe_stream_get_state(ctx) == TRANSCRIBE_STREAM_IDLE);
        transcribe_session_free(ctx);
    }
    for (const char * ok : { "auto", "en", "en-US" }) {
        transcribe_session * ctx = session(model);
        CHECK(ctx != nullptr);
        if (ctx == nullptr) {
            return;
        }
        transcribe_run_params rp;
        transcribe_run_params_init(&rp);
        rp.language                = ok;
        const transcribe_status st = transcribe_stream_begin(ctx, &rp, nullptr);
        if (st != TRANSCRIBE_OK) {
            std::fprintf(stderr, "FAIL: stream_begin(\"%s\") returned %s\n", ok, transcribe_status_string(st));
            ++g_failures;
        }
        transcribe_session_free(ctx);
    }
}

void test_parse() {
    using transcribe::parakeet::kOfflineFullAttentionMaxSeconds;
    using transcribe::parakeet::parse_full_attention_max_seconds;
    CHECK(parse_full_attention_max_seconds(nullptr) == kOfflineFullAttentionMaxSeconds);
    CHECK(parse_full_attention_max_seconds("") == kOfflineFullAttentionMaxSeconds);
    CHECK(parse_full_attention_max_seconds("0") == 0.0);
    CHECK(parse_full_attention_max_seconds("30.5") == 30.5);
    CHECK(parse_full_attention_max_seconds("600") == 600.0);
    for (const char * bad : { "-1", "abc", "120abc", "nan", "inf", " 5x" }) {
        if (parse_full_attention_max_seconds(bad) != kOfflineFullAttentionMaxSeconds) {
            std::fprintf(stderr, "FAIL: parse(\"%s\") did not fall back to the default\n", bad);
            ++g_failures;
        }
    }
    transcribe::test::set_env(kEnv, "120abc");
    CHECK(transcribe::parakeet::offline_full_attention_max_seconds() == kOfflineFullAttentionMaxSeconds);
    transcribe::test::set_env(kEnv, "45");
    CHECK(transcribe::parakeet::offline_full_attention_max_seconds() == 45.0);
    transcribe::test::set_env(kEnv, nullptr);
    CHECK(transcribe::parakeet::offline_full_attention_max_seconds() == kOfflineFullAttentionMaxSeconds);
}

void test_switch(transcribe_model * unified, transcribe_model * plain) {
    using namespace transcribe::parakeet;
    const auto * pm = static_cast<const ParakeetModel *>(unified);
    CHECK(pm->hparams_longform.has_value());
    if (!pm->hparams_longform.has_value()) {
        return;
    }
    const int64_t sr = pm->hparams.fe_sample_rate;
    const int64_t band =
        static_cast<int64_t>(kLongformAttContext) * pm->hparams.enc_subsampling_factor * pm->hparams.fe_hop_length;
    const int64_t lim = static_cast<int64_t>(kOfflineFullAttentionMaxSeconds) * sr;

    CHECK(!offline_runs_windowed(pm, lim, kOfflineFullAttentionMaxSeconds));
    CHECK(offline_runs_windowed(pm, lim + 1, kOfflineFullAttentionMaxSeconds));
    CHECK(&offline_hparams(pm, lim, kOfflineFullAttentionMaxSeconds) == &pm->hparams);
    CHECK(&offline_hparams(pm, lim + 1, kOfflineFullAttentionMaxSeconds) == &*pm->hparams_longform);
    // Limit 0: clips inside the band span keep the model's own hparams.
    CHECK(!offline_runs_windowed(pm, band, 0.0));
    CHECK(offline_runs_windowed(pm, band + 1, 0.0));
    // Windowed copy: Regular-local [256, 256]; the model keeps its style.
    CHECK(pm->hparams_longform->enc_att_context_style == ParakeetHParams::AttContextStyle::Regular);
    CHECK(pm->hparams_longform->enc_att_context_left == kLongformAttContext);
    CHECK(pm->hparams_longform->enc_att_context_right == kLongformAttContext);
    CHECK(pm->hparams.enc_att_context_style == ParakeetHParams::AttContextStyle::ChunkedLimitedWithRc);

    const auto * pp = static_cast<const ParakeetModel *>(plain);
    CHECK(!pp->hparams_longform.has_value());
    CHECK(!offline_runs_windowed(pp, lim * 100, 0.0));
}

}  // namespace

int main() {
    transcribe_model * unified = load("tokenizer_minimal_prompt_buffered.gguf");
    transcribe_model * plain   = load("tokenizer_minimal.gguf");
    if (unified != nullptr && plain != nullptr) {
        test_stream_begin_language(unified);
        test_parse();
        test_switch(unified, plain);
    }
    transcribe_model_free(unified);
    transcribe_model_free(plain);

    if (g_failures > 0) {
        std::fprintf(stderr, "parakeet_unified_gate_unit: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "parakeet_unified_gate_unit: ok\n");
    return EXIT_SUCCESS;
}
