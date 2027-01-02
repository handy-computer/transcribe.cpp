// parakeet_unified_real_smoke.cpp - real-model checks for the unified
// (chunked_limited_with_rc) parakeet GGUFs that the toy fixtures cannot run:
//
//   1. Offline full-attention switch: with TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S
//      at 0 a batch holding a clip past the [256, 256] band span (the 33.9 s
//      ru-long-padded) routes per utterance, and with the default limit the
//      same batch runs batched; both equal serial runs.
//   2. Relaxed buffered (L, C, R): an off-menu tuple (70, 3, 5) streams jfk
//      and commits audio before finalize.
//
// Gated on TRANSCRIBE_PARAKEET_UNIFIED_GGUF (nemotron-labs-unified-asr-0.6b or
// parakeet-unified-en-0.6b); exits 77 when unset.

#include "arch/parakeet/parakeet.h"
#include "test-env.h"
#include "transcribe.h"
#include "transcribe/parakeet.h"
#include "wav.h"

#include <sys/stat.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

const char * kEnv = "TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S";

bool file_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

void check_batch_equals_serial(transcribe_session *                    ctx,
                               const std::vector<std::vector<float>> & clips,
                               const char *                            env_value) {
    transcribe::test::set_env(kEnv, env_value);
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = "en";

    std::vector<std::string> serial;
    for (const auto & clip : clips) {
        CHECK(transcribe_run(ctx, clip.data(), static_cast<int>(clip.size()), &rp) == TRANSCRIBE_OK);
        const char * t = transcribe_full_text(ctx);
        serial.emplace_back(t != nullptr ? t : "");
    }
    CHECK(!serial.front().empty());  // jfk; the Russian clip may decode empty on English-only models
    std::vector<const float *> pcm;
    std::vector<int>           n;
    for (const auto & clip : clips) {
        pcm.push_back(clip.data());
        n.push_back(static_cast<int>(clip.size()));
    }
    CHECK(transcribe_run_batch(ctx, pcm.data(), n.data(), static_cast<int>(clips.size()), &rp) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_n_results(ctx) == static_cast<int>(clips.size()));
    for (int i = 0; i < transcribe_batch_n_results(ctx) && i < static_cast<int>(clips.size()); ++i) {
        CHECK(transcribe_batch_status(ctx, i) == TRANSCRIBE_OK);
        const char * t = transcribe_batch_full_text(ctx, i);
        if (serial[static_cast<size_t>(i)] != (t != nullptr ? t : "")) {
            std::fprintf(stderr, "FAIL: %s=%s utt %d: batch \"%s\" != serial \"%s\"\n", kEnv,
                         env_value != nullptr ? env_value : "<unset>", i, t != nullptr ? t : "",
                         serial[static_cast<size_t>(i)].c_str());
            ++g_failures;
        }
    }
    transcribe::test::set_env(kEnv, nullptr);
}

void check_off_menu_stream(transcribe_session * ctx, const std::vector<float> & pcm) {
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = "en";
    transcribe_parakeet_buffered_stream_ext ext;
    transcribe_parakeet_buffered_stream_ext_init(&ext);
    ext.left_ms  = 5600;  // 70 frames
    ext.chunk_ms = 240;   // 3 frames: not in C = {1, 2, 7, 13}
    ext.right_ms = 400;   // 5 frames: not in R = {0, 1, 2, 3, 4, 7, 13}
    transcribe_stream_params sp;
    transcribe_stream_params_init(&sp);
    sp.family = &ext.ext;
    CHECK(transcribe_stream_begin(ctx, &rp, &sp) == TRANSCRIBE_OK);

    const auto *  pc                     = static_cast<const transcribe::parakeet::ParakeetSession *>(ctx);
    const int64_t window                 = pc->buf_samples_left + pc->buf_samples_chunk + pc->buf_samples_right;
    int64_t       committed_before_final = 0;
    for (size_t pos = 0; pos < pcm.size();) {
        const size_t             take = std::min<size_t>(8000, pcm.size() - pos);
        transcribe_stream_update update;
        transcribe_stream_update_init(&update);
        CHECK(transcribe_stream_feed(ctx, pcm.data() + pos, static_cast<int>(take), &update) == TRANSCRIBE_OK);
        committed_before_final = update.audio_committed_ms;
        pos += take;
        // Keep the last encoder window plus the unread tail, even across multi-chunk feeds.
        const int64_t unread = static_cast<int64_t>(pos) - pc->buf_next_audio_read;
        CHECK(unread >= 0);
        const size_t retained = pc->stream_pcm_buffer.size();
        CHECK(retained == std::min(pos, static_cast<size_t>(window + unread)));
        CHECK(retained <= pos &&
              std::equal(pc->stream_pcm_buffer.begin(), pc->stream_pcm_buffer.end(), pcm.data() + (pos - retained)));
    }
    // At least one chunk ran before finalize.
    CHECK(committed_before_final > 0);
    transcribe_stream_update final;
    transcribe_stream_update_init(&final);
    CHECK(transcribe_stream_finalize(ctx, &final) == TRANSCRIBE_OK);
    CHECK(pc->stream_pcm_buffer.size() == std::min(pcm.size(), static_cast<size_t>(window)));
    const char * t = transcribe_full_text(ctx);
    CHECK(t != nullptr && std::string(t).find("country") != std::string::npos);
}

}  // namespace

int main() {
    const char * model_path = std::getenv("TRANSCRIBE_PARAKEET_UNIFIED_GGUF");
    if (model_path == nullptr || *model_path == '\0' || !file_exists(model_path)) {
        std::fprintf(stderr, "skipping: TRANSCRIBE_PARAKEET_UNIFIED_GGUF unset or missing\n");
        return 77;
    }
    std::vector<float> jfk, ru;
    std::string        error;
    const std::string  dir = TRANSCRIBE_TEST_SAMPLES_DIR;
    if (!transcribe_cli::load_wav_mono_16k(dir + "/jfk.wav", jfk, error) ||
        !transcribe_cli::load_wav_mono_16k(dir + "/ru-long-padded.wav", ru, error)) {
        std::fprintf(stderr, "failed to load samples: %s\n", error.c_str());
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

    // ru-long-padded is Russian; decoded with an English hint it still
    // exercises the routing (only batch == serial is compared).
    const std::vector<std::vector<float>> clips = { jfk, ru };
    check_batch_equals_serial(ctx, clips, "0");
    check_batch_equals_serial(ctx, clips, nullptr);
    check_off_menu_stream(ctx, jfk);

    transcribe_session_free(ctx);
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "parakeet_unified_real_smoke: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "parakeet_unified_real_smoke: ok\n");
    return 0;
}
