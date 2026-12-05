// nemotron3_diar_diarize_unit.cpp - Nemotron-3-Diarization on the DIARIZE
// role, against a real GGUF (TRANSCRIBE_NEMOTRON3_DIAR_GGUF; RC 77 skip when
// unset).
//
// Covers:
//   1. Roles, diarize info, N3DD probe on DIARIZE_RUN only, init stamping.
//   2. Golden segments (CPU, default preset) on the 92 s 8-speaker oracle and
//      its non-aligned 91.337 s truncation (partial last chunk + floor(n/160)
//      framing); the very_high_latency ext and the env hook equal the default.
//   3. LOW_LATENCY ext == TRANSCRIBE_NEMOTRON3_DIAR_PRESET=low_latency on a
//      20 s slice.
//   4. Pre-clear rejection (out-of-range preset, foreign kind) keeps the
//      previous result.
//   5. Sub-hop input (< 160 samples) is an empty OK result (NeMo's
//      floor(n/160) = 0 frames); an abort mid-run returns ERR_ABORTED.
//   6. Push-audio: flush == run per preset and piece size, per-feed turn and
//      lag invariants, and the stream lifecycle.

#include "test-env.h"
#include "transcribe.h"
#include "transcribe/diarize.h"
#include "transcribe/nemotron3_diar.h"
#include "transcribe/sortformer.h"
#include "wav.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

struct Row {
    int64_t t0, t1;
    int32_t spk;

    bool operator==(const Row & o) const { return t0 == o.t0 && t1 == o.t1 && spk == o.spk; }
};

std::vector<Row> diarize_rows(const transcribe_diarize_session * s) {
    std::vector<Row> rows;
    for (int i = 0; i < transcribe_diarize_n_segments(s); ++i) {
        transcribe_speaker_segment r;
        transcribe_speaker_segment_init(&r);
        transcribe_diarize_get_segment(s, i, &r);
        rows.push_back({ r.t0_ms, r.t1_ms, r.speaker_id });
    }
    return rows;
}

transcribe_status run_preset(transcribe_diarize_session *     s,
                             const std::vector<float> &       pcm,
                             transcribe_nemotron3_diar_preset preset) {
    transcribe_nemotron3_diar_diarize_ext ext;
    transcribe_nemotron3_diar_diarize_ext_init(&ext);
    ext.preset = preset;
    transcribe_diarize_params dp;
    transcribe_diarize_params_init(&dp);
    dp.family = &ext.ext;
    return transcribe_diarize_run(s, pcm.data(), static_cast<int>(pcm.size()), &dp);
}

// CPU golden rows (ms, speaker), default preset.
const std::vector<Row> k_golden_92s = {
    { 0,     1870,  1 },
    { 2960,  4130,  1 },
    { 43580, 48490, 1 },
    { 88200, 90110, 1 },
    { 91140, 92000, 1 },
    { 5500,  9530,  2 },
    { 54500, 57980, 2 },
    { 58290, 59480, 2 },
    { 9980,  16000, 3 },
    { 48980, 54000, 3 },
    { 16500, 19100, 4 },
    { 19170, 21470, 4 },
    { 80980, 82060, 4 },
    { 82520, 86990, 4 },
    { 21990, 24680, 5 },
    { 25220, 26980, 5 },
    { 71020, 74800, 5 },
    { 75380, 76000, 5 },
    { 26560, 28000, 6 },
    { 29450, 30000, 6 },
    { 30790, 32000, 6 },
    { 65520, 67310, 6 },
    { 67690, 70500, 6 },
    { 32530, 37330, 7 },
    { 60000, 64960, 7 },
    { 37970, 43000, 8 },
    { 76470, 81600, 8 },
};
const std::vector<Row> k_golden_trunc = {
    { 0,     1870,  1 },
    { 2960,  4130,  1 },
    { 43580, 48490, 1 },
    { 88190, 90120, 1 },
    { 91140, 91330, 1 },
    { 5500,  9530,  2 },
    { 54500, 57980, 2 },
    { 58290, 59480, 2 },
    { 9980,  16000, 3 },
    { 48980, 54000, 3 },
    { 16500, 19100, 4 },
    { 19170, 21470, 4 },
    { 80980, 82050, 4 },
    { 82530, 86990, 4 },
    { 21990, 24680, 5 },
    { 25220, 26980, 5 },
    { 71020, 74800, 5 },
    { 75380, 76000, 5 },
    { 26560, 28000, 6 },
    { 29450, 30000, 6 },
    { 30790, 32000, 6 },
    { 65520, 67310, 6 },
    { 67690, 70500, 6 },
    { 32530, 37330, 7 },
    { 60000, 64960, 7 },
    { 37970, 43000, 8 },
    { 76470, 81600, 8 },
};

transcribe_diarize_params preset_params(transcribe_nemotron3_diar_diarize_ext & ext,
                                        transcribe_nemotron3_diar_preset        preset) {
    transcribe_nemotron3_diar_diarize_ext_init(&ext);
    ext.preset = preset;
    transcribe_diarize_params dp;
    transcribe_diarize_params_init(&dp);
    dp.family = &ext.ext;
    return dp;
}

std::vector<Row> run_rows(transcribe_diarize_session *     s,
                          const std::vector<float> &       pcm,
                          transcribe_nemotron3_diar_preset preset) {
    CHECK(run_preset(s, pcm, preset) == TRANSCRIBE_OK);
    return diarize_rows(s);
}

transcribe_diarize_result get_result(const transcribe_diarize_session * s) {
    transcribe_diarize_result r;
    transcribe_diarize_result_init(&r);
    CHECK(transcribe_diarize_get_result(s, &r) == TRANSCRIBE_OK);
    return r;
}

// Lag bound: chunk + lookahead (80 ms frames) plus the 16 ms half STFT window.
int64_t max_lag_ms(transcribe_nemotron3_diar_preset preset) {
    switch (preset) {
        case TRANSCRIBE_NEMOTRON3_DIAR_PRESET_LOW_LATENCY:
            return (9 + 4) * 80 + 16;
        case TRANSCRIBE_NEMOTRON3_DIAR_PRESET_VERY_LOW_LATENCY:
            return (6 + 2) * 80 + 16;
        case TRANSCRIBE_NEMOTRON3_DIAR_PRESET_ULTRA_LOW_LATENCY:
            return (3 + 1) * 80 + 16;
        default:
            return (340 + 40) * 80 + 16;  // very_high_latency = the GGUF default
    }
}

// Streams `piece`-sample feeds, checking per feed: processed_ms monotonic and
// within the lag bound, closed turns unchanged, open turns only extend.
std::vector<Row> stream(transcribe_diarize_session *     s,
                        const std::vector<float> &       pcm,
                        transcribe_nemotron3_diar_preset preset,
                        size_t                           piece) {
    transcribe_nemotron3_diar_diarize_ext ext;
    transcribe_diarize_params             dp = preset_params(ext, preset);
    CHECK(transcribe_diarize_stream_begin(s, &dp) == TRANSCRIBE_OK);
    std::vector<Row> prev;
    int64_t          prev_processed = 0;
    bool             ok             = true;
    for (size_t off = 0; off < pcm.size() && ok; off += piece) {
        const size_t n = std::min(piece, pcm.size() - off);
        ok             = transcribe_diarize_stream_feed(s, pcm.data() + off, static_cast<int>(n)) == TRANSCRIBE_OK;
        const transcribe_diarize_result r      = get_result(s);
        const int64_t                   fed_ms = static_cast<int64_t>(off + n) * 1000 / 16000;
        ok = ok && r.processed_ms >= prev_processed && fed_ms - r.processed_ms <= max_lag_ms(preset);
        const std::vector<Row> rows = diarize_rows(s);
        ok                          = ok && static_cast<int>(rows.size()) == r.n_segments;
        for (const Row & old : prev) {
            if (old.t1 == prev_processed) {  // open: same start, may extend
                bool found = false;
                for (const Row & cur : rows) {
                    found = found || (cur.spk == old.spk && cur.t0 == old.t0 && cur.t1 >= old.t1);
                }
                ok = ok && found;
            } else {  // closed: unchanged
                ok = ok && std::find(rows.begin(), rows.end(), old) != rows.end();
            }
        }
        for (const Row & cur : rows) {
            ok = ok && cur.t1 <= r.processed_ms;
        }
        prev           = rows;
        prev_processed = r.processed_ms;
    }
    CHECK(ok);
    CHECK(transcribe_diarize_stream_flush(s) == TRANSCRIBE_OK);
    CHECK(get_result(s).processed_ms == static_cast<int64_t>(pcm.size()) * 1000 / 16000);
    return diarize_rows(s);
}

bool g_abort = false;

bool abort_cb(void *) {
    return g_abort;
}

void check_stream_eq(const std::vector<Row> &         ref,
                     transcribe_diarize_session *     st_s,
                     const std::vector<float> &       pcm,
                     transcribe_nemotron3_diar_preset preset,
                     size_t                           piece) {
    CHECK(!ref.empty());
    if (stream(st_s, pcm, preset, piece) != ref) {
        std::fprintf(stderr, "FAIL: stream != run at preset %d, piece %zu, %zu samples\n", static_cast<int>(preset),
                     piece, pcm.size());
        ++g_failures;
    }
}

void test_stream(transcribe_model * model, const std::vector<float> & pcm) {
    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    CHECK(transcribe_diarize_get_info(model, &info) == TRANSCRIBE_OK);
    CHECK(info.supports_streaming);

    transcribe_diarize_session * run_s = nullptr;
    transcribe_diarize_session * st_s  = nullptr;
    CHECK(transcribe_diarize_session_init(model, nullptr, &run_s) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_session_init(model, nullptr, &st_s) == TRANSCRIBE_OK);

    // Whole clip at the offline preset: four cache compressions mid-stream.
    check_stream_eq(k_golden_92s, st_s, pcm, TRANSCRIBE_NEMOTRON3_DIAR_PRESET_DEFAULT, 173 * 16);
    // Every preset on a 12 s slice that ends off the hop and chunk grid.
    const std::vector<float>               slice(pcm.begin(), pcm.begin() + 12 * 16000 + 77);
    const transcribe_nemotron3_diar_preset presets[] = {
        TRANSCRIBE_NEMOTRON3_DIAR_PRESET_DEFAULT,           TRANSCRIBE_NEMOTRON3_DIAR_PRESET_VERY_HIGH_LATENCY,
        TRANSCRIBE_NEMOTRON3_DIAR_PRESET_LOW_LATENCY,       TRANSCRIBE_NEMOTRON3_DIAR_PRESET_VERY_LOW_LATENCY,
        TRANSCRIBE_NEMOTRON3_DIAR_PRESET_ULTRA_LOW_LATENCY,
    };
    for (const transcribe_nemotron3_diar_preset preset : presets) {
        const std::vector<Row> ref = run_rows(run_s, slice, preset);
        for (const size_t piece : { static_cast<size_t>(173 * 16), slice.size() }) {
            check_stream_eq(ref, st_s, slice, preset, piece);
        }
        if (preset == TRANSCRIBE_NEMOTRON3_DIAR_PRESET_LOW_LATENCY) {
            check_stream_eq(ref, st_s, slice, preset, 1);
            check_stream_eq(ref, st_s, slice, preset, 16000);
        }
    }

    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_ERR_INVALID_ARG);

    // A bad preset on begin changes nothing.
    const int                             n_before = transcribe_diarize_n_segments(st_s);
    transcribe_nemotron3_diar_diarize_ext bad;
    transcribe_diarize_params bad_dp = preset_params(bad, static_cast<transcribe_nemotron3_diar_preset>(99));
    CHECK(transcribe_diarize_stream_begin(st_s, &bad_dp) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_n_segments(st_s) == n_before && n_before > 0);

    // Invalid input leaves the stream as it was.
    transcribe_nemotron3_diar_diarize_ext ext;
    transcribe_diarize_params             dp = preset_params(ext, TRANSCRIBE_NEMOTRON3_DIAR_PRESET_ULTRA_LOW_LATENCY);
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_n_segments(st_s) == 0);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 5 * 16000) == TRANSCRIBE_OK);
    const transcribe_diarize_result mid = get_result(st_s);
    CHECK(mid.n_segments > 0 && mid.processed_ms > 0);
    std::vector<float> nan_pcm(160, 0.0f);
    nan_pcm[9] = std::numeric_limits<float>::quiet_NaN();
    CHECK(transcribe_diarize_stream_feed(st_s, nan_pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(st_s, nullptr, 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), -5) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(get_result(st_s).processed_ms == mid.processed_ms && get_result(st_s).n_segments == mid.n_segments);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data() + 5 * 16000, static_cast<int>(slice.size()) - 5 * 16000) ==
          TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_OK);
    CHECK(diarize_rows(st_s) == run_rows(run_s, slice, TRANSCRIBE_NEMOTRON3_DIAR_PRESET_ULTRA_LOW_LATENCY));

    // Reset keeps the last result; run ends a live stream.
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 5 * 16000) == TRANSCRIBE_OK);
    const transcribe_diarize_result before_reset = get_result(st_s);
    transcribe_diarize_stream_reset(st_s);
    CHECK(get_result(st_s).processed_ms == before_reset.processed_ms);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 16000) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_run(st_s, slice.data(), static_cast<int>(slice.size()), &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);

    // Abort ends the stream and clears the result.
    transcribe_diarize_set_abort_callback(st_s, abort_cb, nullptr);
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 3 * 16000) == TRANSCRIBE_OK);
    g_abort = true;
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 16000) == TRANSCRIBE_ERR_ABORTED);
    g_abort = false;
    CHECK(transcribe_diarize_n_segments(st_s) == 0 && get_result(st_s).processed_ms == 0);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    transcribe_diarize_set_abort_callback(st_s, nullptr, nullptr);

    // Under one hop: a stream flushes to no segments.
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, slice.data(), 100) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_n_segments(st_s) == 0);
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_OK);
    CHECK(get_result(st_s).processed_ms == 0);

    transcribe_diarize_session_free(st_s);
    transcribe_diarize_session_free(run_s);
}

int g_abort_polls = 0;

bool abort_after_two(void * /*user*/) {
    return ++g_abort_polls > 2;  // pass the entry poll + one chunk, then abort
}

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_NEMOTRON3_DIAR_GGUF");
    if (path == nullptr || path[0] == '\0') {
        std::fprintf(stderr, "nemotron3_diar_diarize_unit: TRANSCRIBE_NEMOTRON3_DIAR_GGUF not set; skipping.\n");
        return 77;
    }
    std::vector<float> pcm, pcm_trunc;
    std::string        err;
    const std::string  dir = TRANSCRIBE_TEST_SAMPLES_DIR;
    if (!transcribe_cli::load_wav_mono_16k(dir + "/nemotron3-diar-8spk-mix.wav", pcm, err) ||
        !transcribe_cli::load_wav_mono_16k(dir + "/nemotron3-diar-8spk-mix-trunc.wav", pcm_trunc, err)) {
        std::fprintf(stderr, "nemotron3_diar_diarize_unit: wav: %s\n", err.c_str());
        return 77;
    }
    transcribe::test::set_env("TRANSCRIBE_NEMOTRON3_DIAR_PRESET", nullptr);

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend               = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    if (transcribe_model_load_file(path, &mp, &model) != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "FAIL: model load\n");
        return EXIT_FAILURE;
    }

    // 1. Roles, info, extension probe, init stamping.
    CHECK(transcribe_model_roles(model) == TRANSCRIBE_ROLE_DIARIZE);
    CHECK(!transcribe_model_supports(model, TRANSCRIBE_FEATURE_DIARIZATION));
    CHECK(transcribe_model_supports(model, TRANSCRIBE_FEATURE_CANCELLATION));
    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    CHECK(transcribe_diarize_get_info(model, &info) == TRANSCRIBE_OK);
    CHECK(info.sample_rate == 16000 && info.max_speakers == 8);
    CHECK(transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_DIARIZE_RUN,
                                            TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE));
    CHECK(
        !transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_RUN, TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE));
    CHECK(!transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_STREAM,
                                             TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE));
    CHECK(!transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_DIARIZE_RUN,
                                             TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE));
    {
        transcribe_nemotron3_diar_diarize_ext ext;
        transcribe_nemotron3_diar_diarize_ext_init(&ext);
        CHECK(ext.ext.size == sizeof(ext));
        CHECK(ext.ext.kind == TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE);
        CHECK(ext.preset == TRANSCRIBE_NEMOTRON3_DIAR_PRESET_DEFAULT);
    }

    transcribe_diarize_session * dia = nullptr;
    CHECK(transcribe_diarize_session_init(model, nullptr, &dia) == TRANSCRIBE_OK);
    if (dia == nullptr) {
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    // 2. Golden segments; very_high_latency ext and env hook == default.
    CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    CHECK(diarize_rows(dia) == k_golden_92s);
    CHECK(run_preset(dia, pcm, TRANSCRIBE_NEMOTRON3_DIAR_PRESET_VERY_HIGH_LATENCY) == TRANSCRIBE_OK);
    CHECK(diarize_rows(dia) == k_golden_92s);
    transcribe::test::set_env("TRANSCRIBE_NEMOTRON3_DIAR_PRESET", "very_high_latency");
    CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    CHECK(diarize_rows(dia) == k_golden_92s);
    transcribe::test::set_env("TRANSCRIBE_NEMOTRON3_DIAR_PRESET", nullptr);
    CHECK(transcribe_diarize_run(dia, pcm_trunc.data(), static_cast<int>(pcm_trunc.size()), nullptr) == TRANSCRIBE_OK);
    CHECK(diarize_rows(dia) == k_golden_trunc);

    // 3. LOW_LATENCY ext == env preset (20 s slice keeps the test fast).
    {
        const std::vector<float> slice(pcm.begin(), pcm.begin() + 16000 * 20);
        CHECK(run_preset(dia, slice, TRANSCRIBE_NEMOTRON3_DIAR_PRESET_LOW_LATENCY) == TRANSCRIBE_OK);
        const std::vector<Row> ext_rows = diarize_rows(dia);
        CHECK(!ext_rows.empty());
        transcribe::test::set_env("TRANSCRIBE_NEMOTRON3_DIAR_PRESET", "low_latency");
        CHECK(transcribe_diarize_run(dia, slice.data(), static_cast<int>(slice.size()), nullptr) == TRANSCRIBE_OK);
        CHECK(diarize_rows(dia) == ext_rows);
        transcribe::test::set_env("TRANSCRIBE_NEMOTRON3_DIAR_PRESET", nullptr);
    }

    // 4. Pre-clear rejection keeps the previous result.
    CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    {
        transcribe_nemotron3_diar_diarize_ext bad;
        transcribe_nemotron3_diar_diarize_ext_init(&bad);
        bad.preset = static_cast<transcribe_nemotron3_diar_preset>(99);
        transcribe_diarize_params dp;
        transcribe_diarize_params_init(&dp);
        dp.family = &bad.ext;
        CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), &dp) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(diarize_rows(dia) == k_golden_92s);

        transcribe_nemotron3_diar_diarize_ext foreign;
        transcribe_nemotron3_diar_diarize_ext_init(&foreign);
        foreign.ext.kind = TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE;
        dp.family        = &foreign.ext;
        CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), &dp) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(diarize_rows(dia) == k_golden_92s);
    }

    // 5. Sub-hop input is an empty OK result; short clips run; abort.
    for (const int n : { 1, 159, 160, 400, 1601, 8000 }) {
        const std::vector<float> clip(pcm.begin() + 16000 * 44, pcm.begin() + 16000 * 44 + n);
        CHECK(transcribe_diarize_run(dia, clip.data(), n, nullptr) == TRANSCRIBE_OK);
        if (n < 160) {
            CHECK(transcribe_diarize_n_segments(dia) == 0);
        }
    }
    g_abort_polls = 0;
    transcribe_diarize_set_abort_callback(dia, abort_after_two, nullptr);
    CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_diarize_n_segments(dia) == 0);
    transcribe_diarize_set_abort_callback(dia, nullptr, nullptr);

    transcribe_diarize_session_free(dia);
    test_stream(model, pcm);
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "nemotron3_diar_diarize_unit: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("nemotron3_diar_diarize_unit: ok\n");
    return EXIT_SUCCESS;
}
