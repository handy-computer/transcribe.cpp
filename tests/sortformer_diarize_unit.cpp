// sortformer_diarize_unit.cpp - Sortformer on the DIARIZE role, against a
// real GGUF (TRANSCRIBE_SORTFORMER_GGUF; RC 77 skip when unset): golden run
// segments, and the push-audio stream (flush == run bit-exact on CPU at every
// preset and piece size, open / closed turn invariants, lag, lifecycle).

#include "test-env.h"
#include "transcribe.h"
#include "transcribe/diarize.h"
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

transcribe_model * load_cpu(const char * path) {
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend               = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    return transcribe_model_load_file(path, &mp, &model) == TRANSCRIBE_OK ? model : nullptr;
}

std::vector<Row> diarize(transcribe_diarize_session * s,
                         const std::vector<float> &   pcm,
                         transcribe_sortformer_preset preset) {
    transcribe_sortformer_diarize_ext ext;
    transcribe_sortformer_diarize_ext_init(&ext);
    ext.preset = preset;
    transcribe_diarize_params dp;
    transcribe_diarize_params_init(&dp);
    dp.family = &ext.ext;
    CHECK(transcribe_diarize_run(s, pcm.data(), static_cast<int>(pcm.size()), &dp) == TRANSCRIBE_OK);
    return diarize_rows(s);
}

transcribe_diarize_params preset_params(transcribe_sortformer_diarize_ext & ext, transcribe_sortformer_preset preset) {
    transcribe_sortformer_diarize_ext_init(&ext);
    ext.preset = preset;
    transcribe_diarize_params dp;
    transcribe_diarize_params_init(&dp);
    dp.family = &ext.ext;
    return dp;
}

transcribe_diarize_result get_result(const transcribe_diarize_session * s) {
    transcribe_diarize_result r;
    transcribe_diarize_result_init(&r);
    CHECK(transcribe_diarize_get_result(s, &r) == TRANSCRIBE_OK);
    return r;
}

// (chunk + right context) in ms per preset: the stream's lag bound, plus the
// 16 ms half STFT window a mel frame waits for.
int64_t max_lag_ms(transcribe_sortformer_preset preset) {
    switch (preset) {
        case TRANSCRIBE_SORTFORMER_PRESET_VERY_HIGH_LATENCY:
            return (340 + 40) * 80 + 16;
        case TRANSCRIBE_SORTFORMER_PRESET_HIGH_LATENCY:
            return (124 + 1) * 80 + 16;
        case TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY:
            return (6 + 7) * 80 + 16;
        default:
            return (188 + 1) * 80 + 16;  // the GGUF's shipped stream cfg
    }
}

// Stream pcm in `piece`-sample feeds and flush. Checks after every feed that
// processed_ms only grows and lags by at most the preset's bound, that turns
// closed earlier never change, and that an open turn (t1 == processed_ms)
// keeps its start and only extends.
std::vector<Row> stream(transcribe_diarize_session * s,
                        const std::vector<float> &   pcm,
                        transcribe_sortformer_preset preset,
                        size_t                       piece) {
    transcribe_sortformer_diarize_ext ext;
    transcribe_diarize_params         dp = preset_params(ext, preset);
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
            if (old.t1 == prev_processed) {  // was open: same start, may extend
                bool found = false;
                for (const Row & cur : rows) {
                    found = found || (cur.spk == old.spk && cur.t0 == old.t0 && cur.t1 >= old.t1);
                }
                ok = ok && found;
            } else {  // was closed: unchanged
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

void test_stream(transcribe_model * model, const std::vector<float> & pcm) {
    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    CHECK(transcribe_diarize_get_info(model, &info) == TRANSCRIBE_OK);
    CHECK(info.supports_streaming);

    transcribe_diarize_session * run_s = nullptr;
    transcribe_diarize_session * st_s  = nullptr;
    CHECK(transcribe_diarize_session_init(model, nullptr, &run_s) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_session_init(model, nullptr, &st_s) == TRANSCRIBE_OK);

    // flush == run, bit-exact (same rows), at every preset and piece size.
    const transcribe_sortformer_preset presets[] = {
        TRANSCRIBE_SORTFORMER_PRESET_DEFAULT,
        TRANSCRIBE_SORTFORMER_PRESET_VERY_HIGH_LATENCY,
        TRANSCRIBE_SORTFORMER_PRESET_HIGH_LATENCY,
        TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY,
    };
    const size_t pieces[] = { 1, 173 * 16, 16000, pcm.size() };
    for (const transcribe_sortformer_preset preset : presets) {
        const std::vector<Row> ref = diarize(run_s, pcm, preset);
        CHECK(!ref.empty());
        for (const size_t piece : pieces) {
            const std::vector<Row> got = stream(st_s, pcm, preset, piece);
            if (got != ref) {
                std::fprintf(stderr, "FAIL: stream != run at preset %d, piece %zu\n", static_cast<int>(preset), piece);
                ++g_failures;
            }
        }
    }
    // A clip that does not end on a hop boundary or a chunk boundary.
    {
        const std::vector<float> odd(pcm.begin(), pcm.begin() + 7 * 16000 + 77);
        CHECK(stream(st_s, odd, TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY, 1234) ==
              diarize(run_s, odd, TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY));
    }

    // Lifecycle. No live stream: feed / flush are INVALID_ARG.
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_ERR_INVALID_ARG);

    // Begin with a bad preset is rejected before anything is cleared.
    const int                         n_before = transcribe_diarize_n_segments(st_s);
    transcribe_sortformer_diarize_ext bad;
    transcribe_diarize_params         bad_dp = preset_params(bad, static_cast<transcribe_sortformer_preset>(99));
    CHECK(transcribe_diarize_stream_begin(st_s, &bad_dp) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_n_segments(st_s) == n_before && n_before > 0);

    // Invalid input leaves the live stream and the result untouched.
    transcribe_sortformer_diarize_ext ext;
    transcribe_diarize_params         dp = preset_params(ext, TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY);
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_n_segments(st_s) == 0);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 5 * 16000) == TRANSCRIBE_OK);
    const transcribe_diarize_result mid = get_result(st_s);
    CHECK(mid.n_segments > 0 && mid.processed_ms > 0);
    std::vector<float> nan_pcm(160, 0.0f);
    nan_pcm[9] = std::numeric_limits<float>::quiet_NaN();
    CHECK(transcribe_diarize_stream_feed(st_s, nan_pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(st_s, nullptr, 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), -5) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(get_result(st_s).processed_ms == mid.processed_ms && get_result(st_s).n_segments == mid.n_segments);
    // ... and the stream continues to the same final result.
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data() + 5 * 16000, static_cast<int>(pcm.size()) - 5 * 16000) ==
          TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_OK);
    CHECK(diarize_rows(st_s) == diarize(run_s, pcm, TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY));

    // Reset keeps the result and ends the stream.
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 5 * 16000) == TRANSCRIBE_OK);
    transcribe_diarize_stream_reset(st_s);
    CHECK(get_result(st_s).processed_ms == mid.processed_ms && get_result(st_s).n_segments == mid.n_segments);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);

    // run ends a live stream.
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 16000) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_run(st_s, pcm.data(), static_cast<int>(pcm.size()), &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);

    // Abort ends the stream and clears the result.
    transcribe_diarize_set_abort_callback(st_s, abort_cb, nullptr);
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 3 * 16000) == TRANSCRIBE_OK);
    g_abort = true;
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 16000) == TRANSCRIBE_ERR_ABORTED);
    g_abort = false;
    CHECK(transcribe_diarize_n_segments(st_s) == 0 && get_result(st_s).processed_ms == 0);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);

    // Audio too short for two mel frames: run rejects it, a stream flushes
    // to no segments.
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(st_s, pcm.data(), 100) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_n_segments(st_s) == 0);
    CHECK(transcribe_diarize_stream_begin(st_s, &dp) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_flush(st_s) == TRANSCRIBE_OK);
    CHECK(get_result(st_s).processed_ms == 0);

    transcribe_diarize_session_free(st_s);
    transcribe_diarize_session_free(run_s);
}

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_SORTFORMER_GGUF");
    if (path == nullptr || path[0] == '\0') {
        std::fprintf(stderr, "sortformer_diarize_unit: TRANSCRIBE_SORTFORMER_GGUF not set; skipping.\n");
        return 77;
    }
    std::vector<float> pcm;
    std::string        err;
    if (!transcribe_cli::load_wav_mono_16k(std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/sortformer-2spk-mix.wav", pcm,
                                           err)) {
        std::fprintf(stderr, "sortformer_diarize_unit: wav: %s\n", err.c_str());
        return 77;
    }
    transcribe::test::set_env("TRANSCRIBE_SORTFORMER_STREAM_PRESET", nullptr);

    transcribe_model * model = load_cpu(path);
    if (model == nullptr) {
        std::fprintf(stderr, "FAIL: model load\n");
        return EXIT_FAILURE;
    }

    // 1. Roles, info, extension probe.
    CHECK(transcribe_model_roles(model) == TRANSCRIBE_ROLE_DIARIZE);
    CHECK(!transcribe_model_supports(model, TRANSCRIBE_FEATURE_DIARIZATION));
    CHECK(transcribe_model_supports(model, TRANSCRIBE_FEATURE_CANCELLATION));
    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    CHECK(transcribe_diarize_get_info(model, &info) == TRANSCRIBE_OK);
    CHECK(info.sample_rate == 16000 && info.max_speakers == 4);
    CHECK(transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_DIARIZE_RUN,
                                            TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE));
    CHECK(!transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_RUN, TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE));

    transcribe_diarize_session * dia = nullptr;
    CHECK(transcribe_diarize_session_init(model, nullptr, &dia) == TRANSCRIBE_OK);

    // 2. Golden segments (ms, speaker) recorded on CPU, and ext == env preset.
    const std::vector<Row> golden_default = {
        { 320,   2400,  1 },
        { 7360,  9360,  1 },
        { 10240, 10640, 1 },
        { 4240,  6640,  2 },
        { 9760,  12000, 2 },
    };
    const std::vector<Row> golden_low_latency = {
        { 320,   2480,  1 },
        { 7360,  9360,  1 },
        { 10240, 10640, 1 },
        { 4160,  6640,  2 },
        { 9760,  12000, 2 },
    };
    CHECK(diarize(dia, pcm, TRANSCRIBE_SORTFORMER_PRESET_DEFAULT) == golden_default);
    CHECK(diarize(dia, pcm, TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY) == golden_low_latency);
    transcribe::test::set_env("TRANSCRIBE_SORTFORMER_STREAM_PRESET", "low_latency");
    CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    CHECK(diarize_rows(dia) == golden_low_latency);
    transcribe::test::set_env("TRANSCRIBE_SORTFORMER_STREAM_PRESET", nullptr);

    // 3. Pre-clear rejection of a bad preset keeps the previous result.
    const int                         n_before = transcribe_diarize_n_segments(dia);
    transcribe_sortformer_diarize_ext bad;
    transcribe_sortformer_diarize_ext_init(&bad);
    bad.preset = static_cast<transcribe_sortformer_preset>(99);
    transcribe_diarize_params dp;
    transcribe_diarize_params_init(&dp);
    dp.family = &bad.ext;
    CHECK(transcribe_diarize_run(dia, pcm.data(), static_cast<int>(pcm.size()), &dp) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_n_segments(dia) == n_before);

    transcribe_diarize_session_free(dia);
    test_stream(model, pcm);
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("sortformer_diarize_unit: ok\n");
    return EXIT_SUCCESS;
}
