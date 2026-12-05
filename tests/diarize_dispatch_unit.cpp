// diarize_dispatch_unit.cpp - DIARIZE role dispatcher (transcribe-diarize.cpp)
// against fake arches: role checks, pre-clear validation, probs -> segments,
// accessors, the incremental segment builder, and the stream state machine
// (with stream hooks, and NOT_IMPLEMENTED without them).

#include "transcribe-arch.h"
#include "transcribe-diarize.h"
#include "transcribe-model.h"
#include "transcribe.h"
#include "transcribe/diarize.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

constexpr uint32_t k_fake_kind = 0x4B414644;  // 'DFAK'

int               g_run_calls   = 0;
transcribe_status g_run_status  = TRANSCRIBE_OK;
transcribe_status g_validate_st = TRANSCRIBE_OK;

int fake_max_speakers(const transcribe_model *) {
    return 3;
}

transcribe_diarize_session * fake_new_session() {
    return new transcribe_diarize_session();
}

transcribe_status fake_run_validate(const transcribe_diarize_params *) {
    return g_validate_st;
}

// Frames at 80 ms: speaker 1 active in frames 1-2, speaker 2 in frames 2-3.
transcribe_status fake_run(transcribe_diarize_session *,
                           const float *,
                           int,
                           const transcribe_diarize_params *,
                           transcribe::DiarizeProbs & out) {
    ++g_run_calls;
    if (g_run_status != TRANSCRIBE_OK) {
        return g_run_status;
    }
    out.probs      = { 0.1f, 0.0f, 0.9f, 0.0f, 0.8f, 0.7f, 0.2f, 0.6f };
    out.n_frames   = 4;
    out.n_speakers = 2;
    out.frame_ms   = 80.0;
    return TRANSCRIBE_OK;
}

bool fake_accepts(const transcribe_model *, transcribe_ext_slot slot, uint32_t kind) {
    return slot == TRANSCRIBE_EXT_SLOT_DIARIZE_RUN && kind == k_fake_kind;
}

const transcribe::DiarizeOps k_ops = { fake_max_speakers, fake_new_session, fake_run_validate, fake_run };

const transcribe::Arch k_arch = {
    /* .name             = */ "fake-diarize",
    /* .load             = */ nullptr,
    /* .init_context     = */ nullptr,
    /* .run              = */ nullptr,
    /* .run_batch        = */ nullptr,
    /* .stream_validate  = */ nullptr,
    /* .stream_begin     = */ nullptr,
    /* .stream_feed      = */ nullptr,
    /* .stream_finalize  = */ nullptr,
    /* .stream_reset     = */ nullptr,
    /* .accepts_ext_kind = */ fake_accepts,
    /* .run_validate     = */ nullptr,
    /* .diarize          = */ &k_ops,
};

// Streaming fake: every 160 fed samples become one 80 ms frame whose probs
// are g_stream_probs[frame % size]; flush adds one frame for a partial tail.
std::vector<float> g_stream_probs = { 0.9f, 0.1f, 0.9f, 0.9f, 0.1f, 0.9f, 0.1f, 0.1f };  // [4 frames, 2 spk]
int64_t            g_stream_fed   = 0;
int64_t            g_stream_out   = 0;
int                g_begin_calls  = 0;
int                g_reset_calls  = 0;
transcribe_status  g_feed_status  = TRANSCRIBE_OK;

void fake_frames(int64_t upto, transcribe::DiarizeProbs & out) {
    out.n_speakers = 2;
    out.frame_ms   = 80.0;
    for (; g_stream_out < upto; ++g_stream_out) {
        const size_t row = static_cast<size_t>(g_stream_out % 4) * 2;
        out.probs.push_back(g_stream_probs[row]);
        out.probs.push_back(g_stream_probs[row + 1]);
        ++out.n_frames;
    }
}

transcribe_status fake_stream_run(transcribe_diarize_session *,
                                  const float *,
                                  int n_samples,
                                  const transcribe_diarize_params *,
                                  transcribe::DiarizeProbs & out) {
    g_stream_out = 0;
    fake_frames((n_samples + 159) / 160, out);
    return TRANSCRIBE_OK;
}

transcribe_status fake_stream_begin(transcribe_diarize_session *, const transcribe_diarize_params *) {
    ++g_begin_calls;
    g_stream_fed = 0;
    g_stream_out = 0;
    return TRANSCRIBE_OK;
}

transcribe_status fake_stream_feed(transcribe_diarize_session *,
                                   const float *,
                                   int                        n_samples,
                                   transcribe::DiarizeProbs & delta) {
    if (g_feed_status != TRANSCRIBE_OK) {
        return g_feed_status;
    }
    g_stream_fed += n_samples;
    fake_frames(g_stream_fed / 160, delta);
    return TRANSCRIBE_OK;
}

transcribe_status fake_stream_flush(transcribe_diarize_session *, transcribe::DiarizeProbs & delta) {
    fake_frames((g_stream_fed + 159) / 160, delta);
    return TRANSCRIBE_OK;
}

void fake_stream_reset(transcribe_diarize_session *) {
    ++g_reset_calls;
}

const transcribe::DiarizeOps k_stream_ops = {
    fake_max_speakers, fake_new_session, fake_run_validate, fake_stream_run,
    fake_stream_begin, fake_stream_feed, fake_stream_flush, fake_stream_reset
};

const transcribe::Arch k_stream_arch = {
    /* .name             = */ "fake-diarize-stream",
    /* .load             = */ nullptr,
    /* .init_context     = */ nullptr,
    /* .run              = */ nullptr,
    /* .run_batch        = */ nullptr,
    /* .stream_validate  = */ nullptr,
    /* .stream_begin     = */ nullptr,
    /* .stream_feed      = */ nullptr,
    /* .stream_finalize  = */ nullptr,
    /* .stream_reset     = */ nullptr,
    /* .accepts_ext_kind = */ fake_accepts,
    /* .run_validate     = */ nullptr,
    /* .diarize          = */ &k_stream_ops,
};

struct Fixture {
    transcribe_model             model;
    transcribe_diarize_session * session = nullptr;
    std::vector<float>           pcm     = std::vector<float>(1600, 0.0f);

    explicit Fixture(const transcribe::Arch * arch = &k_arch) {
        model.arch  = arch;
        model.roles = TRANSCRIBE_ROLE_DIARIZE;
        CHECK(transcribe_diarize_session_init(&model, nullptr, &session) == TRANSCRIBE_OK);
    }

    ~Fixture() { transcribe_diarize_session_free(session); }

    transcribe_status run(const transcribe_diarize_params * p = nullptr) {
        return transcribe_diarize_run(session, pcm.data(), static_cast<int>(pcm.size()), p);
    }
};

void test_probs_to_segments() {
    // [frames=5, speakers=2]; speaker 2 still active at the end.
    const float probs[] = { 0.6f, 0.0f, 0.6f, 0.0f, 0.4f, 0.0f, 0.9f, 0.51f, 0.0f, 0.7f };
    std::vector<transcribe::SpeakerSegmentEntry> out;
    transcribe::probs_to_segments(probs, 5, 2, 80.0, out);
    CHECK(out.size() == 3);
    CHECK(out[0].speaker_id == 1 && out[0].t0_ms == 0 && out[0].t1_ms == 160);
    CHECK(out[1].speaker_id == 1 && out[1].t0_ms == 240 && out[1].t1_ms == 320);
    CHECK(out[2].speaker_id == 2 && out[2].t0_ms == 240 && out[2].t1_ms == 400);
    CHECK(std::isnan(out[0].p));
}

void test_role_checks() {
    transcribe_model model;
    model.arch  = &k_arch;
    model.roles = TRANSCRIBE_ROLE_ASR;  // no DIARIZE bit

    transcribe_diarize_session * s = reinterpret_cast<transcribe_diarize_session *>(0x1);
    CHECK(transcribe_diarize_session_init(&model, nullptr, &s) == TRANSCRIBE_ERR_UNSUPPORTED_ROLE);
    CHECK(s == nullptr);

    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    CHECK(transcribe_diarize_get_info(&model, &info) == TRANSCRIBE_ERR_UNSUPPORTED_ROLE);

    model.roles = TRANSCRIBE_ROLE_DIARIZE;
    CHECK(transcribe_diarize_get_info(&model, &info) == TRANSCRIBE_OK);
    CHECK(info.sample_rate == 16000 && info.max_speakers == 3);
    CHECK(transcribe_diarize_get_info(nullptr, &info) == TRANSCRIBE_ERR_INVALID_ARG);
    info.struct_size = 0;
    CHECK(transcribe_diarize_get_info(&model, &info) == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);

    transcribe_diarize_session_params sp;
    transcribe_diarize_session_params_init(&sp);
    sp.n_threads = -1;
    CHECK(transcribe_diarize_session_init(&model, &sp, &s) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(s == nullptr);
    sp.n_threads = 2;
    CHECK(transcribe_diarize_session_init(&model, &sp, &s) == TRANSCRIBE_OK);
    CHECK(s != nullptr);
    transcribe_diarize_session_free(s);
    transcribe_diarize_session_free(nullptr);
}

void test_run_and_accessors() {
    Fixture f;
    CHECK(transcribe_diarize_n_segments(f.session) == 0);
    CHECK(f.run() == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_n_segments(f.session) == 2);

    transcribe_speaker_segment row;
    transcribe_speaker_segment_init(&row);
    CHECK(transcribe_diarize_get_segment(f.session, 1, &row) == TRANSCRIBE_OK);
    CHECK(row.speaker_id == 2 && row.t0_ms == 160 && row.t1_ms == 320);
    CHECK(transcribe_diarize_get_segment(f.session, 2, &row) == TRANSCRIBE_OK);  // out of range: zeroed
    CHECK(row.speaker_id == 0 && row.t0_ms == 0 && row.t1_ms == 0);
    CHECK(transcribe_diarize_get_segment(f.session, 0, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);

    transcribe_timings tm;
    transcribe_timings_init(&tm);
    CHECK(transcribe_diarize_get_timings(f.session, &tm) == TRANSCRIBE_OK);
}

// Malformed input and family-rejected params leave the previous result alone
// and never reach the family run.
void test_pre_clear_rejections_preserve_result() {
    g_validate_st = TRANSCRIBE_OK;
    g_run_status  = TRANSCRIBE_OK;
    Fixture f;
    CHECK(f.run() == TRANSCRIBE_OK);
    g_run_calls = 0;

    std::vector<float> bad(1600, 0.0f);
    bad[7] = std::numeric_limits<float>::quiet_NaN();
    CHECK(transcribe_diarize_run(f.session, bad.data(), 1600, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_run(f.session, nullptr, 1600, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_run(f.session, f.pcm.data(), 0, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);

    transcribe_ext            ext{ sizeof(transcribe_ext), 0x12345678u };
    transcribe_diarize_params p;
    transcribe_diarize_params_init(&p);
    p.family = &ext;
    CHECK(f.run(&p) == TRANSCRIBE_ERR_INVALID_ARG);  // kind not accepted on DIARIZE_RUN
    ext.size = 4;
    CHECK(f.run(&p) == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);
    ext           = { sizeof(transcribe_ext), k_fake_kind };
    g_validate_st = TRANSCRIBE_ERR_INVALID_ARG;
    CHECK(f.run(&p) == TRANSCRIBE_ERR_INVALID_ARG);
    p.struct_size = 0;
    CHECK(f.run(&p) == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);

    CHECK(g_run_calls == 0);
    CHECK(transcribe_diarize_n_segments(f.session) == 2);

    // A family failure after the commit point clears the result.
    g_validate_st = TRANSCRIBE_OK;
    g_run_status  = TRANSCRIBE_ERR_ABORTED;
    p.struct_size = sizeof(p);
    CHECK(f.run(&p) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_diarize_n_segments(f.session) == 0);
    g_run_status = TRANSCRIBE_OK;
}

// Pushing frames in pieces gives the same rows as one push, open turns end at
// the last frame, and close ends them there.
void test_segment_builder() {
    const float probs[] = { 0.6f, 0.0f, 0.6f, 0.0f, 0.4f, 0.0f, 0.9f, 0.51f, 0.0f, 0.7f };
    std::vector<transcribe::SpeakerSegmentEntry> whole;
    transcribe::probs_to_segments(probs, 5, 2, 80.0, whole);
    for (int split = 0; split <= 5; ++split) {
        transcribe::DiarizeSegmentBuilder b;
        b.push(probs, split, 2, 80.0);
        b.push(probs + split * 2, 5 - split, 2, 80.0);
        b.close();
        std::vector<transcribe::SpeakerSegmentEntry> rows;
        b.snapshot(rows);
        CHECK(rows.size() == whole.size());
        for (size_t i = 0; i < rows.size() && i < whole.size(); ++i) {
            CHECK(rows[i].t0_ms == whole[i].t0_ms && rows[i].t1_ms == whole[i].t1_ms &&
                  rows[i].speaker_id == whole[i].speaker_id);
        }
    }
    transcribe::DiarizeSegmentBuilder b;
    b.push(probs, 4, 2, 80.0);  // speaker 2 open since frame 3
    std::vector<transcribe::SpeakerSegmentEntry> rows;
    b.snapshot(rows);
    CHECK(rows.size() == 3 && b.end_ms() == 320);
    CHECK(rows.size() == 3 && rows[2].speaker_id == 2 && rows[2].t0_ms == 240 && rows[2].t1_ms == 320);
}

transcribe_diarize_result get_result(const transcribe_diarize_session * s) {
    transcribe_diarize_result r;
    transcribe_diarize_result_init(&r);
    CHECK(transcribe_diarize_get_result(s, &r) == TRANSCRIBE_OK);
    return r;
}

bool rows_equal(const transcribe_diarize_session * a, const transcribe_diarize_session * b) {
    const int n = transcribe_diarize_n_segments(a);
    if (n != transcribe_diarize_n_segments(b)) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        transcribe_speaker_segment ra, rb;
        transcribe_speaker_segment_init(&ra);
        transcribe_speaker_segment_init(&rb);
        transcribe_diarize_get_segment(a, i, &ra);
        transcribe_diarize_get_segment(b, i, &rb);
        if (ra.t0_ms != rb.t0_ms || ra.t1_ms != rb.t1_ms || ra.speaker_id != rb.speaker_id) {
            return false;
        }
    }
    return true;
}

// A family without stream hooks: supports_streaming is false and every stream
// call is NOT_IMPLEMENTED (reset is a no-op).
void test_stream_not_implemented() {
    Fixture                 f;
    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    CHECK(transcribe_diarize_get_info(&f.model, &info) == TRANSCRIBE_OK);
    CHECK(!info.supports_streaming);
    CHECK(f.run() == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_begin(f.session, nullptr) == TRANSCRIBE_ERR_NOT_IMPLEMENTED);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_NOT_IMPLEMENTED);
    CHECK(transcribe_diarize_stream_flush(f.session) == TRANSCRIBE_ERR_NOT_IMPLEMENTED);
    transcribe_diarize_stream_reset(f.session);
    transcribe_diarize_stream_reset(nullptr);
    CHECK(transcribe_diarize_n_segments(f.session) == 2);
    CHECK(get_result(f.session).processed_ms == 100);  // 1600 samples
    CHECK(transcribe_diarize_stream_begin(nullptr, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(nullptr, nullptr, 0) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_flush(nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
}

void test_stream_lifecycle() {
    g_validate_st = TRANSCRIBE_OK;
    g_feed_status = TRANSCRIBE_OK;
    Fixture                 f(&k_stream_arch);
    Fixture                 ref(&k_stream_arch);
    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    CHECK(transcribe_diarize_get_info(&f.model, &info) == TRANSCRIBE_OK);
    CHECK(info.supports_streaming);

    // No live stream.
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_flush(f.session) == TRANSCRIBE_ERR_INVALID_ARG);

    // get_result arguments.
    transcribe_diarize_result r;
    transcribe_diarize_result_init(&r);
    CHECK(r.struct_size == sizeof(r));
    CHECK(transcribe_diarize_get_result(nullptr, &r) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_get_result(f.session, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
    r.struct_size = 8;
    CHECK(transcribe_diarize_get_result(f.session, &r) == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);

    // Begin clears a previous run; bad params are rejected before that.
    CHECK(f.run() == TRANSCRIBE_OK);
    const int                 n_run = transcribe_diarize_n_segments(f.session);
    transcribe_ext            ext{ sizeof(transcribe_ext), 0x12345678u };
    transcribe_diarize_params p;
    transcribe_diarize_params_init(&p);
    p.family = &ext;
    CHECK(n_run > 0);
    CHECK(transcribe_diarize_stream_begin(f.session, &p) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_n_segments(f.session) == n_run);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_begin(f.session, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_n_segments(f.session) == 0 && get_result(f.session).processed_ms == 0);

    // Feeds: 4 frames (speaker 1 frames 0, 2; speaker 2 frames 1, 2), 1 sample
    // at a time across the first frame, then the rest. Open turns end at
    // processed_ms.
    for (int i = 0; i < 160; ++i) {
        CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 1) == TRANSCRIBE_OK);
    }
    CHECK(get_result(f.session).processed_ms == 80 && get_result(f.session).n_segments == 1);
    transcribe_speaker_segment row;
    transcribe_speaker_segment_init(&row);
    transcribe_diarize_get_segment(f.session, 0, &row);
    CHECK(row.speaker_id == 1 && row.t0_ms == 0 && row.t1_ms == 80);  // open
    CHECK(transcribe_diarize_stream_feed(f.session, nullptr, 0) == TRANSCRIBE_OK);

    // Invalid input leaves stream and result alone.
    std::vector<float> bad(160, 0.0f);
    bad[3] = std::numeric_limits<float>::infinity();
    CHECK(transcribe_diarize_stream_feed(f.session, bad.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(f.session, nullptr, 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), -1) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(get_result(f.session).processed_ms == 80 && transcribe_diarize_n_segments(f.session) == 1);

    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 3 * 160 + 50) == TRANSCRIBE_OK);
    CHECK(get_result(f.session).processed_ms == 320);
    CHECK(transcribe_diarize_stream_flush(f.session) == TRANSCRIBE_OK);
    CHECK(get_result(f.session).processed_ms == (4 * 160 + 50) * 1000 / 16000);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_flush(f.session) == TRANSCRIBE_ERR_INVALID_ARG);

    // flush == run on the same audio.
    CHECK(transcribe_diarize_run(ref.session, f.pcm.data(), 4 * 160 + 50, nullptr) == TRANSCRIBE_OK);
    CHECK(rows_equal(f.session, ref.session));
    CHECK(get_result(f.session).processed_ms == get_result(ref.session).processed_ms);

    // Reset keeps the result; reset without a stream does nothing.
    CHECK(transcribe_diarize_stream_begin(f.session, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 320) == TRANSCRIBE_OK);
    const int n_live = transcribe_diarize_n_segments(f.session);
    const int resets = g_reset_calls;
    transcribe_diarize_stream_reset(f.session);
    CHECK(g_reset_calls == resets + 1);
    transcribe_diarize_stream_reset(f.session);
    CHECK(g_reset_calls == resets + 1);
    CHECK(transcribe_diarize_n_segments(f.session) == n_live && get_result(f.session).processed_ms == 160);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);

    // run ends a live stream (a rejected run does not).
    CHECK(transcribe_diarize_stream_begin(f.session, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_run(f.session, nullptr, 0, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_OK);
    CHECK(f.run() == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);

    // A failed feed ends the stream and clears the result.
    CHECK(transcribe_diarize_stream_begin(f.session, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 320) == TRANSCRIBE_OK);
    g_feed_status = TRANSCRIBE_ERR_ABORTED;
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_ABORTED);
    g_feed_status = TRANSCRIBE_OK;
    CHECK(transcribe_diarize_n_segments(f.session) == 0 && get_result(f.session).processed_ms == 0);
    CHECK(transcribe_diarize_stream_feed(f.session, f.pcm.data(), 160) == TRANSCRIBE_ERR_INVALID_ARG);

    // An empty stream flushes to an empty result.
    CHECK(transcribe_diarize_stream_begin(f.session, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_stream_flush(f.session) == TRANSCRIBE_OK);
    CHECK(transcribe_diarize_n_segments(f.session) == 0 && get_result(f.session).processed_ms == 0);
}

}  // namespace

int main() {
    transcribe_log_set(nullptr, nullptr);

    test_probs_to_segments();
    test_role_checks();
    test_run_and_accessors();
    test_pre_clear_rejections_preserve_result();
    test_segment_builder();
    test_stream_not_implemented();
    test_stream_lifecycle();

    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("diarize_dispatch_unit: ok\n");
    return EXIT_SUCCESS;
}
