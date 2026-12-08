// run_dispatch_unit.cpp - dispatcher-level transcribe_run behavior tests.

#include "transcribe-arch.h"
#include "transcribe-batch-util.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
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

// Existing behavior: with no arch->run wired, transcribe_run clears the
// previous snapshot and returns NOT_IMPLEMENTED.
void test_no_run_hook_clears_and_not_implemented() {
    transcribe_session session;
    session.full_text   = "stale";
    session.has_result  = true;
    session.t_mel_us    = 1000;
    session.t_encode_us = 2000;
    session.t_decode_us = 3000;

    float                 pcm = 0.0f;
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    const transcribe_status st = transcribe_run(&session, &pcm, 1, &params);

    CHECK(st == TRANSCRIBE_ERR_NOT_IMPLEMENTED);
    CHECK(!session.has_result);
    CHECK(session.full_text.empty());

    transcribe_timings t;
    transcribe_timings_init(&t);
    CHECK(transcribe_get_timings(&session, &t) == TRANSCRIBE_OK);
    CHECK(t.mel_ms == 0.0f);
    CHECK(t.encode_ms == 0.0f);
    CHECK(t.decode_ms == 0.0f);
}

// ---------------------------------------------------------------------------
// run_validate pre-clear hook: the _RUN-slot analogue of stream_validate.
// A family-rejected run extension must NOT wipe the previous result
// snapshot, mirroring transcribe_stream_begin. (Regression test for the
// undersized-run-ext-clears-snapshot bug.)
// ---------------------------------------------------------------------------

constexpr uint32_t kFakeRunKind = 0xF00D;

bool              g_run_called          = false;
bool              g_run_throw           = false;  // fake_run throws std::bad_alloc
transcribe_status g_run_validate_status = TRANSCRIBE_OK;

transcribe_status fake_run(transcribe_session *          session,
                           const float *                 pcm,
                           int                           n_samples,
                           const transcribe_run_params * params) {
    (void) pcm;
    (void) n_samples;
    (void) params;
    g_run_called = true;
    if (g_run_throw) {
        throw std::bad_alloc();
    }
    // A successful run installs a fresh result.
    session->full_text  = "fresh result";
    session->has_result = true;
    return TRANSCRIBE_OK;
}

bool fake_accepts_run_kind(const transcribe_model * model, transcribe_ext_slot slot, uint32_t kind) {
    (void) model;
    return slot == TRANSCRIBE_EXT_SLOT_RUN && kind == kFakeRunKind;
}

transcribe_status fake_run_validate(const transcribe_session * ctx, const transcribe_run_params * params) {
    (void) ctx;
    (void) params;
    return g_run_validate_status;
}

const transcribe::Arch & run_validate_arch() {
    static const transcribe::Arch arch = {
        "fake-run",
        nullptr,  // load_header
        nullptr,  // load_weights
        nullptr,  // init_context
        fake_run,
        nullptr,  // run_batch
        nullptr,  // stream_validate
        nullptr,  // stream_begin
        nullptr,  // stream_feed
        nullptr,  // stream_finalize
        nullptr,  // stream_reset
        fake_accepts_run_kind,
        fake_run_validate,
    };
    return arch;
}

// A run ext whose kind is accepted and whose header size is valid, but
// which run_validate rejects (modelling a too-small typed ext struct).
void test_run_validate_failure_preserves_snapshot() {
    transcribe_model model;
    model.arch = &run_validate_arch();

    transcribe_session session;
    session.model      = &model;
    session.full_text  = "previous result";
    session.has_result = true;

    transcribe_ext ext;
    ext.size = sizeof(transcribe_ext);  // passes the generic header check
    ext.kind = kFakeRunKind;            // accepted by the arch

    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.family = &ext;

    g_run_called          = false;
    g_run_validate_status = TRANSCRIBE_ERR_BAD_STRUCT_SIZE;

    float                   pcm = 0.0f;
    const transcribe_status st  = transcribe_run(&session, &pcm, 1, &params);

    // Family preflight rejected the call BEFORE the snapshot was cleared
    // and BEFORE the run hook ran. The prior transcript survives intact.
    CHECK(st == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);
    CHECK(g_run_called == false);
    CHECK(session.has_result);
    CHECK(session.full_text == "previous result");
}

// Control: when run_validate passes, the dispatcher clears the snapshot and
// hands off to the run hook (which installs the fresh result). This proves
// the pre-clear gate protects the snapshot ONLY on a validation failure.
void test_run_validate_success_clears_and_runs() {
    transcribe_model model;
    model.arch = &run_validate_arch();

    transcribe_session session;
    session.model      = &model;
    session.full_text  = "previous result";
    session.has_result = true;

    transcribe_ext ext;
    ext.size = sizeof(transcribe_ext);
    ext.kind = kFakeRunKind;

    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.family = &ext;

    g_run_called          = false;
    g_run_validate_status = TRANSCRIBE_OK;

    float                   pcm = 0.0f;
    const transcribe_status st  = transcribe_run(&session, &pcm, 1, &params);

    CHECK(st == TRANSCRIBE_OK);
    CHECK(g_run_called == true);
    CHECK(session.has_result);
    CHECK(session.full_text == "fresh result");
}

// ---------------------------------------------------------------------------
// Advisory enum validation: out-of-range raw values are rejected before the
// warning helper and before snapshot clearing in both single and batch paths.
// A well-formed non-DEFAULT value reaches the run hook (unsupported models only
// WARN). UBSan exercises these calls in the sanitized CI lane.
// ---------------------------------------------------------------------------

void test_advisory_enum_validation() {
    transcribe_model model;
    model.arch = &run_validate_arch();

    transcribe_session session;
    session.model      = &model;
    session.full_text  = "previous result";
    session.has_result = true;

    const int     bad_raw     = 9999;
    float         sample      = 0.0f;
    const float * batch_pcm[] = { &sample };
    const int     batch_n[]   = { 1 };

    for (int field = 0; field < 4; ++field) {
        transcribe_run_params params;
        transcribe_run_params_init(&params);
        void * dst = field == 0 ? static_cast<void *>(&params.pnc) :
                     field == 1 ? static_cast<void *>(&params.itn) :
                     field == 2 ? static_cast<void *>(&params.diarize) :
                                  static_cast<void *>(&params.transcript_style);
        std::memcpy(dst, &bad_raw, sizeof(bad_raw));

        g_run_called          = false;
        g_run_validate_status = TRANSCRIBE_OK;
        transcribe_status st  = transcribe_run(&session, &sample, 1, &params);
        CHECK(st == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(g_run_called == false);
        CHECK(session.has_result);
        CHECK(session.full_text == "previous result");

        st = transcribe_run_batch(&session, batch_pcm, batch_n, 1, &params);
        CHECK(st == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(g_run_called == false);
        CHECK(session.has_result);
        CHECK(session.full_text == "previous result");
    }

    // Well-formed ON passes the gate (feature-less model WARNs, proceeds).
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.diarize             = TRANSCRIBE_DIARIZE_MODE_ON;
    const transcribe_status st = transcribe_run(&session, &sample, 1, &params);
    CHECK(st == TRANSCRIBE_OK);
    CHECK(g_run_called == true);
}

// ---------------------------------------------------------------------------
// Batch abort padding: a batch that aborts partway must still expose exactly
// n result slots. Utterances completed before the abort keep their real
// status; missing slots report TRANSCRIBE_ERR_ABORTED ("did not complete
// because the batch was aborted"). Exercised on the serial fallback path
// (run_batch == nullptr in run_validate_arch).
// ---------------------------------------------------------------------------

int g_abort_after = 0;  // number of poll_abort() calls allowed before firing
int g_abort_polls = 0;

bool fake_abort_cb(void * u) {
    (void) u;
    ++g_abort_polls;
    return g_abort_polls > g_abort_after;
}

void test_batch_abort_pads_missing_to_n() {
    transcribe_model model;
    model.arch = &run_validate_arch();  // run_batch == nullptr -> serial fallback

    transcribe_session session;
    session.model = &model;

    transcribe_run_params params;
    transcribe_run_params_init(&params);

    g_run_validate_status = TRANSCRIBE_OK;
    g_abort_polls         = 0;
    g_abort_after         = 1;  // utterance 0 runs; abort fires before utterance 1
    transcribe_set_abort_callback(&session, fake_abort_cb, nullptr);

    float         s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    const float * pcm[3]       = { &s0, &s1, &s2 };
    const int     n_samples[3] = { 1, 1, 1 };

    const transcribe_status st = transcribe_run_batch(&session, pcm, n_samples, 3, &params);

    // Whole-batch status is ABORTED, but every input still owns a slot.
    CHECK(st == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_batch_n_results(&session) == 3);
    CHECK(transcribe_batch_status(&session, 0) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_status(&session, 1) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_batch_status(&session, 2) == TRANSCRIBE_ERR_ABORTED);

    // Utterance 0 completed and aliases the legacy single-result accessors.
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 0), "fresh result") == 0);
    CHECK(std::strcmp(transcribe_full_text(&session), "fresh result") == 0);

    // Synthesized slots carry no transcript.
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 2), "") == 0);
}

// ---------------------------------------------------------------------------
// Fast-path counterpart: a family run_batch hook that completes one utterance
// and then returns TRANSCRIBE_ERR_ABORTED. The dispatcher must pad missing
// slots to n, just as it does for the serial fallback — covering the run_batch
// != nullptr branch in transcribe_run_batch.
// ---------------------------------------------------------------------------

transcribe_status fake_run_batch_abort(transcribe_session *          session,
                                       const float * const *         pcm,
                                       const int *                   n_samples,
                                       int                           n,
                                       const transcribe_run_params * params) {
    (void) pcm;
    (void) n_samples;
    (void) n;
    (void) params;
    // Complete utterance 0, then abort before producing the rest. The hook
    // retains only what it finished; the dispatcher pads missing slots.
    transcribe_session::ResultSet rs;
    rs.full_text  = "batch result 0";
    rs.has_result = true;
    rs.status     = TRANSCRIBE_OK;
    session->batch_results.push_back(std::move(rs));
    return TRANSCRIBE_ERR_ABORTED;
}

const transcribe::Arch & run_batch_abort_arch() {
    static const transcribe::Arch arch = {
        "fake-run-batch",
        nullptr,               // load_header
        nullptr,               // load_weights
        nullptr,               // init_context
        fake_run,              // run (required; dispatcher gates on it)
        fake_run_batch_abort,  // run_batch (fast path)
        nullptr,               // stream_validate
        nullptr,               // stream_begin
        nullptr,               // stream_feed
        nullptr,               // stream_finalize
        nullptr,               // stream_reset
        nullptr,               // accepts_run_kind
        nullptr,               // run_validate
    };
    return arch;
}

void test_batch_fastpath_abort_pads_missing_to_n() {
    transcribe_model model;
    model.arch = &run_batch_abort_arch();

    transcribe_session session;
    session.model = &model;

    transcribe_run_params params;
    transcribe_run_params_init(&params);

    float         s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    const float * pcm[3]       = { &s0, &s1, &s2 };
    const int     n_samples[3] = { 1, 1, 1 };

    const transcribe_status st = transcribe_run_batch(&session, pcm, n_samples, 3, &params);

    // Same invariant as the serial fallback, via the fast-path branch.
    CHECK(st == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_batch_n_results(&session) == 3);
    CHECK(transcribe_batch_status(&session, 0) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_status(&session, 1) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_batch_status(&session, 2) == TRANSCRIBE_ERR_ABORTED);

    // Hook-completed utterance 0 aliases the legacy single-result accessors.
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 0), "batch result 0") == 0);
    CHECK(std::strcmp(transcribe_full_text(&session), "batch result 0") == 0);
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 2), "") == 0);
}

// ---------------------------------------------------------------------------
// raw_text must ride every result path: the single-run scratch slot, the
// generic serial-fallback batch snapshot (capture_result), and the post-batch
// utterance-0 mirror back into the scratch slot (restore_scratch_from_result).
// Regression test for the raw_text-dropped-by-duplicate-snapshot-helpers bug.
// ---------------------------------------------------------------------------

int g_raw_run_counter = 0;

transcribe_status fake_run_with_raw(transcribe_session *          session,
                                    const float *                 pcm,
                                    int                           n_samples,
                                    const transcribe_run_params * params) {
    (void) pcm;
    (void) n_samples;
    (void) params;
    ++g_raw_run_counter;
    session->full_text  = "clean " + std::to_string(g_raw_run_counter);
    session->raw_text   = "[raw] " + std::to_string(g_raw_run_counter);
    session->has_result = true;
    return TRANSCRIBE_OK;
}

transcribe_status fake_run_batch_with_raw(transcribe_session *          session,
                                          const float * const *         pcm,
                                          const int *                   n_samples,
                                          int                           n,
                                          const transcribe_run_params * params) {
    (void) pcm;
    (void) n_samples;
    (void) n;
    (void) params;
    transcribe_session::ResultSet rs;
    rs.full_text  = "fast clean 0";
    rs.raw_text   = "[fast raw] 0";
    rs.has_result = true;
    rs.status     = TRANSCRIBE_OK;
    session->batch_results.push_back(std::move(rs));
    return TRANSCRIBE_OK;
}

void test_raw_text_single_batch_and_alias() {
    // Serial-fallback arch: no run_batch hook, so the dispatcher snapshots
    // the scratch slot per utterance.
    const transcribe::Arch serial_arch = {
        "fake-raw-serial", nullptr, nullptr, nullptr, fake_run_with_raw, nullptr, nullptr,
        nullptr,           nullptr, nullptr, nullptr, nullptr,           nullptr,
    };

    transcribe_model model;
    model.arch = &serial_arch;

    transcribe_session session;
    session.model = &model;

    transcribe_run_params params;
    transcribe_run_params_init(&params);

    // Single run: raw_text reaches the top-level accessor.
    g_raw_run_counter = 0;
    float s0          = 0.0f;
    CHECK(transcribe_run(&session, &s0, 1, &params) == TRANSCRIBE_OK);
    CHECK(std::strcmp(transcribe_raw_text(&session), "[raw] 1") == 0);
    CHECK(std::strcmp(transcribe_batch_raw_text(&session, 0), "[raw] 1") == 0);

    // Serial-fallback batch: each utterance's raw_text lands in its indexed
    // slot, and the single accessor aliases utterance 0 — NOT the last
    // utterance left in the scratch slot by the loop.
    float         s1     = 0.0f;
    const float * pcm[2] = { &s0, &s1 };
    const int     ns[2]  = { 1, 1 };
    CHECK(transcribe_run_batch(&session, pcm, ns, 2, &params) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_n_results(&session) == 2);
    CHECK(std::strcmp(transcribe_batch_raw_text(&session, 0), "[raw] 2") == 0);
    CHECK(std::strcmp(transcribe_batch_raw_text(&session, 1), "[raw] 3") == 0);
    CHECK(std::strcmp(transcribe_raw_text(&session), "[raw] 2") == 0);
    CHECK(std::strcmp(transcribe_full_text(&session), "clean 2") == 0);

    // Fast-path arch: the family run_batch hook fills batch_results itself;
    // the dispatcher's utterance-0 mirror must carry raw_text back into the
    // scratch slot for the single accessors.
    const transcribe::Arch fast_arch = {
        "fake-raw-fast", nullptr, nullptr, nullptr, fake_run_with_raw, fake_run_batch_with_raw, nullptr, nullptr,
        nullptr,         nullptr, nullptr, nullptr, nullptr,
    };
    model.arch = &fast_arch;
    CHECK(transcribe_run_batch(&session, pcm, ns, 1, &params) == TRANSCRIBE_OK);
    CHECK(std::strcmp(transcribe_batch_raw_text(&session, 0), "[fast raw] 0") == 0);
    CHECK(std::strcmp(transcribe_raw_text(&session), "[fast raw] 0") == 0);
}

}  // namespace

// ---------------------------------------------------------------------------
// release_scratch: the dispatcher releases per-run compute scratch after
// every offline run or batch that reached its commit point: exactly once per
// public call, and never on a pre-clear rejection.
// ---------------------------------------------------------------------------

// release_scratch itself is non-virtual on the base (it always frees the
// base-owned sched/compute_ctx, both null here); count via the family hook
// it invokes afterwards.
struct CountingSession final : public transcribe_session {
    int releases = 0;

    void on_scratch_released() noexcept override { ++releases; }
};

void test_release_scratch_after_run_and_batch() {
    transcribe_model model;
    model.arch = &run_validate_arch();  // run_batch == nullptr -> serial fallback

    CountingSession session;
    session.model = &model;

    transcribe_run_params params;
    transcribe_run_params_init(&params);
    g_run_validate_status = TRANSCRIBE_OK;

    float pcm = 0.0f;
    CHECK(transcribe_run(&session, &pcm, 1, &params) == TRANSCRIBE_OK);
    CHECK(session.releases == 1);

    // A malformed call never reaches the run hook and must not release.
    CHECK(transcribe_run(&session, nullptr, 1, &params) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(session.releases == 1);

    // Family preflight rejection: nothing ran, nothing released.
    transcribe_ext ext;
    ext.size              = sizeof(transcribe_ext);
    ext.kind              = kFakeRunKind;
    params.family         = &ext;
    g_run_validate_status = TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
    CHECK(transcribe_run(&session, &pcm, 1, &params) == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);
    CHECK(session.releases == 1);
    params.family         = nullptr;
    g_run_validate_status = TRANSCRIBE_OK;

    // Batch (serial fallback, 3 utterances): once per call, not per item.
    const float * pcms[3] = { &pcm, &pcm, &pcm };
    const int     lens[3] = { 1, 1, 1 };
    CHECK(transcribe_run_batch(&session, pcms, lens, 3, &params) == TRANSCRIBE_OK);
    CHECK(session.releases == 2);

    // A family hook that throws is mapped to a status by the api_guard and
    // must still release exactly once: the scratch is at its high-water mark
    // on precisely this path. Single run and batch (serial fallback).
    g_run_throw = true;
    CHECK(transcribe_run(&session, &pcm, 1, &params) == TRANSCRIBE_ERR_OOM);
    CHECK(session.releases == 3);
    CHECK(transcribe_run_batch(&session, pcms, lens, 3, &params) == TRANSCRIBE_ERR_OOM);
    CHECK(session.releases == 4);
    g_run_throw = false;
}

// ---------------------------------------------------------------------------
// Serial batch fallback truncation: one truncated or repetition-stopped
// utterance must not mark the rest (the flags are per-run state), and its
// partial transcript must survive. fake_family_run derives its status from the
// session flags, as every autoregressive family's run() does.
// ---------------------------------------------------------------------------

namespace {

transcribe_status fake_family_run(transcribe_session *          session,
                                  const float *                 pcm,
                                  int                           n_samples,
                                  const transcribe_run_params * params) {
    (void) n_samples;
    (void) params;
    const bool repeat   = pcm[0] > 1.5f;
    const bool truncate = pcm[0] > 0.5f && !repeat;
    session->clear_result();
    session->full_text  = repeat ? "looped" : truncate ? "partial" : "complete";
    session->has_result = true;
    if (repeat) {
        session->mark_repetition_stop();
    } else if (truncate) {
        session->was_truncated = true;
    }
    return session->truncation_status();
}

transcribe_status fake_family_run_batch(transcribe_session *          session,
                                        const float * const *         pcm,
                                        const int *                   n_samples,
                                        int                           n,
                                        const transcribe_run_params * params) {
    return transcribe::run_batch_serial(
        session, pcm, n_samples, n, [&](const float * p, int ns) { return fake_family_run(session, p, ns, params); });
}

void check_truncated_then_clean(const transcribe::Arch & arch) {
    transcribe_model model;
    model.arch = &arch;

    transcribe_session session;
    session.model = &model;

    transcribe_run_params params;
    transcribe_run_params_init(&params);

    const float   repeating = 2.0f, truncating = 1.0f, clean = 0.0f;
    const float * pcm[4] = { &repeating, &clean, &truncating, &clean };
    const int     ns[4]  = { 1, 1, 1, 1 };
    CHECK(transcribe_run_batch(&session, pcm, ns, 4, &params) == TRANSCRIBE_OK);
    CHECK(transcribe_batch_n_results(&session) == 4);
    CHECK(transcribe_batch_status(&session, 0) == TRANSCRIBE_ERR_OUTPUT_REPETITION);
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 0), "looped") == 0);
    CHECK(transcribe_batch_status(&session, 1) == TRANSCRIBE_OK);
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 1), "complete") == 0);
    CHECK(transcribe_batch_status(&session, 2) == TRANSCRIBE_ERR_OUTPUT_TRUNCATED);
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 2), "partial") == 0);
    CHECK(transcribe_batch_status(&session, 3) == TRANSCRIBE_OK);
    CHECK(std::strcmp(transcribe_batch_full_text(&session, 3), "complete") == 0);
    CHECK(transcribe_was_truncated(&session));

    // Single-shot: the repetition stop is its own status, keeps its partial,
    // and does not leak into the next run.
    CHECK(transcribe_run(&session, &repeating, 1, &params) == TRANSCRIBE_ERR_OUTPUT_REPETITION);
    CHECK(std::strcmp(transcribe_full_text(&session), "looped") == 0);
    CHECK(transcribe_was_truncated(&session));
    CHECK(transcribe_run(&session, &clean, 1, &params) == TRANSCRIBE_OK);
    CHECK(!transcribe_was_truncated(&session));
}

void test_batch_serial_truncation_is_per_utterance() {
    // Family run_batch hook falling back to its serial path.
    const transcribe::Arch family_arch = {
        "fake-family-serial",
        nullptr,
        nullptr,
        nullptr,
        fake_family_run,
        fake_family_run_batch,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };
    check_truncated_then_clean(family_arch);

    // No run_batch hook: the dispatcher's generic serial fallback.
    const transcribe::Arch dispatcher_arch = {
        "fake-dispatcher-serial",
        nullptr,
        nullptr,
        nullptr,
        fake_family_run,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };
    check_truncated_then_clean(dispatcher_arch);
}

// ---------------------------------------------------------------------------
// Generic prompting fields: validation, warn-and-strip, and the normalized
// full-size view families receive.
// ---------------------------------------------------------------------------

transcribe_run_params g_seen_params;
int                   g_prompt_runs = 0;

transcribe_status capture_run(transcribe_session *          session,
                              const float *                 pcm,
                              int                           n_samples,
                              const transcribe_run_params * params) {
    (void) pcm;
    (void) n_samples;
    g_seen_params = *params;
    ++g_prompt_runs;
    session->full_text  = "fresh result";
    session->has_result = true;
    return TRANSCRIBE_OK;
}

const transcribe::Arch & capture_arch() {
    static const transcribe::Arch arch = {
        "fake-prompt", nullptr, nullptr, nullptr, capture_run, nullptr, nullptr,
        nullptr,       nullptr, nullptr, nullptr, nullptr,     nullptr,
    };
    return arch;
}

transcribe_status prompt_run(transcribe_model & model, const transcribe_run_params & params) {
    transcribe_session session;
    session.model               = &model;
    session.full_text           = "previous result";
    session.has_result          = true;
    float                   pcm = 0.0f;
    const transcribe_status st  = transcribe_run(&session, &pcm, 1, &params);
    if (st != TRANSCRIBE_OK) {
        // Every dispatcher-level prompting rejection is pre-clear (family
        // text checks go through check_prompting_text / run_validate).
        CHECK(session.has_result);
        CHECK(session.full_text == "previous result");
    }
    return st;
}

void test_prompting_validation() {
    transcribe_model model;
    model.arch           = &capture_arch();
    const char * terms[] = { "GGUF", "", "ggml" };

    transcribe_run_params p;
    transcribe_run_params_init(&p);
    CHECK(p.vocabulary == nullptr && p.n_vocabulary == 0 && p.prompt == nullptr && p.prefix == nullptr);

    // Vocabulary shape.
    p.n_vocabulary = -1;
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);
    p.n_vocabulary = 2;
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);
    const char * with_null[] = { "a", nullptr };
    p.vocabulary             = with_null;
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);

    // INSTRUCT without the bit, then its argument rules with it.
    transcribe_run_params_init(&p);
    p.task   = TRANSCRIBE_TASK_INSTRUCT;
    p.prompt = "Summarize.";
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_UNSUPPORTED_TASK);
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_INSTRUCT, true);
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.task == TRANSCRIBE_TASK_INSTRUCT);
    CHECK(std::strcmp(g_seen_params.prompt, "Summarize.") == 0);
    p.prompt = "";
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);
    p.prompt = nullptr;
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);
    p.prompt          = "Summarize.";
    p.target_language = "fr";
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);
    p.target_language = nullptr;
    p.timestamps      = TRANSCRIBE_TIMESTAMPS_NONE;
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);

    // No audio: INSTRUCT runs on the prompt alone; any other task is malformed.
    {
        transcribe_session session;
        session.model = &model;
        CHECK(transcribe_run(&session, nullptr, 0, &p) == TRANSCRIBE_OK);
        CHECK(g_seen_params.task == TRANSCRIBE_TASK_INSTRUCT);
        p.task = TRANSCRIBE_TASK_TRANSCRIBE;
        CHECK(transcribe_run(&session, nullptr, 0, &p) == TRANSCRIBE_ERR_INVALID_ARG);
        p.task = TRANSCRIBE_TASK_INSTRUCT;
    }

    // Prefix: hard gate, and never under INSTRUCT.
    p.prefix = "Good morning";
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_TRANSCRIPT_PREFIX, true);
    CHECK(prompt_run(model, p) == TRANSCRIBE_ERR_INVALID_ARG);
    p.task = TRANSCRIBE_TASK_TRANSCRIBE;
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(std::strcmp(g_seen_params.prefix, "Good morning") == 0);
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_TRANSCRIPT_PREFIX, false);
    p.prefix = "";  // empty == absent
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.prefix == nullptr);

    // Soft inputs without their bits: warn, run, and the family sees none.
    transcribe_run_params_init(&p);
    p.vocabulary   = terms;
    p.n_vocabulary = 3;
    p.prompt       = "Earnings call.";
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.vocabulary == nullptr && g_seen_params.n_vocabulary == 0);
    CHECK(g_seen_params.prompt == nullptr);

    // With the bits, they pass through untouched.
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_VOCABULARY, true);
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_CONTEXT_PROMPT, true);
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.vocabulary == terms && g_seen_params.n_vocabulary == 3);
    CHECK(std::strcmp(g_seen_params.prompt, "Earnings call.") == 0);

    // Vocabulary under INSTRUCT needs both V and I.
    p.task   = TRANSCRIBE_TASK_INSTRUCT;
    p.prompt = "Summarize.";
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.n_vocabulary == 3);
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_VOCABULARY, false);
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.n_vocabulary == 0);
}

// A caller compiled before the prompting fields existed passes a struct that
// ends at spec_k_drafts. Whatever lies past it must be read as defaults.
void test_prompting_short_struct_reads_defaults() {
    transcribe_model model;
    model.arch = &capture_arch();
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_VOCABULARY, true);
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_TRANSCRIPT_PREFIX, true);

    transcribe_run_params p;
    std::memset(&p, 0xA5, sizeof(p));
    transcribe_run_params base;
    transcribe_run_params_init(&base);
    const size_t old_size = offsetof(transcribe_run_params, spec_k_drafts) + sizeof(base.spec_k_drafts);
    std::memcpy(&p, &base, old_size);
    p.struct_size = old_size;

    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.vocabulary == nullptr && g_seen_params.n_vocabulary == 0);
    CHECK(g_seen_params.prompt == nullptr && g_seen_params.prefix == nullptr);
    CHECK(g_seen_params.struct_size == old_size);
}

void test_prompting_batch_rejects_prefix() {
    transcribe_model model;
    model.arch = &capture_arch();
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_TRANSCRIPT_PREFIX, true);
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_VOCABULARY, true);

    transcribe_session session;
    session.model = &model;

    transcribe_run_params p;
    transcribe_run_params_init(&p);
    p.prefix             = "Good morning";
    float         a      = 0.0f;
    const float * pcm[2] = { &a, &a };
    const int     ns[2]  = { 1, 1 };
    CHECK(transcribe_run_batch(&session, pcm, ns, 2, &p) == TRANSCRIBE_ERR_INVALID_ARG);

    // Vocabulary is fine in a batch and reaches every utterance.
    const char * terms[] = { "GGUF" };
    p.prefix             = nullptr;
    p.vocabulary         = terms;
    p.n_vocabulary       = 1;
    g_prompt_runs        = 0;
    CHECK(transcribe_run_batch(&session, pcm, ns, 2, &p) == TRANSCRIBE_OK);
    CHECK(g_prompt_runs == 2);
    CHECK(g_seen_params.n_vocabulary == 1);
}

// ---------------------------------------------------------------------------
// transcript_style: a generic advisory axis with pnc/itn semantics. The
// out-of-range rejection is covered by test_advisory_enum_validation. A
// well-formed non-DEFAULT value against a model without
// TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE WARNs and proceeds; with the bit it is
// silent. The family hook sees the caller's value either way (a family
// without the feature ignores it). An older caller's struct, ending at
// `prefix`, reads DEFAULT.
// ---------------------------------------------------------------------------

bool                     g_record_logs = false;
std::vector<std::string> g_warn_logs;

void recording_log_cb(transcribe_log_level level, const char * msg, void * userdata) {
    (void) userdata;
    if (msg == nullptr) {
        return;
    }
    if (!g_record_logs) {
        std::fprintf(stderr, "%s\n", msg);
        return;
    }
    if (level == TRANSCRIBE_LOG_LEVEL_WARN) {
        g_warn_logs.emplace_back(msg);
    }
}

int style_warns(const char * needle) {
    int n = 0;
    for (const std::string & m : g_warn_logs) {
        if (m.find(needle) != std::string::npos) {
            ++n;
        }
    }
    return n;
}

void test_transcript_style_advisory() {
    transcribe_model model;
    model.arch = &capture_arch();

    transcribe_run_params p;
    transcribe_run_params_init(&p);
    CHECK(p.transcript_style == TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT);

    float         a      = 0.0f;
    const float * pcm[2] = { &a, &a };
    const int     ns[2]  = { 1, 1 };

    g_record_logs = true;

    // DEFAULT is always silent.
    g_warn_logs.clear();
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.transcript_style == TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT);
    CHECK(style_warns("transcript_style") == 0);

    // Feature-less model: WARN and proceed (run and batch).
    const transcribe_transcript_style styles[]   = { TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM,
                                                     TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN };
    const char * const                needles[2] = { "transcript_style=VERBATIM", "transcript_style=CLEAN" };
    for (int i = 0; i < 2; ++i) {
        p.transcript_style = styles[i];
        g_warn_logs.clear();
        CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
        CHECK(g_seen_params.transcript_style == styles[i]);
        CHECK(style_warns(needles[i]) == 1);
        CHECK(style_warns("TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE") == 1);

        transcribe_session session;
        session.model = &model;
        g_warn_logs.clear();
        g_prompt_runs = 0;
        CHECK(transcribe_run_batch(&session, pcm, ns, 2, &p) == TRANSCRIBE_OK);
        CHECK(g_prompt_runs == 2);
        CHECK(g_seen_params.transcript_style == styles[i]);
        // The serial fallback re-validates per utterance (run_one_inner), so
        // the WARN repeats there, as it does for pnc/itn/diarize.
        CHECK(style_warns(needles[i]) >= 1);
    }

    // With the bit: silent, and the value reaches the family.
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE, true);
    CHECK(transcribe_model_supports(&model, TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE));
    p.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN;
    g_warn_logs.clear();
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.transcript_style == TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN);
    CHECK(style_warns("transcript_style") == 0);

    g_record_logs = false;
}

// A caller compiled before transcript_style existed passes a struct that ends
// at `prefix`. The bytes past it (here an out-of-range pattern) must not be
// read: the family sees DEFAULT and the call is not rejected.
void test_transcript_style_short_struct_reads_default() {
    transcribe_model model;
    model.arch = &capture_arch();
    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE, true);

    transcribe_run_params p;
    std::memset(&p, 0xA5, sizeof(p));
    transcribe_run_params base;
    transcribe_run_params_init(&base);
    const size_t old_size = offsetof(transcribe_run_params, prefix) + sizeof(base.prefix);
    CHECK(old_size < sizeof(transcribe_run_params));
    std::memcpy(&p, &base, old_size);
    p.struct_size = old_size;

    g_seen_params.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN;
    CHECK(prompt_run(model, p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.transcript_style == TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT);
    CHECK(g_seen_params.struct_size == old_size);

    transcribe_session session;
    session.model                  = &model;
    float         a                = 0.0f;
    const float * pcm[1]           = { &a };
    const int     ns[1]            = { 1 };
    g_seen_params.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN;
    CHECK(transcribe_run_batch(&session, pcm, ns, 1, &p) == TRANSCRIBE_OK);
    CHECK(g_seen_params.transcript_style == TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT);
}

}  // namespace

int main() {
    transcribe_log_set(recording_log_cb, nullptr);

    test_no_run_hook_clears_and_not_implemented();
    test_batch_serial_truncation_is_per_utterance();
    test_release_scratch_after_run_and_batch();
    test_run_validate_failure_preserves_snapshot();
    test_run_validate_success_clears_and_runs();
    test_advisory_enum_validation();
    test_batch_abort_pads_missing_to_n();
    test_batch_fastpath_abort_pads_missing_to_n();
    test_raw_text_single_batch_and_alias();
    test_prompting_validation();
    test_prompting_short_struct_reads_defaults();
    test_prompting_batch_rejects_prefix();
    test_transcript_style_advisory();
    test_transcript_style_short_struct_reads_default();
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
