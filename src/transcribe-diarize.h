// transcribe-diarize.h - internal DIARIZE role surface: the session base,
// the per-arch ops table, and the shared probs -> segments step.
//
// Families compute frame probabilities; the role dispatcher
// (transcribe-diarize.cpp) turns them into speaker segments.

#pragma once

#include "transcribe-session-core.h"
#include "transcribe/diarize.h"

#include <cstdint>
#include <vector>

namespace transcribe {

// Incremental probs -> speaker segments. Frames arrive in order through push;
// a speaker's turn is a contiguous run of frames with p > 0.5. snapshot lists
// every turn so far speaker-major and time-ordered (speaker_id 1-based,
// p = NaN); a turn still open ends at the last pushed frame. close ends every
// open turn there. Run (push all, close) and stream (push per feed, close at
// flush) share this, so they produce identical rows for identical frames.
struct DiarizeSegmentBuilder {
    int                                           n_speakers = 0;
    double                                        frame_ms   = 0.0;
    int64_t                                       n_frames   = 0;
    std::vector<int64_t>                          open_start;  // per speaker; -1 = no open turn
    std::vector<std::vector<SpeakerSegmentEntry>> closed;      // per speaker

    void    reset();
    // probs is row-major [n, n_spk]. The first push fixes n_spk / ms;
    // later pushes must repeat them.
    void    push(const float * probs, int n, int n_spk, double ms);
    void    close();
    // Appends to out.
    void    snapshot(std::vector<SpeakerSegmentEntry> & out) const;
    int64_t end_ms() const;  // llround(n_frames * frame_ms)
};

}  // namespace transcribe

struct transcribe_diarize_session : transcribe::SessionCore {
    std::vector<transcribe::SpeakerSegmentEntry> segments;  // last result's rows
    int64_t                                      processed_ms = 0;

    // Live stream (begin .. flush / reset / run / failure).
    bool                              stream_live    = false;
    int64_t                           stream_samples = 0;  // samples fed since begin
    transcribe::DiarizeSegmentBuilder stream_segments;
};

namespace transcribe {

// Family output: probs is row-major [n_frames, n_speakers]. For run it covers
// the whole clip; for stream feed / flush it holds only the frames that became
// final during the call (n_frames may be 0; n_speakers and frame_ms are always
// set).
struct DiarizeProbs {
    std::vector<float> probs;
    int                n_frames   = 0;
    int                n_speakers = 0;
    double             frame_ms   = 0.0;
};

struct DiarizeOps {
    int (*max_speakers)(const transcribe_model * model);
    transcribe_diarize_session * (*new_session)();
    // Pure pre-clear check of params->family (already kind/size-checked);
    // NULL = nothing to check.
    transcribe_status (*run_validate)(const transcribe_diarize_params * params);
    transcribe_status (*run)(transcribe_diarize_session *      session,
                             const float *                     pcm,
                             int                               n_samples,
                             const transcribe_diarize_params * params,
                             DiarizeProbs &                    out);

    // Streaming (all four or none; info.supports_streaming is true exactly
    // when they are set). The dispatcher validates params and input, owns the
    // live / not-live state and calls stream_reset after a flush or failure.
    //   stream_begin: start a fresh stream with params (validated).
    //   stream_feed:  append finite PCM (n_samples >= 0) and run every chunk
    //                 whose window is complete; delta = the new final frames.
    //   stream_flush: end-of-audio rules; delta = the remaining frames, so all
    //                 deltas together equal run's probs on the same audio.
    //   stream_reset: drop the stream's state. Must not fail.
    transcribe_status (*stream_begin)(transcribe_diarize_session * session, const transcribe_diarize_params * params);
    transcribe_status (*stream_feed)(transcribe_diarize_session * session,
                                     const float *                pcm,
                                     int                          n_samples,
                                     DiarizeProbs &               delta);
    transcribe_status (*stream_flush)(transcribe_diarize_session * session, DiarizeProbs & delta);
    void (*stream_reset)(transcribe_diarize_session * session);
};

// Append one segment per contiguous run of probs > 0.5 per speaker,
// speaker-major and time-ordered (speaker_id 1-based, p = NaN).
void probs_to_segments(const float *                      probs,
                       int                                n_frames,
                       int                                n_speakers,
                       double                             frame_ms,
                       std::vector<SpeakerSegmentEntry> & out);

}  // namespace transcribe
