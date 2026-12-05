/*
 * include/transcribe/diarize.h - DIARIZE role: who spoke when.
 *
 * Includes transcribe.h; safe to include in C or C++ TUs. For models whose
 * product is speaker turns rather than text (transcribe_model_roles() has
 * TRANSCRIBE_ROLE_DIARIZE). ASR models that attribute speakers inside a
 * transcript keep using transcribe_run_params::diarize instead.
 *
 * Open a transcribe_diarize_session on a loaded model, run, then read the
 * speaker segments. Models with info.supports_streaming also take live audio
 * through transcribe_diarize_stream_begin / _feed / _flush. Usage:
 * docs/diarize.md. Threading and lifetime rules: docs/roles.md.
 */

#ifndef TRANSCRIBE_DIARIZE_H
#define TRANSCRIBE_DIARIZE_H

#include "transcribe.h"

#ifdef __cplusplus
extern "C" {
#endif

struct transcribe_diarize_session;

/* Static facts about a diarization model. */
struct transcribe_diarize_info {
    uint64_t struct_size;
    int32_t  sample_rate;  /* input PCM rate (16000) */
    int32_t  max_speakers; /* speaker_id is in [1, max_speakers] */
    /* True if the model supports transcribe_diarize_stream_*; when false they
     * return TRANSCRIBE_ERR_NOT_IMPLEMENTED. */
    bool     supports_streaming;
};

struct transcribe_diarize_session_params {
    uint64_t struct_size;
    int32_t  n_threads; /* 0 = library default */
};

struct transcribe_diarize_params {
    uint64_t                      struct_size;
    /* Typed family extension on TRANSCRIBE_EXT_SLOT_DIARIZE_RUN, or NULL. */
    const struct transcribe_ext * family;
};

/* Summary of the last run, begin, feed or flush. */
struct transcribe_diarize_result {
    uint64_t struct_size;
    /* Audio covered by final output, in ms. During a stream it lags the audio
     * fed so far by up to the preset's chunk + lookahead (plus half the mel
     * window, 16 ms for Sortformer); after run or flush it is the clip
     * length. During a stream, a segment with t1_ms == processed_ms is a turn
     * still in progress. */
    int64_t  processed_ms;
    int32_t  n_segments; /* = transcribe_diarize_n_segments */
};

TRANSCRIBE_API void transcribe_diarize_info_init(struct transcribe_diarize_info * out);
TRANSCRIBE_API void transcribe_diarize_session_params_init(struct transcribe_diarize_session_params * params);
TRANSCRIBE_API void transcribe_diarize_params_init(struct transcribe_diarize_params * params);
TRANSCRIBE_API void transcribe_diarize_result_init(struct transcribe_diarize_result * out);

/* UNSUPPORTED_ROLE when the model does not serve TRANSCRIBE_ROLE_DIARIZE. */
TRANSCRIBE_API transcribe_status transcribe_diarize_get_info(const struct transcribe_model *  model,
                                                             struct transcribe_diarize_info * out);

/* params may be NULL for defaults. UNSUPPORTED_ROLE when the model does not
 * serve TRANSCRIBE_ROLE_DIARIZE. On failure *out_session is NULL. */
TRANSCRIBE_API transcribe_status
transcribe_diarize_session_init(struct transcribe_model *                        model,
                                const struct transcribe_diarize_session_params * params,
                                struct transcribe_diarize_session **             out_session);

/* NULL is a no-op. */
TRANSCRIBE_API void transcribe_diarize_session_free(struct transcribe_diarize_session * session);

/* Polled during a run, feed or flush; returning true stops it with
 * TRANSCRIBE_ERR_ABORTED. */
TRANSCRIBE_API void transcribe_diarize_set_abort_callback(struct transcribe_diarize_session * session,
                                                          transcribe_abort_callback           cb,
                                                          void *                              user_data);

/*
 * Diarize one recording: 16 kHz mono float32 PCM, every sample finite.
 * params may be NULL for defaults. Replaces the previous result and ends a
 * live stream. Malformed input (NULL pointers, n_samples <= 0, NaN / Inf, a
 * bad extension) returns an error before the previous result or the live
 * stream is touched.
 */
TRANSCRIBE_API transcribe_status transcribe_diarize_run(struct transcribe_diarize_session *      session,
                                                        const float *                            pcm,
                                                        int                                      n_samples,
                                                        const struct transcribe_diarize_params * params);

/*
 * Start a stream. params may be NULL for defaults; its family extension picks
 * the preset (same struct and slot as transcribe_diarize_run). Note that the
 * default preset is the model's offline operating point; pass a low-latency
 * preset for live use.
 *
 * Discards any live stream and clears the result. Invalid params leave the
 * live stream and the result unchanged. NOT_IMPLEMENTED when
 * info.supports_streaming is false.
 */
TRANSCRIBE_API transcribe_status transcribe_diarize_stream_begin(struct transcribe_diarize_session *      session,
                                                                 const struct transcribe_diarize_params * params);

/*
 * Process incoming 16 kHz mono float audio of any length (n_samples may be 0;
 * pcm may then be NULL). Runs every chunk whose window (chunk + lookahead) is
 * now complete. Afterwards the segments are every turn since begin, up to
 * processed_ms: a turn still in progress has t1_ms == processed_ms and may
 * extend on later feeds; every other segment is final.
 *
 * INVALID_ARG with no live stream (call stream_begin first). Invalid input
 * (NULL session, NULL pcm with n_samples > 0, negative n_samples, NaN or
 * infinity) leaves the stream and result unchanged. Abort or a processing
 * error ends the stream and clears the result.
 */
TRANSCRIBE_API transcribe_status transcribe_diarize_stream_feed(struct transcribe_diarize_session * session,
                                                                const float *                       pcm,
                                                                int                                 n_samples);

/* Process the remaining audio with the end-of-audio rules, close open turns
 * and end the stream. The segments then equal transcribe_diarize_run over all
 * fed audio with the same params. INVALID_ARG with no live stream. */
TRANSCRIBE_API transcribe_status transcribe_diarize_stream_flush(struct transcribe_diarize_session * session);

/* End the stream and drop pending audio without processing it; keep the last
 * result. NULL or no live stream does nothing. */
TRANSCRIBE_API void transcribe_diarize_stream_reset(struct transcribe_diarize_session * session);

/* Summary of the last run, begin, feed or flush. Empty before any of them,
 * and after one that passed input validation but then failed. */
TRANSCRIBE_API transcribe_status transcribe_diarize_get_result(const struct transcribe_diarize_session * session,
                                                               struct transcribe_diarize_result *        out);

/*
 * Speaker segments of the last run, begin, feed or flush, grouped by speaker
 * and time-ordered within a speaker; segments of different speakers may
 * overlap. 0 before any run, and 0 after a call that passed input validation
 * but then failed (aborted, backend error). An out-of-range index returns OK
 * with a zeroed row.
 */
TRANSCRIBE_API int               transcribe_diarize_n_segments(const struct transcribe_diarize_session * session);
TRANSCRIBE_API transcribe_status transcribe_diarize_get_segment(const struct transcribe_diarize_session * session,
                                                                int                                       i,
                                                                struct transcribe_speaker_segment *       out);

/* load_ms plus the stage times of the last run, begin, feed or flush. */
TRANSCRIBE_API transcribe_status transcribe_diarize_get_timings(const struct transcribe_diarize_session * session,
                                                                struct transcribe_timings *               out);

#ifdef __cplusplus
}
#endif

#endif /* TRANSCRIBE_DIARIZE_H */
