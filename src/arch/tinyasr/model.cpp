// arch/tinyasr/model.cpp - TinyASR (audio.cpp GGUF) family handler.
//
// general.architecture is "audiocpp"; the pack carries embedded config.json /
// tokens.json, a Zipformer2 or Zapformer encoder, a stateless predictor, and a
// TDT transducer joiner (some packs add a duration head and an LSTM branch).
// Supports offline batch runs and bounded streaming.
//
// Ported from audio.cpp's TinyASR implementation
// (https://github.com/0xShug0/audio.cpp, Copyright 2026 ShugoAI LLC,
// Apache-2.0). The upstream TinyASR sources were also consulted while
// porting; this is not a clean-room implementation.

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "tinyasr.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-path.h"
#include "transcribe-weights-util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace transcribe::tinyasr {

extern const Arch arch;

bool TinyAsrModel::accepts_language(const char * lang) const {
    if (transcribe_model::accepts_language(lang)) {
        return true;
    }
    if (lang == nullptr) {
        return false;
    }
    std::string  base(lang);
    const size_t at = base.find_first_of("-_");
    if (at == std::string::npos || at == 0) {
        return false;
    }
    base.resize(at);
    return transcribe_model::accepts_language(base.c_str());
}

TinyAsrModel::~TinyAsrModel() {
    if (ctx_meta != nullptr) {
        ggml_free(ctx_meta);
        ctx_meta = nullptr;
    }
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary      = nullptr;
    plan.primary_kind = transcribe::BackendKind::Unknown;
}

TinyAsrSession::~TinyAsrSession() {
    if (stream != nullptr) {
        if (stream->decoder != nullptr) {
            tinyasr_stream_decoder_free(stream->decoder);
        }
        delete stream;
        stream = nullptr;
    }
    for (auto & worker : batch_workers) {
        delete worker.session;
        worker.session = nullptr;
        delete worker.model;
        worker.model = nullptr;
    }
    batch_workers.clear();
}

namespace {

constexpr const char * kDefaultVariant = "tinyasr";

transcribe_status load_header(Loader &                             loader,
                              const transcribe_model_load_params * params,
                              transcribe_model **                  out_model) {
    (void) params;
    auto m  = std::make_unique<TinyAsrModel>();
    m->arch = &arch;
    m->backend.clear();

    apply_tinyasr_invariants(*m);
    if (const auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    std::string variant = kDefaultVariant;
    if (const auto st = read_tinyasr_header(loader.gguf(), m->hp, m->token_raw, m->token_piece, m->banned, variant);
        st != TRANSCRIBE_OK) {
        return st;
    }
    m->variant = loader.variant().empty() ? variant : loader.variant();
    m->set_languages(m->hp.languages);
    m->set_language_aliases({ "auto" });
    m->caps.max_audio_ms = kMaxAudioMs;
    *out_model           = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto *           m = static_cast<TinyAsrModel *>(model);
    gguf_init_params init_params{};
    init_params.no_alloc     = true;
    init_params.ctx          = &m->ctx_meta;
    gguf_context * gguf_data = gguf_init_from_file(loader.path().c_str(), init_params);
    if (gguf_data == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    const transcribe_backend_request backend_req = params != nullptr ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (const auto st = transcribe::load_common::init_backends(
            backend_req, params != nullptr ? params->device : nullptr, "tinyasr", m->plan);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;
    if (const auto st = transcribe::load_common::load_weights(loader.path(), gguf_data, m->ctx_meta, m->plan, params,
                                                              "tinyasr", m->weight_storage);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    gguf_free(gguf_data);
    m->source_path = loader.path();
    return fill_tinyasr_host(*m);
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out_ctx) {
    if (model->arch != &arch) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto session       = std::make_unique<TinyAsrSession>();
    session->model     = model;
    session->n_threads = params != nullptr ? params->n_threads : 0;
    session->kv_type   = params != nullptr ? params->kv_type : TRANSCRIBE_KV_TYPE_AUTO;
    *out_ctx           = session.release();
    return TRANSCRIBE_OK;
}

int32_t resolve_language(const TinyAsrModel & model, const char * language) {
    if (language == nullptr || std::strcmp(language, "auto") == 0) {
        return 0;
    }
    std::string base(language);
    // Accept region suffixes such as es-ES / pt-BR.
    for (const char separator : { '-', '_' }) {
        const size_t at = base.find(separator);
        if (at != std::string::npos) {
            base.resize(at);
        }
    }
    for (size_t i = 0; i < model.hp.languages.size(); ++i) {
        if (model.hp.languages[i] == language) {
            return static_cast<int32_t>(i);
        }
    }
    for (size_t i = 0; i < model.hp.languages.size(); ++i) {
        if (model.hp.languages[i] == base) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

transcribe_timestamp_kind resolve_timestamps(const TinyAsrModel & model, transcribe_timestamp_kind requested) {
    if (requested == TRANSCRIBE_TIMESTAMPS_AUTO) {
        return model.caps.max_timestamp_kind;
    }
    return requested;
}

void populate_result(TinyAsrSession &          session,
                     const TinyAsrModel &      model,
                     const DecodedResult &     decoded,
                     const std::string &       text,
                     transcribe_timestamp_kind effective_kind) {
    session.full_text   = text;
    session.raw_text    = text;
    session.has_result  = true;
    session.result_kind = effective_kind;
    session.tokens.clear();
    session.words.clear();
    session.segments.clear();

    const int64_t frame_ms = model.hp.zapformer ? 20 * static_cast<int64_t>(model.hp.output_downsampling_factor) : 40;
    int64_t       first_ms = 0;
    int64_t       last_ms  = 0;

    struct WordBuild {
        std::string text;
        int64_t     t0          = 0;
        int64_t     t1          = 0;
        int         first_token = 0;
        int         n_tokens    = 0;
    };

    std::vector<WordBuild> word_builds;
    WordBuild              current;
    auto                   flush_word = [&] {
        const std::string trimmed = [&] {
            size_t b = 0, e = current.text.size();
            while (b < e && current.text[b] == ' ') {
                ++b;
            }
            while (e > b && current.text[e - 1] == ' ') {
                --e;
            }
            return current.text.substr(b, e - b);
        }();
        if (!trimmed.empty()) {
            current.text = trimmed;
            word_builds.push_back(current);
        }
        current = {};
    };
    const std::string marker = "\xE2\x96\x81";
    for (size_t i = 0; i < decoded.tokens.size(); ++i) {
        const int32_t id    = decoded.tokens[i];
        const int32_t frame = decoded.frames[i];
        const int64_t t0    = static_cast<int64_t>(frame) * frame_ms;
        const int64_t t1    = t0 + frame_ms;
        if (i == 0) {
            first_ms = t0;
        }
        last_ms           = t1;
        std::string piece = id >= 0 && id < static_cast<int32_t>(model.token_piece.size()) ?
                                model.token_piece[static_cast<size_t>(id)] :
                                std::string();
        std::string piece_spaces;
        for (size_t at = piece.find(marker); at != std::string::npos; at = piece.find(marker, at + 1)) {
            piece.replace(at, marker.size(), " ");
        }
        piece_spaces = piece;

        // A leading word marker begins a new word; other pieces append.
        const bool starts_word   = !piece.empty() && piece.front() == ' ';
        const bool has_word_text = piece_spaces.find_first_not_of(' ') != std::string::npos;
        if (starts_word && !current.text.empty()) {
            flush_word();
        }

        transcribe_session::TokenEntry te;
        te.id         = id;
        te.text       = piece_spaces;
        te.p          = std::numeric_limits<float>::quiet_NaN();
        te.t0_ms      = t0;
        te.t1_ms      = t1;
        te.seg_index  = 0;
        te.word_index = has_word_text ? static_cast<int>(word_builds.size()) : -1;
        session.tokens.push_back(std::move(te));

        if (has_word_text) {
            if (current.text.empty()) {
                current.t0          = t0;
                current.first_token = static_cast<int>(i);
            }
            current.text += piece;
            current.t1 = t1;
            current.n_tokens += 1;
        }
    }
    flush_word();

    session.words.reserve(word_builds.size());
    for (size_t i = 0; i < word_builds.size(); ++i) {
        auto &                        wb = word_builds[i];
        // Recompute token spans by matching the token sequence order.
        transcribe_session::WordEntry we;
        we.text        = wb.text;
        we.t0_ms       = wb.t0;
        we.t1_ms       = wb.t1;
        we.seg_index   = 0;
        we.first_token = wb.first_token;
        we.n_tokens    = std::max(wb.n_tokens, 0);
        session.words.push_back(std::move(we));
    }
    transcribe_session::SegmentEntry seg;
    seg.text        = text;
    seg.t0_ms       = first_ms;
    seg.t1_ms       = last_ms;
    seg.first_word  = 0;
    seg.n_words     = static_cast<int>(session.words.size());
    seg.first_token = 0;
    seg.n_tokens    = static_cast<int>(session.tokens.size());
    if (!text.empty() || !session.tokens.empty()) {
        session.segments.push_back(std::move(seg));
    }

    // Apply the caller's timestamp ceiling: a coarser request elides finer
    // per-token / per-word rows (and segment times for NONE).
    if (effective_kind == TRANSCRIBE_TIMESTAMPS_NONE || effective_kind == TRANSCRIBE_TIMESTAMPS_SEGMENT) {
        session.tokens.clear();
        session.words.clear();
        for (auto & s : session.segments) {
            if (effective_kind == TRANSCRIBE_TIMESTAMPS_NONE) {
                s.t0_ms = 0;
                s.t1_ms = 0;
            }
            s.first_word  = 0;
            s.n_words     = 0;
            s.first_token = 0;
            s.n_tokens    = 0;
        }
    } else if (effective_kind == TRANSCRIBE_TIMESTAMPS_WORD) {
        session.tokens.clear();
        for (auto & w : session.words) {
            w.first_token = 0;
            w.n_tokens    = 0;
        }
        for (auto & s : session.segments) {
            s.first_token = 0;
            s.n_tokens    = 0;
        }
    }
}

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (n_samples > kMaxAudioSamples) {
        return TRANSCRIBE_ERR_INPUT_TOO_LONG;
    }
    auto * gc = static_cast<TinyAsrSession *>(session);
    auto * gm = static_cast<TinyAsrModel *>(gc->model);
    if (gm == nullptr || gm->plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    transcribe::debug::init();
    const int32_t language = resolve_language(*gm, params != nullptr ? params->language : nullptr);
    if (language < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    for (int i = 0; i < n_samples; ++i) {
        if (!std::isfinite(pcm[i]) || std::fabs(pcm[i]) > 1000.0f) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }

    // Pad very short audio to 0.25 s so the fbank has at least 25 frames.
    std::vector<float> padded;
    const float *      samples      = pcm;
    int                sample_count = n_samples;
    const int          min_samples  = 4000;
    if (sample_count < min_samples) {
        padded.assign(static_cast<size_t>(min_samples), 0.0f);
        std::copy(pcm, pcm + sample_count, padded.begin());
        samples      = padded.data();
        sample_count = min_samples;
    }

    int           mel_frames = 0;
    const int64_t t_mel      = ggml_time_us();
    tinyasr_fbank(samples, static_cast<size_t>(sample_count), gc->n_threads, gc->mel, mel_frames);
    gc->t_mel_us = ggml_time_us() - t_mel;
    if (mel_frames < 25) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    if (const auto st = run_tinyasr_encoder(*gc, *gm, gc->mel.data(), mel_frames, language); st != TRANSCRIBE_OK) {
        return st;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    constexpr int beams = 4;
    DecodedResult decoded;
    std::string   err;
    const int64_t t_dec = ggml_time_us();
    if (!decode_tinyasr(*gm, gc->enc_projected, gc->enc_frames, language, beams, decoded, err)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s", err.c_str());
        return TRANSCRIBE_ERR_BACKEND;
    }
    gc->t_decode_us                      = ggml_time_us() - t_dec;
    const std::string               text = decode_tinyasr_text(*gm, decoded.tokens);
    const transcribe_timestamp_kind effective_kind =
        resolve_timestamps(*gm, params != nullptr ? params->timestamps : TRANSCRIBE_TIMESTAMPS_AUTO);
    populate_result(*gc, *gm, decoded, text, effective_kind);
    // TinyASR has no language-ID head; detected_language stays empty rather
    // than echoing a hint or the pack's default language.
    return TRANSCRIBE_OK;
}

// Offline batch fast path: each worker owns an independent model/session
// (CPU backend, one thread) so the encoder graph and ggml work buffers are
// never shared across threads. Workers are created lazily and reused across
// calls; non-CPU backends, debug dumps and n<=1 use the dispatcher's serial
// loop. Per-utterance results are captured in input order.
transcribe_status run_batch(transcribe_session *          session,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    auto * gc     = static_cast<TinyAsrSession *>(session);
    auto * gm     = static_cast<TinyAsrModel *>(gc->model);
    auto   serial = [&]() {
        return transcribe::run_batch_serial(session, pcm, n_samples, n,
                                            [&](const float * p, int ns) { return run(session, p, ns, params); });
    };
    transcribe::debug::init();
    const int max_workers = gc->n_threads > 0 ? gc->n_threads : transcribe::default_n_threads(/*cap=*/8);
    const int n_workers   = std::min(n, std::max(1, max_workers));
    if (gm == nullptr || gm->plan.primary_kind != transcribe::BackendKind::Cpu || transcribe::debug::enabled() ||
        n_workers <= 1 || gm->source_path.empty()) {
        return serial();
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (gc->batch_source_stale) {
        return serial();
    }
    std::error_code ec;
    const auto      source      = transcribe::path_from_utf8(gm->source_path);
    const uint64_t  source_size = std::filesystem::file_size(source, ec);
    if (ec) {
        return serial();
    }
    const int64_t source_mtime = std::filesystem::last_write_time(source, ec).time_since_epoch().count();
    if (ec) {
        return serial();
    }
    if (!gc->batch_workers.empty() &&
        (source_size != gc->batch_source_size || source_mtime != gc->batch_source_mtime)) {
        // The worker pool owns model copies loaded from the old file; keep
        // results consistent with the main model by never rebuilding them.
        for (auto & worker : gc->batch_workers) {
            delete worker.session;
            delete worker.model;
        }
        gc->batch_workers.clear();
        gc->batch_source_stale = true;
        return serial();
    }
    gc->batch_source_size  = source_size;
    gc->batch_source_mtime = source_mtime;

    while (static_cast<int>(gc->batch_workers.size()) < n_workers) {
        transcribe_model_load_params wp;
        transcribe_model_load_params_init(&wp);
        wp.backend                = TRANSCRIBE_BACKEND_CPU;
        transcribe_model * wmodel = nullptr;
        if (transcribe_model_load_file(gm->source_path.c_str(), &wp, &wmodel) != TRANSCRIBE_OK || wmodel == nullptr) {
            return serial();
        }
        transcribe_session_params sp;
        transcribe_session_params_init(&sp);
        sp.n_threads            = 1;
        transcribe_session * ws = nullptr;
        if (transcribe_session_init(wmodel, &sp, &ws) != TRANSCRIBE_OK || ws == nullptr) {
            delete wmodel;
            return serial();
        }
        TinyAsrBatchWorker worker;
        worker.model   = wmodel;
        worker.session = static_cast<TinyAsrSession *>(ws);
        gc->batch_workers.push_back(worker);
    }

    std::vector<transcribe_session::ResultSet> results(static_cast<size_t>(n));
    std::vector<uint8_t>                       done(static_cast<size_t>(n), 0);
    std::atomic<int>                           next{ 0 };
    std::atomic<bool>                          aborted{ false };
    transcribe::run_on_threads(n_workers, [&](int tid) {
        auto & worker = gc->batch_workers[static_cast<size_t>(tid)];
        while (!aborted.load(std::memory_order_relaxed)) {
            // The abort callback belongs to the calling thread; only worker 0
            // polls it and publishes the result to the other workers.
            if (tid == 0 && gc->poll_abort()) {
                aborted.store(true, std::memory_order_relaxed);
                break;
            }
            if (aborted.load(std::memory_order_relaxed)) {
                break;
            }
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) {
                break;
            }
            worker.session->clear_result();
            worker.session->t_mel_us              = 0;
            worker.session->t_encode_us           = 0;
            worker.session->t_decode_us           = 0;
            worker.session->was_truncated         = false;
            worker.session->stopped_on_repetition = false;

            transcribe_status st;
            if (pcm[i] == nullptr || n_samples[i] <= 0) {
                st = TRANSCRIBE_ERR_INVALID_ARG;
            } else {
                try {
                    st = run(worker.session, pcm[i], n_samples[i], params);
                } catch (...) {
                    st = TRANSCRIBE_ERR_BACKEND;
                }
            }
            if (st == TRANSCRIBE_OK || worker.session->has_result) {
                results[static_cast<size_t>(i)] = worker.session->capture_result(st);
            } else {
                transcribe_session::ResultSet rs;
                rs.status                       = st;
                results[static_cast<size_t>(i)] = std::move(rs);
            }
            done[static_cast<size_t>(i)] = 1;
            if (st == TRANSCRIBE_ERR_ABORTED) {
                aborted.store(true, std::memory_order_relaxed);
                break;
            }
        }
    });

    bool any_truncated = false;
    for (int i = 0; i < n; ++i) {
        if (!done[static_cast<size_t>(i)]) {
            transcribe_session::ResultSet rs;
            rs.status = TRANSCRIBE_ERR_ABORTED;
            gc->batch_results.push_back(std::move(rs));
            continue;
        }
        auto & rs     = results[static_cast<size_t>(i)];
        any_truncated = any_truncated || rs.status == TRANSCRIBE_ERR_OUTPUT_TRUNCATED ||
                        rs.status == TRANSCRIBE_ERR_OUTPUT_REPETITION;
        gc->batch_results.push_back(std::move(rs));
    }
    gc->was_truncated = any_truncated;
    if (aborted.load(std::memory_order_relaxed) || gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    return TRANSCRIBE_OK;
}

void delete_stream_state(TinyAsrSession & session) {
    if (session.stream != nullptr) {
        if (session.stream->decoder != nullptr) {
            tinyasr_stream_decoder_free(session.stream->decoder);
        }
        delete session.stream;
        session.stream = nullptr;
    }
}

void rebuild_stream_result(TinyAsrSession &          session,
                           const TinyAsrModel &      model,
                           transcribe_timestamp_kind effective_kind) {
    auto &        state = *session.stream;
    DecodedResult decoded;
    decoded.tokens         = state.ids;
    decoded.frames         = state.token_frames;
    const std::string text = decode_tinyasr_text(model, decoded.tokens);
    populate_result(session, model, decoded, text, effective_kind);
    session.n_committed_tokens   = 0;
    session.n_committed_words    = 0;
    session.n_committed_segments = 0;
}

transcribe_status stream_begin(transcribe_session *             session,
                               const transcribe_run_params *    params,
                               const transcribe_stream_params * stream_params) {
    (void) stream_params;
    if (session == nullptr || session->model == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * gc = static_cast<TinyAsrSession *>(session);
    auto * gm = static_cast<TinyAsrModel *>(session->model);
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const int32_t language = resolve_language(*gm, params != nullptr ? params->language : nullptr);
    if (language < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    delete_stream_state(*gc);
    auto state        = std::make_unique<TinyAsrStreamState>();
    state->language   = language;
    state->timestamps = params != nullptr ? params->timestamps : TRANSCRIBE_TIMESTAMPS_AUTO;
    state->decoder    = tinyasr_stream_decoder_new(*gm, language);
    if (state->decoder == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    gc->stream = state.release();
    // The streaming pass grows tentative text; finalize replaces it with one
    // full-context pass (up to the 30 s cap) so the committed transcript
    // matches offline quality. Honor the caller's dispatcher-selected policy.
    return TRANSCRIBE_OK;
}

transcribe_status stream_feed(transcribe_session *       session,
                              const float *              pcm,
                              int                        n_samples,
                              transcribe_stream_update * update) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * gc = static_cast<TinyAsrSession *>(session);
    auto * gm = static_cast<TinyAsrModel *>(session->model);
    if (gc == nullptr || gm == nullptr || gc->stream == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto & state = *gc->stream;
    // Zipformer2 re-encodes the open prefix; cap it at the same 30 s window
    // as offline runs so encoder attention stays bounded.
    if (!gm->hp.zapformer && state.received + n_samples > kMaxAudioSamples) {
        return TRANSCRIBE_ERR_INPUT_TOO_LONG;
    }
    for (int i = 0; i < n_samples; ++i) {
        if (!std::isfinite(pcm[i]) || std::fabs(pcm[i]) > 1000.0f) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }
    state.pcm.insert(state.pcm.end(), pcm, pcm + n_samples);
    state.received += n_samples;

    // Compute only newly ready fbank rows. Right-edge frames wait until their
    // 25 ms window is complete, so the values never change after emission.
    const int64_t ready64 = state.received < 280 ? 0 : (state.received - 280) / 160 + 1;
    const int     ready   = static_cast<int>(ready64);
    if (ready > state.n_feat_ready) {
        std::vector<float> fresh;
        int                fresh_frames = 0;
        tinyasr_fbank_range(state.pcm.data(), state.pcm_base, state.pcm.size(), gc->n_threads, state.n_feat_ready,
                            ready, fresh, fresh_frames);
        state.feats.insert(state.feats.end(), fresh.begin(), fresh.end());
        state.n_feat_ready = ready;
    }
    if (state.received > kMaxAudioSamples) {
        // The full-context finalize path is no longer available; keep only the
        // samples needed by the next ready-frame windows.
        const int64_t keep_from = std::max<int64_t>(0, static_cast<int64_t>(state.n_feat_ready) * 160 - 120);
        if (keep_from > state.pcm_base) {
            const size_t drop = std::min<size_t>(static_cast<size_t>(keep_from - state.pcm_base), state.pcm.size());
            state.pcm.erase(state.pcm.begin(), state.pcm.begin() + static_cast<std::ptrdiff_t>(drop));
            state.pcm_base += static_cast<int64_t>(drop);
        }
    }

    const int                       chunk  = gm->hp.chunk > 0 ? gm->hp.chunk : kDefaultChunkFrames;
    const int                       left   = gm->hp.left_context > 0 ? gm->hp.left_context : kDefaultLeftContextFrames;
    const int                       win    = 2 * (chunk + 3) + 7;
    const int                       step   = 2 * chunk;
    const int                       out_ds = gm->hp.zapformer ? std::max(1, gm->hp.output_downsampling_factor) : 2;
    const int                       out_step       = std::max(1, (chunk + out_ds - 1) / out_ds);
    const transcribe_timestamp_kind effective_kind = resolve_timestamps(*gm, state.timestamps);

    bool result_dirty = false;
    while (state.chunks * step + win <= state.n_feat_ready) {
        if (gc->poll_abort()) {
            if (result_dirty) {
                rebuild_stream_result(*gc, *gm, effective_kind);
            }
            return TRANSCRIBE_ERR_ABORTED;
        }
        const int64_t chunk_end_samples = (state.chunks + 1) * static_cast<int64_t>(step) * 160;
        if (!gm->hp.zapformer) {
            // Zipformer2: re-decode the open prefix with greedy search; the
            // finalize pass replaces it with the full-context beam result.
            // Throttle re-decodes to at most 1/3 of wall time so a slow CPU
            // does not fall behind the live stream (upstream refresh/gap).
            if (chunk_end_samples < state.next_redecode_sample) {
                ++state.chunks;
                continue;
            }
            if (state.n_feat_ready < 25) {
                break;
            }
            const int64_t t_redecode = ggml_time_us();
            if (const auto st = run_tinyasr_encoder(*gc, *gm, state.feats.data(), state.n_feat_ready, state.language);
                st != TRANSCRIBE_OK) {
                return st;
            }
            DecodedResult decoded;
            std::string   err;
            if (!decode_tinyasr(*gm, gc->enc_projected, gc->enc_frames, state.language, 1, decoded, err)) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            const int64_t dt_us        = ggml_time_us() - t_redecode;
            const int64_t equiv        = dt_us * kSampleRate / 1000000;
            const int64_t min_gap      = std::max<int64_t>(static_cast<int64_t>(step) * 160, 2 * equiv);
            state.next_redecode_sample = chunk_end_samples + min_gap;
            state.ids                  = std::move(decoded.tokens);
            state.token_frames         = std::move(decoded.frames);
        } else {
            // Zapformer: causal chunk-masked sliding window over at most
            // 2 * (left_context + chunk) + 16 fbank frames. The current chunk
            // sits at offset (start - wstart) inside the window, with the
            // remaining frames acting as right-context lookahead.
            const int64_t start       = state.chunks * step;
            const int64_t right       = start + win;
            const int64_t max_f       = 2 * static_cast<int64_t>(left) + 2 * static_cast<int64_t>(chunk) + 16;
            const int64_t wstart      = right > max_f ? right - max_f : 0;
            const int64_t local_start = wstart - state.feat_base;
            if (local_start < 0) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            const int     window_frames = static_cast<int>(right - wstart);
            const float * window        = state.feats.data() + static_cast<size_t>(local_start) * kMels;
            if (const auto st = run_tinyasr_zapformer_stream_window(*gc, *gm, window, window_frames, state.language);
                st != TRANSCRIBE_OK) {
                return st;
            }
            const int64_t desired_global = state.chunks * static_cast<int64_t>(out_step);
            const int     enc_frames     = gc->enc_frames;
            if (enc_frames > 0) {
                const int64_t offset = start - wstart;
                int64_t       slice  = (offset * enc_frames + window_frames / 2) / window_frames;
                slice                = std::min<int64_t>(std::max<int64_t>(0, slice), enc_frames);
                const int count      = std::min<int>(out_step, enc_frames - static_cast<int>(slice));
                if (count > 0) {
                    const int64_t dim = gm->hp.joiner_dim;
                    const float * proj =
                        gc->enc_projected.data() + static_cast<size_t>(slice) * static_cast<size_t>(dim);
                    if (!tinyasr_stream_decoder_feed(state.decoder, proj, count, desired_global, state.ids,
                                                     state.token_frames)) {
                        return TRANSCRIBE_ERR_BACKEND;
                    }
                }
            }
        }
        ++state.chunks;
        rebuild_stream_result(*gc, *gm, effective_kind);
        result_dirty = true;
    }

    if (gm->hp.zapformer) {
        // Keep only the fbank frames the next sliding window can still read;
        // the transcript token history itself stays linear in stream length.
        const int64_t next_start  = state.chunks * step;
        const int64_t next_right  = next_start + win;
        const int64_t next_max_f  = 2 * static_cast<int64_t>(left) + 2 * static_cast<int64_t>(chunk) + 16;
        const int64_t next_wstart = next_right > next_max_f ? next_right - next_max_f : 0;
        if (next_wstart > state.feat_base) {
            const int64_t have = state.n_feat_ready - state.feat_base;
            const int64_t drop = std::min(next_wstart - state.feat_base, have);
            if (drop > 0) {
                state.feats.erase(state.feats.begin(), state.feats.begin() + static_cast<std::ptrdiff_t>(drop * kMels));
                state.feat_base += drop;
            }
        }
    }

    const int64_t committed_samples = state.chunks * step * 160;
    gc->stream_audio_input_us       = state.received * 1000 / 16;
    gc->stream_audio_committed_us   = std::min(state.received, committed_samples) * 1000 / 16;
    if (update != nullptr) {
        update->input_received_ms  = state.received / 16;
        update->audio_committed_ms = gc->stream_audio_committed_us / 1000;
        update->buffered_ms        = std::max<int64_t>(0, update->input_received_ms - update->audio_committed_ms);
    }
    return TRANSCRIBE_OK;
}

transcribe_status stream_finalize(transcribe_session * session, transcribe_stream_update * update) {
    if (session == nullptr || session->model == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * gc = static_cast<TinyAsrSession *>(session);
    auto * gm = static_cast<TinyAsrModel *>(session->model);
    if (gc->stream == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    auto & state = *gc->stream;
    if (state.received <= 0) {
        DecodedResult empty;
        populate_result(*gc, *gm, empty, std::string(), resolve_timestamps(*gm, state.timestamps));
        gc->n_committed_tokens        = 0;
        gc->n_committed_words         = 0;
        gc->n_committed_segments      = 0;
        gc->stream_audio_input_us     = 0;
        gc->stream_audio_committed_us = 0;
        if (update != nullptr) {
            update->input_received_ms  = 0;
            update->audio_committed_ms = 0;
            update->buffered_ms        = 0;
        }
        return TRANSCRIBE_OK;
    }

    if (state.received <= kMaxAudioSamples) {
        std::vector<float> padded;
        const float *      samples      = state.pcm.data();
        int                sample_count = static_cast<int>(state.pcm.size());
        if (sample_count < 4000) {
            padded.assign(4000, 0.0f);
            std::copy(state.pcm.begin(), state.pcm.end(), padded.begin());
            samples      = padded.data();
            sample_count = 4000;
        }
        int mel_frames = 0;
        tinyasr_fbank(samples, static_cast<size_t>(sample_count), gc->n_threads, gc->mel, mel_frames);
        if (mel_frames < 25) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        if (const auto st = run_tinyasr_encoder(*gc, *gm, gc->mel.data(), mel_frames, state.language);
            st != TRANSCRIBE_OK) {
            return st;
        }
        if (gc->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        DecodedResult decoded;
        std::string   err;
        if (!decode_tinyasr(*gm, gc->enc_projected, gc->enc_frames, state.language, 4, decoded, err)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s", err.c_str());
            return TRANSCRIBE_ERR_BACKEND;
        }
        const std::string text = decode_tinyasr_text(*gm, decoded.tokens);
        populate_result(*gc, *gm, decoded, text, resolve_timestamps(*gm, state.timestamps));
    } else {
        rebuild_stream_result(*gc, *gm, resolve_timestamps(*gm, state.timestamps));
    }
    gc->n_committed_tokens        = static_cast<int>(gc->tokens.size());
    gc->n_committed_words         = static_cast<int>(gc->words.size());
    gc->n_committed_segments      = static_cast<int>(gc->segments.size());
    gc->stream_audio_input_us     = state.received * 1000 / 16;
    gc->stream_audio_committed_us = gc->stream_audio_input_us;
    if (update != nullptr) {
        update->input_received_ms  = state.received / 16;
        update->audio_committed_ms = update->input_received_ms;
        update->buffered_ms        = 0;
    }
    return TRANSCRIBE_OK;
}

void stream_reset(transcribe_session * session) {
    if (session == nullptr) {
        return;
    }
    auto * gc = static_cast<TinyAsrSession *>(session);
    delete_stream_state(*gc);
    gc->release_scratch();
}

}  // namespace

const Arch arch = {
    /* .name             = */ "audiocpp",
    load_header,
    load_weights,
    init_context,
    run,
    run_batch,
    nullptr,  // stream_validate
    stream_begin,
    stream_feed,
    stream_finalize,
    stream_reset,
    nullptr,  // accepts_ext_kind
    nullptr,  // run_validate
    nullptr,  // diarize
    nullptr,  // langid
    nullptr,  // vad
    nullptr,  // turn
};

}  // namespace transcribe::tinyasr
