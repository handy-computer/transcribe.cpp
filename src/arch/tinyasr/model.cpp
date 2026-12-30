// arch/tinyasr/model.cpp - TinyASR (audio.cpp GGUF) family handler.
//
// general.architecture is "audiocpp"; the pack carries embedded config.json /
// tokens.json, a Zipformer2 or Zapformer encoder, a stateless predictor, and a
// TDT transducer joiner (some packs add a duration head and an LSTM branch).
// Offline only.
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

}  // namespace

const Arch arch = {
    /* .name             = */ "audiocpp",
    load_header,
    load_weights,
    init_context,
    run,
    run_batch,
    nullptr,  // stream_validate
    nullptr,  // stream_begin
    nullptr,  // stream_feed
    nullptr,  // stream_finalize
    nullptr,  // stream_reset
    nullptr,  // accepts_ext_kind
    nullptr,  // run_validate
    nullptr,  // diarize
    nullptr,  // langid
    nullptr,  // vad
    nullptr,  // turn
};

}  // namespace transcribe::tinyasr
