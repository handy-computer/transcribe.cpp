#include "ggml-backend.h"
#include "ggml.h"
#include "tinyasr.h"
#include "transcribe-debug.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace transcribe::tinyasr {

namespace {

constexpr int hop = 160;

int stream_window(const Config & config) {
    // The first frame starts 120 samples before the signal. Wait for the
    // right edge of the last 400-sample window before consuming a chunk.
    return chunk_mels(config.chunk) * hop + (400 - hop) / 2;
}

int stream_stride(const Config & config) {
    return 2 * config.chunk * hop;
}

// ---------------------------------------------------------------------------
// Long-form pause detector. Audio is summarized in 10 ms energy blocks; a
// 200 ms window is quiet when its mean energy is at most k_pause_ratio of the
// loudest 200 ms window in the preceding 2 s AND at most k_pause_floor_mult
// times the quietest window in the preceding 10 s. The relative test is
// independent of the recording level; the floor test rejects quiet syllables
// whose "loud" reference has itself decayed in steady background noise. Once
// the quiet condition has held for k_det_run_blocks, the cut lands while the
// recording is still silent, so the rest of the pause is lead-in for the next
// segment. Only segments at least k_stream_min_segment_ms long are candidates,
// so shorter sessions never reset and stay byte-identical to the unsegmented
// streaming path.
// ---------------------------------------------------------------------------

constexpr int   k_det_block        = 160;   // 10 ms
constexpr int   k_det_win          = 20;    // 200 ms
constexpr int   k_det_ring         = 1600;  // 16 s of block energies
constexpr int   k_det_ref_blocks   = 200;   // loudest window in the preceding 2 s
constexpr int   k_det_floor_blocks = 1000;  // quietest window in the preceding 10 s
constexpr int   k_det_run_blocks   = 20;    // quiet condition must hold 200 ms
constexpr float k_pause_ratio      = 0.05f;
constexpr float k_pause_floor_mult = 5.0f;

// Consume samples for the pause detector. Sets *consumed to the number of
// samples taken (a cut lands on a 10 ms block boundary) and returns true when
// the current segment must end at that point. A cut is placed in the middle
// of a sustained quiet run, at least k_stream_min_segment_ms into the segment,
// or forced once the segment reaches k_stream_max_segment_ms.
bool detector_scan(SegmentDetector & det, int64_t seg_block, const float * pcm, int count, int & consumed) {
    for (int i = 0; i < count; ++i) {
        det.blk_sum += pcm[i] * pcm[i];
        if (++det.blk_fill < k_det_block) {
            continue;
        }
        const float   e            = det.blk_sum / k_det_block;
        const int64_t b            = det.n_blocks;
        det.blk_sum                = 0.0f;
        det.blk_fill               = 0;
        det.blocks[b % k_det_ring] = e;
        det.n_blocks++;
        const int64_t seg_blocks = b + 1 - seg_block;
        bool          quiet      = false;
        if (b + 1 >= k_det_win) {
            float win = 0.0f;
            for (int j = 0; j < k_det_win; ++j) {
                win += det.blocks[(b - j) % k_det_ring];
            }
            float         ref          = 0.0f;
            float         floor        = win;
            const int64_t last_ref_end = b - k_det_win;
            for (int64_t end = last_ref_end; end >= last_ref_end - k_det_ref_blocks && end >= k_det_win - 1; --end) {
                float s = 0.0f;
                for (int j = 0; j < k_det_win; ++j) {
                    s += det.blocks[(end - j) % k_det_ring];
                }
                ref = std::max(ref, s);
            }
            for (int64_t end = b; end >= b - k_det_floor_blocks && end >= k_det_win - 1; --end) {
                float s = 0.0f;
                for (int j = 0; j < k_det_win; ++j) {
                    s += det.blocks[(end - j) % k_det_ring];
                }
                floor = std::min(floor, s);
            }
            quiet = ref > 0.0f && win <= k_pause_ratio * ref && win <= k_pause_floor_mult * std::max(floor, 1e-9f);
        }
        if (quiet) {
            ++det.quiet_blocks;
            if (det.quiet_blocks >= k_det_run_blocks && (b + 1 - seg_block) * 10 >= k_stream_min_segment_ms) {
                // The quiet condition has held for k_det_run_blocks; cut now,
                // while the recording is still silent, so the rest of the
                // pause becomes lead-in for the next segment.
                consumed = i + 1;
                return true;
            }
        } else {
            det.quiet_blocks = 0;
        }
        if (seg_blocks * 10 >= k_stream_max_segment_ms) {
            consumed = i + 1;
            return true;
        }
    }
    consumed = count;
    return false;
}

// A feed can span several chunks. After an abort, keep the first `completed`
// ids readable without advancing the last successful commit.
void publish_completed(TinyASRSession & s, size_t completed) {
    auto & m     = *static_cast<TinyASRModel *>(s.model);
    auto & state = *s.stream;
    state.ids.resize(completed);
    state.times.resize(completed);
    if (completed == s.tokens.size()) {
        return;
    }
    const int     chunk  = m.is_zap ? m.zap_cfg.chunk : m.config.chunk;
    const int64_t stride = static_cast<int64_t>(2) * chunk * hop;
    const int64_t end    = std::min<int64_t>(state.received, state.committed_base + state.chunks * stride);
    clamp_times(state.times, (state.received + 8) / 16);
    populate(s, m.tok, state.ids, state.times, end, state.timestamps);
    ++s.stream_revision;
}

// The dispatcher skips the text views when a call fails, so an aborted call
// exposes the completed chunks as tentative text itself.
transcribe_status expose_if_aborted(TinyASRSession & s, transcribe_status status) {
    if (status == TRANSCRIBE_ERR_ABORTED) {
        s.stream_tentative_text = s.full_text.substr(s.stream_raw_tentative_start_bytes);
    }
    return status;
}

transcribe_status step(TinyASRSession & s) {
    auto &         m      = *static_cast<TinyASRModel *>(s.model);
    auto &         state  = *s.stream;
    auto &         g      = state.graph;
    const Config & config = m.config;
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const auto start  = ggml_time_us();
    // Keep an extra hop before every window except the first. Its samples
    // supply the left edge, so only the actual start of audio is reflected.
    const int  prefix = state.chunks ? 1 : 0;
    const int  frames = compute_fbank(state.pcm.data(), static_cast<int>(state.pcm.size()), state.mel);
    if (frames < chunk_mels(config.chunk) + prefix) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }
    const auto encode_start = ggml_time_us();
    s.t_mel_us += encode_start - start;
    ggml_backend_tensor_set(g.input, state.mel.data() + 80 * prefix, 0, ggml_nbytes(g.input));
    ggml_backend_tensor_set(g.stem.input, state.stem, 0, sizeof(state.stem));
    set_encoder_inputs(g.inputs, config, &state.encoder);
    if (auto st = compute_graph(s, g); st != TRANSCRIBE_OK) {
        return st;
    }
    ggml_backend_tensor_get(g.stem.output, state.stem, 0, sizeof(state.stem));
    get_encoder_state(g.inputs, config, state.encoder);
    if (debug::enabled() && state.committed_base == 0 && state.chunks < 2 && !state.encoder.cache.empty()) {
        const auto      base    = "stream." + std::to_string(state.chunks);
        const Stage &   first   = config.stages[0];
        const int       left    = config.left_context / first.factor;
        const int       width   = first.heads * first.query_head_dim;
        const long long shape[] = { left, width };
        debug::dump_host_f32((base + ".key").c_str(), state.encoder.cache.front().data(), left * width, shape, 2,
                             "encoder");
        debug::dump_tensor((base + ".embed_cache").c_str(), g.stem.output, "encoder");
        debug::dump_tensor((base + ".final").c_str(), g.output, "encoder");
    }
    const auto decode_start = ggml_time_us();
    s.t_encode_us += decode_start - encode_start;
    auto st = decode_chunk(m.weights, read_output(g.output, state.encoded), config.chunk / 2, state.language, &s,
                           state.decoder, state.ids, state.times);
    s.t_decode_us += ggml_time_us() - decode_start;
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    const int stride = stream_stride(config);
    state.pcm.erase(state.pcm.begin(), state.pcm.begin() + stride - (prefix ? 0 : hop));
    ++state.chunks;
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Zapformer streaming: non-causal frontend on a sliding 2*chunk+19 mel window
// (same windowing as scripts/lib/tinyasr_reference.py::_encode_streaming_zapformer)
// followed by upstream Zapformer.streaming_forward cache updates.
// ---------------------------------------------------------------------------

transcribe_status zap_step_if_ready(TinyASRSession & s, bool final_mode, bool & ran) {
    ran          = false;
    auto & m     = *static_cast<TinyASRModel *>(s.model);
    auto & state = *s.stream;
    auto & cfg   = m.zap_cfg;
    auto & g     = state.graph;
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const int chunk   = cfg.chunk;
    const int mel_win = 2 * chunk + 19;
    const int mel_hop = 2 * chunk;
    const int i       = state.zap.chunk_index;
    const int ws      = i == 0 ? 0 : i * mel_hop - 6;
    const int f_need  = i == 0 ? mel_win : i * mel_hop + (mel_win - 6);
    const int n_samp  = static_cast<int>(state.pcm.size());
    if (n_samp <= 0) {
        return TRANSCRIBE_OK;
    }
    // Wait until the right edge of the last frame needed by this window
    // lies in received samples; then the frames are independent of any
    // later tail reflection.
    const int need_samples = (f_need - 1) * hop + ((400 - hop) / 2) + 400;
    if (!final_mode && n_samp < need_samples) {
        return TRANSCRIBE_OK;
    }
    const auto mel_start = ggml_time_us();
    // Frame only this window, not the whole segment. One extra leading hop
    // supplies the left edge, so only the actual start of audio is reflected.
    const int  first     = std::max(0, ws - 1);
    const int  end       = std::min(n_samp, need_samples);
    if (end <= first * hop) {
        return TRANSCRIBE_OK;
    }
    const int frames = first + compute_fbank(state.pcm.data() + first * hop, end - first * hop, state.mel);
    if (frames < f_need || ws < 0 || ws + mel_win > frames) {
        return TRANSCRIBE_OK;
    }
    const auto encode_start = ggml_time_us();
    s.t_mel_us += encode_start - mel_start;
    zap_fill_stream_inputs(g.zap_stream, cfg, state.zap, state.mel.data() + static_cast<size_t>(ws - first) * 80,
                           state.language);
    if (auto st = compute_graph(s, g); st != TRANSCRIBE_OK) {
        return st;
    }
    zap_read_stream_outputs(g.zap_stream, cfg, state.zap);
    const auto decode_start = ggml_time_us();
    s.t_encode_us += decode_start - encode_start;
    if (debug::enabled() && state.committed_base == 0 && i < 2 && state.chunks < 2) {
        const auto &       stg = cfg.stacks[0];
        const int          L   = cfg.left_context / stg.ds;
        const int          H   = stg.heads;
        const int          qd  = stg.qdim;
        const int          kd  = H * qd;
        const auto &       key = state.zap.layers[0].key;  // [qd, L, H]
        std::vector<float> out(static_cast<size_t>(L) * kd);
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < H; ++h) {
                for (int d = 0; d < qd; ++d) {
                    out[static_cast<size_t>(t) * kd + h * qd + d] =
                        key[static_cast<size_t>(d) + static_cast<size_t>(qd) * (t + static_cast<size_t>(L) * h)];
                }
            }
        }
        const long long shape[] = { L, kd };
        const auto      base    = "stream." + std::to_string(i);
        debug::dump_host_f32((base + ".key").c_str(), out.data(), out.size(), shape, 2, "encoder");
        debug::dump_tensor((base + ".final").c_str(), g.output, "encoder");
    }
    const int t_out = (chunk + cfg.out_ds - 1) / cfg.out_ds;
    auto      dst   = zap_decode_chunk(cfg, m.zap_host, read_output(g.output, state.encoded), t_out, state.language, &s,
                                       state.zap_decoder, state.ids, state.times);
    s.t_decode_us += ggml_time_us() - decode_start;
    if (dst != TRANSCRIBE_OK) {
        return dst;
    }
    state.zap.chunk_index++;
    state.chunks++;
    ran = true;
    return TRANSCRIBE_OK;
}

transcribe_status process_zap_segment(TinyASRSession &           s,
                                      const float *              pcm,
                                      int                        count,
                                      bool                       final,
                                      transcribe_stream_update * update) {
    auto & m     = *static_cast<TinyASRModel *>(s.model);
    auto & state = *s.stream;
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const auto before = state.ids.size();
    if (!final) {
        if (count > 0) {
            state.pcm.insert(state.pcm.end(), pcm, pcm + count);
            state.received += count;
            state.seg_received += count;
        }
    } else if (state.seg_received > 0 && !state.zap_final) {
        state.pcm.insert(state.pcm.end(), 16000, 0.0f);
        state.zap_final = true;
    }
    while (true) {
        const auto completed = state.ids.size();
        bool       ran       = false;
        if (auto st = zap_step_if_ready(s, final, ran); st != TRANSCRIBE_OK) {
            if (st == TRANSCRIBE_ERR_ABORTED) {
                publish_completed(s, completed);
            }
            return st;
        }
        if (!ran) {
            break;
        }
    }
    const int64_t stride_ms = static_cast<int64_t>(2) * m.zap_cfg.chunk * hop;
    const int64_t committed =
        final ? state.received : std::min<int64_t>(state.received, state.committed_base + state.chunks * stride_ms);
    s.stream_audio_input_us     = state.received * 1000 / 16;
    s.stream_audio_committed_us = committed * 1000 / 16;
    if (final) {
        clamp_times(state.times, (state.received + 8) / 16);
    }
    if (state.ids.size() != before || final) {
        populate(s, m.tok, state.ids, state.times, committed, state.timestamps);
        s.n_committed_tokens   = static_cast<int>(s.tokens.size());
        // The last word can still grow until the segment is final.
        s.n_committed_words    = final ? static_cast<int>(s.words.size()) : 0;
        s.n_committed_segments = final ? static_cast<int>(s.segments.size()) : 0;
        ++s.stream_revision;
    }
    if (update) {
        update->input_received_ms  = state.received / 16;
        update->audio_committed_ms = committed / 16;
        update->buffered_ms        = (state.received - committed) / 16;
    }
    return TRANSCRIBE_OK;
}

// Zipformer streaming within one segment.
transcribe_status process_zip_segment(TinyASRSession &           s,
                                      const float *              pcm,
                                      int                        count,
                                      bool                       final,
                                      transcribe_stream_update * update) {
    auto & m     = *static_cast<TinyASRModel *>(s.model);
    auto & state = *s.stream;
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const auto before = state.ids.size();
    if (!final) {
        state.received += count;
        state.seg_received += count;
    }
    const int window = stream_window(m.config);
    const int stride = stream_stride(m.config);
    // Finalize adds one second of silence, as in the upstream first pass.
    // The overlap and lookahead stay bounded even for large feed calls.
    while (count > 0) {
        const int needed = window + (state.chunks ? hop : 0) - static_cast<int>(state.pcm.size());
        const int take   = std::min(count, needed);
        if (final) {
            state.pcm.insert(state.pcm.end(), take, 0.0f);
        } else {
            state.pcm.insert(state.pcm.end(), pcm, pcm + take);
            pcm += take;
        }
        count -= take;
        // Final framing uses rounded sample count, with reflected right
        // padding. Never let a feed boundary introduce an artificial edge.
        if (take == needed || (final && needed - take <= 200)) {
            const auto completed = state.ids.size();
            if (auto st = step(s); st != TRANSCRIBE_OK) {
                if (st == TRANSCRIBE_ERR_ABORTED) {
                    publish_completed(s, completed);
                }
                return st;
            }
        }
    }

    const int64_t committed     = final ? state.received : state.committed_base + state.chunks * stride;
    s.stream_audio_input_us     = state.received * 1000 / 16;
    s.stream_audio_committed_us = committed * 1000 / 16;
    if (final) {
        clamp_times(state.times, (state.received + 8) / 16);
    }
    if (state.ids.size() != before || final) {
        populate(s, m.tok, state.ids, state.times, committed, state.timestamps);
        s.n_committed_tokens   = static_cast<int>(s.tokens.size());
        // The last word can still grow until the segment is final.
        s.n_committed_words    = final ? static_cast<int>(s.words.size()) : 0;
        s.n_committed_segments = final ? static_cast<int>(s.segments.size()) : 0;
        ++s.stream_revision;
    }
    if (update) {
        update->input_received_ms  = state.received / 16;
        update->audio_committed_ms = committed / 16;
        update->buffered_ms        = (state.received - committed) / 16;
    }
    return TRANSCRIBE_OK;
}

transcribe_status process_segment(TinyASRSession &           s,
                                  const float *              pcm,
                                  int                        count,
                                  bool                       final,
                                  transcribe_stream_update * update) {
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (m.is_zap) {
        return process_zap_segment(s, pcm, count, final, update);
    }
    return process_zip_segment(s, pcm, count, final, update);
}

// Restore the encoder/decoder caches to their fresh-stream values for the
// next segment. The compiled graph and the accumulated token ids are kept, so
// text already produced is never rewritten.
void reset_segment(TinyASRSession & s) {
    auto & m     = *static_cast<TinyASRModel *>(s.model);
    auto & state = *s.stream;
    state.pcm.clear();
    state.mel.clear();
    state.zap_final             = false;
    state.chunks                = 0;
    state.committed_base        = state.received;
    state.seg_received          = 0;
    state.seg_block             = state.detector.n_blocks;
    // The segment just finished was published as final; the session is still
    // streaming and its one result segment keeps growing, so uncommit it.
    s.n_committed_segments      = 0;
    s.n_committed_words         = 0;
    state.detector.quiet_blocks = 0;
    // Block history stays: pause detection across segments uses the same
    // 10 s floor and 2 s peak context as within a segment.
    if (m.is_zap) {
        zap_stream_state_init(m.weights, m.zap_cfg, state.zap);
        zap_decode_state_init(m.zap_cfg, state.zap_decoder);
        state.zap_decoder.time_ms      = state.committed_base / 16;
        state.zap_decoder.dumped_probe = true;
        return;
    }
    state.encoder              = EncoderState{};
    state.decoder              = DecoderState{};
    state.decoder.time_ms      = state.committed_base / 16;
    state.decoder.dumped_probe = true;
    std::fill(std::begin(state.stem), std::end(state.stem), 0.0f);
}

transcribe_status finish_segment(TinyASRSession & s, transcribe_stream_update * update) {
    auto & m     = *static_cast<TinyASRModel *>(s.model);
    auto & state = *s.stream;
    if (m.is_zap) {
        return process_zap_segment(s, nullptr, 0, true, update);
    }
    return process_zip_segment(s, nullptr, state.seg_received > 0 ? 16000 : 0, true, update);
}

transcribe_status process(TinyASRSession &           s,
                          const float *              pcm,
                          int                        count,
                          bool                       final,
                          transcribe_stream_update * update) {
    if (final) {
        return finish_segment(s, update);
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    auto & state = *s.stream;
    while (count > 0) {
        int  consumed = 0;
        bool cut      = detector_scan(state.detector, state.seg_block, pcm, count, consumed);
        if (consumed > 0) {
            if (auto st = process_segment(s, pcm, consumed, false, update); st != TRANSCRIBE_OK) {
                return st;
            }
            pcm += consumed;
            count -= consumed;
        }
        if (cut) {
            if (auto st = finish_segment(s, update); st != TRANSCRIBE_OK) {
                return st;
            }
            reset_segment(s);
        }
    }
    return TRANSCRIBE_OK;
}

}  // namespace

transcribe_status stream_begin(transcribe_session *          session,
                               const transcribe_run_params * params,
                               const transcribe_stream_params *) {
    auto & s = *static_cast<TinyASRSession *>(session);
    auto & m = *static_cast<TinyASRModel *>(s.model);
    debug::init();
    s.release_scratch();
    const int language = language_index(m, params ? params->language : nullptr);
    if (language < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    s.stream     = std::make_unique<StreamState>();
    auto & state = *s.stream;
    state.pcm.reserve(static_cast<size_t>(stream_window(m.config) + hop));
    state.language   = language;
    state.timestamps = resolve_timestamps(params);
    if (m.is_zap) {
        zap_stream_state_init(m.weights, m.zap_cfg, state.zap);
        zap_decode_state_init(m.zap_cfg, state.zap_decoder);
        return build_graph(s, state.graph, 0, state.language, m.plan.scheduler_list, true);
    }
    return build_graph(s, state.graph, chunk_mels(m.config.chunk), state.language, m.plan.scheduler_list, true);
}

transcribe_status stream_feed(transcribe_session *       session,
                              const float *              pcm,
                              int                        count,
                              transcribe_stream_update * update) {
    auto & s = *static_cast<TinyASRSession *>(session);
    return expose_if_aborted(s, process(s, pcm, count, false, update));
}

transcribe_status stream_finalize(transcribe_session * session, transcribe_stream_update * update) {
    auto & s = *static_cast<TinyASRSession *>(session);
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (m.is_zap) {
        auto st = process_zap_segment(s, nullptr, 0, true, update);
        s.release_scratch();
        return expose_if_aborted(s, st);
    }
    auto st = process(s, nullptr, s.stream->received ? 16000 : 0, true, update);
    s.release_scratch();
    return expose_if_aborted(s, st);
}

void stream_reset(transcribe_session * session) {
    session->release_scratch();
}

}  // namespace transcribe::tinyasr
