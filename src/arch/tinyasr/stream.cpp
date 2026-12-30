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
    if (debug::enabled() && state.chunks < 2 && !state.encoder.cache.empty()) {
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
    auto st = decode_chunk(m.weights, ggml_get_data_f32(g.output), config.chunk / 2, state.language, &s, state.decoder,
                           state.ids);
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
    if (!final_mode) {
        // Wait until the right edge of the last frame needed by this window
        // lies in received samples; then the frames are independent of any
        // later tail reflection.
        const int need_samples = (f_need - 1) * hop + ((400 - hop) / 2) + 400;
        if (n_samp < need_samples) {
            return TRANSCRIBE_OK;
        }
    }
    const auto mel_start = ggml_time_us();
    const int  frames    = compute_fbank(state.pcm.data(), static_cast<size_t>(n_samp), state.mel);
    if (frames < f_need || ws < 0 || ws + mel_win > frames) {
        return TRANSCRIBE_OK;
    }
    const auto encode_start = ggml_time_us();
    s.t_mel_us += encode_start - mel_start;
    zap_fill_stream_inputs(g.zap_stream, cfg, state.zap, state.mel.data() + static_cast<size_t>(ws) * 80,
                           state.language);
    if (auto st = compute_graph(s, g); st != TRANSCRIBE_OK) {
        return st;
    }
    zap_read_stream_outputs(g.zap_stream, cfg, state.zap);
    const auto decode_start = ggml_time_us();
    s.t_encode_us += decode_start - encode_start;
    if (debug::enabled() && i < 2 && state.chunks < 2) {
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
    auto      dst   = zap_decode_chunk(cfg, m.zap_host, ggml_get_data_f32(g.output), t_out, state.language, &s,
                                       state.zap_decoder, state.ids);
    s.t_decode_us += ggml_time_us() - decode_start;
    if (dst != TRANSCRIBE_OK) {
        return dst;
    }
    state.zap.chunk_index++;
    state.chunks++;
    ran = true;
    return TRANSCRIBE_OK;
}

transcribe_status process_zap(TinyASRSession &           s,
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
        }
    } else if (state.received > 0) {
        state.pcm.insert(state.pcm.end(), 16000, 0.0f);
        state.zap_final = true;
    }
    while (true) {
        bool ran = false;
        if (auto st = zap_step_if_ready(s, final, ran); st != TRANSCRIBE_OK) {
            return st;
        }
        if (!ran) {
            break;
        }
    }
    const int64_t stride_ms     = static_cast<int64_t>(2) * m.zap_cfg.chunk * hop;
    const int64_t committed     = final ? state.received : std::min<int64_t>(state.received, state.chunks * stride_ms);
    s.stream_audio_input_us     = state.received * 1000 / 16;
    s.stream_audio_committed_us = committed * 1000 / 16;
    if (state.ids.size() != before || final) {
        populate(s, m.tok, state.ids, committed);
        s.n_committed_tokens   = static_cast<int>(s.tokens.size());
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

transcribe_status process(TinyASRSession &           s,
                          const float *              pcm,
                          int                        count,
                          bool                       final,
                          transcribe_stream_update * update) {
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (m.is_zap) {
        return process_zap(s, pcm, count, final, update);
    }
    auto & state = *s.stream;
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const auto before = state.ids.size();
    if (!final) {
        state.received += count;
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
                if (st == TRANSCRIBE_ERR_ABORTED && completed > before) {
                    // A feed can span multiple chunks. Keep completed chunks
                    // readable, without advancing the last successful commit.
                    state.ids.resize(completed);
                    const auto end = std::min(state.received, state.chunks * stride);
                    populate(s, static_cast<TinyASRModel *>(s.model)->tok, state.ids, end);
                    s.stream_tentative_text = s.full_text.substr(s.stream_raw_tentative_start_bytes);
                }
                return st;
            }
        }
    }

    const int64_t committed     = final ? state.received : state.chunks * stride;
    s.stream_audio_input_us     = state.received * 1000 / 16;
    s.stream_audio_committed_us = committed * 1000 / 16;
    if (state.ids.size() != before || final) {
        populate(s, static_cast<TinyASRModel *>(s.model)->tok, state.ids, committed);
        s.n_committed_tokens   = static_cast<int>(s.tokens.size());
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
    state.language = language;
    if (m.is_zap) {
        zap_stream_state_init(m.weights, m.zap_cfg, state.zap);
        zap_decode_state_init(m.zap_cfg, state.language, state.zap_decoder);
        return build_graph(s, state.graph, 0, state.language, m.plan.scheduler_list, true);
    }
    return build_graph(s, state.graph, chunk_mels(m.config.chunk), state.language, m.plan.scheduler_list, true);
}

transcribe_status stream_feed(transcribe_session *       session,
                              const float *              pcm,
                              int                        count,
                              transcribe_stream_update * update) {
    return process(*static_cast<TinyASRSession *>(session), pcm, count, false, update);
}

transcribe_status stream_finalize(transcribe_session * session, transcribe_stream_update * update) {
    auto & s = *static_cast<TinyASRSession *>(session);
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (m.is_zap) {
        auto st = process_zap(s, nullptr, 0, true, update);
        s.release_scratch();
        return st;
    }
    auto st = process(s, nullptr, s.stream->received ? 16000 : 0, true, update);
    s.release_scratch();
    return st;
}

void stream_reset(transcribe_session * session) {
    session->release_scratch();
}

}  // namespace transcribe::tinyasr
