#include "ggml-backend.h"
#include "ggml.h"
#include "tinyasr.h"
#include "transcribe-debug.h"

#include <algorithm>
#include <cstring>

namespace transcribe::tinyasr {

namespace {

constexpr int hop    = 160;
constexpr int stride = 2 * k_chunk * hop;
// The first frame starts 120 samples before the signal. Wait for the
// right edge of the last 400-sample window before consuming a chunk.
constexpr int window = k_chunk_mels * hop + (400 - hop) / 2;

transcribe_status step(TinyASRSession & s) {
    auto & m     = *static_cast<TinyASRModel *>(s.model);
    auto & state = *s.stream;
    auto & g     = state.graph;
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const auto start  = ggml_time_us();
    // Keep an extra hop before every window except the first. Its samples
    // supply the left edge, so only the actual start of audio is reflected.
    const int  prefix = state.chunks ? 1 : 0;
    const int  frames = compute_fbank(state.pcm.data(), static_cast<int>(state.pcm.size()), state.mel);
    if (frames < k_chunk_mels + prefix) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }
    const auto encode_start = ggml_time_us();
    s.t_mel_us += encode_start - start;
    ggml_backend_tensor_set(g.input, state.mel.data() + 80 * prefix, 0, ggml_nbytes(g.input));
    ggml_backend_tensor_set(g.stem.input, state.stem, 0, sizeof(state.stem));
    set_encoder_inputs(g.inputs, &state.encoder);
    if (auto st = compute_graph(s, g); st != TRANSCRIBE_OK) {
        return st;
    }
    ggml_backend_tensor_get(g.stem.output, state.stem, 0, sizeof(state.stem));
    get_encoder_state(g.inputs, state.encoder);
    if (debug::enabled() && state.chunks < 2) {
        const auto      base    = "stream." + std::to_string(state.chunks);
        const long long shape[] = { k_left_context, 128 };
        debug::dump_host_f32((base + ".key").c_str(), state.encoder.cache.front().data(), k_left_context * 128, shape,
                             2, "encoder");
        debug::dump_tensor((base + ".embed_cache").c_str(), g.stem.output, "encoder");
        debug::dump_tensor((base + ".final").c_str(), g.output, "encoder");
    }
    const auto decode_start = ggml_time_us();
    s.t_encode_us += decode_start - encode_start;
    auto st =
        decode_chunk(m.weights, ggml_get_data_f32(g.output), k_chunk / 2, state.language, &s, state.decoder, state.ids);
    s.t_decode_us += ggml_time_us() - decode_start;
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    state.pcm.erase(state.pcm.begin(), state.pcm.begin() + stride - (prefix ? 0 : hop));
    ++state.chunks;
    return TRANSCRIBE_OK;
}

transcribe_status process(TinyASRSession &           s,
                          const float *              pcm,
                          int                        count,
                          bool                       final,
                          transcribe_stream_update * update) {
    auto & state = *s.stream;
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const auto before = state.ids.size();
    if (!final) {
        state.received += count;
    }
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
    s.stream     = std::make_unique<StreamState>();
    auto & state = *s.stream;
    state.pcm.reserve(window + hop);
    state.language = language_index(params->language);
    return build_graph(s, state.graph, k_chunk_mels, state.language, m.plan.scheduler_list, true);
}

transcribe_status stream_feed(transcribe_session *       session,
                              const float *              pcm,
                              int                        count,
                              transcribe_stream_update * update) {
    return process(*static_cast<TinyASRSession *>(session), pcm, count, false, update);
}

transcribe_status stream_finalize(transcribe_session * session, transcribe_stream_update * update) {
    auto & s  = *static_cast<TinyASRSession *>(session);
    auto   st = process(s, nullptr, s.stream->received ? 16000 : 0, true, update);
    s.release_scratch();
    return st;
}

void stream_reset(transcribe_session * session) {
    session->release_scratch();
}

}  // namespace transcribe::tinyasr
