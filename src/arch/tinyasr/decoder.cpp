#include "decoder.h"

#include "transcribe-debug.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"
#include "weights.h"

#if TRANSCRIBE_HAS_BLAS
#    ifdef __APPLE__
#        if defined(__MAC_13_3) && __MAC_OS_X_VERSION_MIN_REQUIRED >= __MAC_13_3 && !defined(ACCELERATE_NEW_LAPACK)
#            define ACCELERATE_NEW_LAPACK
#        endif
#        include <Accelerate/Accelerate.h>
#    else
#        include <cblas.h>
#    endif
#endif

#include <algorithm>
#include <cmath>
#include <vector>

namespace transcribe::tinyasr {
namespace {

void linear(const float * matrix, const float * bias, const float * x, float * y, int rows, int cols) {
#if TRANSCRIBE_HAS_BLAS
    if (bias) {
        std::copy_n(bias, rows, y);
    }
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, matrix, cols, x, 1, bias ? 1.0f : 0.0f, y, 1);
#else
    for (int i = 0; i < rows; ++i) {
        // Independent sums keep this vectorizable without fast-math.
        float         sums[8] = {};
        const float * row     = matrix + static_cast<size_t>(i) * cols;
        int           j       = 0;
        for (; j + 8 <= cols; j += 8) {
            for (int k = 0; k < 8; ++k) {
                sums[k] += row[j + k] * x[j + k];
            }
        }
        float value = bias ? bias[i] : 0.0f;
        for (float sum : sums) {
            value += sum;
        }
        for (; j < cols; ++j) {
            value += row[j] * x[j];
        }
        y[i] = value;
    }
#endif
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void dump_row(const char * name, const float * row, int width) {
    const long long shape[] = { 1, width };
    debug::dump_host_f32(name, row, width, shape, 2, "decoder");
}

void advance(const Weights & w, DecoderState & state, int token, int language, bool dump) {
    const Config & cfg        = w.config;
    const int      dim        = cfg.decoder_dim;
    const int      context    = cfg.context;
    const int      group_sz   = 4;
    const int      joiner_dim = cfg.joiner_dim;
    const float *  embeddings = w.host("decoder.embedding.weight");
    const float *  current    = embeddings + static_cast<size_t>(token) * dim;
    const bool     has_lstm   = w.has("decoder.lstm.weight_ih_l0");

    if (has_lstm) {
        linear(w.host("decoder.lstm.weight_ih_l0"), w.host("decoder.lstm.bias_ih_l0"), current, state.gates.data(),
               4 * dim, dim);
        linear(w.host("decoder.lstm.weight_hh_l0"), w.host("decoder.lstm.bias_hh_l0"), state.hidden.data(),
               state.recurrent.data(), 4 * dim, dim);
        for (int i = 0; i < 4 * dim; ++i) {
            state.gates[static_cast<size_t>(i)] += state.recurrent[static_cast<size_t>(i)];
        }
        // PyTorch LSTM gate order is input, forget, candidate, output.
        for (int i = 0; i < dim; ++i) {
            const float gi                       = sigmoid(state.gates[static_cast<size_t>(i)]);
            const float gf                       = sigmoid(state.gates[static_cast<size_t>(dim + i)]);
            const float gg                       = std::tanh(state.gates[static_cast<size_t>(2 * dim + i)]);
            const float go                       = sigmoid(state.gates[static_cast<size_t>(3 * dim + i)]);
            state.cell[static_cast<size_t>(i)]   = gf * state.cell[static_cast<size_t>(i)] + gi * gg;
            state.hidden[static_cast<size_t>(i)] = go * std::tanh(state.cell[static_cast<size_t>(i)]);
        }
        linear(w.host("decoder.lstm_proj.weight"), nullptr, state.hidden.data(), state.prediction.data(), dim, dim);
    }
    const float   gate   = has_lstm ? *w.host("decoder.lstm_gate_m.g") : 0.0f;
    const float * kernel = w.host("decoder.conv.weight");
    // Grouped convolution [out, 4, context] over the last context embeddings.
    for (int i = 0; i < dim; ++i) {
        float     value         = 0.0f;
        const int group_channel = (i / group_sz) * group_sz;
        for (int j = 0; j < group_sz; ++j) {
            const int channel = group_channel + j;
            for (int t = 0; t < context; ++t) {
                const int input_token = t + 1 < context ? state.history[static_cast<size_t>(t)] : token;
                value += kernel[static_cast<size_t>(i) * group_sz * context + j * context + t] *
                         embeddings[static_cast<size_t>(input_token) * dim + channel];
            }
        }
        state.prediction[static_cast<size_t>(i)] =
            std::max(0.0f, value) + (has_lstm ? gate * state.prediction[i] : 0.0f);
    }
    if (w.has("lang_dec.weight")) {
        const float * lang_row = w.host("lang_dec.weight") + static_cast<size_t>(language) * dim;
        for (int i = 0; i < dim; ++i) {
            state.prediction[static_cast<size_t>(i)] += lang_row[i];
        }
    }
    if (dump) {
        dump_row("dec.token_emb", current, dim);
        dump_row("dec.out_before_head", state.prediction.data(), dim);
    }
    linear(w.host("joiner.decoder_proj.weight"), w.host("joiner.decoder_proj.bias"), state.prediction.data(),
           state.projected.data(), joiner_dim, dim);
    if (state.history.size() > 1) {
        for (size_t i = 0; i + 1 < state.history.size(); ++i) {
            state.history[i] = state.history[i + 1];
        }
    }
    if (!state.history.empty()) {
        state.history.back() = token;
    }
    state.last_token = token;
}

int best_token(const Weights & w, const float * joint, int language, bool dump, float * logits) {
    // Every language admits shared punctuation, the base block (English for
    // the v5tok packs that include it) and its own block. For the first step
    // compute the full raw logit row and dump it before applying the mask.
    const Config & cfg    = w.config;
    const float *  matrix = w.host("joiner.output_linear.weight");
    const float *  bias   = w.host("joiner.output_linear.bias");
    const int      dim    = cfg.joiner_dim;
    const int      vocab  = cfg.vocab;
    if (cfg.lang_size <= 0 || cfg.active_lang_blocks <= 1) {
        // Shared-only or alias/single-block packs: every active token is allowed;
        // the language row still selects the language embedding.
        linear(matrix, bias, joint, logits, vocab, dim);
        if (dump) {
            dump_row("dec.logits_raw", logits, vocab);
        }
        return static_cast<int>(std::max_element(logits, logits + vocab) - logits);
    }

    // Shared ids plus the language's own token block; when the pack has an
    // English base block (row 0), English pieces stay available in every language.
    struct Interval {
        int start;
        int end;
    };

    Interval raw[3];
    int      n_intervals = 0;
    raw[n_intervals++]   = { 0, cfg.shared };
    raw[n_intervals++]   = { cfg.shared + language * cfg.lang_size, cfg.shared + (language + 1) * cfg.lang_size };
    if (cfg.en_row >= 0 && cfg.en_row != language) {
        raw[n_intervals++] = { cfg.shared + cfg.en_row * cfg.lang_size, cfg.shared + (cfg.en_row + 1) * cfg.lang_size };
    }
    // Insertion sort by start, then merge overlaps/adjacent ranges.
    for (int i = 1; i < n_intervals; ++i) {
        const Interval key = raw[i];
        int            j   = i - 1;
        while (j >= 0 && raw[j].start > key.start) {
            raw[j + 1] = raw[j];
            --j;
        }
        raw[j + 1] = key;
    }
    Interval merged[3];
    int      n_merged = 0;
    for (int i = 0; i < n_intervals; ++i) {
        if (n_merged > 0 && raw[i].start <= merged[n_merged - 1].end) {
            merged[n_merged - 1].end = std::max(merged[n_merged - 1].end, raw[i].end);
        } else {
            merged[n_merged++] = raw[i];
        }
    }
    auto clamp_interval = [&](Interval & interval) {
        interval.start = std::max(0, std::min(interval.start, vocab));
        interval.end   = std::max(interval.start, std::min(interval.end, vocab));
    };
    for (int i = 0; i < n_merged; ++i) {
        clamp_interval(merged[i]);
    }
    if (dump) {
        linear(matrix, bias, joint, logits, vocab, dim);
        dump_row("dec.logits_raw", logits, vocab);
    } else {
        for (int i = 0; i < n_merged; ++i) {
            if (merged[i].end > merged[i].start) {
                linear(matrix + static_cast<size_t>(merged[i].start) * dim, bias + merged[i].start, joint,
                       logits + merged[i].start, merged[i].end - merged[i].start, dim);
            }
        }
    }
    int best_index = -1;
    for (int i = 0; i < n_merged; ++i) {
        if (merged[i].end <= merged[i].start) {
            continue;
        }
        const float * best = std::max_element(logits + merged[i].start, logits + merged[i].end);
        if (best_index < 0 || *best > logits[best_index]) {
            best_index = static_cast<int>(best - logits);
        }
    }
    return best_index < 0 ? 0 : best_index;
}

void init_state(const Config & cfg, DecoderState & state) {
    if (state.dim != 0) {
        return;
    }
    const int dim        = cfg.decoder_dim;
    const int joiner_dim = cfg.joiner_dim;
    state.dim            = dim;
    state.joiner_dim     = joiner_dim;
    state.hidden.assign(static_cast<size_t>(dim), 0.0f);
    state.cell.assign(static_cast<size_t>(dim), 0.0f);
    state.projected.assign(static_cast<size_t>(joiner_dim), 0.0f);
    state.gates.assign(static_cast<size_t>(4 * dim), 0.0f);
    state.recurrent.assign(static_cast<size_t>(4 * dim), 0.0f);
    state.prediction.assign(static_cast<size_t>(dim), 0.0f);
    state.history.assign(static_cast<size_t>(cfg.context > 0 ? cfg.context - 1 : 0), 0);
}

}  // namespace

transcribe_status decode(const Weights &          w,
                         const float *            encoded,
                         int                      frames,
                         int                      language,
                         transcribe_session *     session,
                         int64_t                  offset_ms,
                         std::vector<int32_t> &   ids,
                         std::vector<TokenTime> & times) {
    ids.clear();
    times.clear();
    DecoderState state;
    state.time_ms = offset_ms;
    return decode_chunk(w, encoded, frames, language, session, state, ids, times);
}

transcribe_status decode_chunk(const Weights &          w,
                               const float *            encoded,
                               int                      frames,
                               int                      language,
                               transcribe_session *     session,
                               DecoderState &           state,
                               std::vector<int32_t> &   ids,
                               std::vector<TokenTime> & times) {
    const Config & cfg = w.config;
    if (language < 0 || language >= cfg.n_langs) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (state.dim == 0) {
        init_state(cfg, state);
    } else if (state.dim != cfg.decoder_dim || state.joiner_dim != cfg.joiner_dim) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    const int          dim          = cfg.joiner_dim;
    const bool         has_duration = w.has("joiner.duration_linear.weight");
    std::vector<float> acoustic(static_cast<size_t>(dim));
    std::vector<float> joint(static_cast<size_t>(dim));
    std::vector<float> duration(static_cast<size_t>(k_durations));
    std::vector<float> logits(static_cast<size_t>(cfg.vocab));
    int                repeats = 0;
    int                frame   = state.skip;
    while (frame < frames) {
        if (session && session->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        const bool dump = !state.started && !state.dumped_probe && session && debug::enabled();
        if (!state.started) {
            // Start the convolution at [blank, blank], but feed the LSTM only once.
            advance(w, state, 0, language, dump);
            state.started = true;
        }
        if (repeats == 0) {
            linear(w.host("joiner.encoder_proj.weight"), w.host("joiner.encoder_proj.bias"),
                   encoded + static_cast<size_t>(frame) * cfg.encoder_width, acoustic.data(), dim, cfg.encoder_width);
        }
        for (int i = 0; i < dim; ++i) {
            joint[static_cast<size_t>(i)] =
                std::tanh(acoustic[static_cast<size_t>(i)] + state.projected[static_cast<size_t>(i)]);
        }
        const int token = best_token(w, joint.data(), language, dump, logits.data());
        int       step  = 1;
        if (has_duration) {
            linear(w.host("joiner.duration_linear.weight"), w.host("joiner.duration_linear.bias"), joint.data(),
                   duration.data(), k_durations, dim);
            if (dump) {
                dump_row("dec.duration", duration.data(), k_durations);
            }
        }

        // Blank must choose among positive durations. Force progress after
        // five consecutive zero-duration symbols on one frame. Packs without
        // a duration head use one frame per symbol (standard RNNT greedy).
        if (token != 0) {
            const int span =
                has_duration ? static_cast<int>(std::max_element(duration.begin(), duration.end()) - duration.begin()) :
                               1;
            const int64_t t0 = state.time_ms + static_cast<int64_t>(frame) * k_frame_ms;
            times.push_back({ t0, t0 + static_cast<int64_t>(span) * k_frame_ms });
            ids.push_back(token);
            advance(w, state, token, language, false);
        }
        if (has_duration) {
            step = static_cast<int>(std::max_element(duration.begin() + (token == 0 ? 1 : 0), duration.end()) -
                                    duration.begin());
            if (step == 0 && ++repeats == 5) {
                step = 1;
            }
        } else {
            if (token == 0) {
                step    = 1;
                repeats = 0;
            } else {
                step = 0;
                if (++repeats >= 20) {
                    step    = 1;
                    repeats = 0;
                }
            }
        }
        if (step > 0) {
            frame += step;
            repeats = 0;
        }
    }
    state.skip = frame - frames;
    state.time_ms += static_cast<int64_t>(frames) * k_frame_ms;
    return TRANSCRIBE_OK;
}

std::string render(const Tokenizer & tokenizer, const std::vector<int32_t> & ids) {
    std::vector<int> pieces;
    for (int id : ids) {
        if (is_text_token(id)) {
            pieces.push_back(id);
        }
    }
    std::string  text  = tokenizer.decode(pieces.data(), static_cast<int>(pieces.size()));
    const size_t start = text.find_first_not_of(' ');
    return start == std::string::npos ? std::string() : text.substr(start, text.find_last_not_of(' ') - start + 1);
}

}  // namespace transcribe::tinyasr
