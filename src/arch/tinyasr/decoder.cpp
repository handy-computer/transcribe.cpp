#include "decoder.h"

#include "beam.h"
#include "linear_batch.h"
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
#include <map>
#include <utility>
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

// LSTM cell update from the summed gates.
void lstm_cell(DecoderState & state, int dim) {
    // PyTorch LSTM gate order is input, forget, candidate, output.
    for (int i = 0; i < dim; ++i) {
        const float gi                       = sigmoid(state.gates[static_cast<size_t>(i)]);
        const float gf                       = sigmoid(state.gates[static_cast<size_t>(dim + i)]);
        const float gg                       = std::tanh(state.gates[static_cast<size_t>(2 * dim + i)]);
        const float go                       = sigmoid(state.gates[static_cast<size_t>(3 * dim + i)]);
        state.cell[static_cast<size_t>(i)]   = gf * state.cell[static_cast<size_t>(i)] + gi * gg;
        state.hidden[static_cast<size_t>(i)] = go * std::tanh(state.cell[static_cast<size_t>(i)]);
    }
}

// Add the context convolution and the language vector to the LSTM output that
// state.prediction holds (ignored without an LSTM).
void mix_context(const Weights & w, DecoderState & state, int token, int language) {
    const Config & cfg        = w.config;
    const int      dim        = cfg.decoder_dim;
    const int      context    = cfg.context;
    const int      group_sz   = 4;
    const float *  embeddings = w.host("decoder.embedding.weight");
    const bool     has_lstm   = w.has("decoder.lstm.weight_ih_l0");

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
}

void remember_token(DecoderState & state, int token) {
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

void advance(const Weights & w, DecoderState & state, int token, int language, bool dump) {
    const Config & cfg        = w.config;
    const int      dim        = cfg.decoder_dim;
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
        lstm_cell(state, dim);
        linear(w.host("decoder.lstm_proj.weight"), nullptr, state.hidden.data(), state.prediction.data(), dim, dim);
    }
    mix_context(w, state, token, language);
    if (dump) {
        dump_row("dec.token_emb", current, dim);
        dump_row("dec.out_before_head", state.prediction.data(), dim);
    }
    linear(w.host("joiner.decoder_proj.weight"), w.host("joiner.decoder_proj.bias"), state.prediction.data(),
           state.projected.data(), joiner_dim, dim);
    remember_token(state, token);
}

struct Interval {
    int start;
    int end;
};

bool all_tokens_allowed(const Config & cfg) {
    return cfg.lang_size <= 0 || cfg.active_lang_blocks <= 1;
}

// Token ranges of a block-structured pack that the language may emit.
int language_intervals(const Config & cfg, int language, Interval (&merged)[3]) {
    const int vocab = cfg.vocab;
    // Shared ids plus the language's own token block; when the pack has an
    // English base block (row 0), English pieces stay available in every language.
    Interval  raw[3];
    int       n_intervals = 0;
    raw[n_intervals++]    = { 0, cfg.shared };
    raw[n_intervals++]    = { cfg.shared + language * cfg.lang_size, cfg.shared + (language + 1) * cfg.lang_size };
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
    int n_merged = 0;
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
    return n_merged;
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
    if (all_tokens_allowed(cfg)) {
        // Shared-only or alias/single-block packs: every active token is allowed;
        // the language row still selects the language embedding.
        linear(matrix, bias, joint, logits, vocab, dim);
        if (dump) {
            dump_row("dec.logits_raw", logits, vocab);
        }
        return static_cast<int>(std::max_element(logits, logits + vocab) - logits);
    }

    Interval  merged[3];
    const int n_merged = language_intervals(cfg, language, merged);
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

// linear() over several vectors. A BLAS build keeps BLAS.
void linear_many(const float *         matrix,
                 const float *         bias,
                 const float * const * x,
                 float * const *       y,
                 int                   n,
                 int                   rows,
                 int                   cols,
                 RowPool *             pool) {
#if TRANSCRIBE_HAS_BLAS
    for (int v = 0; v < n; ++v) {
        linear(matrix, bias, x[v], y[v], rows, cols);
    }
    (void) pool;
#else
    linear_blocked(matrix, bias, x, y, n, rows, cols, pool);
#endif
}

// advance() for several states at once: one pass over each predictor matrix,
// and the LSTM's input product computed once per token.
class BatchPredictor {
  public:
    BatchPredictor(const Weights & w, int language, RowPool * pool) : w_(w), language_(language), pool_(pool) {}

    void advance(DecoderState * const * states, const int32_t * tokens, int n) {
        const Config & cfg      = w_.config;
        const int      dim      = cfg.decoder_dim;
        const bool     has_lstm = w_.has("decoder.lstm.weight_ih_l0");
        x_.resize(static_cast<size_t>(n));
        y_.resize(static_cast<size_t>(n));
        auto apply = [&](const char * weight, const char * bias, auto && input, auto && output, int rows) {
            for (int v = 0; v < n; ++v) {
                x_[static_cast<size_t>(v)] = input(*states[v]).data();
                y_[static_cast<size_t>(v)] = output(*states[v]).data();
            }
            linear_many(w_.host(weight), bias ? w_.host(bias) : nullptr, x_.data(), y_.data(), n, rows, dim, pool_);
        };
        if (has_lstm) {
            apply(
                "decoder.lstm.weight_hh_l0", "decoder.lstm.bias_hh_l0",
                [](DecoderState & s) -> auto & { return s.hidden; },
                [](DecoderState & s) -> auto & { return s.recurrent; }, 4 * dim);
            for (int v = 0; v < n; ++v) {
                DecoderState &             state = *states[v];
                const std::vector<float> & input = input_gates(tokens[v]);
                for (int i = 0; i < 4 * dim; ++i) {
                    state.gates[static_cast<size_t>(i)] =
                        input[static_cast<size_t>(i)] + state.recurrent[static_cast<size_t>(i)];
                }
                lstm_cell(state, dim);
            }
            apply(
                "decoder.lstm_proj.weight", nullptr, [](DecoderState & s) -> auto & { return s.hidden; },
                [](DecoderState & s) -> auto & { return s.prediction; }, dim);
        }
        for (int v = 0; v < n; ++v) {
            mix_context(w_, *states[v], tokens[v], language_);
        }
        apply(
            "joiner.decoder_proj.weight", "joiner.decoder_proj.bias",
            [](DecoderState & s) -> auto & { return s.prediction; },
            [](DecoderState & s) -> auto & { return s.projected; }, cfg.joiner_dim);
        for (int v = 0; v < n; ++v) {
            remember_token(*states[v], tokens[v]);
        }
    }

  private:
    const std::vector<float> & input_gates(int token) {
        const auto [entry, added] = inputs_.try_emplace(token);
        if (added) {
            const int     dim = w_.config.decoder_dim;
            const float * x   = w_.host("decoder.embedding.weight") + static_cast<size_t>(token) * dim;
            entry->second.resize(static_cast<size_t>(4 * dim));
            float * y = entry->second.data();
            linear_many(w_.host("decoder.lstm.weight_ih_l0"), w_.host("decoder.lstm.bias_ih_l0"), &x, &y, 1, 4 * dim,
                        dim, pool_);
        }
        return entry->second;
    }

    const Weights &                   w_;
    const int                         language_;
    RowPool * const                   pool_;
    std::map<int, std::vector<float>> inputs_;
    std::vector<const float *>        x_;
    std::vector<float *>              y_;
};

// EXPERIMENTAL: beam search over the frames of one full-context utterance.
transcribe_status decode_beam(const Weights &          w,
                              const float *            encoded,
                              int                      frames,
                              int                      language,
                              transcribe_session *     session,
                              int64_t                  offset_ms,
                              int                      width,
                              std::vector<int32_t> &   ids,
                              std::vector<TokenTime> & times) {
    const Config & cfg = w.config;
    if (language < 0 || language >= cfg.n_langs) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const int  dim          = cfg.joiner_dim;
    const bool has_duration = w.has("joiner.duration_linear.weight");

    // The same tokens greedy search may emit.
    Interval intervals[3];
    int      n_intervals = 1;
    intervals[0]         = { 0, cfg.vocab };
    if (!all_tokens_allowed(cfg)) {
        n_intervals = language_intervals(cfg, language, intervals);
    }
    std::vector<int32_t> allowed;
    for (int i = 0; i < n_intervals; ++i) {
        for (int id = intervals[i].start; id < intervals[i].end; ++id) {
            allowed.push_back(id);
        }
    }

    // The predictor starts from [blank, blank] and has fed the LSTM once.
    DecoderState initial;
    init_state(cfg, initial);
    advance(w, initial, 0, language, false);
    RowPool        pool(beam_threads(session));
    BatchPredictor predictor(w, language, &pool);

    // Project every encoder frame up front.
    std::vector<float> acoustic(static_cast<size_t>(std::max(frames, 0)) * dim);
    for (int frame = 0; frame < frames; frame += 4) {
        const float * x[4];
        float *       y[4];
        const int     n = std::min(4, frames - frame);
        for (int v = 0; v < n; ++v) {
            x[v] = encoded + static_cast<size_t>(frame + v) * cfg.encoder_width;
            y[v] = acoustic.data() + static_cast<size_t>(frame + v) * dim;
        }
        linear_many(w.host("joiner.encoder_proj.weight"), w.host("joiner.encoder_proj.bias"), x, y, n, dim,
                    cfg.encoder_width, &pool);
    }

    std::vector<float>         joint;
    std::vector<const float *> inputs;
    std::vector<float *>       outputs;
    auto score = [&](int frame, const DecoderState * const * states, int n, float * const * tokens,
                     float * const * durations) {
        joint.resize(static_cast<size_t>(n) * dim);
        inputs.resize(static_cast<size_t>(n));
        outputs.assign(tokens, tokens + n);
        const float * a = acoustic.data() + static_cast<size_t>(frame) * dim;
        for (int h = 0; h < n; ++h) {
            float * out = joint.data() + static_cast<size_t>(h) * dim;
            for (int i = 0; i < dim; ++i) {
                out[i] = std::tanh(a[i] + states[h]->projected[static_cast<size_t>(i)]);
            }
            inputs[static_cast<size_t>(h)] = out;
        }
        const float * matrix = w.host("joiner.output_linear.weight");
        const float * bias   = w.host("joiner.output_linear.bias");
        for (int i = 0; i < n_intervals; ++i) {
            const int rows = intervals[i].end - intervals[i].start;
            if (rows > 0) {
                linear_many(matrix + static_cast<size_t>(intervals[i].start) * dim, bias + intervals[i].start,
                            inputs.data(), outputs.data(), n, rows, dim, &pool);
                for (float *& out : outputs) {
                    out += rows;
                }
            }
        }
        if (has_duration) {
            linear_many(w.host("joiner.duration_linear.weight"), w.host("joiner.duration_linear.bias"), inputs.data(),
                        durations, n, k_durations, dim, &pool);
        }
    };
    auto push = [&](DecoderState * const * states, const int32_t * tokens, int n) {
        predictor.advance(states, tokens, n);
    };

    BeamSpec spec;
    spec.frames    = frames;
    spec.width     = width;
    spec.durations = has_duration ? k_durations : 0;
    spec.blank     = 0;
    spec.offset_ms = offset_ms;
    spec.allowed   = &allowed;
    spec.session   = session;
    return beam_search(spec, std::move(initial), score, push, ids, times);
}

}  // namespace

transcribe_status decode(const Weights &          w,
                         const float *            encoded,
                         int                      frames,
                         int                      language,
                         transcribe_session *     session,
                         int64_t                  offset_ms,
                         std::vector<int32_t> &   ids,
                         std::vector<TokenTime> & times,
                         int                      beam_width) {
    ids.clear();
    times.clear();
    if (beam_width > 0) {
        return decode_beam(w, encoded, frames, language, session, offset_ms, beam_width, ids, times);
    }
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
