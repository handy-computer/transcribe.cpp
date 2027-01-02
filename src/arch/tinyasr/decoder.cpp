// arch/tinyasr/decoder.cpp - host TDT transducer decoder.
//
// The predictor is a grouped convolution over the previous two token
// embeddings; larger packs also add a gated LSTM branch, a duration head, and
// an optional decoder language embedding. Without a duration head a token
// stays at its frame and a blank leaves it; with one, both beam and greedy
// decoding pick from {0, 1, 2, 3, 4} frames.
//
// Decoder layout, beam search and text cleanup follow the author TinyASR
// implementation (dkaraush/tinyasr, Apache-2.0): model.rs Decoding/search and
// text.rs words/balance_quotes. The initial port was derived from audio.cpp;
// this file has been audited against the author source.

#include "tinyasr.h"
#include "transcribe-unicode.h"

#if TRANSCRIBE_HAS_BLAS
#    ifdef __APPLE__
#        ifndef ACCELERATE_NEW_LAPACK
#            define ACCELERATE_NEW_LAPACK
#        endif
#        include <Accelerate/Accelerate.h>
#    else
#        include <cblas.h>
#    endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace transcribe::tinyasr {
namespace {

constexpr int32_t kMaxSymbolsPerFrame = 10;  // beam search without a duration head
// Limits of the author runtime: zero-duration tokens in a row before a TDT
// pack moves on, and greedy tokens per frame without a duration head.
constexpr int32_t kMaxZeroDuration    = 5;
constexpr int32_t kGreedyMaxPerFrame  = 3;

#if !TRANSCRIBE_HAS_BLAS
// Eight independent partial sums let the compiler auto-vectorize float32 FMA
// without reassociating floats (a single running sum is a serial dependency).
inline float dot_f32(const float * a, const float * b, int n) {
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int   j      = 0;
    for (; j + 8 <= n; j += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[j + k] * b[j + k];
        }
    }
    float sum = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; j < n; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}
#endif

// y = W @ x + b, where W is [out, in_dim] row-major, x is [in_dim], b is [out].
void matvec_add(const float * W, const float * b, const float * x, int out, int in_dim, float * y) {
#if TRANSCRIBE_HAS_BLAS
    std::memcpy(y, b, static_cast<size_t>(out) * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasNoTrans, out, in_dim, 1.0f, W, in_dim, x, 1, 1.0f, y, 1);
#else
    for (int i = 0; i < out; ++i) {
        const float * row = W + static_cast<size_t>(i) * in_dim;
        y[i]              = b[i] + dot_f32(row, x, in_dim);
    }
#endif
}

// y = W @ x, where W is [out, in_dim] row-major.
void matvec(const float * W, const float * x, int out, int in_dim, float * y) {
#if TRANSCRIBE_HAS_BLAS
    cblas_sgemv(CblasRowMajor, CblasNoTrans, out, in_dim, 1.0f, W, in_dim, x, 1, 0.0f, y, 1);
#else
    for (int i = 0; i < out; ++i) {
        const float * row = W + static_cast<size_t>(i) * in_dim;
        y[i]              = dot_f32(row, x, in_dim);
    }
#endif
}

struct PredictorState {
    int32_t              token = 0;
    std::vector<int32_t> history;
    std::vector<float>   predicted;
    std::vector<float>   projected;
    std::vector<float>   hidden;
    std::vector<float>   cell;
};

struct DecoderRunner {
    const TinyAsrModel &         model;
    const std::vector<int32_t> & allowed;
    int32_t                      language = 0;
    std::vector<float>           context;
    std::vector<float>           combined;
    std::vector<float>           allowed_w;
    std::vector<float>           allowed_b;
    std::vector<float>           allowed_logits;
    std::vector<float>           duration_logits;

    DecoderRunner(const TinyAsrModel & m, const std::vector<int32_t> & allowed_ids, int32_t lang) :
        model(m),
        allowed(allowed_ids),
        language(lang) {
        const size_t n_allowed = allowed.size();
        const size_t jdim      = static_cast<size_t>(m.hp.joiner_dim);
        context.resize(static_cast<size_t>(m.hp.decoder_dim));
        combined.resize(jdim);
        allowed_w.resize(n_allowed * jdim);
        allowed_b.resize(n_allowed);
        allowed_logits.resize(n_allowed);
        duration_logits.assign(m.decoder.has_duration ? 5 : 1, 0.0f);
        // Pack only the active language's allowed joiner rows into a contiguous
        // matrix so every beam step runs a single cache-friendly BLAS/SIMD sgemv.
        const float * src_w = m.decoder.joiner_w.data();
        const float * src_b = m.decoder.joiner_b.data();
        for (size_t i = 0; i < n_allowed; ++i) {
            const size_t id = static_cast<size_t>(allowed[i]);
            std::memcpy(allowed_w.data() + i * jdim, src_w + id * jdim, jdim * sizeof(float));
            allowed_b[i] = src_b[id];
        }
    }

    PredictorState reset_state() const {
        PredictorState state;
        state.token = model.hp.blank_id;
        state.history.assign(static_cast<size_t>(std::max<int32_t>(model.hp.context_size, 2)), model.hp.blank_id);
        state.predicted.assign(static_cast<size_t>(model.hp.decoder_dim), 0.0f);
        state.projected.assign(static_cast<size_t>(model.hp.joiner_dim), 0.0f);
        if (model.decoder.has_lstm) {
            state.hidden.assign(static_cast<size_t>(model.hp.decoder_dim), 0.0f);
            state.cell.assign(static_cast<size_t>(model.hp.decoder_dim), 0.0f);
        }
        return state;
    }

    void predict_token(PredictorState & state, int32_t token_id) {
        const int64_t dim          = model.hp.decoder_dim;
        const int64_t context_size = std::max<int32_t>(model.hp.context_size, 2);
        const float * embedding    = model.decoder.embedding.data();
        if (state.history.size() != static_cast<size_t>(context_size)) {
            state.history.assign(static_cast<size_t>(context_size), model.hp.blank_id);
        }
        state.history.erase(state.history.begin());
        state.history.push_back(token_id);
        const float * current = embedding + static_cast<size_t>(token_id) * dim;

        if (model.decoder.has_conv2) {
            const int64_t      k2         = model.decoder.conv2_k;
            const int64_t      k1         = context_size - (k2 - 1);
            const float *      kernel_all = model.decoder.context_kernel.data();
            std::vector<float> h1(static_cast<size_t>(k2 * dim));
            for (int64_t t = 0; t < k2; ++t) {
                float * row = h1.data() + static_cast<size_t>(t * dim);
                for (int64_t out = 0; out < dim; ++out) {
                    const int64_t group  = out / 4;
                    const float * kernel = kernel_all + static_cast<size_t>(out * 4 * k1);
                    float         sum    = 0.0f;
                    for (int64_t i = 0; i < 4; ++i) {
                        for (int64_t k = 0; k < k1; ++k) {
                            const int32_t tok = state.history[static_cast<size_t>(t + k)];
                            sum += kernel[i * k1 + k] * embedding[static_cast<size_t>(tok) * dim + group * 4 + i];
                        }
                    }
                    row[out] = std::max(sum, 0.0f);
                }
            }
            const float *      dw_w = model.decoder.conv2_dw_w.data();
            const float *      dw_b = model.decoder.conv2_dw_b.data();
            std::vector<float> dw(static_cast<size_t>(dim));
            for (int64_t out = 0; out < dim; ++out) {
                float sum = dw_b[out];
                for (int64_t t = 0; t < k2; ++t) {
                    sum += dw_w[out * k2 + t] * h1[static_cast<size_t>(t * dim + out)];
                }
                dw[static_cast<size_t>(out)] = sum;
            }
            std::vector<float> vg(static_cast<size_t>(dim));
            matvec_add(model.decoder.conv2_in_w.data(), model.decoder.conv2_in_b.data(), dw.data(),
                       static_cast<int>(dim), static_cast<int>(dim), vg.data());
            const int64_t      half = dim / 2;
            std::vector<float> mid(static_cast<size_t>(half));
            for (int64_t j = 0; j < half; ++j) {
                const float gate            = vg[static_cast<size_t>(half + j)];
                mid[static_cast<size_t>(j)] = vg[static_cast<size_t>(j)] * (gate / (1.0f + std::exp(-gate)));
            }
            std::vector<float> residual(static_cast<size_t>(dim));
            matvec(model.decoder.conv2_out_w.data(), mid.data(), static_cast<int>(dim), static_cast<int>(half),
                   residual.data());
            for (int64_t out = 0; out < dim; ++out) {
                context[static_cast<size_t>(out)] = h1[static_cast<size_t>((k2 - 1) * dim + out)] +
                                                    model.decoder.conv2_gate * residual[static_cast<size_t>(out)];
            }
        } else {
            const int64_t width      = 4;
            const float * kernel_all = model.decoder.context_kernel.data();
            for (int64_t out = 0; out < dim; ++out) {
                const int64_t first  = out / width * width;
                const float * kernel = kernel_all + static_cast<size_t>(out * width * context_size);
                float         sum    = 0.0f;
                for (int64_t k = 0; k < context_size; ++k) {
                    const float * row = embedding + static_cast<size_t>(state.history[static_cast<size_t>(k)]) * dim;
                    for (int64_t i = 0; i < width; ++i) {
                        sum += row[first + i] * kernel[static_cast<size_t>(i * context_size + k)];
                    }
                }
                context[static_cast<size_t>(out)] = std::max(sum, 0.0f);
            }
        }
        if (model.decoder.has_lang_dec) {
            const float * language_embedding = model.decoder.lang_dec.data() + static_cast<size_t>(language) * dim;
            for (int64_t out = 0; out < dim; ++out) {
                context[static_cast<size_t>(out)] += language_embedding[out];
            }
        }
        if (model.decoder.has_lstm) {
            const int32_t      gates_count = static_cast<int32_t>(4 * dim);
            std::vector<float> gates(static_cast<size_t>(gates_count));
            std::vector<float> recurrent(static_cast<size_t>(gates_count));
            matvec_add(model.decoder.lstm_w_ih.data(), model.decoder.lstm_b_ih.data(), current, gates_count,
                       static_cast<int32_t>(dim), gates.data());
            matvec_add(model.decoder.lstm_w_hh.data(), model.decoder.lstm_b_hh.data(), state.hidden.data(), gates_count,
                       static_cast<int32_t>(dim), recurrent.data());
            const auto sigmoid = [](float value) {
                return 1.0f / (1.0f + std::exp(-value));
            };
            for (int64_t i = 0; i < dim; ++i) {
                const float value = gates[static_cast<size_t>(i)] + recurrent[static_cast<size_t>(i)];
                const float forget_value =
                    gates[static_cast<size_t>(dim + i)] + recurrent[static_cast<size_t>(dim + i)];
                const float cell_value =
                    gates[static_cast<size_t>(2 * dim + i)] + recurrent[static_cast<size_t>(2 * dim + i)];
                const float output_value =
                    gates[static_cast<size_t>(3 * dim + i)] + recurrent[static_cast<size_t>(3 * dim + i)];
                const float new_cell =
                    sigmoid(forget_value) * state.cell[static_cast<size_t>(i)] + sigmoid(value) * std::tanh(cell_value);
                state.cell[static_cast<size_t>(i)]   = new_cell;
                state.hidden[static_cast<size_t>(i)] = sigmoid(output_value) * std::tanh(new_cell);
            }
            std::vector<float> branch(static_cast<size_t>(dim));
            matvec(model.decoder.lstm_proj.data(), state.hidden.data(), static_cast<int>(dim), static_cast<int>(dim),
                   branch.data());
            for (int64_t i = 0; i < dim; ++i) {
                state.predicted[static_cast<size_t>(i)] =
                    context[static_cast<size_t>(i)] + model.decoder.lstm_gate_m * branch[static_cast<size_t>(i)];
            }
        } else {
            state.predicted = context;
        }
        state.token           = token_id;
        const int64_t out_dim = model.hp.joiner_dim;
        state.projected.resize(static_cast<size_t>(out_dim));
        matvec_add(model.decoder.decoder_proj_w.data(), model.decoder.decoder_proj_b.data(), state.predicted.data(),
                   static_cast<int>(out_dim), static_cast<int>(dim), state.projected.data());
    }

    // Fills allowed_logits and duration_logits; returns false on non-finite scores.
    bool joint(const float * encoder_frame, const std::vector<float> & projected) {
        const int64_t jdim = model.hp.joiner_dim;
        for (int64_t i = 0; i < jdim; ++i) {
            combined[static_cast<size_t>(i)] = std::tanh(encoder_frame[i] + projected[static_cast<size_t>(i)]);
        }
        const int n_allowed = static_cast<int>(allowed.size());
        matvec_add(allowed_w.data(), allowed_b.data(), combined.data(), n_allowed, static_cast<int>(jdim),
                   allowed_logits.data());
        for (int i = 0; i < n_allowed; ++i) {
            if (!std::isfinite(allowed_logits[static_cast<size_t>(i)])) {
                return false;
            }
        }
        if (model.decoder.has_duration) {
            matvec_add(model.decoder.duration_w.data(), model.decoder.duration_b.data(), combined.data(), 5,
                       static_cast<int>(jdim), duration_logits.data());
            for (const float score : duration_logits) {
                if (!std::isfinite(score)) {
                    return false;
                }
            }
        }
        return true;
    }
};

// Author allowed set: shared block + English (block 0 when first_block_all) +
// the language's own block, minus pieces containing a letter another language
// owns. The end-of-utterance token (id 12) stays in the set; it is dropped from
// the text/token output, not from decoding.
std::vector<int32_t> allowed_for_language(const TinyAsrModel & model, int32_t language) {
    const int64_t         shared  = model.hp.shared_tokens;
    const int64_t         per     = model.hp.tokens_per_language;
    const int64_t         n_langs = static_cast<int64_t>(model.hp.languages.size());
    std::vector<uint32_t> mine;
    std::vector<uint32_t> theirs;
    const auto            own_text = [&](int64_t index) -> const std::string & {
        static const std::string empty;
        return index >= 0 && index < static_cast<int64_t>(model.hp.language_own.size()) ?
                   model.hp.language_own[static_cast<size_t>(index)] :
                   empty;
    };
    try {
        const auto add_cpts = [](const std::string & text, std::vector<uint32_t> & out) {
            for (const uint32_t cp : transcribe::unicode::cpts_from_utf8(text)) {
                out.push_back(cp);
            }
        };
        add_cpts(own_text(language), mine);
        for (int64_t i = 0; i < n_langs; ++i) {
            if (i == language) {
                continue;
            }
            std::vector<uint32_t> other;
            add_cpts(own_text(i), other);
            for (const uint32_t cp : other) {
                if (std::find(mine.begin(), mine.end(), cp) == mine.end() &&
                    std::find(theirs.begin(), theirs.end(), cp) == theirs.end()) {
                    theirs.push_back(cp);
                }
            }
        }
    } catch (const std::exception &) {
        mine.clear();
        theirs.clear();
    }
    const auto script_ok = [&](int32_t id) -> bool {
        if (theirs.empty() || id < 0 || id >= static_cast<int32_t>(model.token_piece.size())) {
            return true;
        }
        try {
            for (const uint32_t cp : transcribe::unicode::cpts_from_utf8(model.token_piece[static_cast<size_t>(id)])) {
                if (std::find(theirs.begin(), theirs.end(), cp) != theirs.end()) {
                    return false;
                }
            }
        } catch (const std::exception &) {
            return true;
        }
        return true;
    };
    // A language with an empty token block falls back to the first block.
    const int64_t begin      = shared + static_cast<int64_t>(language) * per;
    bool          has_tokens = false;
    if (begin >= 0 && begin + per <= static_cast<int64_t>(model.token_raw.size())) {
        for (int64_t i = 0; i < per; ++i) {
            if (model.token_raw[static_cast<size_t>(begin + i)] != "<unused>") {
                has_tokens = true;
                break;
            }
        }
    }
    const int64_t        own = has_tokens ? language : 0;
    std::vector<int32_t> allowed;
    allowed.reserve(static_cast<size_t>(shared + 2 * per));
    for (int32_t id = 0; id < shared && id < model.hp.vocab_size; ++id) {
        if (script_ok(id)) {
            allowed.push_back(id);
        }
    }
    for (int64_t index = 0; index < n_langs; ++index) {
        const bool first_block = model.hp.first_block_all && index == 0;
        if (index != own && !first_block) {
            continue;
        }
        const int64_t start = shared + index * per;
        for (int64_t i = 0; i < per; ++i) {
            const int64_t id = start + i;
            if (id >= 0 && id < model.hp.vocab_size && script_ok(static_cast<int32_t>(id))) {
                allowed.push_back(static_cast<int32_t>(id));
            }
        }
    }
    return allowed;
}

struct BeamToken {
    int32_t                          id;
    int32_t                          frame;
    std::shared_ptr<const BeamToken> previous;
};

uint64_t extend_hash(uint64_t hash, int32_t token) {
    hash = (hash ^ static_cast<uint64_t>(token)) * 0x9E3779B97F4A7C15ULL;
    return hash ^ (hash >> 32);
}

struct Hypothesis {
    std::shared_ptr<const BeamToken>      last;
    uint64_t                              text  = 0;
    float                                 score = 0.0f;
    std::shared_ptr<const PredictorState> state;
    bool                                  pending = false;  // `state` does not include `last` yet
    int32_t                               symbols = 0;      // tokens on this frame, without a duration head
};

Hypothesis start_hypothesis(DecoderRunner & runner, int32_t blank) {
    auto state = std::make_shared<PredictorState>(runner.reset_state());
    runner.predict_token(*state, blank);
    Hypothesis hypothesis;
    hypothesis.state = std::move(state);
    return hypothesis;
}

// Run the predictor over a token that survived pruning.
void advance(DecoderRunner & runner, Hypothesis & hypothesis) {
    if (hypothesis.pending) {
        auto state = std::make_shared<PredictorState>(*hypothesis.state);
        runner.predict_token(*state, hypothesis.last->id);
        hypothesis.state   = std::move(state);
        hypothesis.pending = false;
    }
}

Hypothesis extend(const Hypothesis & from, int32_t id, int32_t blank, int frame, float score) {
    Hypothesis next = from;
    next.score      = score;
    if (id != blank) {
        next.last    = std::make_shared<BeamToken>(BeamToken{ id, frame, from.last });
        next.text    = extend_hash(from.text, id);
        next.pending = true;
    }
    return next;
}

// Add to a pool, summing the probabilities of hypotheses with the same text.
void push(std::vector<Hypothesis> & pool, Hypothesis candidate) {
    for (auto & other : pool) {
        if (other.text == candidate.text) {
            const float high = std::max(other.score, candidate.score);
            const float low  = std::min(other.score, candidate.score);
            other.score      = high + std::log1p(std::exp(low - high));
            return;
        }
    }
    pool.push_back(std::move(candidate));
}

float log_sum_exp(const std::vector<float> & values) {
    const float high = *std::max_element(values.begin(), values.end());
    double      sum  = 0.0;
    for (const float value : values) {
        sum += std::exp(static_cast<double>(value) - high);
    }
    return high + static_cast<float>(std::log(sum));
}

// Insert into a list kept sorted by descending score. The earlier entry wins a
// tie, and entries past `width` fall off.
template <typename Step> void insert_top(std::vector<Step> & top, const Step & step, size_t width) {
    if (top.size() == width && step.score <= top.back().score) {
        return;
    }
    const auto at = std::find_if(top.begin(), top.end(), [&](const Step & other) { return step.score > other.score; });
    top.insert(at, step);
    if (top.size() > width) {
        top.pop_back();
    }
}

void collect_best(const std::vector<Hypothesis> & done, DecodedResult & out) {
    const auto best = std::max_element(done.begin(), done.end(),
                                       [](const Hypothesis & a, const Hypothesis & b) { return a.score < b.score; });
    if (best == done.end()) {
        return;
    }
    for (auto token = best->last.get(); token != nullptr; token = token->previous.get()) {
        out.tokens.push_back(token->id);
        out.frames.push_back(token->frame);
    }
    std::reverse(out.tokens.begin(), out.tokens.end());
    std::reverse(out.frames.begin(), out.frames.end());
}

// TDT beam search of the author runtime (Model::beam_tdt). Hypotheses wait in
// one bucket per encoder frame. A frame runs in rounds, because zero-duration
// tokens stay on it: each round keeps the best `beams` hypotheses, and each of
// those contributes its best `beams` (token, duration) pairs.
bool decode_beam_tdt(DecoderRunner &            runner,
                     const std::vector<float> & projected,
                     int                        frames,
                     int64_t                    jdim,
                     int32_t                    blank,
                     int                        beams,
                     DecodedResult &            out) {
    struct Step {
        float  score;
        size_t token;
        size_t duration;
    };

    const size_t                         width = static_cast<size_t>(beams);
    std::vector<std::vector<Hypothesis>> buckets(static_cast<size_t>(frames) + 1);  // the last one holds finished text
    const auto                           land = [&](int64_t frame) -> std::vector<Hypothesis> & {
        return buckets[static_cast<size_t>(std::min<int64_t>(frame, frames))];
    };
    buckets.front().push_back(start_hypothesis(runner, blank));
    std::vector<Step> tokens;
    std::vector<Step> steps;
    for (int frame = 0; frame < frames; ++frame) {
        std::vector<Hypothesis> current = std::move(buckets[static_cast<size_t>(frame)]);
        for (int round = 0; round <= kMaxZeroDuration && !current.empty(); ++round) {
            std::stable_sort(current.begin(), current.end(),
                             [](const Hypothesis & a, const Hypothesis & b) { return a.score > b.score; });
            if (current.size() > width) {
                current.erase(current.begin() + beams, current.end());
            }
            std::vector<Hypothesis> stay;
            for (auto & hypothesis : current) {
                advance(runner, hypothesis);
                if (!runner.joint(projected.data() + static_cast<size_t>(frame * jdim), hypothesis.state->projected)) {
                    return false;
                }
                const float token_total    = log_sum_exp(runner.allowed_logits);
                const float duration_total = log_sum_exp(runner.duration_logits);
                tokens.clear();
                for (size_t i = 0; i < runner.allowed.size(); ++i) {
                    insert_top(tokens, { runner.allowed_logits[i] - token_total, i, 0 }, width);
                }
                steps.clear();
                for (const Step & token : tokens) {
                    // A blank always advances: (blank, duration 0) is not a transition.
                    for (size_t d = runner.allowed[token.token] == blank ? 1 : 0; d < runner.duration_logits.size();
                         ++d) {
                        const float duration = runner.duration_logits[d] - duration_total;
                        insert_top(steps, { hypothesis.score + token.score + duration, token.token, d }, width);
                    }
                }
                for (const Step & step : steps) {
                    push(step.duration == 0 ? stay : land(frame + static_cast<int64_t>(step.duration)),
                         extend(hypothesis, runner.allowed[step.token], blank, frame, step.score));
                }
            }
            current = std::move(stay);
        }
        // Still on this frame after the last round: forced on by one.
        for (auto & hypothesis : current) {
            push(land(frame + 1), std::move(hypothesis));
        }
    }
    collect_best(buckets.back(), out);
    return true;
}

// Beam search for packs without a duration head. A token stays on its frame
// and a blank moves on by one, so a frame can emit several tokens (up to
// kMaxSymbolsPerFrame). The author's beam_rnnt is modified_beam_search with
// at most one token per frame; on FLEURS English that drops whole clips and
// costs 0.36 pp WER (8.99% vs 8.63% for the same beam=4), so multi-token per
// frame stays the default here. See docs/porting/families/tinyasr.md (Beam
// search) and reports/wer/2026-12-31-rerun/beam-ablation/.
bool decode_beam_rnnt(DecoderRunner &            runner,
                      const std::vector<float> & projected,
                      int                        frames,
                      int64_t                    jdim,
                      int32_t                    blank,
                      int                        beams,
                      DecodedResult &            out) {
    struct Step {
        float  score;
        size_t token;
    };

    const auto less = [](const Hypothesis & a, const Hypothesis & b) {
        return a.score < b.score;
    };
    const size_t            width = static_cast<size_t>(beams);
    std::vector<Hypothesis> current{ start_hypothesis(runner, blank) };
    std::vector<Step>       steps;
    for (int frame = 0; frame < frames; ++frame) {
        std::vector<Hypothesis> next;
        while (!current.empty()) {
            const auto top        = std::max_element(current.begin(), current.end(), less);
            Hypothesis hypothesis = std::move(*top);
            current.erase(top);
            // Scores only fall, so once `width` finished hypotheses beat the
            // best open one, nothing left on this frame can enter the beam.
            const auto ahead = std::partition(next.begin(), next.end(),
                                              [&](const Hypothesis & other) { return less(hypothesis, other); });
            if (static_cast<size_t>(ahead - next.begin()) >= width) {
                next.erase(ahead, next.end());
                break;
            }
            advance(runner, hypothesis);
            if (!runner.joint(projected.data() + static_cast<size_t>(frame * jdim), hypothesis.state->projected)) {
                return false;
            }
            const float total = log_sum_exp(runner.allowed_logits);
            steps.clear();
            for (size_t i = 0; i < runner.allowed.size(); ++i) {
                insert_top(steps, { runner.allowed_logits[i] - total, i }, width + 1);
            }
            for (const Step & step : steps) {
                const int32_t id        = runner.allowed[step.token];
                Hypothesis    candidate = extend(hypothesis, id, blank, frame, hypothesis.score + step.score);
                const bool    stays     = id != blank && hypothesis.symbols + 1 < kMaxSymbolsPerFrame;
                candidate.symbols       = stays ? hypothesis.symbols + 1 : 0;
                push(stays ? current : next, std::move(candidate));
            }
        }
        current = std::move(next);
    }
    collect_best(current, out);
    return true;
}

}  // namespace

std::string token_text(const std::string & token) {
    if (token.size() < 2 || token.front() != '<' || token.back() != '>') {
        return token;
    }
    const std::string dup = "<dup:";
    if (token.compare(0, dup.size(), dup) == 0) {
        const size_t separator = token.find(':', dup.size());
        if (separator != std::string::npos) {
            return token_text(token.substr(separator + 1, token.size() - separator - 2));
        }
    }
    return {};
}

bool decode_tinyasr(const TinyAsrModel &       model,
                    const std::vector<float> & projected,
                    int                        frames,
                    int32_t                    language,
                    int                        beams,
                    DecodedResult &            out,
                    std::string &              err) {
    out.tokens.clear();
    out.frames.clear();
    const std::vector<int32_t> allowed = allowed_for_language(model, language);
    DecoderRunner              runner(model, allowed, language);
    const int32_t              blank = model.hp.blank_id;
    const int64_t              jdim  = model.hp.joiner_dim;
    const bool ok = model.decoder.has_duration ? decode_beam_tdt(runner, projected, frames, jdim, blank, beams, out) :
                                                 decode_beam_rnnt(runner, projected, frames, jdim, blank, beams, out);
    if (!ok) {
        err = "tinyasr: decoder produced a non-finite score";
        return false;
    }
    size_t kept = 0;
    for (size_t i = 0; i < out.tokens.size(); ++i) {
        if (!model.banned[static_cast<size_t>(out.tokens[i])]) {
            out.tokens[kept] = out.tokens[i];
            out.frames[kept] = out.frames[i];
            ++kept;
        }
    }
    out.tokens.resize(kept);
    out.frames.resize(kept);
    return true;
}

struct TinyAsrStreamDecoder {
    const TinyAsrModel & model;
    std::vector<int32_t> allowed;
    DecoderRunner        runner;
    PredictorState       state;
    int32_t              blank = 0;
    int64_t              time  = 0;
    int32_t              run   = 0;  // tokens in a row that did not advance the frame

    TinyAsrStreamDecoder(const TinyAsrModel & m, int32_t language) :
        model(m),
        allowed(allowed_for_language(m, language)),
        runner(m, allowed, language),
        blank(m.hp.blank_id) {
        state = runner.reset_state();
        runner.predict_token(state, blank);
    }
};

TinyAsrStreamDecoder * tinyasr_stream_decoder_new(const TinyAsrModel & model, int32_t language) {
    return new TinyAsrStreamDecoder(model, language);
}

void tinyasr_stream_decoder_free(TinyAsrStreamDecoder * decoder) {
    delete decoder;
}

bool tinyasr_stream_decoder_feed(TinyAsrStreamDecoder * decoder,
                                 const float *          projected,
                                 int                    frames,
                                 int64_t                frame_offset,
                                 std::vector<int32_t> & tokens,
                                 std::vector<int32_t> & token_frames) {
    if (decoder == nullptr || frames < 0 || (frames > 0 && projected == nullptr)) {
        return false;
    }
    const int64_t jdim = decoder->model.hp.joiner_dim;
    const int64_t end  = frame_offset + frames;
    if (decoder->time < frame_offset) {
        decoder->time = frame_offset;
    }
    while (decoder->time < end) {
        const int64_t local = decoder->time - frame_offset;
        const float * f     = projected + static_cast<size_t>(local) * static_cast<size_t>(jdim);
        if (!decoder->runner.joint(f, decoder->state.projected)) {
            return false;
        }
        int32_t label = -1;
        float   best  = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < decoder->runner.allowed.size(); ++i) {
            const float score = decoder->runner.allowed_logits[i];
            if (score > best) {
                best  = score;
                label = decoder->runner.allowed[i];
            }
        }
        // A blank always advances, so its duration is chosen among 1, 2, ...
        const auto & durations = decoder->runner.duration_logits;
        const bool   is_blank  = label == decoder->blank;
        int64_t      duration  = is_blank ? 1 : 0;
        for (size_t i = static_cast<size_t>(duration) + 1; i < durations.size(); ++i) {
            if (durations[i] > durations[static_cast<size_t>(duration)]) {
                duration = static_cast<int64_t>(i);
            }
        }
        if (is_blank) {
            decoder->run = 0;
        } else {
            // The end-of-utterance token advances the predictor but is not text.
            if (label < 0 || label >= static_cast<int32_t>(decoder->model.banned.size()) ||
                !decoder->model.banned[static_cast<size_t>(label)]) {
                tokens.push_back(label);
                token_frames.push_back(static_cast<int32_t>(decoder->time));
            }
            decoder->runner.predict_token(decoder->state, label);
            const int32_t limit = decoder->model.decoder.has_duration ? kMaxZeroDuration : kGreedyMaxPerFrame;
            decoder->run        = duration == 0 ? decoder->run + 1 : 0;
            if (decoder->run >= limit) {
                duration     = 1;
                decoder->run = 0;
            }
        }
        decoder->time += duration;
    }
    return true;
}

namespace {

bool cp_is_alnum(uint32_t cp) {
    const auto flags = transcribe::unicode::flags_from_cpt(cp);
    return flags.is_letter() || flags.is_number();
}

// Bytes of the leading run of non-alphanumeric codepoints (author text::balance_quotes edge).
size_t edge_front_bytes(const std::string & text) {
    size_t offset = 0;
    while (offset < text.size()) {
        const size_t start = offset;
        uint32_t     cp    = 0;
        try {
            cp = transcribe::unicode::cpt_from_utf8(text, offset);
        } catch (const std::exception &) {
            return text.size();
        }
        if (cp_is_alnum(cp)) {
            return start;
        }
    }
    return text.size();
}

// Bytes of the trailing run of non-alphanumeric codepoints.
size_t edge_back_bytes(const std::string & text) {
    size_t offset   = 0;
    size_t last_end = 0;
    while (offset < text.size()) {
        uint32_t cp = 0;
        try {
            cp = transcribe::unicode::cpt_from_utf8(text, offset);
        } catch (const std::exception &) {
            break;
        }
        if (cp_is_alnum(cp)) {
            last_end = offset;
        }
    }
    return text.size() - last_end;
}

std::string replace_all(std::string text, const std::string & from, const std::string & to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
    return text;
}

// Author text::balance_quotes: fix quote direction from position first, then
// drop unmatched marks and empty words.
std::vector<std::string> balance_quotes(std::vector<std::string> words) {
    const std::string left  = "\xC2\xAB";
    const std::string right = "\xC2\xBB";
    for (auto & word : words) {
        const size_t prefix = edge_front_bytes(word);
        word                = replace_all(word.substr(0, prefix), right, left) + word.substr(prefix);
        const size_t suffix = word.size() - edge_back_bytes(word);
        word                = word.substr(0, suffix) + replace_all(word.substr(suffix), left, right);
    }
    std::vector<size_t> open;
    for (size_t i = 0; i < words.size(); ++i) {
        std::string kept;
        size_t      offset = 0;
        while (offset < words[i].size()) {
            const size_t start = offset;
            uint32_t     cp    = 0;
            try {
                cp = transcribe::unicode::cpt_from_utf8(words[i], offset);
            } catch (const std::exception &) {
                kept.append(words[i], start, words[i].size() - start);
                break;
            }
            if (cp == 0xAB) {
                open.push_back(i);
                kept.append(words[i], start, offset - start);
            } else if (cp == 0xBB) {
                if (!open.empty()) {
                    open.pop_back();
                    kept.append(words[i], start, offset - start);
                }
            } else {
                kept.append(words[i], start, offset - start);
            }
        }
        words[i] = std::move(kept);
    }
    for (const size_t i : open) {
        const size_t at = words[i].rfind(left);
        if (at != std::string::npos) {
            words[i].erase(at, left.size());
        }
    }
    words.erase(std::remove_if(words.begin(), words.end(), [](const std::string & w) { return w.empty(); }),
                words.end());
    return words;
}

}  // namespace

std::string decode_tinyasr_text(const TinyAsrModel & model, const std::vector<int32_t> & tokens) {
    constexpr int32_t        kEouToken = 12;
    const std::string        marker    = "\xE2\x96\x81";
    std::vector<std::string> words;
    for (const int32_t id : tokens) {
        if (id < 0 || id >= static_cast<int32_t>(model.token_piece.size()) || id == kEouToken) {
            continue;
        }
        const std::string & piece = model.token_piece[static_cast<size_t>(id)];
        if (!words.empty() && piece.compare(0, marker.size(), marker) != 0) {
            words.back() += piece;
        } else {
            std::string word = piece;
            for (size_t at = word.find(marker); at != std::string::npos; at = word.find(marker, at)) {
                word.erase(at, marker.size());
            }
            words.push_back(std::move(word));
        }
    }
    words.erase(std::remove_if(words.begin(), words.end(), [](const std::string & w) { return w.empty(); }),
                words.end());
    words = balance_quotes(std::move(words));
    std::string text;
    for (const std::string & word : words) {
        if (!text.empty()) {
            text += ' ';
        }
        text += word;
    }
    return text;
}

}  // namespace transcribe::tinyasr
