// arch/tinyasr/decoder.cpp - host TDT transducer decoder.
//
// The predictor is a grouped convolution over the previous two token
// embeddings; larger packs also add a gated LSTM branch, a duration head, and
// an optional decoder language embedding. Without a duration head a token
// stays at its frame and a blank leaves it; with one, both beam and greedy
// decoding pick from {0, 1, 2, 3, 4} frames.
//
// Decoder layout, beam search and text cleanup follow audio.cpp's TinyASR
// implementation (https://github.com/0xShug0/audio.cpp, Copyright 2026
// ShugoAI LLC, Apache-2.0). The upstream TinyASR sources were also consulted
// while porting; this is not a clean-room implementation.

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

#include "uppercase.inc"

constexpr int64_t kContextGroups      = 128;
constexpr int32_t kMaxSymbolsPerFrame = 10;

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

std::string trim_ascii(const std::string & input) {
    size_t begin = 0;
    size_t end   = input.size();
    auto   space = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    };
    while (begin < end && space(input[begin])) {
        ++begin;
    }
    while (end > begin && space(input[end - 1])) {
        --end;
    }
    return input.substr(begin, end - begin);
}

void erase_all(std::string & text, const char * piece) {
    const std::string pattern(piece);
    for (size_t at = text.find(pattern); at != std::string::npos; at = text.find(pattern, at)) {
        text.erase(at, pattern.size());
    }
}

size_t count_piece(const std::string & text, const char * piece) {
    const std::string pattern(piece);
    size_t            result = 0;
    for (size_t at = text.find(pattern); at != std::string::npos; at = text.find(pattern, at + pattern.size())) {
        ++result;
    }
    return result;
}

const TinyAsrUpperEntry * find_uppercase(uint32_t cp) {
    const auto * begin = kTinyAsrUppercase;
    const auto * end   = begin + sizeof(kTinyAsrUppercase) / sizeof(kTinyAsrUppercase[0]);
    const auto * it    = std::lower_bound(
        begin, end, cp, [](const TinyAsrUpperEntry & entry, uint32_t value) { return entry.cp < value; });
    return it != end && it->cp == cp ? it : nullptr;
}

bool has_letter_or_number(const std::string & text) {
    try {
        for (const uint32_t cp : transcribe::unicode::cpts_from_utf8(text)) {
            const auto flags = transcribe::unicode::flags_from_cpt(cp);
            if (flags.is_letter() || flags.is_number()) {
                return true;
            }
        }
    } catch (const std::exception &) {
        return false;
    }
    return false;
}

std::string uppercase_initial(const std::string & text) {
    if (text.empty()) {
        return text;
    }
    size_t   offset = 0;
    uint32_t cp     = 0;
    try {
        cp = transcribe::unicode::cpt_from_utf8(text, offset);
    } catch (const std::exception &) {
        return text;
    }
    const TinyAsrUpperEntry * entry = find_uppercase(cp);
    if (entry == nullptr) {
        return text;
    }
    std::string out;
    out.reserve(text.size());
    for (uint8_t i = 0; i < entry->len; ++i) {
        out += transcribe::unicode::cpt_to_utf8(entry->upper[i]);
    }
    out.append(text.begin() + static_cast<std::ptrdiff_t>(offset), text.end());
    return out;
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

    int32_t duration_at(size_t index) const { return model.decoder.has_duration ? static_cast<int32_t>(index) : 0; }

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
            const int64_t width      = model.hp.zapformer ? 4 : dim / kContextGroups;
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
        if (!model.banned[static_cast<size_t>(id)] && script_ok(id)) {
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
            if (id >= 0 && id < model.hp.vocab_size && !model.banned[static_cast<size_t>(id)] &&
                script_ok(static_cast<int32_t>(id))) {
                allowed.push_back(static_cast<int32_t>(id));
            }
        }
    }
    return allowed;
}

bool decode_greedy(const TinyAsrModel &       model,
                   DecoderRunner &            runner,
                   const std::vector<float> & projected,
                   int                        frames,
                   int32_t                    blank,
                   DecodedResult &            out) {
    const int64_t  jdim  = model.hp.joiner_dim;
    PredictorState state = runner.reset_state();
    runner.predict_token(state, blank);

    int64_t time            = 0;
    int64_t last_label_time = -1;
    int64_t labels_at_time  = 0;
    while (time < frames) {
        const float * frame = projected.data() + static_cast<size_t>(time * jdim);
        if (!runner.joint(frame, state.projected)) {
            return false;
        }
        int32_t label = -1;
        float   best  = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < runner.allowed.size(); ++i) {
            const float score = runner.allowed_logits[i];
            if (score > best) {
                best  = score;
                label = runner.allowed[i];
            }
        }
        size_t best_duration       = 0;
        float  best_duration_score = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < runner.duration_logits.size(); ++i) {
            if (runner.duration_logits[i] > best_duration_score) {
                best_duration_score = runner.duration_logits[i];
                best_duration       = i;
            }
        }
        int64_t duration = runner.duration_at(best_duration);
        if (label == blank) {
            if (duration == 0) {
                duration = 1;
            }
            time += duration;
            continue;
        }
        out.tokens.push_back(label);
        out.frames.push_back(static_cast<int32_t>(time));
        runner.predict_token(state, label);
        if (time == last_label_time) {
            ++labels_at_time;
        } else {
            last_label_time = time;
            labels_at_time  = 1;
        }
        time += duration;
        if (labels_at_time >= kMaxSymbolsPerFrame && time == last_label_time) {
            ++time;
        }
    }
    return true;
}

// Beam search ported from audio.cpp runtime/model decoder: beam over
// (token, duration) pairs; without duration head every non-blank has
// duration 0 and blank advances one frame.
bool decode_beam(const TinyAsrModel &       model,
                 DecoderRunner &            runner,
                 const std::vector<float> & projected,
                 int                        frames,
                 int32_t                    blank,
                 int                        beams,
                 DecodedResult &            out) {
    struct Token {
        int32_t                      id;
        int32_t                      frame;
        int32_t                      duration;
        std::shared_ptr<const Token> previous;
    };

    struct Prediction {
        std::shared_ptr<const Prediction> before;
        int32_t                           token     = 0;
        bool                              has_state = false;
        PredictorState                    state;
    };

    struct Hypothesis {
        std::shared_ptr<const Token> last;
        uint64_t                     text_hash = 0;
        double                       score     = 0.0;
        int64_t                      frame     = 0;
        int64_t                      symbols   = 0;
        std::shared_ptr<Prediction>  prediction;
    };

    auto predict_for = [&](const Hypothesis & hypothesis) -> const PredictorState & {
        auto & prediction = *hypothesis.prediction;
        if (!prediction.has_state) {
            PredictorState state = prediction.before->state;
            runner.predict_token(state, prediction.token);
            prediction.state     = std::move(state);
            prediction.has_state = true;
            prediction.before.reset();
        }
        return prediction.state;
    };
    auto better = [](const Hypothesis & a, const Hypothesis & b) {
        return a.score > b.score;
    };
    auto merge = [&](std::vector<Hypothesis> & pool, Hypothesis candidate) {
        for (auto & other : pool) {
            if (other.frame == candidate.frame && other.text_hash == candidate.text_hash) {
                const double high = std::max(other.score, candidate.score);
                const double low  = std::min(other.score, candidate.score);
                if (better(candidate, other)) {
                    other = std::move(candidate);
                }
                other.score = high + std::log1p(std::exp(low - high));
                return;
            }
        }
        pool.push_back(std::move(candidate));
    };
    auto extend_hash = [](uint64_t hash, int32_t token) {
        hash = (hash ^ static_cast<uint64_t>(token)) * 0x9E3779B97F4A7C15ULL;
        return hash ^ (hash >> 32);
    };

    PredictorState start = runner.reset_state();
    runner.predict_token(start, blank);
    std::vector<Hypothesis> beam(1);
    beam.front().prediction = std::make_shared<Prediction>(Prediction{ nullptr, start.token, true, start });
    // Top token candidates, kept sorted by (score desc, id desc) exactly as
    // std::partial_sort over the full list did, without building or sorting a
    // full candidate vector on every joint step. The author's beam_tdt keeps
    // the top `beam` tokens; beam_rnnt has no token prefilter, so keep the
    // existing beams+1 approximation there.
    const size_t top_limit  = static_cast<size_t>(model.decoder.has_duration ? beams : beams + 1);
    std::vector<std::pair<float, int32_t>> top_tokens;
    top_tokens.reserve(top_limit);
    const size_t  top_count   = std::min(runner.allowed.size(), top_limit);
    const int64_t jdim        = model.hp.joiner_dim;
    auto          pair_better = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return a.first > b.first || (a.first == b.first && a.second > b.second);
    };

    while (true) {
        int64_t frame = frames;
        for (const auto & hypothesis : beam) {
            frame = std::min(frame, hypothesis.frame);
        }
        if (frame == frames) {
            break;
        }
        const auto active_end =
            std::stable_partition(beam.begin(), beam.end(), [&](const Hypothesis & h) { return h.frame == frame; });
        std::vector<Hypothesis> active(std::make_move_iterator(beam.begin()), std::make_move_iterator(active_end));
        beam.erase(beam.begin(), active_end);
        while (!active.empty()) {
            const auto top        = std::min_element(active.begin(), active.end(), better);
            Hypothesis hypothesis = std::move(*top);
            active.erase(top);
            const auto ahead = std::partition(beam.begin(), beam.end(),
                                              [&](const Hypothesis & other) { return better(other, hypothesis); });
            if (ahead - beam.begin() >= beams) {
                beam.erase(ahead, beam.end());
                break;
            }
            if (!runner.joint(projected.data() + static_cast<size_t>(frame * jdim),
                              predict_for(hypothesis).projected)) {
                return false;
            }
            double max_score = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < runner.allowed.size(); ++i) {
                max_score = std::max(max_score, static_cast<double>(runner.allowed_logits[i]));
            }
            top_tokens.clear();
            double sum = 0.0;
            for (size_t i = 0; i < runner.allowed.size(); ++i) {
                const float score = runner.allowed_logits[i];
                sum += std::exp(static_cast<double>(score) - max_score);
                const std::pair<float, int32_t> candidate{ score, runner.allowed[i] };
                if (top_tokens.size() < top_count) {
                    size_t at = top_tokens.size();
                    top_tokens.push_back(candidate);
                    while (at > 0 && pair_better(top_tokens[at], top_tokens[at - 1])) {
                        std::swap(top_tokens[at], top_tokens[at - 1]);
                        --at;
                    }
                } else if (top_count > 0 && pair_better(candidate, top_tokens[top_count - 1])) {
                    size_t at      = top_count - 1;
                    top_tokens[at] = candidate;
                    while (at > 0 && pair_better(top_tokens[at], top_tokens[at - 1])) {
                        std::swap(top_tokens[at], top_tokens[at - 1]);
                        --at;
                    }
                }
            }
            const double token_total  = max_score + std::log(sum);
            double       duration_max = -std::numeric_limits<double>::infinity();
            for (const float score : runner.duration_logits) {
                duration_max = std::max(duration_max, static_cast<double>(score));
            }
            double duration_sum = 0.0;
            for (const float score : runner.duration_logits) {
                duration_sum += std::exp(static_cast<double>(score) - duration_max);
            }
            const double duration_total = duration_max + std::log(duration_sum);
            for (const auto & token : top_tokens) {
                const auto prediction =
                    token.second == blank ?
                        hypothesis.prediction :
                        std::make_shared<Prediction>(Prediction{ hypothesis.prediction, token.second, false, {} });
                for (size_t duration_index = 0; duration_index < runner.duration_logits.size(); ++duration_index) {
                    Hypothesis candidate = hypothesis;
                    candidate.score += static_cast<double>(token.first) - token_total +
                                       static_cast<double>(runner.duration_logits[duration_index]) - duration_total;
                    int64_t step = runner.duration_at(duration_index);
                    if (token.second == blank) {
                        // beam_tdt skips (blank, duration 0): it is not a valid
                        // TDT transition. Without this skip, forcing step=1
                        // merges the d=0 and d=1 scores into the same frame
                        // and double-counts the blank transition.
                        if (model.decoder.has_duration && step == 0) {
                            continue;
                        }
                        step = std::max<int64_t>(step, 1);
                    } else {
                        candidate.last = std::make_shared<Token>(
                            Token{ token.second, static_cast<int32_t>(frame), 0, hypothesis.last });
                        candidate.text_hash  = extend_hash(hypothesis.text_hash, token.second);
                        candidate.prediction = prediction;
                        if (step == 0 && hypothesis.symbols + 1 == kMaxSymbolsPerFrame) {
                            step = 1;
                        }
                    }
                    candidate.symbols = step == 0 ? hypothesis.symbols + 1 : 0;
                    candidate.frame   = std::min<int64_t>(frame + step, frames);
                    merge(step == 0 ? active : beam, std::move(candidate));
                }
            }
        }
    }
    auto best = std::min_element(beam.begin(), beam.end(), better);
    if (best == beam.end()) {
        return false;
    }
    for (auto token = best->last.get(); token != nullptr; token = token->previous.get()) {
        out.tokens.push_back(token->id);
        out.frames.push_back(token->frame);
    }
    std::reverse(out.tokens.begin(), out.tokens.end());
    std::reverse(out.frames.begin(), out.frames.end());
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
    const bool                 ok    = beams > 1 ? decode_beam(model, runner, projected, frames, blank, beams, out) :
                                                   decode_greedy(model, runner, projected, frames, blank, out);
    if (!ok) {
        err = "tinyasr: decoder produced a non-finite score";
        return false;
    }
    return true;
}

struct TinyAsrStreamDecoder {
    const TinyAsrModel & model;
    std::vector<int32_t> allowed;
    DecoderRunner        runner;
    PredictorState       state;
    int32_t              blank           = 0;
    int64_t              time            = 0;
    int64_t              last_label_time = -1;
    int64_t              labels_at_time  = 0;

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
        size_t best_duration       = 0;
        float  best_duration_score = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < decoder->runner.duration_logits.size(); ++i) {
            if (decoder->runner.duration_logits[i] > best_duration_score) {
                best_duration_score = decoder->runner.duration_logits[i];
                best_duration       = i;
            }
        }
        int64_t duration = decoder->runner.duration_at(best_duration);
        if (label == decoder->blank) {
            if (duration == 0) {
                duration = 1;
            }
            decoder->time += duration;
            continue;
        }
        tokens.push_back(label);
        token_frames.push_back(static_cast<int32_t>(decoder->time));
        decoder->runner.predict_token(decoder->state, label);
        if (decoder->time == decoder->last_label_time) {
            ++decoder->labels_at_time;
        } else {
            decoder->last_label_time = decoder->time;
            decoder->labels_at_time  = 1;
        }
        decoder->time += duration;
        if (decoder->labels_at_time >= kMaxSymbolsPerFrame && decoder->time == decoder->last_label_time) {
            ++decoder->time;
        }
    }
    return true;
}

std::string decode_tinyasr_text(const TinyAsrModel & model, const std::vector<int32_t> & tokens) {
    std::string text;
    for (const int32_t id : tokens) {
        if (id >= 0 && id < static_cast<int32_t>(model.token_piece.size())) {
            text += model.token_piece[static_cast<size_t>(id)];
        }
    }
    const std::string marker = "\xE2\x96\x81";
    for (size_t at = text.find(marker); at != std::string::npos; at = text.find(marker, at + 1)) {
        text.replace(at, marker.size(), " ");
    }
    // Reference finish_segment cleanup: no straight quotes, balanced guillemets,
    // trim trailing soft punctuation.
    erase_all(text, "\"");
    const std::string left  = "\xC2\xAB";
    const std::string right = "\xC2\xBB";
    if (count_piece(text, left.c_str()) != count_piece(text, right.c_str())) {
        erase_all(text, left.c_str());
        erase_all(text, right.c_str());
    }
    text                    = trim_ascii(text);
    const char * trailing[] = { " ", ",", ":", ";", "\xE2\x80\x94", "-" };
    for (bool changed = true; changed;) {
        changed = false;
        for (const char * piece : trailing) {
            const size_t n = std::strlen(piece);
            if (text.size() >= n && text.compare(text.size() - n, n, piece) == 0) {
                text.resize(text.size() - n);
                changed = true;
            }
        }
    }
    if (!has_letter_or_number(text)) {
        return {};
    }
    return uppercase_initial(text);
}

}  // namespace transcribe::tinyasr
