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

namespace transcribe::tinyasr {
namespace {

constexpr int dim       = DecoderState::dim;
constexpr int shared    = 32;
constexpr int block     = 1024;
constexpr int durations = 5;

// All matrices here have 512 columns, including both halves of the recurrent transform.
void linear(const float * matrix, const float * bias, const float * x, float * y, int rows) {
#if TRANSCRIBE_HAS_BLAS
    if (bias) {
        std::copy_n(bias, rows, y);
    }
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, dim, 1.0f, matrix, dim, x, 1, bias ? 1.0f : 0.0f, y, 1);
#else
    for (int i = 0; i < rows; ++i) {
        // Independent sums keep this vectorizable without fast-math.
        float sums[8] = {};
        for (int j = 0; j < dim; j += 8) {
            for (int k = 0; k < 8; ++k) {
                sums[k] += matrix[i * dim + j + k] * x[j + k];
            }
        }
        float value = bias ? bias[i] : 0.0f;
        for (float sum : sums) {
            value += sum;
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

void advance(const Weights & w, DecoderState & state, int token, bool dump) {
    const float * embeddings = w.host("decoder.embedding.weight");
    const float * previous   = embeddings + state.last_token * dim;
    const float * current    = embeddings + token * dim;
    float         gates[4 * dim], recurrent[4 * dim];
    linear(w.host("decoder.lstm.weight_ih_l0"), w.host("decoder.lstm.bias_ih_l0"), current, gates, 4 * dim);
    linear(w.host("decoder.lstm.weight_hh_l0"), w.host("decoder.lstm.bias_hh_l0"), state.hidden, recurrent, 4 * dim);
    for (int i = 0; i < 4 * dim; ++i) {
        gates[i] += recurrent[i];
    }
    // PyTorch LSTM gate order is input, forget, candidate, output.
    for (int i = 0; i < dim; ++i) {
        state.cell[i]   = sigmoid(gates[dim + i]) * state.cell[i] + sigmoid(gates[i]) * std::tanh(gates[2 * dim + i]);
        state.hidden[i] = sigmoid(gates[3 * dim + i]) * std::tanh(state.cell[i]);
    }

    float prediction[dim];
    linear(w.host("decoder.lstm_proj.weight"), nullptr, state.hidden, prediction, dim);
    const float   gate   = *w.host("decoder.lstm_gate_m.g");
    const float * kernel = w.host("decoder.conv.weight");
    // Grouped convolution [out, 4, 2] over the last two embeddings.
    for (int i = 0; i < dim; ++i) {
        float value = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const int channel = (i / 4) * 4 + j;
            value += kernel[i * 8 + 2 * j] * previous[channel];
            value += kernel[i * 8 + 2 * j + 1] * current[channel];
        }
        prediction[i] = std::max(0.0f, value) + gate * prediction[i];
    }
    if (dump) {
        dump_row("dec.token_emb", current, dim);
        dump_row("dec.out_before_head", prediction, dim);
    }
    linear(w.host("joiner.decoder_proj.weight"), w.host("joiner.decoder_proj.bias"), prediction, state.projected, dim);
    state.last_token = token;
}

int best_token(const Weights & w, const float * joint, int language, bool dump) {
    // All languages admit shared punctuation and English. Russian follows
    // English directly; Ukrainian skips the Russian block. Compute masked
    // rows only for the first-step raw logit dump.
    const float * matrix = w.host("joiner.output_linear.weight");
    const float * bias   = w.host("joiner.output_linear.bias");
    const int     prefix = shared + (language == 1 ? 2 : 1) * block;
    float         logits[k_vocab];
    linear(matrix, bias, joint, logits, dump ? k_vocab : prefix);
    if (dump) {
        dump_row("dec.logits_raw", logits, k_vocab);
    }
    const float * best = std::max_element(logits, logits + prefix);
    if (language == 2) {
        constexpr int start = shared + 2 * block;
        if (!dump) {
            linear(matrix + start * dim, bias + start, joint, logits + start, block);
        }
        const float * own = std::max_element(logits + start, logits + k_vocab);
        if (*own > *best) {
            best = own;
        }
    }
    return static_cast<int>(best - logits);
}

}  // namespace

transcribe_status decode(const Weights &        w,
                         const float *          encoded,
                         int                    frames,
                         int                    language,
                         transcribe_session *   session,
                         std::vector<int32_t> & ids) {
    ids.clear();
    DecoderState state;
    return decode_chunk(w, encoded, frames, language, session, state, ids);
}

transcribe_status decode_chunk(const Weights &        w,
                               const float *          encoded,
                               int                    frames,
                               int                    language,
                               transcribe_session *   session,
                               DecoderState &         state,
                               std::vector<int32_t> & ids) {
    float acoustic[dim], joint[dim], duration[durations];
    int   repeats = 0;
    int   frame   = state.skip;
    while (frame < frames) {
        if (session && session->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        const bool dump = !state.started && session && debug::enabled();
        if (!state.started) {
            // Start the convolution at [blank, blank], but feed the LSTM only once.
            advance(w, state, 0, dump);
            state.started = true;
        }
        if (repeats == 0) {
            linear(w.host("joiner.encoder_proj.weight"), w.host("joiner.encoder_proj.bias"),
                   encoded + static_cast<size_t>(frame) * dim, acoustic, dim);
        }
        for (int i = 0; i < dim; ++i) {
            joint[i] = std::tanh(acoustic[i] + state.projected[i]);
        }
        const int token = best_token(w, joint, language, dump);
        linear(w.host("joiner.duration_linear.weight"), w.host("joiner.duration_linear.bias"), joint, duration,
               durations);
        if (dump) {
            dump_row("dec.duration", duration, durations);
        }

        // Blank must choose among positive durations. Force progress after
        // five consecutive zero-duration symbols on one frame.
        if (token != 0) {
            ids.push_back(token);
            advance(w, state, token, false);
        }
        int step = static_cast<int>(std::max_element(duration + (token == 0), duration + durations) - duration);
        if (step == 0 && ++repeats == 5) {
            step = 1;
        }
        if (step > 0) {
            frame += step;
            repeats = 0;
        }
    }
    state.skip = frame - frames;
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
