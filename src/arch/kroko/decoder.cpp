// arch/kroko/decoder.cpp - predictor/joiner forward and greedy RNN-T decode.
#include "decoder.h"

#include "transcribe-debug.h"

#include <algorithm>
#include <cmath>

namespace transcribe::kroko {
namespace {

std::vector<float> predictor(const Model & m, int a, int b) {
    const Tensor &      emb                = m.w.at("pred.decoder.embedding.weight");
    const long long     D                  = emb.ne[0];
    const Tensor &      cw                 = m.w.at("pred.decoder.conv.weight");
    constexpr long long channels_per_group = 4;
    constexpr long long context_size       = 2;
    const int           ids[context_size]  = { a, b };
    std::vector<float>  conv(size_t(D), 0.0F);
    for (long long o = 0; o < D; ++o) {
        const long long group_start = (o / channels_per_group) * channels_per_group;
        double          sum         = 0.0;
        for (long long i = 0; i < channels_per_group; ++i) {
            for (long long k = 0; k < context_size; ++k) {
                const int token = ids[k];
                if (token >= 0) {
                    sum += double(emb[size_t(token * D + group_start + i)]) *
                           double(cw[size_t((o * channels_per_group + i) * context_size + k)]);
                }
            }
        }
        conv[size_t(o)] = float(std::max(0.0, sum));
    }
    const Tensor &     pw = m.w.at("pred.decoder_proj.weight");
    const Tensor &     pb = m.w.at("pred.decoder_proj.bias");
    long long          O  = (long long) pb.size();
    std::vector<float> out(size_t(O), 0.0F);
    // ONNX Gemm transB=1: out[o] = sum_i conv[i]*W[o,i] + b[o].
    for (long long o = 0; o < O; ++o) {
        double s = 0.0;
        for (long long i = 0; i < D; ++i) {
            s += double(conv[size_t(i)]) * double(pw[size_t(o * D + i)]);
        }
        out[size_t(o)] = float(s + pb[size_t(o)]);
    }
    return out;
}

std::vector<float> joiner(const Model & m, const float * enc, const std::vector<float> & dec) {
    const Tensor &     w = m.w.at("joint.output_linear.weight");
    const Tensor &     b = m.w.at("joint.output_linear.bias");
    long long          V = (long long) b.size();
    long long          D = (long long) dec.size();
    std::vector<float> logits(static_cast<size_t>(V));
    std::vector<float> hidden(static_cast<size_t>(D));
    for (long long i = 0; i < D; ++i) {
        hidden[size_t(i)] = std::tanh(enc[i] + dec[size_t(i)]);
    }
    for (long long v = 0; v < V; ++v) {
        double s = 0.0;
        for (long long i = 0; i < D; ++i) {
            s += double(hidden[size_t(i)]) * double(w[size_t(v * D + i)]);
        }
        logits[size_t(v)] = float(s + b[size_t(v)]);
    }
    return logits;
}

}  // namespace

std::vector<int> greedy_decode(const Model &              m,
                               const std::vector<float> & enc,
                               long long                  frames,
                               Session &                  session,
                               bool                       dump) {
    std::vector<int> out;
    constexpr int    blank   = 0;
    constexpr int    unknown = 2;
    int              prev2   = -1;
    int              prev    = blank;
    auto             dec     = predictor(m, prev2, prev);
    for (long long f = 0; f < frames; ++f) {
        if (session.poll_abort()) {
            return {};
        }
        const float * ef     = enc.data() + f * (size_t) m.hp.encoder_out_dim;
        const auto    logits = joiner(m, ef, dec);
        if (f == 0 && dump) {
            const long long pred_shape[]   = { m.hp.joiner_dim };
            const long long joiner_shape[] = { m.hp.vocab_size };
            debug::dump_host_f32("pred.out", dec.data(), dec.size(), pred_shape, 1, "decoder");
            debug::dump_host_f32("joiner.logits", logits.data(), logits.size(), joiner_shape, 1, "decoder");
        }
        const int tok = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (tok != blank && tok != unknown) {
            out.push_back(tok);
            prev2 = prev;
            prev  = tok;
            dec   = predictor(m, prev2, prev);
        }
    }
    return out;
}

}  // namespace transcribe::kroko
