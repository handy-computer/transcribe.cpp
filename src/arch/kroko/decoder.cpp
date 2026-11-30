// arch/kroko/decoder.cpp - predictor/joiner forward and RNN-T decode modes.
#include "decoder.h"

#include "transcribe-debug.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace transcribe::kroko {
namespace {

constexpr int kBlank   = 0;
constexpr int kUnknown = 2;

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

uint64_t state_key(int prev2, int prev) {
    return (uint64_t(uint32_t(prev2 + 1)) << 32) | uint64_t(uint32_t(prev + 1));
}

std::vector<float> log_softmax(const std::vector<float> & x) {
    std::vector<float> out(x.size());
    float              max = *std::max_element(x.begin(), x.end());
    double             sum = 0.0;
    for (float v : x) {
        sum += std::exp(double(v - max));
    }
    const float offset = max + float(std::log(sum));
    for (size_t i = 0; i < x.size(); ++i) {
        out[i] = x[i] - offset;
    }
    return out;
}

float log_add(float a, float b) {
    const float lowest = std::numeric_limits<float>::lowest();
    if (a == lowest) {
        return b;
    }
    if (b == lowest) {
        return a;
    }
    const float hi = std::max(a, b);
    const float lo = std::min(a, b);
    return hi + float(std::log1p(std::exp(double(lo - hi))));
}

struct Hypothesis {
    float              score       = std::numeric_limits<float>::lowest();
    int                prev2       = -1;
    int                prev        = kBlank;
    int                boost_state = transcribe::PhraseBoost::root;
    std::vector<int>   tokens;
    std::vector<float> confidences;
};

void sort_hypotheses(std::vector<Hypothesis> & hyps, size_t keep) {
    std::sort(hyps.begin(), hyps.end(), [](const Hypothesis & a, const Hypothesis & b) { return a.score > b.score; });
    if (hyps.size() > keep) {
        hyps.resize(keep);
    }
}

// RNN-T paths that reduce to the same token sequence are one hypothesis;
// combine their log probabilities with log-sum-exp, as the upstream
// modified-beam-search decoder does.
void merge_hypotheses(std::vector<Hypothesis> & hyps) {
    std::map<std::vector<int>, Hypothesis> merged;
    for (auto & h : hyps) {
        auto it = merged.find(h.tokens);
        if (it == merged.end()) {
            merged.emplace(h.tokens, std::move(h));
            continue;
        }
        Hypothesis & kept = it->second;
        if (h.score > kept.score) {
            kept.confidences = std::move(h.confidences);
        }
        kept.score = log_add(kept.score, h.score);
    }
    hyps.clear();
    hyps.reserve(merged.size());
    for (auto & entry : merged) {
        hyps.push_back(std::move(entry.second));
    }
}

// The upstream decoder ranks by log_prob divided by the hypothesis length,
// where length counts the two initial context slots as well as the tokens.
float normalized_score(const Hypothesis & h) {
    const size_t length = std::max<size_t>(1, h.tokens.size() + 2);
    return h.score / float(length);
}

void as_result(const std::vector<Hypothesis> & hyps, int nbest, DecodeResult & out) {
    out = {};
    if (hyps.empty()) {
        return;
    }
    std::vector<Hypothesis> ranked = hyps;
    std::sort(ranked.begin(), ranked.end(),
              [](const Hypothesis & a, const Hypothesis & b) { return normalized_score(a) > normalized_score(b); });
    out.tokens         = ranked.front().tokens;
    out.confidences    = ranked.front().confidences;
    const size_t limit = std::min<size_t>(size_t(std::max(1, nbest)), ranked.size());
    for (size_t i = 0; i < limit; ++i) {
        out.nbest.push_back(ranked[i].tokens);
    }
}

void dump_nbest(const DecodeResult & result) {
    const char * dir = std::getenv("TRANSCRIBE_DUMP_DIR");
    if (dir == nullptr || *dir == '\0' || result.nbest.empty()) {
        return;
    }
    char path[512];
    std::snprintf(path, sizeof(path), "%s/decode.nbest.txt", dir);
    FILE * f = std::fopen(path, "wb");
    if (f == nullptr) {
        return;
    }
    for (size_t h = 0; h < result.nbest.size(); ++h) {
        std::fprintf(f, "hyp %zu:", h);
        for (int id : result.nbest[h]) {
            std::fprintf(f, " %d", id);
        }
        std::fprintf(f, "\n");
    }
    for (float c : result.confidences) {
        std::fprintf(f, "conf %.6f\n", std::exp(double(c)));
    }
    std::fclose(f);
}

}  // namespace

transcribe_status decode_rnnt_greedy(const Model &                   m,
                                     const float *                   enc_out,
                                     int                             T_enc,
                                     int                             d_enc,
                                     Session &                       session,
                                     DecodeResult &                  out,
                                     const transcribe::PhraseBoost * boost,
                                     bool                            dump) {
    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0 || d_enc != m.hp.encoder_out_dim) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    Hypothesis         hyp;
    std::vector<float> dec = predictor(m, hyp.prev2, hyp.prev);
    std::vector<float> boosted;
    for (int f = 0; f < T_enc; ++f) {
        if (session.poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        const float * ef     = enc_out + size_t(f) * size_t(d_enc);
        auto          logits = joiner(m, ef, dec);
        if (f == 0 && dump) {
            const long long pred_shape[]   = { m.hp.joiner_dim };
            const long long joiner_shape[] = { m.hp.vocab_size };
            debug::dump_host_f32("pred.out", dec.data(), dec.size(), pred_shape, 1, "decoder");
            debug::dump_host_f32("joiner.logits", logits.data(), logits.size(), joiner_shape, 1, "decoder");
        }
        if (boost != nullptr && !boost->empty()) {
            boosted = logits;
            boost->apply(hyp.boost_state, boosted.data(), int(boosted.size()), kBlank);
            logits.swap(boosted);
        }
        const auto probs = log_softmax(logits);
        const int  tok   = int(std::max_element(probs.begin(), probs.end()) - probs.begin());
        hyp.score        = log_add(hyp.score, probs[size_t(tok)]);
        if (tok != kBlank && tok != kUnknown) {
            hyp.tokens.push_back(tok);
            hyp.confidences.push_back(probs[size_t(tok)]);
            if (boost != nullptr && !boost->empty()) {
                hyp.boost_state = boost->next(hyp.boost_state, tok);
            }
            hyp.prev2 = hyp.prev;
            hyp.prev  = tok;
            dec       = predictor(m, hyp.prev2, hyp.prev);
        }
    }
    std::vector<Hypothesis> hyps;
    hyps.push_back(std::move(hyp));
    as_result(hyps, 1, out);
    if (dump) {
        dump_nbest(out);
    }
    return TRANSCRIBE_OK;
}

namespace {

std::vector<Hypothesis> expand(const Model &                                      m,
                               const float *                                      ef,
                               const std::vector<Hypothesis> &                    hyps,
                               const transcribe::PhraseBoost *                    boost,
                               std::unordered_map<uint64_t, std::vector<float>> & cache) {
    std::vector<Hypothesis> next;
    next.reserve(hyps.size() * 2);
    for (const Hypothesis & h : hyps) {
        const uint64_t key = state_key(h.prev2, h.prev);
        auto           it  = cache.find(key);
        if (it == cache.end()) {
            const auto dec = predictor(m, h.prev2, h.prev);
            it             = cache.emplace(key, log_softmax(joiner(m, ef, dec))).first;
        }
        const auto & probs = it->second;
        Hypothesis   blank = h;
        blank.score += probs[size_t(kBlank)];
        next.push_back(std::move(blank));
        for (int tok = 1; tok < int(probs.size()); ++tok) {
            if (tok == kUnknown) {
                continue;
            }
            Hypothesis cand  = h;
            float      delta = probs[size_t(tok)];
            if (boost != nullptr && !boost->empty()) {
                delta += boost->delta(h.boost_state, tok);
                cand.boost_state = boost->next(h.boost_state, tok);
            }
            cand.score += delta;
            cand.tokens.push_back(tok);
            cand.confidences.push_back(delta);
            cand.prev2 = h.prev;
            cand.prev  = tok;
            next.push_back(std::move(cand));
        }
    }
    return next;
}

transcribe_status decode_beam(const Model &                   m,
                              const float *                   enc_out,
                              int                             T_enc,
                              int                             d_enc,
                              int                             beam,
                              int                             nbest,
                              Session &                       session,
                              DecodeResult &                  out,
                              const transcribe::PhraseBoost * boost,
                              bool                            dump,
                              bool                            merge_first) {
    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0 || d_enc != m.hp.encoder_out_dim) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    std::vector<Hypothesis> hyps(1);
    hyps.front().score = 0.0F;
    const size_t keep  = size_t(std::max(1, beam));
    for (int f = 0; f < T_enc; ++f) {
        if (session.poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        const float *                                    ef = enc_out + size_t(f) * size_t(d_enc);
        std::unordered_map<uint64_t, std::vector<float>> cache;
        auto                                             next = expand(m, ef, hyps, boost, cache);
        if (merge_first) {
            merge_hypotheses(next);
            sort_hypotheses(next, keep);
        } else {
            sort_hypotheses(next, keep);
            merge_hypotheses(next);
            sort_hypotheses(next, keep);
        }
        hyps.swap(next);
    }
    as_result(hyps, nbest, out);
    if (dump) {
        dump_nbest(out);
    }
    return TRANSCRIBE_OK;
}

}  // namespace

transcribe_status decode_rnnt_modified_beam(const Model &                   m,
                                            const float *                   enc_out,
                                            int                             T_enc,
                                            int                             d_enc,
                                            int                             beam,
                                            int                             nbest,
                                            Session &                       session,
                                            DecodeResult &                  out,
                                            const transcribe::PhraseBoost * boost,
                                            bool                            dump) {
    return decode_beam(m, enc_out, T_enc, d_enc, beam, nbest, session, out, boost, dump, false);
}

transcribe_status decode_rnnt_prefix_beam(const Model &                   m,
                                          const float *                   enc_out,
                                          int                             T_enc,
                                          int                             d_enc,
                                          int                             beam,
                                          int                             nbest,
                                          Session &                       session,
                                          DecodeResult &                  out,
                                          const transcribe::PhraseBoost * boost,
                                          bool                            dump) {
    return decode_beam(m, enc_out, T_enc, d_enc, beam, nbest, session, out, boost, dump, true);
}

}  // namespace transcribe::kroko
