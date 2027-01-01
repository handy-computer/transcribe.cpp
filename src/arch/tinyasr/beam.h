// beam.h - EXPERIMENTAL offline beam search shared by both TinyASR decoders.
//
// Ported to C++ from Model::beam_tdt and Model::beam_rnnt in src/model.rs of
// https://github.com/dkaraush/tinyasr (Apache-2.0, commit caecfc07), without
// their context biasing; see THIRD-PARTY-LICENSES.md. Their beam_rnnt is a
// port of icefall's modified_beam_search.
#pragma once

#include "decoder.h"
#include "transcribe-batch-util.h"
#include "transcribe-session.h"
#include "transcribe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace transcribe::tinyasr {

// Rounds of zero-duration tokens a hypothesis may add on one frame after the
// first before it is moved on by one frame (TDT_MAX_SYM there). This
// allows one token more per frame than greedy search, which caps at five.
constexpr int k_beam_max_symbols = 5;

// Threads for the beam's matrix products. Greedy search stays on one thread.
inline int beam_threads(const transcribe_session * session) {
#if TRANSCRIBE_HAS_BLAS
    (void) session;
    return 1;  // the products go to BLAS, which does its own threading
#else
    if (!session) {
        return 1;
    }
    return std::min(session->n_threads > 0 ? session->n_threads : default_n_threads(), 8);
#endif
}

struct BeamSpec {
    int                          frames    = 0;
    int                          width     = 1;
    int                          durations = 0;  // 0: no duration head (RNN-T, one token per frame at most)
    int                          blank     = 0;
    int64_t                      offset_ms = 0;
    const std::vector<int32_t> * allowed   = nullptr;  // token ids the language may emit, blank included
    transcribe_session *         session   = nullptr;  // abort polling only
};

// State is the predictor state. It is copied once per token sequence: a
// sequence already reached by another hypothesis is looked up, not recomputed.
// Both callbacks take a batch of at most spec.width states.
//   score(frame, states, n, tokens, durations): for each states[h], write the
//     joiner's raw token logits (one per entry of spec.allowed) to tokens[h]
//     and its duration logits to durations[h].
//   advance(states, tokens, n): feed states[h] the emitted token tokens[h].
template <class State, class Score, class Advance>
transcribe_status beam_search(const BeamSpec &         spec,
                              State                    initial,
                              Score &&                 score,
                              Advance &&               advance,
                              std::vector<int32_t> &   ids,
                              std::vector<TokenTime> & times) {
    // One per token sequence some hypothesis still holds or extended from one.
    struct Node {
        State                                                  state;
        std::vector<std::pair<int32_t, std::shared_ptr<Node>>> next;
    };

    struct Hyp {
        std::shared_ptr<Node>  node;
        float                  logp = 0.0f;  // of the text: all its alignments added
        float                  path = 0.0f;  // of the one alignment `times` describes
        std::vector<int32_t>   ids;
        std::vector<TokenTime> times;
        bool                   pending = false;  // node is still the one before ids.back()
    };

    ids.clear();
    times.clear();
    if (spec.frames <= 0) {
        return TRANSCRIBE_OK;
    }

    const std::vector<int32_t> & allowed = *spec.allowed;
    const int                    width   = std::max(1, spec.width);

    // Hypotheses with the same tokens are one: add their probabilities and
    // keep the times of the likelier alignment. (That runtime keeps the first
    // to arrive, which only changes times.)
    auto merge = [](std::vector<Hyp> & list, Hyp && hyp) {
        for (Hyp & other : list) {
            if (other.ids == hyp.ids) {
                const float hi = std::max(other.logp, hyp.logp);
                const float lo = std::min(other.logp, hyp.logp);
                other.logp     = hi + std::log1p(std::exp(lo - hi));
                if (hyp.path > other.path) {
                    other.path  = hyp.path;
                    other.times = std::move(hyp.times);
                }
                return;
            }
        }
        list.push_back(std::move(hyp));
    };
    // Move pending hypotheses to the node of their last token, feeding the
    // predictor in one batch for the sequences not seen before.
    std::vector<State *> advancing;
    std::vector<int32_t> advancing_tokens;
    auto                 catch_up = [&](std::vector<Hyp> & list) {
        advancing.clear();
        advancing_tokens.clear();
        for (Hyp & hyp : list) {
            if (!hyp.pending) {
                continue;
            }
            const int32_t         token = hyp.ids.back();
            std::shared_ptr<Node> child;
            for (const auto & [id, node] : hyp.node->next) {
                if (id == token) {
                    child = node;
                    break;
                }
            }
            if (!child) {
                child = std::make_shared<Node>(Node{ hyp.node->state, {} });
                hyp.node->next.emplace_back(token, child);
                advancing.push_back(&child->state);
                advancing_tokens.push_back(token);
            }
            hyp.node    = std::move(child);
            hyp.pending = false;
        }
        if (!advancing.empty()) {
            advance(advancing.data(), advancing_tokens.data(), static_cast<int>(advancing.size()));
        }
    };
    auto emit = [&](Hyp & hyp, int token, int frame, int span) {
        const int64_t t0 = spec.offset_ms + static_cast<int64_t>(frame) * k_frame_ms;
        hyp.ids.push_back(token);
        hyp.times.push_back({ t0, t0 + static_cast<int64_t>(span) * k_frame_ms });
        hyp.pending = true;
    };
    auto log_softmax = [](float * values, size_t size) {
        const float best = *std::max_element(values, values + size);
        float       sum  = 0.0f;
        for (size_t i = 0; i < size; ++i) {
            sum += std::exp(values[i] - best);
        }
        const float norm = best + std::log(sum);
        for (size_t i = 0; i < size; ++i) {
            values[i] -= norm;
        }
    };

    struct Cand {
        float score;
        int   hyp;
        int   token;  // index into allowed
        int   span;
    };

    // Keep the `width` highest scores in descending order; equal scores keep
    // the order they arrived in.
    std::vector<Cand> cand;
    cand.reserve(static_cast<size_t>(width) + 1);
    auto offer = [&](const Cand & c) {
        if (static_cast<int>(cand.size()) >= width && !(c.score > cand.back().score)) {
            return;
        }
        auto pos = cand.begin();
        while (pos != cand.end() && !(c.score > pos->score)) {
            ++pos;
        }
        cand.insert(pos, c);
        if (static_cast<int>(cand.size()) > width) {
            cand.pop_back();
        }
    };

    // Rows of logits for one batch of hypotheses.
    const size_t               vocab     = allowed.size();
    const size_t               durations = static_cast<size_t>(spec.durations);
    std::vector<float>         token_rows(vocab * static_cast<size_t>(width));
    std::vector<float>         span_rows(durations * static_cast<size_t>(width));
    std::vector<float *>       tokens(static_cast<size_t>(width));
    std::vector<float *>       spans(static_cast<size_t>(width));
    std::vector<const State *> states;
    states.reserve(static_cast<size_t>(width));
    for (size_t h = 0; h < static_cast<size_t>(width); ++h) {
        tokens[h] = token_rows.data() + h * vocab;
        spans[h]  = span_rows.data() + h * durations;
    }
    auto score_all = [&](int frame, const std::vector<Hyp> & list) {
        states.clear();
        for (const Hyp & hyp : list) {
            states.push_back(&hyp.node->state);
        }
        score(frame, states.data(), static_cast<int>(states.size()), tokens.data(), spans.data());
    };

    Hyp start;
    start.node = std::make_shared<Node>(Node{ std::move(initial), {} });

    std::vector<Hyp> done;
    if (spec.durations == 0) {
        // RNN-T: the best (hypothesis, token) pairs of each frame survive.
        std::vector<Hyp> hyps;
        hyps.push_back(std::move(start));
        for (int frame = 0; frame < spec.frames; ++frame) {
            if (spec.session && spec.session->poll_abort()) {
                return TRANSCRIBE_ERR_ABORTED;
            }
            cand.clear();
            score_all(frame, hyps);
            for (int h = 0; h < static_cast<int>(hyps.size()); ++h) {
                float * row = tokens[static_cast<size_t>(h)];
                log_softmax(row, vocab);
                for (int k = 0; k < static_cast<int>(vocab); ++k) {
                    offer({ hyps[static_cast<size_t>(h)].logp + row[k], h, k, 1 });
                }
            }
            std::vector<Hyp> next;
            next.reserve(cand.size());
            for (const Cand & c : cand) {
                Hyp hyp = hyps[static_cast<size_t>(c.hyp)];
                hyp.path += c.score - hyp.logp;
                hyp.logp      = c.score;
                const int tok = allowed[static_cast<size_t>(c.token)];
                if (tok != spec.blank) {
                    emit(hyp, tok, frame, c.span);
                }
                merge(next, std::move(hyp));
            }
            catch_up(next);
            hyps = std::move(next);
        }
        done = std::move(hyps);
    } else {
        // TDT: a (token, duration) pair moves the hypothesis `duration`
        // frames ahead; each frame holds the hypotheses that arrived there.
        std::vector<std::vector<Hyp>> buckets(static_cast<size_t>(spec.frames));
        buckets[0].push_back(std::move(start));
        std::vector<std::pair<float, int>> top;
        top.reserve(static_cast<size_t>(width) + 1);
        for (int frame = 0; frame < spec.frames; ++frame) {
            if (spec.session && spec.session->poll_abort()) {
                return TRANSCRIBE_ERR_ABORTED;
            }
            std::vector<Hyp> cur = std::move(buckets[static_cast<size_t>(frame)]);
            for (int round = 0; round <= k_beam_max_symbols && !cur.empty(); ++round) {
                const size_t keep = std::min(static_cast<size_t>(width), cur.size());
                for (size_t j = 0; j < keep; ++j) {
                    size_t best = j;
                    for (size_t m = j + 1; m < cur.size(); ++m) {
                        if (cur[m].logp > cur[best].logp) {
                            best = m;
                        }
                    }
                    std::swap(cur[j], cur[best]);
                }
                cur.resize(keep);
                catch_up(cur);          // survivors only
                score_all(frame, cur);
                std::vector<Hyp> stay;  // zero duration: same frame, next round
                for (size_t h = 0; h < cur.size(); ++h) {
                    const Hyp & hyp = cur[h];
                    log_softmax(tokens[h], vocab);
                    log_softmax(spans[h], durations);
                    // This hypothesis' best `width` tokens, then its best
                    // `width` (token, duration) pairs among those.
                    const int kk = std::min(width, static_cast<int>(vocab));
                    top.clear();
                    for (int k = 0; k < static_cast<int>(vocab); ++k) {
                        const float v = tokens[h][k];
                        if (static_cast<int>(top.size()) >= kk && !(v > top.back().first)) {
                            continue;
                        }
                        auto pos = top.begin();
                        while (pos != top.end() && !(v > pos->first)) {
                            ++pos;
                        }
                        top.insert(pos, { v, k });
                        if (static_cast<int>(top.size()) > kk) {
                            top.pop_back();
                        }
                    }
                    cand.clear();
                    for (const auto & [logp, k] : top) {
                        const bool blank = allowed[static_cast<size_t>(k)] == spec.blank;
                        for (int d = blank ? 1 : 0; d < spec.durations; ++d) {
                            offer({ hyp.logp + logp + spans[h][d], 0, k, d });
                        }
                    }
                    for (const Cand & c : cand) {
                        Hyp next = hyp;
                        next.path += c.score - hyp.logp;
                        next.logp     = c.score;
                        const int tok = allowed[static_cast<size_t>(c.token)];
                        if (tok != spec.blank) {
                            emit(next, tok, frame, c.span);
                        }
                        if (c.span == 0) {
                            merge(stay, std::move(next));
                        } else if (frame + c.span >= spec.frames) {
                            merge(done, std::move(next));
                        } else {
                            merge(buckets[static_cast<size_t>(frame + c.span)], std::move(next));
                        }
                    }
                }
                cur = std::move(stay);
            }
            catch_up(cur);
            for (Hyp & hyp : cur) {  // out of rounds: force one frame on
                if (frame + 1 >= spec.frames) {
                    merge(done, std::move(hyp));
                } else {
                    merge(buckets[static_cast<size_t>(frame + 1)], std::move(hyp));
                }
            }
        }
    }

    // Highest total log-probability, without length normalisation.
    Hyp * best = nullptr;
    for (Hyp & hyp : done) {
        if (!best || hyp.logp >= best->logp) {
            best = &hyp;
        }
    }
    if (best) {
        ids   = std::move(best->ids);
        times = std::move(best->times);
    }
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::tinyasr
