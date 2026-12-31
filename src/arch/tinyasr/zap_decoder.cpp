#include "zap_decoder.h"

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
#include <cstdint>
#include <unordered_set>
#include <utility>

namespace transcribe::tinyasr {

namespace {

constexpr int durations = 5;

void linear(const float * matrix, const float * bias, const float * x, float * y, int in_dim, int out_dim) {
#if TRANSCRIBE_HAS_BLAS
    if (bias) {
        std::copy_n(bias, out_dim, y);
    }
    cblas_sgemv(CblasRowMajor, CblasNoTrans, out_dim, in_dim, 1.0f, matrix, in_dim, x, 1, bias ? 1.0f : 0.0f, y, 1);
#else
    for (int i = 0; i < out_dim; ++i) {
        // Independent sums keep this vectorizable without fast-math.
        float         sums[8] = {};
        const float * row     = matrix + static_cast<size_t>(i) * in_dim;
        int           j       = 0;
        for (; j + 8 <= in_dim; j += 8) {
            for (int k = 0; k < 8; ++k) {
                sums[k] += row[j + k] * x[j + k];
            }
        }
        float value = bias ? bias[i] : 0.0f;
        for (float sum : sums) {
            value += sum;
        }
        for (; j < in_dim; ++j) {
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

void predictor_step(const ZapHostWeights & hw, int lang, ZapDecodeState & st) {
    const int dim     = k_zap_decoder_dim;
    const int context = hw.context;
    const int k1      = hw.k1;
    const int k2      = hw.dec_conv2_k;
    const int h1_len  = context - k1 + 1;

    // Embed 6-slot window; negative slots are zero vectors (zero left padding).
    std::vector<float> emb(static_cast<size_t>(context) * dim, 0.0f);
    for (int i = 0; i < context; ++i) {
        const int id = st.window[i];
        if (id >= 0 && id < hw.vocab) {
            const float * src = hw.embedding + static_cast<size_t>(id) * dim;
            std::copy_n(src, dim, emb.data() + static_cast<size_t>(i) * dim);
        }
    }

    if (context > 1) {
        // grouped conv1d groups=dim/4, in/group=4, out/group=4
        const int          groups = dim / 4;
        std::vector<float> h1(static_cast<size_t>(h1_len) * dim, 0.0f);
        for (int t = 0; t < h1_len; ++t) {
            for (int o = 0; o < dim; ++o) {
                const int gbase        = (o / (dim / groups)) * (dim / groups);
                const int in_per_group = 4;
                float     sum          = 0.0f;
                for (int tap = 0; tap < k1; ++tap) {
                    const float * e = emb.data() + static_cast<size_t>(t + tap) * dim;
                    for (int j = 0; j < in_per_group; ++j) {
                        const int c = gbase + j;
                        sum += e[c] * hw.conv[(static_cast<size_t>(o) * in_per_group + j) * k1 + tap];
                    }
                }
                h1[static_cast<size_t>(t) * dim + o] = std::max(0.0f, sum);
            }
        }
        float dec[512] = {};
        if (k2 > 1) {
            const int          align_t = k2 - 1;
            const int          c2_len  = h1_len - k2 + 1;
            std::vector<float> c2(static_cast<size_t>(c2_len) * dim, 0.0f);
            for (int t = 0; t < c2_len; ++t) {
                for (int o = 0; o < dim; ++o) {
                    float sum = hw.conv2_dw_b[o];
                    for (int tap = 0; tap < k2; ++tap) {
                        sum += h1[static_cast<size_t>(t + tap) * dim + o] *
                               hw.conv2_dw_w[(static_cast<size_t>(o) * k2) + tap];
                    }
                    c2[static_cast<size_t>(t) * dim + o] = sum;
                }
            }
            float in_out[512];
            linear(hw.conv2_in_w, hw.conv2_in_b, c2.data(), in_out, dim, dim);
            float v[256], g[256];
            std::copy_n(in_out, 256, v);
            std::copy_n(in_out + 256, 256, g);
            float act[256];
            for (int i = 0; i < 256; ++i) {
                act[i] = v[i] * (g[i] * sigmoid(g[i]));
            }
            float out2[512];
            linear(hw.conv2_out_w, nullptr, act, out2, dim / 2, dim);
            const float * aligned = h1.data() + static_cast<size_t>(align_t) * dim;
            for (int i = 0; i < dim; ++i) {
                dec[i] = aligned[i] + hw.conv2_gate * out2[i];
            }
        } else {
            // k1 == context, h1_len == 1
            std::copy_n(h1.data(), dim, dec);
        }
        std::copy_n(dec, dim, st.dec_out);
    } else {
        // context_size == 1: embedding only
        std::copy_n(emb.data(), dim, st.dec_out);
    }

    if (hw.lang_dec_w) {
        const float * ld = hw.lang_dec_w + static_cast<size_t>(lang) * dim;
        for (int i = 0; i < dim; ++i) {
            st.dec_out[i] += ld[i];
        }
    }
    linear(hw.dec_proj_w, hw.dec_proj_b, st.dec_out, st.dec_proj, dim, dim);
}

bool token_allowed(const ZapConfig & cfg, int lang, int id) {
    if (id < 0 || id >= cfg.vocab) {
        return false;
    }
    if (cfg.lang_size == 0) {
        return true;
    }
    if (id < cfg.shared) {
        return true;
    }
    const int block = cfg.active_lang_blocks == 1 ? 0 : lang;
    const int lo    = cfg.shared + block * cfg.lang_size;
    const int hi    = lo + cfg.lang_size;
    return id >= lo && id < hi;
}

std::vector<uint32_t> utf8_codepoints(const std::string & s) {
    std::vector<uint32_t> out;
    size_t                i = 0;
    while (i < s.size()) {
        const unsigned char c  = static_cast<unsigned char>(s[i]);
        uint32_t            cp = 0;
        size_t              n  = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            n  = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            n  = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            n  = 4;
        } else {
            cp = 0xFFFD;
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

}  // namespace

void zap_build_allowed_masks(const ZapConfig & cfg, const Tokenizer & tok, std::vector<std::vector<uint8_t>> & out) {
    out.assign(static_cast<size_t>(cfg.n_langs), std::vector<uint8_t>(static_cast<size_t>(cfg.vocab), 0));
    for (int r = 0; r < cfg.n_langs; ++r) {
        for (int id = 0; id < cfg.vocab; ++id) {
            out[static_cast<size_t>(r)][static_cast<size_t>(id)] = token_allowed(cfg, r, id) ? 1 : 0;
        }
    }
    if (cfg.own.empty()) {
        return;
    }
    std::vector<std::unordered_set<uint32_t>> own_sets(static_cast<size_t>(cfg.n_langs));
    for (int r = 0; r < cfg.n_langs && r < static_cast<int>(cfg.own.size()); ++r) {
        for (uint32_t cp : utf8_codepoints(cfg.own[static_cast<size_t>(r)])) {
            own_sets[static_cast<size_t>(r)].insert(cp);
        }
    }
    for (int r = 0; r < cfg.n_langs; ++r) {
        std::unordered_set<uint32_t> forbid;
        for (int j = 0; j < cfg.n_langs; ++j) {
            if (j == r) {
                continue;
            }
            for (uint32_t cp : own_sets[static_cast<size_t>(j)]) {
                if (own_sets[static_cast<size_t>(r)].find(cp) == own_sets[static_cast<size_t>(r)].end()) {
                    forbid.insert(cp);
                }
            }
        }
        if (forbid.empty()) {
            continue;
        }
        for (int tid = 32; tid < cfg.vocab; ++tid) {
            if (!out[static_cast<size_t>(r)][static_cast<size_t>(tid)]) {
                continue;
            }
            for (uint32_t cp : utf8_codepoints(tok.token(tid))) {
                if (forbid.find(cp) != forbid.end()) {
                    out[static_cast<size_t>(r)][static_cast<size_t>(tid)] = 0;
                    break;
                }
            }
        }
    }
}

transcribe_status zap_prepare_decoder(const Weights &   w,
                                      const ZapConfig & cfg,
                                      const Tokenizer & tok,
                                      ZapHostWeights &  hw) {
    hw             = ZapHostWeights{};
    hw.vocab       = cfg.vocab;
    hw.context     = cfg.context;
    hw.dec_conv2_k = cfg.dec_conv2_k;
    hw.k1          = cfg.dec_conv2_k > 1 ? cfg.context - cfg.dec_conv2_k + 1 : cfg.context;
    hw.embedding   = w.host("decoder.embedding.weight");
    hw.conv        = w.host("decoder.conv.weight");
    hw.conv2_dw_w  = w.host("decoder.conv2_dw.weight");
    hw.conv2_dw_b  = w.host("decoder.conv2_dw.bias");
    hw.conv2_in_w  = w.host("decoder.conv2_in.weight");
    hw.conv2_in_b  = w.host("decoder.conv2_in.bias");
    hw.conv2_out_w = w.host("decoder.conv2_out.weight");
    hw.conv2_gate  = *w.host("decoder.conv2_gate.g");
    hw.enc_proj_w  = w.host("joiner.encoder_proj.weight");
    hw.enc_proj_b  = w.host("joiner.encoder_proj.bias");
    hw.dec_proj_w  = w.host("joiner.decoder_proj.weight");
    hw.dec_proj_b  = w.host("joiner.decoder_proj.bias");
    hw.out_w       = w.host("joiner.output_linear.weight");
    hw.out_b       = w.host("joiner.output_linear.bias");
    hw.dur_w       = w.host("joiner.duration_linear.weight");
    hw.dur_b       = w.host("joiner.duration_linear.bias");
    hw.lang_dec_w  = w.host("lang_dec.weight");
    zap_build_allowed_masks(cfg, tok, hw.allowed_masks);
    return TRANSCRIBE_OK;
}

void zap_decode_state_init(const ZapConfig & cfg, int lang, ZapDecodeState & st) {
    st = ZapDecodeState{};
    // Reference greedy starts from a window of `context` blank tokens
    // (matches scripts/lib/tinyasr_reference.py).
    for (int i = 0; i < k_zap_max_context; ++i) {
        st.window[i] = cfg.blank;
    }
    (void) lang;
}

transcribe_status zap_decode_chunk(const ZapConfig &        cfg,
                                   const ZapHostWeights &   hw,
                                   const float *            encoded,
                                   int                      frames,
                                   int                      lang,
                                   transcribe_session *     session,
                                   ZapDecodeState &         st,
                                   std::vector<int32_t> &   ids,
                                   std::vector<TokenTime> & times) {
    if (!st.started) {
        predictor_step(hw, lang, st);
        st.started = true;
    }
    const int            dim = k_zap_decoder_dim;
    float                acoustic[512];
    float                joint[512];
    float                duration[durations];
    int                  repeats = 0;
    int                  frame   = st.skip;
    std::vector<int32_t> allowed;
    allowed.reserve(static_cast<size_t>(cfg.vocab));
    if (!hw.allowed_masks.empty() && lang >= 0 && lang < static_cast<int>(hw.allowed_masks.size())) {
        for (int id = 0; id < cfg.vocab; ++id) {
            if (hw.allowed_masks[static_cast<size_t>(lang)][static_cast<size_t>(id)]) {
                allowed.push_back(id);
            }
        }
    } else {
        for (int id = 0; id < cfg.vocab; ++id) {
            if (token_allowed(cfg, lang, id)) {
                allowed.push_back(id);
            }
        }
    }
    // Allowed ids form a few contiguous blocks: score each with one product.
    std::vector<std::pair<int, int>> runs;
    for (int id : allowed) {
        if (!runs.empty() && runs.back().second == id) {
            ++runs.back().second;
        } else {
            runs.emplace_back(id, id + 1);
        }
    }
    std::vector<float> scores(static_cast<size_t>(cfg.vocab));
    while (frame < frames) {
        if (session && session->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        linear(hw.enc_proj_w, hw.enc_proj_b, encoded + static_cast<size_t>(frame) * dim, acoustic, dim, dim);
        for (int i = 0; i < dim; ++i) {
            joint[i] = std::tanh(acoustic[i] + st.dec_proj[i]);
        }
        int   best_id  = 0;
        float best_val = -1e30f;
        for (const auto & [begin, end] : runs) {
            linear(hw.out_w + static_cast<size_t>(begin) * dim, hw.out_b ? hw.out_b + begin : nullptr, joint,
                   scores.data() + begin, dim, end - begin);
            for (int id = begin; id < end; ++id) {
                if (scores[static_cast<size_t>(id)] > best_val) {
                    best_val = scores[static_cast<size_t>(id)];
                    best_id  = id;
                }
            }
        }
        linear(hw.dur_w, hw.dur_b, joint, duration, dim, durations);
        if (!st.dumped_probe && session && debug::enabled()) {
            dump_row("dec.token_emb", hw.embedding + static_cast<size_t>(cfg.blank) * dim, dim);
            dump_row("dec.out_before_head", st.dec_out, dim);
            std::vector<float> logits(static_cast<size_t>(cfg.vocab));
            for (int id = 0; id < cfg.vocab; ++id) {
                const float * row = hw.out_w + static_cast<size_t>(id) * dim;
                float         v   = hw.out_b ? hw.out_b[id] : 0.0f;
                for (int i = 0; i < dim; ++i) {
                    v += row[i] * joint[i];
                }
                logits[static_cast<size_t>(id)] = v;
            }
            dump_row("dec.logits_raw", logits.data(), cfg.vocab);
            dump_row("dec.duration", duration, durations);
            st.dumped_probe = true;
        }
        const int start = best_id == cfg.blank ? 1 : 0;
        int       step  = start;
        for (int i = start + 1; i < durations; ++i) {
            if (duration[i] > duration[step]) {
                step = i;
            }
        }
        if (best_id != cfg.blank) {
            const int64_t t0 = st.time_ms + static_cast<int64_t>(frame) * k_frame_ms;
            times.push_back({ t0, t0 + static_cast<int64_t>(step) * k_frame_ms });
            ids.push_back(best_id);
            for (int i = 0; i + 1 < hw.context; ++i) {
                st.window[i] = st.window[i + 1];
            }
            st.window[hw.context - 1] = best_id;
            predictor_step(hw, lang, st);
        }
        if (step == 0 && ++repeats == 5) {
            step = 1;
        }
        if (step > 0) {
            frame += step;
            repeats = 0;
        }
    }
    st.skip = frame - frames;
    st.time_ms += static_cast<int64_t>(frames) * k_frame_ms;
    return TRANSCRIBE_OK;
}

transcribe_status zap_decode(const ZapConfig &        cfg,
                             const ZapHostWeights &   hw,
                             const float *            encoded,
                             int                      frames,
                             int                      lang,
                             transcribe_session *     session,
                             int64_t                  offset_ms,
                             std::vector<int32_t> &   ids,
                             std::vector<TokenTime> & times) {
    ids.clear();
    times.clear();
    ZapDecodeState st;
    zap_decode_state_init(cfg, lang, st);
    st.time_ms = offset_ms;
    return zap_decode_chunk(cfg, hw, encoded, frames, lang, session, st, ids, times);
}

std::string zap_render(const Tokenizer & tokenizer, const std::vector<int32_t> & ids) {
    std::vector<int> pieces;
    for (int id : ids) {
        if (id < 3 || id == 12) {  // specials + EOU marker
            continue;
        }
        pieces.push_back(id);
    }
    std::string  text  = tokenizer.decode(pieces.data(), static_cast<int>(pieces.size()));
    const size_t start = text.find_first_not_of(' ');
    return start == std::string::npos ? std::string() : text.substr(start, text.find_last_not_of(' ') - start + 1);
}

}  // namespace transcribe::tinyasr
