// arch/tinyasr/zapformer.cpp - Zapformer encoder graph for TinyASR packs.
//
// Follows the official tinyasr Zapformer reference: a Swash ConvNeXt
// front-end, four relative-position Transformer stacks with causal depthwise
// convolutions and cumulative sequence normalisation, and a final output
// downsample. Activations are [channels, frames] F32 matrices.
//
// Ported from the official tinyasr implementation (Apache-2.0) and audio.cpp's
// TinyASR port; the upstream sources were consulted, so this is not a
// clean-room implementation.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "tinyasr.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transcribe::tinyasr {
namespace {

struct ZapBuildResult {
    ggml_tensor *              embed_out = nullptr;
    std::vector<ggml_tensor *> stages;
    ggml_tensor *              values    = nullptr;
    ggml_tensor *              projected = nullptr;
};

struct ZapBuilder {
    TinyAsrModel &         model;
    TinyAsrSession &       session;
    ggml_context *         ctx = nullptr;
    const TinyAsrHParams & hp;
    const float *          language     = nullptr;
    bool                   streaming    = false;
    int32_t                stream_chunk = 0;
    int32_t                stream_left  = 0;

    ZapBuilder(TinyAsrModel &   m,
               TinyAsrSession & s,
               ggml_context *   c,
               const float *    lang,
               bool             stream = false,
               int32_t          chunk  = 0,
               int32_t          left   = 0) :
        model(m),
        session(s),
        ctx(c),
        hp(m.hp),
        language(lang),
        streaming(stream),
        stream_chunk(chunk),
        stream_left(left) {}

    ggml_tensor * tensor(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(model.ctx_meta, name.c_str());
        if (t == nullptr) {
            throw std::runtime_error("tinyasr: missing tensor " + name);
        }
        return t;
    }

    const std::vector<float> & host(const std::string & name) const {
        const auto it = model.host.find(name);
        if (it == model.host.end()) {
            throw std::runtime_error("tinyasr: missing host constant " + name);
        }
        return it->second;
    }

    float scalar(const std::string & name) const {
        const auto & values = host(name);
        if (values.empty()) {
            throw std::runtime_error("tinyasr: empty scalar " + name);
        }
        return values[0];
    }

    ggml_tensor * constant2d(int64_t ne0, int64_t ne1, std::vector<float> values) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_input(t);
        session.constants.push_back({ t, std::move(values) });
        return t;
    }

    ggml_tensor * linear(ggml_tensor * x, const std::string & prefix) {
        ggml_tensor * weight = tensor(prefix + ".weight");
        ggml_tensor * bias   = tensor(prefix + ".bias");
        return ggml_add(ctx, ggml_mul_mat(ctx, weight, x), bias);
    }

    ggml_tensor * linear_no_bias(ggml_tensor * x, const std::string & prefix) {
        return ggml_mul_mat(ctx, tensor(prefix + ".weight"), x);
    }

    ggml_tensor * swash(ggml_tensor * x) {
        auto positive = ggml_softplus(ctx, ggml_scale_bias(ctx, x, 4.0f, -1.0f));
        auto scaled   = ggml_scale(ctx, positive, 0.25f);
        auto residual = ggml_scale(ctx, x, -0.08f);
        auto sum      = ggml_add(ctx, scaled, residual);
        return ggml_scale_bias(ctx, sum, 1.0f, -0.07831542f);
    }

    ggml_tensor * rms_norm(ggml_tensor * x, const std::string & prefix) {
        const float scale = scalar(prefix + ".scale");
        const float eps   = scalar(prefix + ".eps");
        const float eps2  = std::max(eps * eps, 1e-12f);
        return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps2), scale);
    }

    ggml_tensor * repeat_2d(ggml_tensor * v, int64_t channels, int64_t frames) {
        return ggml_repeat_4d(ctx, v, channels, frames, 1, 1);
    }

    ggml_tensor * lower_tri(int64_t n) {
        std::vector<float> values(static_cast<size_t>(n * n), 0.0f);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t k = 0; k <= i; ++k) {
                values[static_cast<size_t>(i * n + k)] = 1.0f;
            }
        }
        return constant2d(n, n, std::move(values));
    }

    ggml_tensor * cumsum_time(ggml_tensor * x, ggml_tensor * lower) {
        auto transposed = ggml_cont(ctx, ggml_transpose(ctx, x));  // [frames, channels]
        auto summed     = ggml_mul_mat(ctx, lower, transposed);    // [frames, channels]
        return ggml_cont(ctx, ggml_transpose(ctx, summed));        // [channels, frames]
    }

    ggml_tensor * causal_seq_norm(ggml_tensor *       x,
                                  int64_t             dim,
                                  int64_t             frames,
                                  const std::string & prefix,
                                  ggml_tensor *       lower) {
        const float scale          = scalar(prefix + ".scale");
        const float offset         = scalar(prefix + ".offset");
        const float ballast_rms    = scalar(prefix + ".ballast_rms");
        const float ballast_frames = 100.0f * std::fabs(scalar(prefix + ".ballast_frames"));
        const float ballast_sum    = ballast_frames * ballast_rms * ballast_rms;

        auto squared = ggml_sqr(ctx, x);
        auto sums    = ggml_scale(ctx, ggml_sum_rows(ctx, squared), 1.0f / static_cast<float>(dim));  // [1, frames]
        auto as_col  = ggml_reshape_2d(ctx, sums, frames, 1);
        auto cumsum  = ggml_mul_mat(ctx, lower, as_col);                                              // [frames, 1]
        auto run     = ggml_clamp(ctx, ggml_scale_bias(ctx, cumsum, 1.0f, ballast_sum), 1e-12f, 1e30f);

        std::vector<float> lengths(static_cast<size_t>(frames));
        for (int64_t i = 0; i < frames; ++i) {
            lengths[static_cast<size_t>(i)] = ballast_frames + static_cast<float>(i + 1);
        }
        auto len_t    = constant2d(frames, 1, std::move(lengths));
        auto ratio    = ggml_div(ctx, len_t, run);
        auto mult     = ggml_scale_bias(ctx, ggml_sqrt(ctx, ratio), scale, offset);
        auto mult_row = ggml_reshape_2d(ctx, mult, 1, frames);
        auto repeated = repeat_2d(mult_row, dim, frames);
        return ggml_mul(ctx, x, repeated);
    }

    ggml_tensor * conv2d(ggml_tensor * x, const std::string & prefix, int sW, int sH, int pW, int pH) {
        ggml_tensor * w    = tensor(prefix + ".weight");
        ggml_tensor * b    = tensor(prefix + ".bias");
        auto          y    = ggml_conv_2d_direct(ctx, w, x, sW, sH, pW, pH, 1, 1);
        auto          bias = ggml_reshape_4d(ctx, b, 1, 1, y->ne[2], 1);
        y                  = ggml_add(ctx, y, bias);
        return swash(y);
    }

    ggml_tensor * embed(ggml_tensor * features) {
        auto x  = conv2d(features, "encoder_embed.conv.0", 1, 1, 1, 0);
        x       = conv2d(x, "encoder_embed.conv.3", 2, 2, 0, 0);
        auto c2 = conv2d(x, "encoder_embed.conv.5", 2, 1, 0, 0);

        ggml_tensor * dw = nullptr;
        {
            ggml_tensor * w    = tensor("encoder_embed.convnext.depthwise_conv.weight");
            ggml_tensor * b    = tensor("encoder_embed.convnext.depthwise_conv.bias");
            auto          y    = ggml_conv_2d_dw_direct(ctx, w, c2, 1, 1, 3, 3, 1, 1);
            auto          bias = ggml_reshape_4d(ctx, b, 1, 1, y->ne[2], 1);
            dw                 = ggml_add(ctx, y, bias);
        }
        const int64_t width     = dw->ne[0];
        const int64_t height    = dw->ne[1];
        const int64_t channels  = dw->ne[2];
        const int64_t positions = width * height;
        auto          flat_pos  = ggml_cont(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3));
        flat_pos                = ggml_reshape_2d(ctx, flat_pos, channels, positions);
        auto h                  = linear(flat_pos, "encoder_embed.convnext.pointwise_conv1");
        h                       = swash(h);
        auto z                  = linear(h, "encoder_embed.convnext.pointwise_conv2");
        auto z3                 = ggml_reshape_3d(ctx, z, channels, width, height);
        auto z4                 = ggml_cont(ctx, ggml_permute(ctx, z3, 2, 0, 1, 3));
        x                       = ggml_add(ctx, c2, z4);

        auto ordered = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        ordered      = ggml_reshape_2d(ctx, ordered, channels * width, height);
        auto out     = linear(ordered, "encoder_embed.out");
        return ggml_scale(ctx, out, 0.15f);
    }

    std::vector<float> relative_basis(int64_t t) const {
        constexpr double  pi            = 3.14159265358979323846;
        constexpr int64_t kFreqs        = 64;
        const double      low           = 0.001;
        const double      lo            = std::log(low);
        const double      hi            = std::log(1.0 + low);
        double            freqs[kFreqs] = { 0.0 };
        for (int64_t k = 1; k < kFreqs; ++k) {
            const double a = lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(kFreqs - 1);
            freqs[k]       = pi * (std::exp(a) - low);
        }
        double wl[kFreqs], wr[kFreqs], sf[kFreqs];
        for (int64_t k = 0; k < kFreqs; ++k) {
            wl[k] = k == 0 ? freqs[1] - freqs[0] : freqs[k] - freqs[k - 1];
            wr[k] = k + 1 == kFreqs ? freqs[kFreqs - 1] - freqs[kFreqs - 2] : freqs[k + 1] - freqs[k];
            sf[k] = 0.5 * (wl[k] + wr[k]);
        }
        const int64_t      n_lags = 2 * t - 1;
        const int64_t      nf2    = 2 * kFreqs;
        std::vector<float> basis(static_cast<size_t>(n_lags * nf2), 0.0f);
        const int64_t      zero_idx = t - 1;
        for (int64_t k = 0; k < kFreqs; ++k) {
            basis[static_cast<size_t>(zero_idx * nf2 + k)] = 1.0f;
        }
        for (int64_t d = 1; d < t; ++d) {
            const double  dt      = static_cast<double>(d);
            const double  t2      = dt * dt;
            const int64_t pos_off = (zero_idx + d) * nf2;
            const int64_t neg_off = (zero_idx - d) * nf2;
            for (int64_t k = 0; k < kFreqs; ++k) {
                const double c                                   = freqs[k];
                const double ang                                 = c * dt;
                const double ang_r                               = (c - wr[k]) * dt;
                const double ang_l                               = (c + wl[k]) * dt;
                const double inv_sf                              = 1.0 / sf[k];
                const double re                                  = ((std::cos(ang) - std::cos(ang_r)) / (wr[k] * t2) +
                                                                    (std::cos(ang) - std::cos(ang_l)) / (wl[k] * t2)) *
                                                                   inv_sf;
                const double im                                  = ((std::sin(ang) - std::sin(ang_r)) / (wr[k] * t2) +
                                                                    (std::sin(ang) - std::sin(ang_l)) / (wl[k] * t2)) *
                                                                   inv_sf;
                basis[static_cast<size_t>(pos_off + k)]          = static_cast<float>(re);
                basis[static_cast<size_t>(pos_off + kFreqs + k)] = static_cast<float>(im);
                basis[static_cast<size_t>(neg_off + k)]          = static_cast<float>(re);
                basis[static_cast<size_t>(neg_off + kFreqs + k)] = static_cast<float>(-im);
            }
        }
        return basis;
    }

    ggml_tensor * attention(ggml_tensor *       x_qkp,
                            ggml_tensor *       x_vg,
                            int64_t             frames,
                            int64_t             dim,
                            const std::string & prefix,
                            int64_t             stack,
                            ggml_tensor *       basis,
                            ggml_tensor *       lower,
                            ggml_tensor *       inv,
                            ggml_tensor *       mask) {
        const int64_t heads = hp.num_heads[stack];
        const int64_t qd    = hp.query_head_dims[stack];
        const int64_t pd    = hp.pos_head_dims[stack];
        const int64_t vd    = hp.value_head_dims[stack];
        const int64_t qdim  = heads * qd;
        const int64_t vdim  = heads * vd;

        auto qk_norm = rms_norm(x_qkp, prefix + ".in_norm");
        auto qkp     = linear(qk_norm, prefix + ".qkp_in_proj");
        auto vg      = linear(x_vg, prefix + ".vg_in_proj");
        auto v_raw   = ggml_cont(ctx, ggml_view_2d(ctx, vg, vdim, frames, vg->nb[1], 0));
        auto g_in =
            ggml_cont(ctx, ggml_view_2d(ctx, vg, vdim, frames, vg->nb[1], static_cast<size_t>(vdim) * vg->nb[0]));
        auto g_out =
            ggml_cont(ctx, ggml_view_2d(ctx, vg, vdim, frames, vg->nb[1], static_cast<size_t>(2 * vdim) * vg->nb[0]));
        auto v    = ggml_mul(ctx, v_raw, ggml_sigmoid(ctx, g_in));
        auto wm   = cumsum_time(v, lower);
        auto wm_w = constant2d(vdim, 1, host(prefix + ".weighted_mean.weights"));
        wm        = ggml_mul(ctx, wm, repeat_2d(wm_w, vdim, frames));
        wm        = ggml_mul(ctx, wm, repeat_2d(inv, vdim, frames));

        std::vector<ggml_tensor *> head_outs;
        head_outs.reserve(static_cast<size_t>(heads));
        auto rel = tensor(prefix + ".rel_pos.weight");
        for (int64_t h = 0; h < heads; ++h) {
            auto q = ggml_cont(
                ctx, ggml_view_2d(ctx, qkp, qd, frames, qkp->nb[1], static_cast<size_t>(h * qd) * qkp->nb[0]));
            q      = ggml_scale(ctx, q, 1.0f / std::sqrt(static_cast<float>(qd)));
            auto k = ggml_cont(
                ctx, ggml_view_2d(ctx, qkp, qd, frames, qkp->nb[1], static_cast<size_t>(qdim + h * qd) * qkp->nb[0]));
            auto p      = ggml_cont(ctx, ggml_view_2d(ctx, qkp, pd, frames, qkp->nb[1],
                                                      static_cast<size_t>(2 * qdim + h * pd) * qkp->nb[0]));
            auto scores = ggml_mul_mat(ctx, k, q);

            auto rel_h    = ggml_cont(ctx, ggml_transpose(ctx, ggml_view_2d(ctx, rel, 128, pd, rel->nb[1],
                                                                            static_cast<size_t>(h) * rel->nb[2])));
            auto ph_rel   = ggml_mul_mat(ctx, rel_h, p);
            auto pos_all  = ggml_mul_mat(ctx, basis, ph_rel);
            auto pos_view = ggml_view_2d(ctx, pos_all, frames, frames, pos_all->nb[1] - pos_all->nb[0],
                                         static_cast<size_t>(frames - 1) * pos_all->nb[0]);
            auto summed   = ggml_add(ctx, scores, ggml_cont(ctx, pos_view));
            if (mask != nullptr) {
                summed = ggml_add(ctx, summed, mask);
            }
            auto probs = ggml_soft_max(ctx, summed);

            auto v_h =
                ggml_cont(ctx, ggml_view_2d(ctx, v, vd, frames, v->nb[1], static_cast<size_t>(h * vd) * v->nb[0]));
            auto v_t   = ggml_cont(ctx, ggml_transpose(ctx, v_h));
            auto out_h = ggml_mul_mat(ctx, v_t, probs);
            head_outs.push_back(ggml_reshape_3d(ctx, out_h, vd, 1, frames));
        }
        ggml_tensor * stacked = head_outs.front();
        for (size_t h = 1; h < head_outs.size(); ++h) {
            stacked = ggml_concat(ctx, stacked, head_outs[h], 1);
        }
        auto out_v = ggml_reshape_2d(ctx, stacked, vdim, frames);
        out_v      = ggml_mul(ctx, ggml_add(ctx, out_v, wm), ggml_sigmoid(ctx, g_out));
        return linear(out_v, prefix + ".out_proj");
    }

    ggml_tensor * conv_module(ggml_tensor *       x,
                              const std::string & prefix,
                              int64_t             kernel,
                              int64_t             frames,
                              ggml_tensor *       lower,
                              ggml_tensor *       inv) {
        const int64_t dim       = x->ne[0];
        auto          projected = linear(ggml_scale(ctx, x, 3.0f), prefix + ".in_proj");
        auto          x_part    = ggml_cont(ctx, ggml_view_2d(ctx, projected, dim, frames, projected->nb[1], 0));
        auto          y_gate    = ggml_cont(ctx, ggml_view_2d(ctx, projected, dim, frames, projected->nb[1],
                                                              static_cast<size_t>(dim) * projected->nb[0]));
        auto          gate      = ggml_sigmoid(ctx, y_gate);

        auto               x_tc = ggml_cont(ctx, ggml_permute(ctx, x_part, 1, 0, 2, 3));  // [frames, dim]
        std::vector<float> zeros(static_cast<size_t>((kernel - 1) * dim), 0.0f);
        auto               padded = ggml_concat(ctx, constant2d(kernel - 1, dim, std::move(zeros)), x_tc, 0);
        auto               in4    = ggml_reshape_4d(ctx, padded, frames + kernel - 1, 1, dim, 1);
        auto               w      = ggml_cont(ctx, tensor(prefix + ".depthwise_conv.weight"));
        w                         = ggml_reshape_4d(ctx, w, kernel, 1, 1, dim);
        auto causal               = ggml_conv_2d_dw_direct(ctx, w, in4, 1, 1, 0, 0, 1, 1);
        causal                    = ggml_reshape_2d(ctx, ggml_cont(ctx, causal), frames, dim);
        causal                    = ggml_cont(ctx, ggml_permute(ctx, causal, 1, 0, 2, 3));

        auto wm   = cumsum_time(x_part, lower);
        auto wm_w = constant2d(dim, 1, host(prefix + ".weighted_mean.weights"));
        wm        = ggml_mul(ctx, wm, repeat_2d(wm_w, dim, frames));
        wm        = ggml_mul(ctx, wm, repeat_2d(inv, dim, frames));
        auto h    = ggml_mul(ctx, ggml_add(ctx, causal, wm), gate);
        h         = ggml_silu(ctx, h);
        return linear(h, prefix + ".out_proj");
    }

    ggml_tensor * feed_forward(ggml_tensor * x, const std::string & prefix) {
        auto h = ggml_silu(ctx, linear(x, prefix + ".in_proj"));
        return linear(h, prefix + ".out_proj");
    }

    ggml_tensor * layer(ggml_tensor *       input,
                        int64_t             frames,
                        int64_t             dim,
                        const std::string & prefix,
                        int64_t             stack,
                        int64_t             kernel,
                        ggml_tensor *       basis,
                        ggml_tensor *       lower,
                        ggml_tensor *       inv,
                        ggml_tensor *       mask) {
        auto original = input;
        auto x        = ggml_add(ctx, input, feed_forward(input, prefix + ".feed_forward1"));
        auto sa       = attention(original, x, frames, dim, prefix + ".self_attn", stack, basis, lower, inv, mask);
        x             = ggml_add(ctx, x, sa);
        if (kernel > 0) {
            x = ggml_add(ctx, x, conv_module(x, prefix + ".conv_module", kernel, frames, lower, inv));
            x = ggml_add(ctx, x, feed_forward(x, prefix + ".feed_forward2"));
        }
        x = ggml_add(ctx, original, ggml_scale(ctx, ggml_sub(ctx, x, original), 0.25f));
        x = causal_seq_norm(x, dim, frames, prefix + ".norm", lower);
        return ggml_clamp(ctx, x, -5.0f, 5.0f);
    }

    ggml_tensor * stack(ggml_tensor * x, int64_t stack_index, int64_t t_pad, int64_t d0) {
        const int64_t     ds       = hp.downsampling_factors[stack_index];
        const int64_t     dim      = hp.encoder_dims[stack_index];
        const int64_t     full_dim = d0 * ds;
        const int64_t     frames   = t_pad / ds;
        const std::string prefix   = "encoder." + std::to_string(stack_index);

        auto grouped = ggml_reshape_2d(ctx, x, full_dim, frames);
        auto src     = linear_no_bias(grouped, prefix + ".proj");
        auto bypass  = ggml_scale(ctx, src, host(prefix + ".residual_scales")[0]);
        src          = ggml_scale(ctx, src, scalar(prefix + ".input_scale"));

        const int64_t      n_lags = 2 * frames - 1;
        auto               basis  = constant2d(128, n_lags, relative_basis(frames));
        auto               lower  = lower_tri(frames);
        std::vector<float> inv_values(static_cast<size_t>(frames));
        for (int64_t i = 0; i < frames; ++i) {
            inv_values[static_cast<size_t>(i)] = 1.0f / static_cast<float>(i + 1);
        }
        auto          inv  = constant2d(1, frames, std::move(inv_values));
        ggml_tensor * mask = nullptr;
        if (streaming && stream_chunk > 0) {
            const int64_t      chunk_s     = stream_chunk >= ds ? stream_chunk / ds : 0;
            const int64_t      left_chunks = stream_left / stream_chunk;
            std::vector<float> values(static_cast<size_t>(frames * frames), 0.0f);
            for (int64_t i = 0; i < frames; ++i) {
                int64_t lo_j = 0;
                int64_t hi_j = frames;
                if (chunk_s > 0) {
                    const int64_t tc   = i / chunk_s;
                    const int64_t lo_c = tc > left_chunks ? tc - left_chunks : 0;
                    lo_j               = lo_c * chunk_s;
                    hi_j               = std::min<int64_t>(frames, (tc + 1) * chunk_s);
                }
                for (int64_t j = 0; j < frames; ++j) {
                    if (j < lo_j || j >= hi_j) {
                        values[static_cast<size_t>(j + i * frames)] = -1.0e9f;
                    }
                }
            }
            mask = constant2d(frames, frames, std::move(values));
        }
        const int64_t kernel = hp.cnn_module_kernels[stack_index];
        const auto &  scales = host(prefix + ".residual_scales");
        for (int64_t l = 0; l < hp.num_encoder_layers[stack_index]; ++l) {
            src    = layer(src, frames, dim, prefix + ".layer." + std::to_string(l), stack_index, kernel, basis, lower,
                           inv, mask);
            bypass = ggml_add(ctx, bypass, ggml_scale(ctx, src, scales[static_cast<size_t>(l + 1)]));
        }
        auto delta = linear_no_bias(bypass, prefix + ".proj_t");
        grouped    = ggml_add(ctx, grouped, delta);
        return ggml_reshape_2d(ctx, grouped, d0, t_pad);
    }

    ZapBuildResult build(int64_t mel_frames) {
        auto mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kMels, mel_frames, 1, 1);
        ggml_set_input(mel_in);
        session.constants.push_back({ mel_in, {} });

        const int64_t d0              = hp.encoder_dims.front();
        auto          language_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d0);
        ggml_set_input(language_tensor);

        auto embed_out = embed(mel_in);
        transcribe::debug::mark_tensor_for_dump(embed_out);
        auto          x  = ggml_add(ctx, embed_out, language_tensor);
        const int64_t tc = x->ne[1];

        int64_t ds_max = 1;
        for (const int32_t ds : hp.downsampling_factors) {
            ds_max = std::max<int64_t>(ds_max, ds);
        }
        const int64_t t_pad = ((tc + ds_max - 1) / ds_max) * ds_max;
        if (t_pad > tc) {
            auto last     = ggml_view_2d(ctx, x, d0, 1, x->nb[1], static_cast<size_t>(tc - 1) * x->nb[1]);
            auto repeated = ggml_repeat_4d(ctx, last, d0, t_pad - tc, 1, 1);
            x             = ggml_concat(ctx, x, repeated, 1);
        }
        std::vector<ggml_tensor *> stages;
        for (size_t s = 0; s < hp.encoder_dims.size(); ++s) {
            x = stack(x, static_cast<int64_t>(s), t_pad, d0);
            transcribe::debug::mark_tensor_for_dump(x);
            stages.push_back(x);
        }

        const int64_t out_ds  = hp.output_downsampling_factor;
        const int64_t enc_dim = d0 * out_ds;
        const int64_t t_out   = (tc + out_ds - 1) / out_ds;
        auto          grouped = ggml_reshape_2d(ctx, x, enc_dim, t_pad / out_ds);
        if (t_pad / out_ds != t_out) {
            grouped = ggml_cont(ctx, ggml_view_2d(ctx, grouped, enc_dim, t_out, grouped->nb[1], 0));
        }
        grouped = rms_norm(grouped, "encoder.out_norm");
        transcribe::debug::mark_tensor_for_dump(grouped);
        auto projected = linear(grouped, "joiner.encoder_proj");
        ggml_set_output(projected);

        ZapBuildResult result;
        result.embed_out = embed_out;
        result.stages    = std::move(stages);
        result.values    = grouped;
        result.projected = projected;
        session.lang_in  = language_tensor;
        return result;
    }
};

}  // namespace

transcribe_status run_tinyasr_zapformer_encoder(TinyAsrSession & session,
                                                TinyAsrModel &   model,
                                                const float *    mel,
                                                int              n_frames,
                                                int32_t          language) {
    if (n_frames < 25) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (session.compute_ctx != nullptr) {
        ggml_free(session.compute_ctx);
        session.compute_ctx = nullptr;
    }
    ggml_init_params params{};
    params.mem_size     = 128 * 1024 * 1024;
    params.mem_buffer   = nullptr;
    params.no_alloc     = true;
    session.compute_ctx = ggml_init(params);
    if (session.compute_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    session.constants.clear();
    session.lang_in = nullptr;

    const std::vector<float> & lang_embed = model.language_embeddings;
    const int64_t              edim       = model.hp.encoder_dims.front();
    const size_t               n_langs    = model.hp.languages.size();
    const float *              lang_ptr   = nullptr;
    if (language >= 0 && static_cast<size_t>(language) < n_langs) {
        lang_ptr = lang_embed.data() + static_cast<size_t>(language) * edim;
    }

    try {
        ZapBuilder     builder(model, session, session.compute_ctx, lang_ptr);
        ZapBuildResult outputs = builder.build(n_frames);
        ggml_cgraph *  graph   = ggml_new_graph_custom(session.compute_ctx, 32768, false);
        ggml_build_forward_expand(graph, outputs.projected);
        if (session.sched == nullptr) {
            session.sched = ggml_backend_sched_new(model.plan.scheduler_list.data(), nullptr,
                                                   static_cast<int>(model.plan.scheduler_list.size()),
                                                   /*graph_size=*/32768, /*parallel=*/false, /*op_offload=*/true);
            if (session.sched == nullptr) {
                return TRANSCRIBE_ERR_BACKEND;
            }
        }
        ggml_backend_sched_reset(session.sched);
        if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(session.sched, graph, "tinyasr-zapformer")) {
            return TRANSCRIBE_ERR_OOM;
        }
        configure_sched_n_threads(session.sched, session.n_threads);

        ggml_backend_tensor_set(session.constants.front().tensor, mel, 0,
                                static_cast<size_t>(n_frames) * kMels * sizeof(float));
        if (session.lang_in != nullptr && lang_ptr != nullptr) {
            ggml_backend_tensor_set(session.lang_in, lang_ptr, 0, static_cast<size_t>(edim) * sizeof(float));
        }
        for (size_t i = 1; i < session.constants.size(); ++i) {
            auto & c = session.constants[i];
            if (c.tensor == nullptr || c.values.empty()) {
                continue;
            }
            ggml_backend_tensor_set(c.tensor, c.values.data(), 0, c.values.size() * sizeof(float));
        }

        const int64_t t0 = ggml_time_us();
        if (ggml_backend_sched_graph_compute(session.sched, graph) != GGML_STATUS_SUCCESS) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: zapformer encoder graph compute failed");
            return TRANSCRIBE_ERR_BACKEND;
        }
        session.t_encode_us = ggml_time_us() - t0;

        const int64_t frames = outputs.projected->ne[1];
        const int64_t dim    = outputs.projected->ne[0];
        session.enc_frames   = static_cast<int32_t>(frames);
        session.enc_projected.resize(static_cast<size_t>(frames * dim));
        ggml_backend_tensor_get(outputs.projected, session.enc_projected.data(), 0,
                                session.enc_projected.size() * sizeof(float));
        if (transcribe::debug::enabled()) {
            const long long mel_shape[2] = { n_frames, kMels };
            transcribe::debug::dump_host_f32("enc.mel.in", mel, static_cast<long long>(n_frames) * kMels, mel_shape, 2,
                                             "encoder.mel");
            transcribe::debug::dump_tensor("enc.subsample.out", outputs.embed_out, "encoder.subsample");
            for (size_t s = 0; s < outputs.stages.size(); ++s) {
                const std::string name = "enc.stage." + std::to_string(s) + ".out";
                transcribe::debug::dump_tensor(name.c_str(), outputs.stages[s], "encoder.stage");
            }
            transcribe::debug::dump_tensor("enc.out", outputs.values, "encoder.out");
            const long long proj_shape[2] = { frames, dim };
            transcribe::debug::dump_host_f32("enc.projected", session.enc_projected.data(),
                                             static_cast<long long>(frames) * dim, proj_shape, 2, "encoder.projected");
        }
        return TRANSCRIBE_OK;
    } catch (const std::exception & e) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: zapformer encoder build failed: %s", e.what());
        return TRANSCRIBE_ERR_GGUF;
    }
}

transcribe_status run_tinyasr_zapformer_stream_window(TinyAsrSession & session,
                                                      TinyAsrModel &   model,
                                                      const float *    mel,
                                                      int              n_frames,
                                                      int32_t          language) {
    if (n_frames < 25) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (session.compute_ctx != nullptr) {
        ggml_free(session.compute_ctx);
        session.compute_ctx = nullptr;
    }
    ggml_init_params params{};
    params.mem_size     = 128 * 1024 * 1024;
    params.mem_buffer   = nullptr;
    params.no_alloc     = true;
    session.compute_ctx = ggml_init(params);
    if (session.compute_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    session.constants.clear();
    session.lang_in = nullptr;

    const std::vector<float> & lang_embed = model.language_embeddings;
    const int64_t              edim       = model.hp.encoder_dims.front();
    const size_t               n_langs    = model.hp.languages.size();
    const float *              lang_ptr   = nullptr;
    if (language >= 0 && static_cast<size_t>(language) < n_langs) {
        lang_ptr = lang_embed.data() + static_cast<size_t>(language) * edim;
    }

    try {
        ZapBuilder     builder(model, session, session.compute_ctx, lang_ptr, /*stream=*/true, model.hp.chunk,
                               model.hp.left_context);
        ZapBuildResult outputs = builder.build(n_frames);
        ggml_cgraph *  graph   = ggml_new_graph_custom(session.compute_ctx, 32768, false);
        ggml_build_forward_expand(graph, outputs.projected);
        if (session.sched == nullptr) {
            session.sched = ggml_backend_sched_new(model.plan.scheduler_list.data(), nullptr,
                                                   static_cast<int>(model.plan.scheduler_list.size()),
                                                   /*graph_size=*/32768, /*parallel=*/false, /*op_offload=*/true);
            if (session.sched == nullptr) {
                return TRANSCRIBE_ERR_BACKEND;
            }
        }
        ggml_backend_sched_reset(session.sched);
        if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(session.sched, graph, "tinyasr-zapformer")) {
            return TRANSCRIBE_ERR_OOM;
        }
        configure_sched_n_threads(session.sched, session.n_threads);

        ggml_backend_tensor_set(session.constants.front().tensor, mel, 0,
                                static_cast<size_t>(n_frames) * kMels * sizeof(float));
        if (session.lang_in != nullptr && lang_ptr != nullptr) {
            ggml_backend_tensor_set(session.lang_in, lang_ptr, 0, static_cast<size_t>(edim) * sizeof(float));
        }
        for (size_t i = 1; i < session.constants.size(); ++i) {
            auto & c = session.constants[i];
            if (c.tensor == nullptr || c.values.empty()) {
                continue;
            }
            ggml_backend_tensor_set(c.tensor, c.values.data(), 0, c.values.size() * sizeof(float));
        }

        const int64_t t0 = ggml_time_us();
        if (ggml_backend_sched_graph_compute(session.sched, graph) != GGML_STATUS_SUCCESS) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: zapformer stream encoder graph compute failed");
            return TRANSCRIBE_ERR_BACKEND;
        }
        session.t_encode_us = ggml_time_us() - t0;

        const int64_t frames = outputs.projected->ne[1];
        const int64_t dim    = outputs.projected->ne[0];
        session.enc_frames   = static_cast<int32_t>(frames);
        session.enc_projected.resize(static_cast<size_t>(frames * dim));
        ggml_backend_tensor_get(outputs.projected, session.enc_projected.data(), 0,
                                session.enc_projected.size() * sizeof(float));
        if (transcribe::debug::enabled()) {
            const long long mel_shape[2] = { n_frames, kMels };
            transcribe::debug::dump_host_f32("enc.mel.in", mel, static_cast<long long>(n_frames) * kMels, mel_shape, 2,
                                             "encoder.mel");
            transcribe::debug::dump_tensor("enc.subsample.out", outputs.embed_out, "encoder.subsample");
            for (size_t s = 0; s < outputs.stages.size(); ++s) {
                const std::string name = "enc.stage." + std::to_string(s) + ".out";
                transcribe::debug::dump_tensor(name.c_str(), outputs.stages[s], "encoder.stage");
            }
            transcribe::debug::dump_tensor("enc.out", outputs.values, "encoder.out");
            const long long proj_shape[2] = { frames, dim };
            transcribe::debug::dump_host_f32("enc.projected", session.enc_projected.data(),
                                             static_cast<long long>(frames) * dim, proj_shape, 2, "encoder.projected");
        }
        return TRANSCRIBE_OK;
    } catch (const std::exception & e) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: zapformer stream encoder build failed: %s", e.what());
        return TRANSCRIBE_ERR_GGUF;
    }
}

}  // namespace transcribe::tinyasr
