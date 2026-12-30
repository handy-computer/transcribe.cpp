// Zapformer v10 c6 encoder graph: frontend, 4 stacks, full-context path.
// Layout: activations are [channels, time]. Attention matrices are
// [key_time, query_time, heads]. See reports/porting/tinyasr/
// forward-map-zapformer.md for the canonical PyTorch math.

#include "zap_encoder.h"

#include "conformer/conformer.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-debug.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace transcribe::tinyasr {

namespace {

ggml_tensor * linear(ggml_context * ctx, const Weights & w, const std::string & prefix, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w.get(prefix + ".weight"), x);
    return ggml_add(ctx, y, w.get(prefix + ".bias"));
}

ggml_tensor * slice_rows(ggml_context * ctx, ggml_tensor * x, int start, int count) {
    ggml_tensor * v = ggml_view_2d(ctx, x, count, x->ne[1], x->nb[1], static_cast<size_t>(start) * x->nb[0]);
    return ggml_cont(ctx, v);
}

float host_scalar(const Weights & w, const std::string & name, int idx = 0) {
    ggml_tensor * t = w.get(name);
    return static_cast<const float *>(t->data)[idx];
}

ggml_tensor * swash(ggml_context * ctx, ggml_tensor * x) {
    // 0.25 * log1p(exp(4x - 1)) - 0.08*x - 0.07831542175
    ggml_tensor * y = ggml_softplus(ctx, ggml_scale_bias(ctx, x, 4.0f, -1.0f));
    y               = ggml_scale(ctx, y, 0.25f);
    y               = ggml_add(ctx, y, ggml_scale(ctx, x, -0.08f));
    return ggml_scale_bias(ctx, y, 1.0f, -0.07831542175f);
}

ggml_tensor * conv2d_bias(ggml_context * ctx, ggml_tensor * x, const Weights & w, const char * prefix) {
    return conformer::add_conv_bias(ctx, x, w.get(std::string(prefix) + ".bias"));
}

ggml_tensor * cumsum_time(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * y = ggml_cont(ctx, ggml_transpose(ctx, x));  // [T, C]
    y               = ggml_cumsum(ctx, y);
    return ggml_cont(ctx, ggml_transpose(ctx, y));             // [C, T]
}

ggml_tensor * rms_norm_channels(ggml_context * ctx, ggml_tensor * x, float scale, float eps) {
    ggml_tensor * msq = ggml_mean(ctx, ggml_sqr(ctx, x));  // [1,T]
    ggml_tensor * den = ggml_sqrt(ctx, ggml_scale_bias(ctx, msq, 1.0f, eps * eps));
    ggml_tensor * y   = ggml_div(ctx, x, den);
    return ggml_scale(ctx, y, scale);
}

// WeightedMean in causal mode, full sequence: cumsum(x)/t * weights.
ggml_tensor * weighted_mean_full(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weights, ggml_tensor * pos_idx) {
    ggml_tensor * cs = cumsum_time(ctx, x);
    ggml_tensor * m  = ggml_div(ctx, cs, pos_idx);
    return ggml_mul(ctx, m, weights);
}

// Causal depthwise Conv1d on [D,T], left-pad (k-1) zeros.
ggml_tensor * depthwise_causal_full(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int k) {
    const int64_t D   = x->ne[0];
    const int64_t T   = x->ne[1];
    ggml_tensor * z   = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, k - 1), 0.0f);
    ggml_tensor * xp  = ggml_concat(ctx, z, x, /*dim=*/1);                  // [D, T+k-1]
    ggml_tensor * xw  = ggml_reshape_4d(ctx, xp, D, T + k - 1, 1, 1);
    xw                = ggml_cont(ctx, ggml_permute(ctx, xw, 2, 0, 1, 3));  // [T+k-1, 1, D, 1]
    ggml_tensor * knl = kernel;
    if (knl->type != GGML_TYPE_F32) {
        knl = ggml_cast(ctx, knl, GGML_TYPE_F32);
    }
    knl              = ggml_reshape_4d(ctx, knl, k, 1, 1, D);                   // [K,1,1,C]
    ggml_tensor * yw = ggml_conv_2d_dw_direct(ctx, knl, xw, 1, 1, 0, 0, 1, 1);  // [T,1,D,1]
    ggml_tensor * y  = ggml_cont(ctx, ggml_permute(ctx, yw, 1, 2, 0, 3));       // [D,T,1,1]
    return ggml_reshape_2d(ctx, y, D, T);
}

struct AttnCtx {
    AttnCtx(const ZapConfig & c, const Weights & ww) : cfg(c), w(ww) {}

    const ZapConfig & cfg;
    const Weights &   w;
    int               stack       = 0;
    int               layer       = 0;
    int               S           = 0;  // query chunk length
    int               KV          = 0;  // key length (equal S full-context)
    ggml_tensor *     basis       = nullptr;
    ggml_tensor *     mask        = nullptr;
    ggml_tensor *     pos         = nullptr;
    int               left_chunks = 0;
};

// Gated relative-position attention on layout [C,T].
ggml_tensor * build_attention(ggml_context * ctx, AttnCtx & ac, ggml_tensor * x_qkp, ggml_tensor * x_vg) {
    const auto &      st = ac.cfg.stacks[static_cast<size_t>(ac.stack)];
    const std::string lp = "enc." + std::to_string(ac.stack) + "." + std::to_string(ac.layer) + ".";
    const int64_t     T  = x_qkp->ne[1];
    const int         H  = st.heads;
    const int         qd = st.qdim;
    const int         vd = st.vdim;
    const int         pd = st.pdim;

    ggml_tensor * xn  = rms_norm_channels(ctx, x_qkp, host_scalar(ac.w, lp + "sa.in_norm.scale"),
                                          host_scalar(ac.w, lp + "sa.in_norm.eps"));
    ggml_tensor * qkp = linear(ctx, ac.w, lp + "sa.qkp_in_proj", xn);  // [H*(2qd+pd),T]

    ggml_tensor * q_rows = slice_rows(ctx, qkp, 0, H * qd);
    ggml_tensor * k_rows = slice_rows(ctx, qkp, H * qd, H * qd);
    ggml_tensor * p_rows = slice_rows(ctx, qkp, 2 * H * qd, H * pd);
    ggml_tensor * q2     = ggml_reshape_3d(ctx, q_rows, qd, H, T);
    q2                   = ggml_cont(ctx, ggml_permute(ctx, q2, 0, 2, 1, 3));  // [qd,T,H]
    ggml_tensor * k2     = ggml_scale(ctx, k_rows, 1.0f / std::sqrt(static_cast<float>(qd)));
    k2                   = ggml_reshape_3d(ctx, k2, qd, H, T);
    k2                   = ggml_cont(ctx, ggml_permute(ctx, k2, 0, 2, 1, 3));  // [qd,T,H]
    ggml_tensor * p2     = ggml_reshape_3d(ctx, p_rows, pd, H, T);
    p2                   = ggml_cont(ctx, ggml_permute(ctx, p2, 0, 2, 1, 3));  // [pd,T,H]

    ggml_tensor * scores = ggml_mul_mat(ctx, k2, q2);                          // [Tkv, S, H]

    // Relative-position scores: Wrel [128,P,H] @ basis^T [128,Trows].
    ggml_tensor * rw    = ac.w.get(lp + "sa.rel_pos.weight");                 // [128,P,H]
    ggml_tensor * rw2   = ggml_reshape_2d(ctx, rw, 128, pd * H);
    ggml_tensor * rx    = ggml_mul_mat(ctx, rw2, ac.basis);                   // [P*H, Trows] rows p + P*h
    rx                  = ggml_reshape_3d(ctx, rx, pd, H, rx->ne[1]);         // [P,H,Trows]
    rx                  = ggml_cont(ctx, ggml_permute(ctx, rx, 0, 2, 1, 3));  // [P,Trows,H]
    ggml_tensor * rel   = ggml_mul_mat(ctx, rx, p2);                          // [Trows, S, H]
    const int64_t Trows = ac.basis->ne[1];
    (void) Trows;
    ggml_tensor * rel_view = ggml_view_3d(ctx, rel, ac.KV, ac.S, H, rel->nb[1] - rel->nb[0], rel->nb[2],
                                          static_cast<size_t>(ac.S - 1) * rel->nb[0]);
    scores                 = ggml_add(ctx, scores, rel_view);
    if (ac.mask != nullptr) {
        scores = ggml_add(ctx, scores, ac.mask);
    }
    ggml_tensor * probs = ggml_soft_max(ctx, scores);                    // softmax over dim0 (keys)

    ggml_tensor * vg   = linear(ctx, ac.w, lp + "sa.vg_in_proj", x_vg);  // [3*dv,T]
    const int     dv   = H * vd;
    ggml_tensor * vrow = slice_rows(ctx, vg, 0, dv);
    ggml_tensor * gin  = slice_rows(ctx, vg, dv, dv);
    ggml_tensor * gout = slice_rows(ctx, vg, 2 * dv, dv);
    ggml_tensor * v    = ggml_mul(ctx, vrow, ggml_sigmoid(ctx, gin));  // [dv,T]

    ggml_tensor * wm = weighted_mean_full(ctx, v, ac.w.get(lp + "sa.wmean.weights"), ac.pos);

    ggml_tensor * v3 = ggml_reshape_3d(ctx, v, vd, H, T);                  // [vd,H,T]
    v3               = ggml_cont(ctx, ggml_permute(ctx, v3, 1, 2, 0, 3));  // [T,vd,H]
    ggml_tensor * o  = ggml_mul_mat(ctx, v3, probs);                       // [vd,S,H]
    o                = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));   // [vd,H,S]
    o                = ggml_reshape_2d(ctx, o, H * vd, ac.S);              // [dv,S]
    o                = ggml_add(ctx, o, wm);
    o                = ggml_mul(ctx, o, ggml_sigmoid(ctx, gout));
    return linear(ctx, ac.w, lp + "sa.out_proj", o);
}

ggml_tensor * build_ff(ggml_context * ctx, const Weights & w, const std::string & prefix, ggml_tensor * x) {
    ggml_tensor * y = linear(ctx, w, prefix + ".in_proj", x);
    y               = ggml_silu(ctx, y);
    return linear(ctx, w, prefix + ".out_proj", y);
}

ggml_tensor * build_conv_module(ggml_context *      ctx,
                                const Weights &     w,
                                const std::string & lp,
                                ggml_tensor *       x,
                                int                 kernel,
                                ggml_tensor *       pos) {
    const int64_t D  = x->ne[0];
    ggml_tensor * xy = linear(ctx, w, lp + "conv.in_proj", ggml_scale(ctx, x, 3.0f));
    ggml_tensor * cx = slice_rows(ctx, xy, 0, static_cast<int>(D));
    ggml_tensor * yg = ggml_sigmoid(ctx, slice_rows(ctx, xy, static_cast<int>(D), static_cast<int>(D)));
    ggml_tensor * wm = weighted_mean_full(ctx, cx, w.get(lp + "conv.wmean.weights"), pos);
    ggml_tensor * cv = depthwise_causal_full(ctx, cx, w.get(lp + "conv.dw.weight"), kernel);
    ggml_tensor * y  = ggml_add(ctx, cv, wm);
    y                = ggml_mul(ctx, y, yg);
    y                = ggml_silu(ctx, y);
    return linear(ctx, w, lp + "conv.out_proj", y);
}

ggml_tensor * causal_norm_full(ggml_context * ctx,
                               ggml_tensor *  x,
                               float          scale,
                               float          offset,
                               float          ballast_rms,
                               float          ballast_frames_param,
                               ggml_tensor *  pos) {
    const float   ballast_frames = 100.0f * std::fabs(ballast_frames_param);
    const float   ballast        = ballast_frames * ballast_rms * ballast_rms;
    ggml_tensor * msq            = ggml_mean(ctx, ggml_sqr(ctx, x));
    ggml_tensor * cs             = cumsum_time(ctx, msq);  // [1,T]
    ggml_tensor * stats          = ggml_scale_bias(ctx, cs, 1.0f, ballast);
    ggml_tensor * lengths        = ggml_scale_bias(ctx, pos, 1.0f, ballast_frames);
    ggml_tensor * ratio          = ggml_div(ctx, lengths, stats);
    ggml_tensor * scales         = ggml_sqrt(ctx, ratio);
    ggml_tensor * affine         = ggml_scale_bias(ctx, scales, scale, offset);
    return ggml_mul(ctx, x, affine);
}

ggml_tensor * build_layer(ggml_context * ctx, AttnCtx & ac, ggml_tensor * src) {
    const auto &      st       = ac.cfg.stacks[static_cast<size_t>(ac.stack)];
    const std::string lp       = "enc." + std::to_string(ac.stack) + "." + std::to_string(ac.layer) + ".";
    ggml_tensor *     src_orig = src;
    ggml_tensor *     pre_ff1  = src;

    ggml_tensor * ff1  = build_ff(ctx, ac.w, lp + "ff1", src);
    src                = ggml_add(ctx, src, ff1);
    ggml_tensor * attn = build_attention(ctx, ac, pre_ff1, src);
    src                = ggml_add(ctx, src, attn);

    if (st.kernel > 0) {
        ggml_tensor * cv  = build_conv_module(ctx, ac.w, lp, src, st.kernel, ac.pos);
        src               = ggml_add(ctx, src, cv);
        ggml_tensor * ff2 = build_ff(ctx, ac.w, lp + "ff2", src);
        src               = ggml_add(ctx, src, ff2);
    }
    ggml_tensor * offset = ggml_scale(ctx, ggml_sub(ctx, src, src_orig), 0.25f);
    src                  = ggml_add(ctx, src_orig, offset);
    src = causal_norm_full(ctx, src, host_scalar(ac.w, lp + "norm.scale"), host_scalar(ac.w, lp + "norm.offset"),
                           host_scalar(ac.w, lp + "norm.ballast_rms"), host_scalar(ac.w, lp + "norm.ballast_frames"),
                           ac.pos);
    return ggml_clamp(ctx, src, -5.0f, 5.0f);
}

}  // namespace

void zap_make_angular_basis(int seq_len, int left_context, std::vector<float> & out) {
    constexpr int F     = 64;
    const int     Trows = 2 * seq_len + left_context - 1;
    out.assign(static_cast<size_t>(Trows) * (2 * F), 0.0f);

    double freqs[F];
    {
        uint32_t     fbuf[F];
        const double lo = std::log(0.001);
        const double hi = std::log(1.001);
        for (int i = 0; i < F; ++i) {
            const double lf = lo + (hi - lo) * (static_cast<double>(i) / (F - 1));
            const float  fr = static_cast<float>(std::exp(lf) - 0.001);
            float        v  = static_cast<float>(3.14159265358979323846 * static_cast<double>(fr));
            if (i == 0) {
                v = 0.0f;
            }
            std::memcpy(&fbuf[i], &v, sizeof(v));
            freqs[i] = static_cast<double>(v);
        }
    }
    double W[F - 1], Wl[F], Wr[F], scale[F];
    for (int i = 0; i < F - 1; ++i) {
        W[i] = freqs[i + 1] - freqs[i];
    }
    for (int i = 0; i < F; ++i) {
        Wl[i]    = i == 0 ? W[0] : W[i - 1];
        Wr[i]    = i == F - 1 ? W[F - 2] : W[i];
        scale[i] = 0.5 * (Wr[i] + Wl[i]);
    }
    const double pi = 3.14159265358979323846;
    (void) pi;
    for (int r = 0; r < Trows; ++r) {
        const double t   = static_cast<double>(r - (seq_len + left_context - 1));
        float *      row = out.data() + static_cast<size_t>(r) * (2 * F);
        if (t == 0.0) {
            for (int i = 0; i < F; ++i) {
                row[i]     = 1.0f;
                row[F + i] = 0.0f;
            }
            continue;
        }
        const double t2 = t * t;
        for (int i = 0; i < F; ++i) {
            const double C   = freqs[i];
            const double ang = C * t;
            const double ar  = (C - Wr[i]) * t;
            const double al  = (C + Wl[i]) * t;
            double re = (std::cos(ang) - std::cos(ar)) / (Wr[i] * t2) + (std::cos(ang) - std::cos(al)) / (Wl[i] * t2);
            double im = (std::sin(ang) - std::sin(ar)) / (Wr[i] * t2) + (std::sin(ang) - std::sin(al)) / (Wl[i] * t2);
            re /= scale[i];
            im /= scale[i];
            row[i]     = static_cast<float>(re);
            row[F + i] = static_cast<float>(im);
        }
    }
}

transcribe_status zap_build_full_graph(ggml_context *    ctx,
                                       const Weights &   w,
                                       const ZapConfig & cfg,
                                       int               T_mel,
                                       int               lang,
                                       ZapFullGraph &    g) {
    g          = ZapFullGraph{};
    g.T_mel    = T_mel;
    g.lang     = lang;
    g.n_stacks = cfg.n_stacks;
    if (!ctx || T_mel <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    g.inputs.mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, T_mel);
    ggml_set_name(g.inputs.mel, "enc.mel.in");
    ggml_set_input(g.inputs.mel);
    g.inputs.lang_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(g.inputs.lang_ids, "zap.lang");
    ggml_set_input(g.inputs.lang_ids);

    // ---- Frontend ----
    ggml_tensor * x = ggml_reshape_4d(ctx, g.inputs.mel, 80, T_mel, 1, 1);
    // conv.0: k=3, stride=(freq=1,time=1), pad=(freq=1,time=0)
    x               = ggml_conv_2d_direct(ctx, w.get("encoder_embed.conv.0.weight"), x, 1, 1, 1, 0, 1, 1);
    x               = swash(ctx, conv2d_bias(ctx, x, w, "encoder_embed.conv.0"));
    // conv.3: stride 2/2
    x               = ggml_conv_2d_direct(ctx, w.get("encoder_embed.conv.3.weight"), x, 2, 2, 0, 0, 1, 1);
    x               = swash(ctx, conv2d_bias(ctx, x, w, "encoder_embed.conv.3"));
    // conv.5: stride freq=2, time=1
    x               = ggml_conv_2d_direct(ctx, w.get("encoder_embed.conv.5.weight"), x, 2, 1, 0, 0, 1, 1);
    x               = swash(ctx, conv2d_bias(ctx, x, w, "encoder_embed.conv.5"));

    // ConvNeXt residual block [W=19, H=T_embed, C=128, N=1]
    {
        ggml_tensor * bypass = x;
        ggml_tensor * y      = x;
        const int     pad_t  = 6;  // 7x7 depthwise causal left padding in time
        ggml_tensor * knl    = w.get("encoder_embed.convnext.depthwise_conv.weight");
        if (knl->type != GGML_TYPE_F32) {
            knl = ggml_cast(ctx, knl, GGML_TYPE_F32);
        }
        if (cfg.embed_causal) {
            ggml_tensor * z =
                ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, y->ne[0], pad_t, y->ne[2], y->ne[3]), 0.0f);
            y = ggml_concat(ctx, z, y, /*dim=*/1);                      // [W, H+6, C, N]
            y = ggml_conv_2d_dw_direct(ctx, knl, y, 1, 1, 3, 0, 1, 1);  // freq pad 3, time pad 0
        } else {
            y = ggml_conv_2d_dw_direct(ctx, knl, y, 1, 1, 3, 3, 1, 1);
        }
        y = conv2d_bias(ctx, y, w, "encoder_embed.convnext.depthwise_conv");
        y = ggml_conv_2d_direct(ctx, w.get("encoder_embed.convnext.pointwise_conv1.weight"), y, 1, 1, 0, 0, 1, 1);
        y = conv2d_bias(ctx, y, w, "encoder_embed.convnext.pointwise_conv1");
        y = swash(ctx, y);
        y = ggml_conv_2d_direct(ctx, w.get("encoder_embed.convnext.pointwise_conv2.weight"), y, 1, 1, 0, 0, 1, 1);
        y = conv2d_bias(ctx, y, w, "encoder_embed.convnext.pointwise_conv2");
        x = ggml_add(ctx, bypass, y);
    }

    // Flatten [W=19,H=T',C=128,N=1] -> [W,C,H,N] -> [2432,T']
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x = ggml_reshape_2d(ctx, x, 19 * 128, x->ne[2] * x->ne[3]);
    x = linear(ctx, w, "encoder_embed.out", x);
    x = ggml_scale(ctx, x, 0.15f);
    ggml_set_name(x, "enc.subsample.out");
    g.dumps.subsample = x;
    debug::mark_tensor_for_dump(x);

    g.T_embed = static_cast<int>(x->ne[1]);
    if (g.T_embed <= 0) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }

    // Language embedding row add.
    ggml_tensor * lang_vec = ggml_get_rows(ctx, w.get("lang_embed.weight"), g.inputs.lang_ids);
    lang_vec               = ggml_reshape_2d(ctx, lang_vec, 256, 1);
    x                      = ggml_add(ctx, x, lang_vec);

    // Pad to multiple of max ds by repeating the last frame.
    int max_ds = 1;
    for (const auto & st : cfg.stacks) {
        max_ds = std::max(max_ds, st.ds);
    }
    const int orig_T = g.T_embed;
    const int pad    = (max_ds - orig_T % max_ds) % max_ds;
    g.T_pad          = orig_T + pad;
    if (pad > 0) {
        ggml_tensor * last = ggml_view_2d(ctx, x, x->ne[0], 1, x->nb[1], static_cast<size_t>(orig_T - 1) * x->nb[1]);
        ggml_tensor * rep  = ggml_repeat_4d(ctx, last, x->ne[0], pad, 1, 1);
        x                  = ggml_concat(ctx, x, rep, /*dim=*/1);
    }

    ggml_tensor * cur         = x;
    const int     left_chunks = cfg.left_context / cfg.chunk;
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const auto & st  = cfg.stacks[static_cast<size_t>(s)];
        const int    ds  = st.ds;
        const int    T_s = g.T_pad / ds;
        g.T_stack[s]     = T_s;
        const int full   = st.ds * cfg.stacks[0].dim;
        if (ds > 1) {
            cur = ggml_reshape_2d(ctx, cur, full, T_s);
        }

        ZapStackInputs & si = g.inputs.stacks[s];
        si.basis            = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2 * T_s - 1);
        ggml_set_name(si.basis, "zap.basis");
        ggml_set_input(si.basis);
        si.mask = nullptr;
        si.pos  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T_s);
        ggml_set_name(si.pos, "zap.pos");
        ggml_set_input(si.pos);

        ggml_tensor * src_orig = cur;
        ggml_tensor * pw       = w.get("enc." + std::to_string(s) + ".proj.weight");
        ggml_tensor * pw_eff   = pw;
        if (cfg.proj_raw) {
            const float scale = static_cast<float>((1.0 / std::sqrt(static_cast<double>(full))) / 0.3);
            pw_eff            = ggml_scale(ctx, pw, scale);
        }
        ggml_tensor *      src_t    = ggml_mul_mat(ctx, pw_eff, src_orig);  // [dim,T_s]
        const float        in_scale = host_scalar(w, "enc." + std::to_string(s) + ".input_scale");
        const int          rscale_n = st.layers + 1;
        std::vector<float> rscales(static_cast<size_t>(rscale_n));
        {
            ggml_tensor * rw = w.get("enc." + std::to_string(s) + ".residual_scales");
            for (int i = 0; i < rscale_n; ++i) {
                rscales[static_cast<size_t>(i)] = static_cast<const float *>(rw->data)[i];
            }
        }
        ggml_tensor * bypass = ggml_scale(ctx, src_t, rscales[0]);
        ggml_tensor * src    = ggml_scale(ctx, src_t, in_scale);

        for (int l = 0; l < st.layers; ++l) {
            AttnCtx ac(cfg, w);
            ac.stack       = s;
            ac.layer       = l;
            ac.S           = T_s;
            ac.KV          = T_s;
            ac.basis       = si.basis;
            ac.mask        = nullptr;  // canonical full-context has no chunk mask
            ac.pos         = si.pos;
            ac.left_chunks = left_chunks;
            src            = build_layer(ctx, ac, src);
            bypass         = ggml_add(ctx, bypass, ggml_scale(ctx, src, rscales[static_cast<size_t>(l + 1)]));
        }

        ggml_tensor * pw_t      = ggml_cont(ctx, ggml_transpose(ctx, pw_eff));  // [dim,full]
        ggml_tensor * delta     = ggml_mul_mat(ctx, pw_t, bypass);              // [full,T_s]
        ggml_tensor * stack_out = ggml_add(ctx, src_orig, delta);
        {
            char nm[32];
            std::snprintf(nm, sizeof(nm), "enc.stack.%d.out", s);
            ggml_set_name(stack_out, nm);
            debug::mark_tensor_for_dump(stack_out);
            g.dumps.stack[s] = stack_out;
        }
        cur = stack_out;
        if (ds > 1) {
            cur = ggml_reshape_2d(ctx, cur, cfg.stacks[0].dim, g.T_pad);
        }
    }

    // Output downsampling by out_ds, truncate to ceil(orig_T/out_ds).
    const int od         = cfg.out_ds;
    cur                  = ggml_reshape_2d(ctx, cur, cur->ne[0] * od, cur->ne[1] / od);
    g.T_out              = (orig_T + od - 1) / od;
    ggml_tensor * out    = ggml_cont(ctx, ggml_view_2d(ctx, cur, cur->ne[0], g.T_out, cur->nb[1], 0));
    const float   oscale = host_scalar(w, "enc.out_norm.scale");
    const float   oeps   = host_scalar(w, "enc.out_norm.eps");
    out                  = rms_norm_channels(ctx, out, oscale, oeps);
    ggml_set_name(out, "enc.final");
    g.dumps.final = out;
    debug::mark_tensor_for_dump(out);

    g.graph = ggml_new_graph_custom(ctx, 16384, /*grads=*/false);
    ggml_build_forward_expand(g.graph, out);
    return TRANSCRIBE_OK;
}

void zap_fill_full_inputs(const ZapFullGraph & g, const ZapConfig & cfg) {
    // lang id
    {
        int32_t v = g.lang;
        ggml_backend_tensor_set(g.inputs.lang_ids, &v, 0, sizeof(v));
    }
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const int    T_s = g.T_stack[s];
        const auto & si  = g.inputs.stacks[s];
        // basis
        {
            std::vector<float> basis;
            zap_make_angular_basis(T_s, 0, basis);
            ggml_backend_tensor_set(si.basis, basis.data(), 0, basis.size() * sizeof(float));
        }
        // pos counters 1..T
        {
            std::vector<float> pos(static_cast<size_t>(T_s));
            for (int t = 0; t < T_s; ++t) {
                pos[static_cast<size_t>(t)] = static_cast<float>(t + 1);
            }
            ggml_backend_tensor_set(si.pos, pos.data(), 0, pos.size() * sizeof(float));
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming implementation
// ---------------------------------------------------------------------------

namespace {

ggml_tensor * depthwise_time_nopad(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int k) {
    const int64_t D   = x->ne[0];
    const int64_t T   = x->ne[1];
    ggml_tensor * xw  = ggml_reshape_4d(ctx, x, D, T, 1, 1);
    xw                = ggml_cont(ctx, ggml_permute(ctx, xw, 2, 0, 1, 3));  // [T,1,D,1]
    ggml_tensor * knl = kernel;
    if (knl->type != GGML_TYPE_F32) {
        knl = ggml_cast(ctx, knl, GGML_TYPE_F32);
    }
    knl              = ggml_reshape_4d(ctx, knl, k, 1, 1, D);
    ggml_tensor * yw = ggml_conv_2d_dw_direct(ctx, knl, xw, 1, 1, 0, 0, 1, 1);  // [T-k+1,1,D,1]
    ggml_tensor * y  = ggml_cont(ctx, ggml_permute(ctx, yw, 1, 2, 0, 3));       // [D,T-k+1,1,1]
    return ggml_reshape_2d(ctx, y, D, y->ne[1]);
}

ggml_tensor * build_attention_stream(ggml_context *         ctx,
                                     AttnCtx &              ac,
                                     ZapLayerCacheTensors & c,
                                     ggml_tensor *          x_qkp,
                                     ggml_tensor *          x_vg) {
    const auto &      st = ac.cfg.stacks[static_cast<size_t>(ac.stack)];
    const std::string lp = "enc." + std::to_string(ac.stack) + "." + std::to_string(ac.layer) + ".";
    const int64_t     T  = x_qkp->ne[1];  // = ac.S
    const int         H  = st.heads;
    const int         qd = st.qdim;
    const int         vd = st.vdim;
    const int         pd = st.pdim;
    const int         L  = ac.cfg.left_context / st.ds;

    ggml_tensor * xn  = rms_norm_channels(ctx, x_qkp, host_scalar(ac.w, lp + "sa.in_norm.scale"),
                                          host_scalar(ac.w, lp + "sa.in_norm.eps"));
    ggml_tensor * qkp = linear(ctx, ac.w, lp + "sa.qkp_in_proj", xn);

    ggml_tensor * q_rows = slice_rows(ctx, qkp, 0, H * qd);
    ggml_tensor * k_rows = slice_rows(ctx, qkp, H * qd, H * qd);
    ggml_tensor * p_rows = slice_rows(ctx, qkp, 2 * H * qd, H * pd);

    ggml_tensor * q2 = ggml_reshape_3d(ctx, q_rows, qd, H, T);
    q2               = ggml_cont(ctx, ggml_permute(ctx, q2, 0, 2, 1, 3));  // [qd,S,H]
    ggml_tensor * k2 = ggml_scale(ctx, k_rows, 1.0f / std::sqrt(static_cast<float>(qd)));
    k2               = ggml_reshape_3d(ctx, k2, qd, H, T);
    k2               = ggml_cont(ctx, ggml_permute(ctx, k2, 0, 2, 1, 3));  // [qd,S,H]
    ggml_tensor * p2 = ggml_reshape_3d(ctx, p_rows, pd, H, T);
    p2               = ggml_cont(ctx, ggml_permute(ctx, p2, 0, 2, 1, 3));  // [pd,S,H]

    // key cache concat along time dim1
    ggml_tensor * k_full = ggml_concat(ctx, c.key_in, k2, /*dim=*/1);  // [qd,L+S,H]
    const int64_t KV     = k_full->ne[1];
    c.key_out            = ggml_cont(ctx, ggml_view_3d(ctx, k_full, qd, L, H, k_full->nb[1], k_full->nb[2],
                                                       static_cast<size_t>(ac.S) * k_full->nb[1]));
    ggml_set_output(c.key_out);

    ggml_tensor * scores = ggml_mul_mat(ctx, k_full, q2);  // [KV,S,H]

    ggml_tensor * rw       = ac.w.get(lp + "sa.rel_pos.weight");
    ggml_tensor * rw2      = ggml_reshape_2d(ctx, rw, 128, pd * H);
    ggml_tensor * rx       = ggml_mul_mat(ctx, rw2, ac.basis);
    rx                     = ggml_reshape_3d(ctx, rx, pd, H, rx->ne[1]);
    rx                     = ggml_cont(ctx, ggml_permute(ctx, rx, 0, 2, 1, 3));  // [pd,Trows,H]
    ggml_tensor * rel      = ggml_mul_mat(ctx, rx, p2);                          // [Trows,S,H]
    ggml_tensor * rel_view = ggml_view_3d(ctx, rel, KV, ac.S, H, rel->nb[1] - rel->nb[0], rel->nb[2],
                                          static_cast<size_t>(ac.S - 1) * rel->nb[0]);
    scores                 = ggml_add(ctx, scores, rel_view);
    if (ac.mask != nullptr) {
        scores = ggml_add(ctx, scores, ac.mask);
    }
    ggml_tensor * probs = ggml_soft_max(ctx, scores);  // dim0 keys

    ggml_tensor * vg   = linear(ctx, ac.w, lp + "sa.vg_in_proj", x_vg);
    const int     dv   = H * vd;
    ggml_tensor * vrow = slice_rows(ctx, vg, 0, dv);
    ggml_tensor * gin  = slice_rows(ctx, vg, dv, dv);
    ggml_tensor * gout = slice_rows(ctx, vg, 2 * dv, dv);
    ggml_tensor * v    = ggml_mul(ctx, vrow, ggml_sigmoid(ctx, gin));

    ggml_tensor * cs  = cumsum_time(ctx, v);
    ggml_tensor * sum = ggml_add(ctx, cs, c.attn_sum_in);
    ggml_tensor * wm  = ggml_mul(ctx, ggml_div(ctx, sum, ac.pos), ac.w.get(lp + "sa.wmean.weights"));
    c.attn_sum_out =
        ggml_cont(ctx, ggml_view_2d(ctx, sum, dv, 1, sum->nb[1], static_cast<size_t>(ac.S - 1) * sum->nb[1]));
    ggml_set_output(c.attn_sum_out);

    ggml_tensor * v3       = ggml_reshape_3d(ctx, v, vd, H, T);
    v3                     = ggml_cont(ctx, ggml_permute(ctx, v3, 1, 2, 0, 3));  // [S,vd,H]
    ggml_tensor * val_full = ggml_concat(ctx, c.val_in, v3, /*dim=*/0);          // [KV,vd,H]
    c.val_out              = ggml_cont(ctx, ggml_view_3d(ctx, val_full, L, vd, H, val_full->nb[1], val_full->nb[2],
                                                         static_cast<size_t>(ac.S) * val_full->nb[0]));
    ggml_set_output(c.val_out);

    ggml_tensor * o = ggml_mul_mat(ctx, val_full, probs);                // [vd,S,H]
    o               = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));  // [vd,H,S]
    o               = ggml_reshape_2d(ctx, o, dv, ac.S);
    o               = ggml_add(ctx, o, wm);
    o               = ggml_mul(ctx, o, ggml_sigmoid(ctx, gout));
    return linear(ctx, ac.w, lp + "sa.out_proj", o);
}

ggml_tensor * build_conv_stream(ggml_context *         ctx,
                                const Weights &        w,
                                const std::string &    lp,
                                ggml_tensor *          x,
                                int                    kernel,
                                ggml_tensor *          pos,
                                ZapLayerCacheTensors & c) {
    const int64_t D  = x->ne[0];
    const int64_t S  = x->ne[1];
    ggml_tensor * xy = linear(ctx, w, lp + "conv.in_proj", ggml_scale(ctx, x, 3.0f));
    ggml_tensor * cx = slice_rows(ctx, xy, 0, static_cast<int>(D));
    ggml_tensor * yg = ggml_sigmoid(ctx, slice_rows(ctx, xy, static_cast<int>(D), static_cast<int>(D)));

    ggml_tensor * cs  = cumsum_time(ctx, cx);
    ggml_tensor * sum = ggml_add(ctx, cs, c.conv_sum_in);
    ggml_tensor * wm  = ggml_mul(ctx, ggml_div(ctx, sum, pos), w.get(lp + "conv.wmean.weights"));
    c.conv_sum_out = ggml_cont(ctx, ggml_view_2d(ctx, sum, D, 1, sum->nb[1], static_cast<size_t>(S - 1) * sum->nb[1]));
    ggml_set_output(c.conv_sum_out);

    ggml_tensor * joined = ggml_concat(ctx, c.conv_in, cx, /*dim=*/1);  // [D,S+k-1]
    c.conv_out =
        ggml_cont(ctx, ggml_view_2d(ctx, joined, D, kernel - 1, joined->nb[1], static_cast<size_t>(S) * joined->nb[1]));
    ggml_set_output(c.conv_out);

    ggml_tensor * cv = depthwise_time_nopad(ctx, joined, w.get(lp + "conv.dw.weight"), kernel);  // [D,S]
    ggml_tensor * y  = ggml_add(ctx, cv, wm);
    y                = ggml_mul(ctx, y, yg);
    y                = ggml_silu(ctx, y);
    return linear(ctx, w, lp + "conv.out_proj", y);
}

ggml_tensor * causal_norm_stream(ggml_context *         ctx,
                                 ggml_tensor *          x,
                                 ggml_tensor *          pos,
                                 float                  scale,
                                 float                  offset,
                                 float                  ballast_frames_eff,
                                 ZapLayerCacheTensors & c) {
    const int64_t S     = x->ne[1];
    ggml_tensor * msq   = ggml_mean(ctx, ggml_sqr(ctx, x));
    ggml_tensor * cs    = cumsum_time(ctx, msq);
    ggml_tensor * stats = ggml_add(ctx, cs, c.norm_in);
    c.norm_out =
        ggml_cont(ctx, ggml_view_2d(ctx, stats, 1, 1, stats->nb[1], static_cast<size_t>(S - 1) * stats->nb[1]));
    ggml_set_output(c.norm_out);
    ggml_tensor * lengths = ggml_scale_bias(ctx, pos, 1.0f, ballast_frames_eff);
    ggml_tensor * ratio   = ggml_div(ctx, lengths, stats);
    ggml_tensor * scales  = ggml_sqrt(ctx, ratio);
    ggml_tensor * affine  = ggml_scale_bias(ctx, scales, scale, offset);
    return ggml_mul(ctx, x, affine);
}

ggml_tensor * build_layer_stream(ggml_context *         ctx,
                                 const ZapConfig &      cfg,
                                 const Weights &        w,
                                 int                    s,
                                 int                    l,
                                 ggml_tensor *          src,
                                 ggml_tensor *          basis,
                                 ggml_tensor *          mask,
                                 ggml_tensor *          pos,
                                 ZapLayerCacheTensors & c) {
    const auto &      st = cfg.stacks[static_cast<size_t>(s)];
    const std::string lp = "enc." + std::to_string(s) + "." + std::to_string(l) + ".";
    AttnCtx           ac(cfg, w);
    ac.stack = s;
    ac.layer = l;
    ac.S     = static_cast<int>(src->ne[1]);
    ac.KV    = ac.S + cfg.left_context / st.ds;
    ac.basis = basis;
    ac.mask  = mask;
    ac.pos   = pos;

    ggml_tensor * src_orig = src;
    ggml_tensor * pre_ff1  = src;
    ggml_tensor * ff1      = build_ff(ctx, w, lp + "ff1", src);
    src                    = ggml_add(ctx, src, ff1);
    ggml_tensor * attn     = build_attention_stream(ctx, ac, c, pre_ff1, src);
    src                    = ggml_add(ctx, src, attn);
    if (st.kernel > 0) {
        ggml_tensor * cv  = build_conv_stream(ctx, w, lp, src, st.kernel, pos, c);
        src               = ggml_add(ctx, src, cv);
        ggml_tensor * ff2 = build_ff(ctx, w, lp + "ff2", src);
        src               = ggml_add(ctx, src, ff2);
    }
    ggml_tensor * offset = ggml_scale(ctx, ggml_sub(ctx, src, src_orig), 0.25f);
    src                  = ggml_add(ctx, src_orig, offset);
    const float bframes  = 100.0f * std::fabs(host_scalar(w, lp + "norm.ballast_frames"));
    src = causal_norm_stream(ctx, src, pos, host_scalar(w, lp + "norm.scale"), host_scalar(w, lp + "norm.offset"),
                             bframes, c);
    return ggml_clamp(ctx, src, -5.0f, 5.0f);
}

std::string cache_name(const char * base, int s, int l) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "zap.%s.%d.%d", base, s, l);
    return buf;
}

}  // namespace

void zap_stream_state_init(const Weights & w, const ZapConfig & cfg, ZapStreamState & st) {
    st             = ZapStreamState{};
    st.chunk_index = 0;
    int idx        = 0;
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const auto & stg = cfg.stacks[static_cast<size_t>(s)];
        st.layer_base.push_back(idx);
        st.layer_count.push_back(stg.layers);
        const int L  = cfg.left_context / stg.ds;
        const int dv = stg.heads * stg.vdim;
        for (int l = 0; l < stg.layers; ++l, ++idx) {
            ZapLayerStreamCache c;
            c.key.assign(static_cast<size_t>(stg.qdim) * L * stg.heads, 0.0f);
            c.value.assign(static_cast<size_t>(L) * stg.vdim * stg.heads, 0.0f);
            if (stg.kernel > 0) {
                c.conv.assign(static_cast<size_t>(stg.dim) * (stg.kernel - 1), 0.0f);
            }
            const std::string lp      = "enc." + std::to_string(s) + "." + std::to_string(l) + ".";
            const float       bframes = 100.0f * std::fabs(host_scalar(w, lp + "norm.ballast_frames"));
            const float       brms    = host_scalar(w, lp + "norm.ballast_rms");
            c.norm_stats              = bframes * brms * brms;
            c.attn_sum.assign(static_cast<size_t>(dv), 0.0f);
            if (stg.kernel > 0) {
                c.conv_sum.assign(static_cast<size_t>(stg.dim), 0.0f);
            }
            st.layers.push_back(std::move(c));
        }
    }
}

transcribe_status zap_build_stream_graph(ggml_context *    ctx,
                                         const Weights &   w,
                                         const ZapConfig & cfg,
                                         bool              first_chunk,
                                         ZapStreamGraph &  g) {
    g          = ZapStreamGraph{};
    g.n_stacks = cfg.n_stacks;
    g.chunk    = cfg.chunk;
    g.T_mel    = 2 * cfg.chunk + 19;
    g.first    = first_chunk;
    if (!ctx) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const int chunk = cfg.chunk;
    const int T_mel = g.T_mel;

    g.mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, T_mel);
    ggml_set_name(g.mel, "zap.stream.mel");
    ggml_set_input(g.mel);
    g.lang_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(g.lang_ids, "zap.stream.lang");
    ggml_set_input(g.lang_ids);

    // Non-causal frontend on the sliding mel window.
    ggml_tensor * x = ggml_reshape_4d(ctx, g.mel, 80, T_mel, 1, 1);
    x               = ggml_conv_2d_direct(ctx, w.get("encoder_embed.conv.0.weight"), x, 1, 1, 1, 0, 1, 1);
    x               = swash(ctx, conv2d_bias(ctx, x, w, "encoder_embed.conv.0"));
    x               = ggml_conv_2d_direct(ctx, w.get("encoder_embed.conv.3.weight"), x, 2, 2, 0, 0, 1, 1);
    x               = swash(ctx, conv2d_bias(ctx, x, w, "encoder_embed.conv.3"));
    x               = ggml_conv_2d_direct(ctx, w.get("encoder_embed.conv.5.weight"), x, 2, 1, 0, 0, 1, 1);
    x               = swash(ctx, conv2d_bias(ctx, x, w, "encoder_embed.conv.5"));
    {
        ggml_tensor * bypass = x;
        ggml_tensor * y      = x;
        ggml_tensor * knl    = w.get("encoder_embed.convnext.depthwise_conv.weight");
        if (knl->type != GGML_TYPE_F32) {
            knl = ggml_cast(ctx, knl, GGML_TYPE_F32);
        }
        if (cfg.embed_causal) {
            ggml_tensor * z =
                ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, y->ne[0], 6, y->ne[2], y->ne[3]), 0.0f);
            y = ggml_concat(ctx, z, y, /*dim=*/1);
            y = ggml_conv_2d_dw_direct(ctx, knl, y, 1, 1, 3, 0, 1, 1);
        } else {
            y = ggml_conv_2d_dw_direct(ctx, knl, y, 1, 1, 3, 3, 1, 1);
        }
        y = conv2d_bias(ctx, y, w, "encoder_embed.convnext.depthwise_conv");
        y = ggml_conv_2d_direct(ctx, w.get("encoder_embed.convnext.pointwise_conv1.weight"), y, 1, 1, 0, 0, 1, 1);
        y = swash(ctx, conv2d_bias(ctx, y, w, "encoder_embed.convnext.pointwise_conv1"));
        y = ggml_conv_2d_direct(ctx, w.get("encoder_embed.convnext.pointwise_conv2.weight"), y, 1, 1, 0, 0, 1, 1);
        y = conv2d_bias(ctx, y, w, "encoder_embed.convnext.pointwise_conv2");
        x = ggml_add(ctx, bypass, y);
    }
    x                = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x                = ggml_reshape_2d(ctx, x, 19 * 128, x->ne[2] * x->ne[3]);
    x                = linear(ctx, w, "encoder_embed.out", x);
    x                = ggml_scale(ctx, x, 0.15f);
    const int T_feat = static_cast<int>(x->ne[1]);
    if (chunk + 3 > T_feat) {
        return TRANSCRIBE_ERR_GGUF;
    }
    (void) first_chunk;
    ggml_tensor * sl0 = ggml_cont(ctx, ggml_view_2d(ctx, x, 256, chunk, x->nb[1], 0));
    ggml_tensor * sl1 = ggml_cont(ctx, ggml_view_2d(ctx, x, 256, chunk, x->nb[1], static_cast<size_t>(3) * x->nb[1]));
    g.sel_first       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    g.sel_rest        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(g.sel_first);
    ggml_set_input(g.sel_rest);
    x                      = ggml_add(ctx, ggml_mul(ctx, sl0, g.sel_first), ggml_mul(ctx, sl1, g.sel_rest));
    ggml_tensor * lang_vec = ggml_reshape_2d(ctx, ggml_get_rows(ctx, w.get("lang_embed.weight"), g.lang_ids), 256, 1);
    x                      = ggml_add(ctx, x, lang_vec);

    ggml_tensor * cur = x;
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const auto & st   = cfg.stacks[static_cast<size_t>(s)];
        const int    ds   = st.ds;
        const int    S    = chunk / ds;
        const int    L    = cfg.left_context / ds;
        const int    full = ds * cfg.stacks[0].dim;
        if (ds > 1) {
            cur = ggml_reshape_2d(ctx, cur, full, S);
        }
        auto & si = g.stacks[s];
        si.basis  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2 * S + L - 1);
        ggml_set_input(si.basis);
        si.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L + S, S);
        ggml_set_input(si.mask);
        si.pos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, S);
        ggml_set_input(si.pos);
        si.layers.resize(static_cast<size_t>(st.layers));

        ggml_tensor * src_orig = cur;
        ggml_tensor * pw       = w.get("enc." + std::to_string(s) + ".proj.weight");
        ggml_tensor * pw_eff   = pw;
        if (cfg.proj_raw) {
            const float scale = static_cast<float>((1.0 / std::sqrt(static_cast<double>(full))) / 0.3);
            pw_eff            = ggml_scale(ctx, pw, scale);
        }
        ggml_tensor *      src_t    = ggml_mul_mat(ctx, pw_eff, src_orig);
        const float        in_scale = host_scalar(w, "enc." + std::to_string(s) + ".input_scale");
        const int          rscale_n = st.layers + 1;
        std::vector<float> rscales(static_cast<size_t>(rscale_n));
        {
            ggml_tensor * rw = w.get("enc." + std::to_string(s) + ".residual_scales");
            for (int i = 0; i < rscale_n; ++i) {
                rscales[static_cast<size_t>(i)] = static_cast<const float *>(rw->data)[i];
            }
        }
        ggml_tensor * bypass = ggml_scale(ctx, src_t, rscales[0]);
        ggml_tensor * src    = ggml_scale(ctx, src_t, in_scale);

        for (int l = 0; l < st.layers; ++l) {
            auto &    c  = si.layers[static_cast<size_t>(l)];
            const int dv = st.heads * st.vdim;
            c.key_in     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, st.qdim, L, st.heads);
            ggml_set_name(c.key_in, cache_name("key_in", s, l).c_str());
            ggml_set_input(c.key_in);
            c.val_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, st.vdim, st.heads);
            ggml_set_name(c.val_in, cache_name("val_in", s, l).c_str());
            ggml_set_input(c.val_in);
            c.norm_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            ggml_set_input(c.norm_in);
            c.attn_sum_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dv);
            ggml_set_input(c.attn_sum_in);
            if (st.kernel > 0) {
                c.conv_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, st.dim, st.kernel - 1);
                ggml_set_input(c.conv_in);
                c.conv_sum_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, st.dim);
                ggml_set_input(c.conv_sum_in);
            }
            src    = build_layer_stream(ctx, cfg, w, s, l, src, si.basis, si.mask, si.pos, c);
            bypass = ggml_add(ctx, bypass, ggml_scale(ctx, src, rscales[static_cast<size_t>(l + 1)]));
        }
        ggml_tensor * pw_t  = ggml_cont(ctx, ggml_transpose(ctx, pw_eff));
        ggml_tensor * delta = ggml_mul_mat(ctx, pw_t, bypass);
        cur                 = ggml_add(ctx, src_orig, delta);
        if (ds > 1) {
            cur = ggml_reshape_2d(ctx, cur, cfg.stacks[0].dim, chunk);
        }
    }

    const int od        = cfg.out_ds;
    cur                 = ggml_reshape_2d(ctx, cur, cur->ne[0] * od, cur->ne[1] / od);
    const int     T_out = (chunk + od - 1) / od;
    ggml_tensor * out   = ggml_cont(ctx, ggml_view_2d(ctx, cur, cur->ne[0], T_out, cur->nb[1], 0));
    out = rms_norm_channels(ctx, out, host_scalar(w, "enc.out_norm.scale"), host_scalar(w, "enc.out_norm.eps"));
    ggml_set_name(out, "stream.final");
    ggml_set_output(out);
    g.output = out;

    g.graph = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(g.graph, out);
    for (int s = 0; s < cfg.n_stacks; ++s) {
        for (auto & c : g.stacks[s].layers) {
            ggml_tensor * outs[] = { c.key_out, c.val_out, c.conv_out, c.norm_out, c.attn_sum_out, c.conv_sum_out };
            for (ggml_tensor * t : outs) {
                if (t != nullptr) {
                    ggml_build_forward_expand(g.graph, t);
                }
            }
        }
    }
    return TRANSCRIBE_OK;
}

void zap_fill_stream_inputs(const ZapStreamGraph & g,
                            const ZapConfig &      cfg,
                            const ZapStreamState & st,
                            const float *          mel,
                            int                    lang) {
    ggml_backend_tensor_set(g.mel, mel, 0, static_cast<size_t>(g.T_mel) * 80 * sizeof(float));
    int32_t lid = lang;
    ggml_backend_tensor_set(g.lang_ids, &lid, 0, sizeof(lid));
    {
        const float sf = st.chunk_index == 0 ? 1.0f : 0.0f;
        const float sr = 1.0f - sf;
        ggml_backend_tensor_set(g.sel_first, &sf, 0, sizeof(float));
        ggml_backend_tensor_set(g.sel_rest, &sr, 0, sizeof(float));
    }

    int idx = 0;
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const auto & stg = cfg.stacks[static_cast<size_t>(s)];
        const auto & si  = g.stacks[s];
        const int    S   = g.chunk / stg.ds;
        const int    L   = cfg.left_context / stg.ds;
        const int    KV  = L + S;
        {
            std::vector<float> basis;
            zap_make_angular_basis(S, L, basis);
            ggml_backend_tensor_set(si.basis, basis.data(), 0, basis.size() * sizeof(float));
        }
        {
            std::vector<float> pos(static_cast<size_t>(S));
            const int          processed = st.chunk_index * S;
            for (int t = 0; t < S; ++t) {
                pos[static_cast<size_t>(t)] = static_cast<float>(processed + t + 1);
            }
            ggml_backend_tensor_set(si.pos, pos.data(), 0, pos.size() * sizeof(float));
        }
        {
            const int          seen      = std::min(st.chunk_index * S, L);
            const int          pad_slots = L - seen;
            std::vector<float> m(static_cast<size_t>(KV) * S);
            for (int q = 0; q < S; ++q) {
                for (int j = 0; j < KV; ++j) {
                    m[static_cast<size_t>(j) + static_cast<size_t>(KV) * q] = j < pad_slots ? -1000.0f : 0.0f;
                }
            }
            ggml_backend_tensor_set(si.mask, m.data(), 0, m.size() * sizeof(float));
        }
        for (int l = 0; l < stg.layers; ++l, ++idx) {
            const auto & c  = si.layers[static_cast<size_t>(l)];
            const auto & cs = st.layers[static_cast<size_t>(idx)];
            ggml_backend_tensor_set(c.key_in, cs.key.data(), 0, cs.key.size() * sizeof(float));
            ggml_backend_tensor_set(c.val_in, cs.value.data(), 0, cs.value.size() * sizeof(float));
            ggml_backend_tensor_set(c.norm_in, &cs.norm_stats, 0, sizeof(float));
            ggml_backend_tensor_set(c.attn_sum_in, cs.attn_sum.data(), 0, cs.attn_sum.size() * sizeof(float));
            if (c.conv_in != nullptr) {
                ggml_backend_tensor_set(c.conv_in, cs.conv.data(), 0, cs.conv.size() * sizeof(float));
                ggml_backend_tensor_set(c.conv_sum_in, cs.conv_sum.data(), 0, cs.conv_sum.size() * sizeof(float));
            }
        }
    }
}

void zap_read_stream_outputs(const ZapStreamGraph & g, const ZapConfig & cfg, ZapStreamState & st) {
    int idx = 0;
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const auto & stg = cfg.stacks[static_cast<size_t>(s)];
        for (int l = 0; l < stg.layers; ++l, ++idx) {
            const auto & c  = g.stacks[s].layers[static_cast<size_t>(l)];
            auto &       cs = st.layers[static_cast<size_t>(idx)];
            ggml_backend_tensor_get(c.key_out, cs.key.data(), 0, cs.key.size() * sizeof(float));
            ggml_backend_tensor_get(c.val_out, cs.value.data(), 0, cs.value.size() * sizeof(float));
            ggml_backend_tensor_get(c.norm_out, &cs.norm_stats, 0, sizeof(float));
            ggml_backend_tensor_get(c.attn_sum_out, cs.attn_sum.data(), 0, cs.attn_sum.size() * sizeof(float));
            if (c.conv_out != nullptr) {
                ggml_backend_tensor_get(c.conv_out, cs.conv.data(), 0, cs.conv.size() * sizeof(float));
                ggml_backend_tensor_get(c.conv_sum_out, cs.conv_sum.data(), 0, cs.conv_sum.size() * sizeof(float));
            }
        }
    }
}

}  // namespace transcribe::tinyasr
