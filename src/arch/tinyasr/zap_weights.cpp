#include "transcribe-log.h"
#include "transcribe-weights-util.h"
#include "weights.h"

#include <cstdio>
#include <string>

namespace transcribe::tinyasr {

namespace {

#define GET_ZAP(name, types, ...)                                                                             \
    do {                                                                                                      \
        const std::string _zname = (name);                                                                    \
        ggml_tensor *     _t =                                                                                \
            transcribe::weights::find_tensor(ctx, _zname.c_str(), { types }, { __VA_ARGS__ }, "tinyasr-zap"); \
        if (!_t) {                                                                                            \
            return TRANSCRIBE_ERR_GGUF;                                                                       \
        }                                                                                                     \
        weights.tensors[_zname] = _t;                                                                         \
    } while (0)

#define GET_ZAP_F32(name, ...)  GET_ZAP(name, GGML_TYPE_F32, __VA_ARGS__)
#define GET_ZAP_LIN(name, ...)  GET_ZAP(name, TRANSCRIBE_QUANT_LINEAR_TYPES, __VA_ARGS__)
#define GET_ZAP_CONV(name, ...) GET_ZAP(name, TRANSCRIBE_QUANT_CONV_TYPES, __VA_ARGS__)
#define GET_ZAP_LINEAR(prefix, in, out)       \
    do {                                      \
        const std::string _p = (prefix);      \
        GET_ZAP_LIN(_p + ".weight", in, out); \
        GET_ZAP_F32(_p + ".bias", out);       \
    } while (0)

std::string layer_prefix(int s, int l) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "enc.%d.%d.", s, l);
    return buf;
}

std::string stack_prefix(int s) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "enc.%d.", s);
    return buf;
}

}  // namespace

transcribe_status zap_bind_weights(ggml_context * ctx, Weights & weights, ZapConfig & cfg) {
    if (!ctx) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    weights.tensors.clear();

    // Frontend: 3 conv2d layers + ConvNeXt.
    GET_ZAP_CONV("encoder_embed.conv.0.weight", 3, 3, 1, 16);
    GET_ZAP_F32("encoder_embed.conv.0.bias", 16);
    GET_ZAP_CONV("encoder_embed.conv.3.weight", 3, 3, 16, 64);
    GET_ZAP_F32("encoder_embed.conv.3.bias", 64);
    GET_ZAP_CONV("encoder_embed.conv.5.weight", 3, 3, 64, 128);
    GET_ZAP_F32("encoder_embed.conv.5.bias", 128);
    GET_ZAP_CONV("encoder_embed.convnext.depthwise_conv.weight", 7, 7, 1, 128);
    GET_ZAP_F32("encoder_embed.convnext.depthwise_conv.bias", 128);
    GET_ZAP_CONV("encoder_embed.convnext.pointwise_conv1.weight", 1, 1, 128, 384);
    GET_ZAP_F32("encoder_embed.convnext.pointwise_conv1.bias", 384);
    GET_ZAP_CONV("encoder_embed.convnext.pointwise_conv2.weight", 1, 1, 384, 128);
    GET_ZAP_F32("encoder_embed.convnext.pointwise_conv2.bias", 128);
    GET_ZAP_LINEAR("encoder_embed.out", 128 * 19, 256);

    GET_ZAP_F32("lang_embed.weight", 256, 16);
    GET_ZAP_F32("lang_dec.weight", cfg.decoder_dim, 16);
    GET_ZAP_F32("enc.out_norm.scale", 1);
    GET_ZAP_F32("enc.out_norm.eps", 1);

    const int input_dim = cfg.stacks[0].dim;
    for (int s = 0; s < cfg.n_stacks; ++s) {
        auto &            st   = cfg.stacks[static_cast<size_t>(s)];
        const std::string sp   = stack_prefix(s);
        const int         full = st.ds * input_dim;
        // B's quant policy pins enc.<s>.proj.weight F32-only (the runtime
        // applies the OrthogonalLinear factor and transposes it).
        GET_ZAP_F32(sp + "proj.weight", full, st.dim);
        GET_ZAP_F32(sp + "residual_scales", st.layers + 1);
        GET_ZAP_F32(sp + "input_scale", 1);

        if (st.ff <= 0) {
            const std::string probe_name = sp + "0.ff1.in_proj.weight";
            ggml_tensor *     probe      = ggml_get_tensor(ctx, probe_name.c_str());
            if (!probe || probe->ne[0] != st.dim) {
                return TRANSCRIBE_ERR_GGUF;
            }
            st.ff = static_cast<int>(probe->ne[1]);
        }
        for (int l = 0; l < st.layers; ++l) {
            const std::string lp = layer_prefix(s, l);
            GET_ZAP_F32(lp + "norm.scale", 1);
            GET_ZAP_F32(lp + "norm.offset", 1);
            GET_ZAP_F32(lp + "norm.ballast_rms", 1);
            GET_ZAP_F32(lp + "norm.ballast_frames", 1);
            GET_ZAP_F32(lp + "sa.in_norm.scale", 1);
            GET_ZAP_F32(lp + "sa.in_norm.eps", 1);
            GET_ZAP_LINEAR(lp + "sa.qkp_in_proj", st.dim, st.heads * (2 * st.qdim + st.pdim));
            GET_ZAP_LINEAR(lp + "sa.vg_in_proj", st.dim, 3 * st.heads * st.vdim);
            GET_ZAP_LINEAR(lp + "sa.out_proj", st.heads * st.vdim, st.dim);
            GET_ZAP_F32(lp + "sa.rel_pos.weight", 2 * cfg.num_freqs, st.pdim, st.heads);
            GET_ZAP_F32(lp + "sa.wmean.weights", st.heads * st.vdim);

            const std::string ff1 = lp + "ff1";
            GET_ZAP_LINEAR(ff1 + ".in_proj", st.dim, st.ff);
            GET_ZAP_LINEAR(ff1 + ".out_proj", st.ff, st.dim);
            if (st.kernel > 0) {
                const std::string ff2 = lp + "ff2";
                GET_ZAP_LINEAR(ff2 + ".in_proj", st.dim, st.ff);
                GET_ZAP_LINEAR(ff2 + ".out_proj", st.ff, st.dim);
                GET_ZAP_LINEAR(lp + "conv.in_proj", st.dim, 2 * st.dim);
                GET_ZAP_CONV(lp + "conv.dw.weight", st.kernel, 1, st.dim);
                GET_ZAP_F32(lp + "conv.wmean.weights", st.dim);
                GET_ZAP_LINEAR(lp + "conv.out_proj", st.dim, st.dim);
            }
        }
    }

    const int k1 = cfg.dec_conv2_k > 1 ? cfg.context - cfg.dec_conv2_k + 1 : cfg.context;
    if (k1 <= 0) {
        return TRANSCRIBE_ERR_GGUF;
    }
    GET_ZAP_LIN("decoder.embedding.weight", cfg.decoder_dim, cfg.vocab);
    GET_ZAP_CONV("decoder.conv.weight", k1, 4, cfg.decoder_dim);
    GET_ZAP_CONV("decoder.conv2_dw.weight", cfg.dec_conv2_k, 1, cfg.decoder_dim);
    GET_ZAP_F32("decoder.conv2_dw.bias", cfg.decoder_dim);
    GET_ZAP_LINEAR("decoder.conv2_in", cfg.decoder_dim, cfg.decoder_dim);
    GET_ZAP_LIN("decoder.conv2_out.weight", cfg.decoder_dim / 2, cfg.decoder_dim);
    GET_ZAP_F32("decoder.conv2_gate.g", 1);

    GET_ZAP_LINEAR("joiner.encoder_proj", 512, cfg.joiner_dim);
    GET_ZAP_LINEAR("joiner.decoder_proj", cfg.decoder_dim, cfg.joiner_dim);
    GET_ZAP_LINEAR("joiner.output_linear", cfg.joiner_dim, cfg.vocab);
    GET_ZAP_LINEAR("joiner.duration_linear", cfg.joiner_dim, 5);

    return TRANSCRIBE_OK;
}

#undef GET_ZAP_LINEAR
#undef GET_ZAP_CONV
#undef GET_ZAP_LIN
#undef GET_ZAP_F32
#undef GET_ZAP

}  // namespace transcribe::tinyasr
