#include "frontend.h"

#include "conformer/conformer.h"
#include "encoder.h"
#include "ggml.h"
#include "transcribe-kaldi-fbank.h"

#include <string>

namespace transcribe::tinyasr {

namespace {

KaldiFbankParams fbank_params() {
    KaldiFbankParams p;
    p.n_mels          = 80;
    p.sample_rate     = 16000;
    p.win_length      = 400;
    p.hop_length      = 160;
    p.lfr_m           = 1;
    p.lfr_n           = 1;
    p.d_input         = p.n_mels;
    p.upscale_samples = false;
    p.lhotse          = true;
    return p;
}

ggml_tensor * conv(ggml_context *      ctx,
                   const Weights &     w,
                   ggml_tensor *       x,
                   const std::string & name,
                   int                 stride_f,
                   int                 stride_t,
                   int                 pad_f) {
    // The direct CPU op keeps F32 and tiles im2col instead of expanding the full utterance.
    x = ggml_conv_2d_direct(ctx, w.get(name + ".weight"), x, stride_f, stride_t, pad_f, 0, 1, 1);
    return conformer::add_conv_bias(ctx, x, w.get(name + ".bias"));
}

}  // namespace

int compute_fbank(const float * samples, int n_samples, std::vector<float> & mel) {
    static const KaldiFbankFrontend frontend(fbank_params());
    return frontend.compute(samples, n_samples > 0 ? static_cast<size_t>(n_samples) : 0, mel);
}

ggml_tensor * subsample(ggml_context * ctx, const Weights & w, ggml_tensor * mel, SubsampleCache * cache) {
    // ggml dimensions are frequency, time, channels. Only the middle layer strides in time.
    ggml_tensor * x = swoosh_r(ctx, conv(ctx, w, mel, "encoder_embed.conv.0", 1, 1, 1));
    x               = swoosh_r(ctx, conv(ctx, w, x, "encoder_embed.conv.4", 2, 2, 0));
    x               = swoosh_r(ctx, conv(ctx, w, x, "encoder_embed.conv.7", 2, 1, 0));

    const int     chunk = w.config.chunk;
    ggml_tensor * y     = x;
    if (cache) {
        // The last three stem frames are future context, not part of this chunk.
        // Carry the three frames immediately before them into the next call.
        cache->input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, x->ne[0], 3, x->ne[2]);
        ggml_set_input(cache->input);
        y = ggml_concat(ctx, cache->input, x, 1);
        cache->output =
            ggml_cont(ctx, ggml_view_3d(ctx, x, x->ne[0], 3, x->ne[2], x->nb[1], x->nb[2], (chunk - 3) * x->nb[1]));
        ggml_set_output(cache->output);
        x = ggml_view_3d(ctx, x, x->ne[0], chunk, x->ne[2], x->nb[1], x->nb[2], 0);
    }

    y = conformer::conv_2d_dw_direct_f32(ctx, w.get("encoder_embed.convnext.depthwise_conv.weight"), y, 1, 1, 3,
                                         cache ? 0 : 3, 1, 1);
    y = conformer::add_conv_bias(ctx, y, w.get("encoder_embed.convnext.depthwise_conv.bias"));
    y = swoosh_l(ctx, conv(ctx, w, y, "encoder_embed.convnext.pointwise_conv1", 1, 1, 0));
    y = conv(ctx, w, y, "encoder_embed.convnext.pointwise_conv2", 1, 1, 0);
    x = ggml_add(ctx, y, x);

    // Flatten channels and frequency with frequency varying fastest.
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x = ggml_reshape_2d(ctx, x, x->ne[0] * x->ne[1], x->ne[2]);
    x = ggml_add(ctx, ggml_mul_mat(ctx, w.get("encoder_embed.out.weight"), x), w.get("encoder_embed.out.bias"));
    return bias_norm(ctx, x, w.get("encoder_embed.out_norm.bias"), w.get("encoder_embed.out_norm.log_scale"));
}

}  // namespace transcribe::tinyasr
