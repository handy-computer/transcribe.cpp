// Zipformer2. Activations use ggml [channels, time] except inside
// depthwise convolutions and attention, where time is a reduction axis.
#include "encoder.h"

#include "conformer/conformer.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "read_batch.h"
#include "transcribe-debug.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace transcribe::tinyasr {

static ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, float shift, float offset) {
    ggml_tensor * y = ggml_softplus(ctx, ggml_scale_bias(ctx, x, 1.0f, -shift));
    y               = ggml_sub(ctx, y, ggml_scale(ctx, x, 0.08f));
    return ggml_scale_bias(ctx, y, 1.0f, -offset);
}

ggml_tensor * swoosh_l(ggml_context * ctx, ggml_tensor * x) {
    return swoosh(ctx, x, 4.0f, 0.035f);
}

ggml_tensor * swoosh_r(ggml_context * ctx, ggml_tensor * x) {
    return swoosh(ctx, x, 1.0f, 0.313261687f);
}

ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, ggml_tensor * log_scale) {
    // The bias affects only the denominator. The numerator is the original x.
    ggml_tensor * rms   = ggml_sqrt(ctx, ggml_mean(ctx, ggml_sqr(ctx, ggml_sub(ctx, x, bias))));
    ggml_tensor * scale = ggml_repeat(ctx, ggml_exp(ctx, log_scale), rms);
    return ggml_mul(ctx, x, ggml_div(ctx, scale, rms));
}

static ggml_tensor * linear(ggml_context * ctx, const Weights & w, ggml_tensor * x, const std::string & prefix) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w.get(prefix + ".weight"), x), w.get(prefix + ".bias"));
}

static ggml_tensor * channels(ggml_context * ctx, ggml_tensor * x, int64_t start, int64_t count) {
    return ggml_view_2d(ctx, x, count, x->ne[1], x->nb[1], start * x->nb[0]);
}

static ggml_tensor * bypass(ggml_context * ctx, ggml_tensor * original, ggml_tensor * x, ggml_tensor * scale) {
    return ggml_add(ctx, original, ggml_mul(ctx, ggml_sub(ctx, x, original), scale));
}

static ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias) {
    const int64_t dim    = x->ne[0];
    const int64_t frames = x->ne[1];
    const int64_t factor = bias->ne[0];
    const int64_t groups = (frames + factor - 1) / factor;
    const int64_t pad    = groups * factor - frames;
    if (pad > 0) {
        ggml_tensor * last = ggml_view_2d(ctx, x, dim, 1, x->nb[1], (frames - 1) * x->nb[1]);
        x                  = ggml_concat(ctx, x, ggml_repeat_4d(ctx, last, dim, pad, 1, 1), 1);
    }
    // One learned distribution over offsets inside each group of frames.
    x = ggml_reshape_3d(ctx, x, dim, factor, groups);
    x = ggml_cont(ctx, ggml_transpose(ctx, x));
    x = ggml_mul_mat(ctx, ggml_soft_max(ctx, bias), x);
    return ggml_reshape_2d(ctx, x, dim, groups);
}

static ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int factor, int64_t frames) {
    const int64_t dim = x->ne[0];
    x                 = ggml_reshape_3d(ctx, x, dim, 1, x->ne[1]);
    x                 = ggml_repeat_4d(ctx, x, dim, factor, x->ne[2], 1);
    return ggml_view_2d(ctx, x, dim, frames, x->nb[1], 0);
}

static ggml_tensor * head_view(ggml_context * ctx, ggml_tensor * x, int heads, int dim, int start) {
    // [head dimension, time, heads] inside a packed projection.
    return ggml_view_3d(ctx, x, dim, x->ne[1], heads, x->nb[1], dim * x->nb[0], start * x->nb[0]);
}

struct Chunk {
    EncoderInputs & inputs;
    int             left;
    ggml_tensor *   mask;
};

// Keep the joined tensor until the host reads its last 'left' frames.
// The causal convolutions have shorter histories than the attention heads.
static ggml_tensor * prepend_cache(ggml_context * ctx, EncoderInputs & inputs, ggml_tensor * x, int left) {
    ggml_tensor * previous = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, x->ne[0], left);
    ggml_set_input(previous);
    ggml_tensor * joined = ggml_concat(ctx, previous, x, 1);
    ggml_set_output(joined);
    inputs.cache.push_back({ previous, joined });
    return joined;
}

static ggml_tensor * attention_weights(ggml_context *      ctx,
                                       const Weights &     w,
                                       ggml_tensor *       x,
                                       ggml_tensor *       positions,
                                       const std::string & prefix,
                                       const Stage &       stage,
                                       Chunk *             chunk) {
    const int64_t frames = x->ne[1];
    const int     heads  = stage.heads;
    const int     qdim   = stage.query_head_dim;
    const int     pdim   = stage.pos_head_dim;
    ggml_tensor * qkp    = linear(ctx, w, x, prefix + ".in_proj");
    ggml_tensor * q      = head_view(ctx, qkp, heads, qdim, 0);
    ggml_tensor * k;
    if (chunk) {
        k = channels(ctx, qkp, heads * qdim, heads * qdim);
        k = head_view(ctx, prepend_cache(ctx, chunk->inputs, k, chunk->left), heads, qdim, 0);
    } else {
        k = head_view(ctx, qkp, heads, qdim, heads * qdim);
    }
    ggml_tensor * p   = head_view(ctx, qkp, heads, pdim, heads * 2 * qdim);
    ggml_tensor * pos = ggml_mul_mat(ctx, w.get(prefix + ".linear_pos.weight"), positions);
    ggml_tensor * rel = ggml_mul_mat(ctx, head_view(ctx, pos, heads, pdim, 0), p);
    // Relative column T - 1 + key - query. Advancing one query also moves
    // the start of the row one column to the left.
    rel =
        ggml_view_3d(ctx, rel, k->ne[1], frames, heads, rel->nb[1] - rel->nb[0], rel->nb[2], (frames - 1) * rel->nb[0]);
    ggml_tensor * scores = ggml_add(ctx, ggml_mul_mat(ctx, k, q), rel);
    if (chunk) {
        scores = ggml_add(ctx, scores, chunk->mask);
    }
    return ggml_soft_max(ctx, scores);
}

static ggml_tensor * nonlinear_attention(ggml_context *      ctx,
                                         const Weights &     w,
                                         ggml_tensor *       x,
                                         ggml_tensor *       attn,
                                         const std::string & prefix,
                                         Chunk *             chunk) {
    ggml_tensor * sxy = linear(ctx, w, x, prefix + ".in_proj");
    const int64_t dim = sxy->ne[0] / 3;
    ggml_tensor * s   = ggml_tanh(ctx, channels(ctx, sxy, 0, dim));
    ggml_tensor * v   = ggml_mul(ctx, s, channels(ctx, sxy, dim, dim));
    if (chunk) {
        v = prepend_cache(ctx, chunk->inputs, v, chunk->left);
    }
    ggml_tensor * a = ggml_view_2d(ctx, attn, attn->ne[0], attn->ne[1], attn->nb[1], 0);
    v               = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), a);
    v               = ggml_mul(ctx, v, channels(ctx, sxy, 2 * dim, dim));
    return ggml_add(ctx, x, linear(ctx, w, v, prefix + ".out_proj"));
}

static ggml_tensor * self_attention(ggml_context *      ctx,
                                    const Weights &     w,
                                    ggml_tensor *       x,
                                    ggml_tensor *       attn,
                                    const std::string & prefix,
                                    Chunk *             chunk) {
    const int64_t heads = attn->ne[2];
    ggml_tensor * v     = linear(ctx, w, x, prefix + ".in_proj");
    if (chunk) {
        v = prepend_cache(ctx, chunk->inputs, v, chunk->left);
    }
    const int64_t dim = v->ne[0];
    v                 = ggml_reshape_3d(ctx, v, dim / heads, heads, v->ne[1]);
    v                 = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
    v                 = ggml_mul_mat(ctx, v, attn);
    v                 = ggml_cont_2d(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), dim, x->ne[1]);
    return ggml_add(ctx, x, linear(ctx, w, v, prefix + ".out_proj"));
}

static ggml_tensor * feed_forward(ggml_context * ctx, const Weights & w, ggml_tensor * x, const std::string & prefix) {
    ggml_tensor * y = swoosh_l(ctx, linear(ctx, w, x, prefix + ".in_proj"));
    return ggml_add(ctx, x, linear(ctx, w, y, prefix + ".out_proj"));
}

static ggml_tensor * depthwise(ggml_context *      ctx,
                               const Weights &     w,
                               ggml_tensor *       x,
                               const std::string & prefix,
                               int                 padding) {
    ggml_tensor * kernel = w.get(prefix + ".weight");
    kernel               = ggml_reshape_4d(ctx, kernel, kernel->ne[0], 1, 1, x->ne[1]);
    x                    = ggml_reshape_4d(ctx, x, x->ne[0], 1, x->ne[1], 1);
    x                    = conformer::conv_2d_dw_direct_f32(ctx, kernel, x, 1, 1, padding, 0, 1, 1);
    x                    = conformer::add_conv_bias(ctx, x, w.get(prefix + ".bias"));
    return ggml_reshape_2d(ctx, x, x->ne[0], x->ne[2]);
}

static ggml_tensor * chunk_scale(ggml_context * ctx, ggml_tensor * edges, int64_t frames) {
    const int64_t kernel = edges->ne[0];
    const int64_t dim    = edges->ne[1];
    // Both corrections apply in the overlap, including chunks shorter than a kernel.
    const int64_t n      = std::min(kernel, frames);
    ggml_tensor * left   = ggml_view_2d(ctx, edges, n, dim, edges->nb[1], 0);
    ggml_tensor * right  = ggml_view_2d(ctx, edges, n, dim, edges->nb[1], edges->nb[2] + (kernel - n) * edges->nb[0]);
    if (frames > kernel) {
        const int pad = static_cast<int>(frames - kernel);
        left          = ggml_pad(ctx, left, pad, 0, 0, 0);
        right         = ggml_pad_ext(ctx, right, pad, 0, 0, 0, 0, 0, 0, 0);
    }
    return ggml_scale_bias(ctx, ggml_add(ctx, left, right), 1.0f, 1.0f);
}

static ggml_tensor * convolution(ggml_context *      ctx,
                                 const Weights &     w,
                                 ggml_tensor *       x,
                                 const std::string & prefix,
                                 Chunk *             chunk) {
    const int64_t dim   = x->ne[0];
    ggml_tensor * y     = linear(ctx, w, x, prefix + ".in_proj");
    ggml_tensor * gate  = ggml_sigmoid(ctx, channels(ctx, y, dim, dim));
    ggml_tensor * gated = ggml_mul(ctx, gate, channels(ctx, y, 0, dim));
    y                   = ggml_cont(ctx, ggml_transpose(ctx, gated));
    ggml_tensor * edges = w.get(prefix + ".dw.chunkwise_conv_scale");
    const int     pad   = static_cast<int>(edges->ne[0] / 2);
    ggml_tensor * left  = chunk ? ggml_cont(ctx, ggml_transpose(ctx, prepend_cache(ctx, chunk->inputs, gated, pad))) :
                                  ggml_pad_ext(ctx, y, pad, 0, 0, 0, 0, 0, 0, 0);
    ggml_tensor * past  = depthwise(ctx, w, left, prefix + ".dw.causal_conv", 0);
    ggml_tensor * centered = depthwise(ctx, w, y, prefix + ".dw.chunkwise_conv", pad);
    y                      = ggml_add(ctx, past, ggml_mul(ctx, centered, chunk_scale(ctx, edges, x->ne[1])));
    y                      = swoosh_r(ctx, ggml_cont(ctx, ggml_transpose(ctx, y)));
    return ggml_add(ctx, x, linear(ctx, w, y, prefix + ".out_proj"));
}

static ggml_tensor * layer(ggml_context *      ctx,
                           const Weights &     w,
                           ggml_tensor *       x,
                           ggml_tensor *       positions,
                           const std::string & prefix,
                           const Stage &       stage,
                           Chunk *             chunk) {
    ggml_tensor * original = x;
    // All three attention branches use scores from the unmodified layer input.
    ggml_tensor * attn     = attention_weights(ctx, w, x, positions, prefix + ".attn", stage, chunk);
    x                      = feed_forward(ctx, w, x, prefix + ".ff1");
    x                      = nonlinear_attention(ctx, w, x, attn, prefix + ".nlin", chunk);
    x                      = self_attention(ctx, w, x, attn, prefix + ".sa1", chunk);
    x                      = convolution(ctx, w, x, prefix + ".conv1", chunk);
    x                      = feed_forward(ctx, w, x, prefix + ".ff2");
    x                      = bypass(ctx, original, x, w.get(prefix + ".bypass_mid.bypass_scale"));
    x                      = self_attention(ctx, w, x, attn, prefix + ".sa2", chunk);
    x                      = convolution(ctx, w, x, prefix + ".conv2", chunk);
    x                      = feed_forward(ctx, w, x, prefix + ".ff3");
    x                      = bias_norm(ctx, x, w.get(prefix + ".norm.bias"), w.get(prefix + ".norm.log_scale"));
    return bypass(ctx, original, x, w.get(prefix + ".bypass.bypass_scale"));
}

ggml_tensor * encode(ggml_context * ctx, const Weights & w, ggml_tensor * x, EncoderInputs & inputs, bool streaming) {
    const Config & cfg     = w.config;
    const int64_t  frames  = x->ne[1];
    const int      history = streaming ? cfg.left_context : 0;
    inputs.cache.clear();
    inputs.stacks.assign(static_cast<size_t>(cfg.n_stacks), nullptr);
    inputs.masks.assign(static_cast<size_t>(cfg.n_stacks), nullptr);
    inputs.positions = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.pos_dim, history + 2 * frames - 1);
    ggml_set_name(inputs.positions, "enc.positions");
    ggml_set_input(inputs.positions);

    for (int i = 0; i < cfg.n_stacks; ++i) {
        const Stage &     stage  = cfg.stages[static_cast<size_t>(i)];
        const std::string prefix = "enc." + std::to_string(i);
        if (stage.dim > x->ne[0]) {
            x = ggml_pad(ctx, x, stage.dim - static_cast<int>(x->ne[0]), 0, 0, 0);
        } else if (stage.dim < x->ne[0]) {
            x = ggml_cont(ctx, channels(ctx, x, 0, stage.dim));
        }
        ggml_tensor * original = x;
        if (stage.factor > 1) {
            x = downsample(ctx, x, w.get(prefix + ".downsample.bias"));
        }

        const int left = history / stage.factor;
        if (streaming) {
            inputs.masks[static_cast<size_t>(i)] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, left + x->ne[1]);
            ggml_set_input(inputs.masks[static_cast<size_t>(i)]);
        }
        Chunk         chunk{ inputs, left, inputs.masks[static_cast<size_t>(i)] };
        ggml_tensor * pos   = inputs.positions;
        const int64_t start = history + frames - left - x->ne[1];
        pos = ggml_view_2d(ctx, pos, cfg.pos_dim, left + 2 * x->ne[1] - 1, pos->nb[1], start * pos->nb[1]);
        for (int j = 0; j < stage.layers; ++j) {
            x = layer(ctx, w, x, pos, prefix + "." + std::to_string(j), stage, streaming ? &chunk : nullptr);
        }
        if (stage.factor > 1) {
            x = upsample(ctx, x, stage.factor, frames);
            x = bypass(ctx, original, x, w.get(prefix + ".out_combiner.bypass_scale"));
        }
        inputs.stacks[static_cast<size_t>(i)] = ggml_format_name(x, "enc.block.%d.out", i);
        if (i == 0 || i == cfg.n_stacks / 2 || i == cfg.n_stacks - 1) {
            debug::mark_tensor_for_dump(x);
        }
    }

    // Recover each channel from the latest stack that still had it.
    for (int i = cfg.n_stacks - 2; i >= 0; --i) {
        ggml_tensor * prev = inputs.stacks[static_cast<size_t>(i)];
        if (prev->ne[0] > x->ne[0]) {
            x = ggml_concat(ctx, x, channels(ctx, prev, x->ne[0], prev->ne[0] - x->ne[0]), 0);
        }
    }
    return downsample(ctx, x, w.get("enc.downsample_output.bias"));
}

void set_encoder_inputs(const EncoderInputs & inputs, const Config & config, const EncoderState * state) {
    const int64_t      size   = inputs.positions->ne[1];
    const int64_t      zero   = state ? static_cast<int64_t>(config.left_context) + config.chunk - 1 : size / 2;
    const float        length = std::sqrt(static_cast<float>(config.pos_dim));
    const float        scale  = static_cast<float>(config.pos_dim / (2.0 * std::acos(-1.0)));
    std::vector<float> positions(static_cast<size_t>(size) * config.pos_dim);
    for (int64_t i = 0; i < size; ++i) {
        const float delta = static_cast<float>(i - zero);
        const float value = length * (std::log(std::abs(delta) + length) - std::log(length));
        const float angle = std::atan(std::copysign(value, delta) / scale);
        float *     row   = positions.data() + i * config.pos_dim;
        for (int j = 0; j < config.pos_dim / 2; ++j) {
            row[2 * j]     = std::cos(angle * (j + 1));
            row[2 * j + 1] = std::sin(angle * (j + 1));
        }
        row[config.pos_dim - 1] = 1.0f;
    }
    ggml_backend_tensor_set(inputs.positions, positions.data(), 0, positions.size() * sizeof(float));
    if (!state) {
        return;
    }

    for (size_t i = 0; i < inputs.masks.size(); ++i) {
        const Stage &      stage = config.stages[i];
        std::vector<float> mask(static_cast<size_t>(inputs.masks[i]->ne[0]), 0.0f);
        const int          padded = (config.left_context - state->left) / stage.factor;
        const int          fill   = std::min(padded, static_cast<int>(mask.size()));
        if (fill > 0) {
            std::fill_n(mask.begin(), fill, -std::numeric_limits<float>::infinity());
        }
        ggml_backend_tensor_set(inputs.masks[i], mask.data(), 0, ggml_nbytes(inputs.masks[i]));
    }
    for (size_t i = 0; i < inputs.cache.size(); ++i) {
        ggml_tensor * previous = inputs.cache[i].previous;
        if (state->cache.empty()) {
            ggml_backend_tensor_memset(previous, 0, 0, ggml_nbytes(previous));
        } else {
            ggml_backend_tensor_set(previous, state->cache[i].data(), 0, ggml_nbytes(previous));
        }
    }
}

void get_encoder_state(const EncoderInputs & inputs, const Config & config, EncoderState & state) {
    state.cache.resize(inputs.cache.size());
    ReadBatch reads;
    for (size_t i = 0; i < inputs.cache.size(); ++i) {
        const auto & cache = inputs.cache[i];
        const size_t bytes = ggml_nbytes(cache.previous);
        state.cache[i].resize(bytes / sizeof(float));
        reads.add(cache.joined, state.cache[i].data(), ggml_nbytes(cache.joined) - bytes, bytes);
    }
    reads.run();
    state.left = std::min(state.left + config.chunk, config.left_context);
}

}  // namespace transcribe::tinyasr
