// arch/tinyasr/encoder.cpp - Zipformer2 encoder graph for TinyASR.
//
// The graph follows audio.cpp's reference implementation (Conv2dSubsampling
// + ConvNeXt -> six Zipformer stacks with SimpleDownsample / bypass ->
// final 2x downsampling -> joiner.encoder_proj). Activations are kept as
// [channels, frames] F32 matrices; attention is built per head so no custom
// kernels are required.
//
// Ported from audio.cpp's TinyASR implementation
// (https://github.com/0xShug0/audio.cpp, Copyright 2026 ShugoAI LLC,
// Apache-2.0). The upstream TinyASR sources were also consulted while
// porting; this is not a clean-room implementation.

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
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transcribe::tinyasr {
namespace {

constexpr float kSwooshRConstant = -0.313261687f;
constexpr float kSwooshLConstant = -0.035f;

struct BuildResult {
    ggml_tensor *              values    = nullptr;
    ggml_tensor *              projected = nullptr;
    ggml_tensor *              embed_out = nullptr;
    ggml_tensor *              lang_in   = nullptr;
    std::vector<ggml_tensor *> stages;
};

struct Builder {
    TinyAsrModel &                 model;
    std::vector<TinyAsrConstant> & constants;
    ggml_context *                 ctx = nullptr;
    const TinyAsrHParams &         hp;
    TinyAsrStreamGraph *           stream = nullptr;  // null for the full-context graph
    int64_t                        left   = 0;        // history frames of the current stack
    ggml_tensor *                  mask   = nullptr;  // attention mask of the current stack

    Builder(TinyAsrModel &                 m,
            std::vector<TinyAsrConstant> & values,
            ggml_context *                 c,
            TinyAsrStreamGraph *           s = nullptr) :
        model(m),
        constants(values),
        ctx(c),
        hp(m.hp),
        stream(s) {}

    ggml_tensor * prepend_history(ggml_tensor * x, int64_t rows) {
        return stream != nullptr ? stream->prepend(ctx, x, rows) : x;
    }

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

    ggml_tensor * constant2d(int64_t ne0, int64_t ne1, std::vector<float> values) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_input(t);
        constants.push_back({ t, std::move(values) });
        return t;
    }

    ggml_tensor * f32_weight(ggml_tensor * t) {
        if (t->type == GGML_TYPE_F32) {
            return t;
        }
        return ggml_cast(ctx, t, GGML_TYPE_F32);
    }

    ggml_tensor * linear(ggml_tensor * x, const std::string & prefix) {
        ggml_tensor * weight = tensor(prefix + ".weight");
        ggml_tensor * bias   = tensor(prefix + ".bias");
        ggml_tensor * y      = ggml_mul_mat(ctx, weight, x);
        return ggml_add(ctx, y, bias);
    }

    ggml_tensor * swoosh(ggml_tensor * x, float offset, float constant) {
        auto shifted  = ggml_scale_bias(ctx, x, 1.0f, -offset);
        auto positive = ggml_softplus(ctx, shifted);
        auto residual = ggml_scale(ctx, x, -0.08f);
        auto sum      = ggml_add(ctx, positive, residual);
        return ggml_scale_bias(ctx, sum, 1.0f, constant);
    }

    ggml_tensor * swoosh_l(ggml_tensor * x) { return swoosh(x, 4.0f, kSwooshLConstant); }

    ggml_tensor * swoosh_r(ggml_tensor * x) { return swoosh(x, 1.0f, kSwooshRConstant); }

    ggml_tensor * bias_norm(ggml_tensor * x, const std::string & prefix) {
        ggml_tensor *              bias      = tensor(prefix + ".bias");
        const std::vector<float> & log_scale = host(prefix + ".log_scale");
        if (log_scale.empty()) {
            throw std::runtime_error("tinyasr: empty log_scale");
        }
        x             = ggml_cont(ctx, x);
        auto centered = ggml_sub(ctx, x, bias);
        auto squared  = ggml_sqr(ctx, centered);
        auto mean     = ggml_mean(ctx, squared);
        auto denom    = ggml_sqrt(ctx, mean);
        auto divided  = ggml_div(ctx, x, denom);
        return ggml_scale(ctx, divided, std::exp(log_scale[0]));
    }

    ggml_tensor * bypass(ggml_tensor *       original,
                         ggml_tensor *       transformed,
                         const std::string & name,
                         int64_t             factor = 1) {
        if (factor > 1) {
            transformed = upsample(transformed, factor, original->ne[1]);
        }
        ggml_tensor * scale  = tensor(name + ".bypass_scale");
        auto          delta  = ggml_sub(ctx, transformed, original);
        auto          scaled = ggml_mul(ctx, delta, scale);
        return ggml_add(ctx, original, scaled);
    }

    ggml_tensor * upsample(ggml_tensor * x, int64_t factor, int64_t frames) {
        const int64_t channels = x->ne[0];
        const int64_t groups   = x->ne[1];
        auto          y        = ggml_reshape_3d(ctx, ggml_cont(ctx, x), channels, 1, groups);
        y                      = ggml_repeat_4d(ctx, y, channels, factor, groups, 1);
        y                      = ggml_reshape_3d(ctx, ggml_cont(ctx, y), channels, 1, groups * factor);
        auto sliced            = ggml_view_3d(ctx, y, channels, 1, frames, y->nb[1], y->nb[2], 0);
        return ggml_reshape_2d(ctx, ggml_cont(ctx, sliced), channels, frames);
    }

    ggml_tensor * downsample(ggml_tensor * x, const std::string & name, int64_t factor) {
        x                                   = ggml_cont(ctx, x);
        const int64_t              channels = x->ne[0];
        const int64_t              frames   = x->ne[1];
        const std::vector<float> & logits   = host(name);
        if (static_cast<int64_t>(logits.size()) != factor) {
            throw std::runtime_error("tinyasr: downsample weight size mismatch " + name);
        }
        std::vector<float> weights(static_cast<size_t>(factor));
        const float        maximum = *std::max_element(logits.begin(), logits.end());
        float              total   = 0.0f;
        for (int64_t i = 0; i < factor; ++i) {
            weights[static_cast<size_t>(i)] = std::exp(logits[static_cast<size_t>(i)] - maximum);
            total += weights[static_cast<size_t>(i)];
        }
        for (float & w : weights) {
            w /= total;
        }
        const int64_t groups  = (frames + factor - 1) / factor;
        const int64_t missing = groups * factor - frames;
        auto          padded  = x;
        if (missing > 0) {
            auto last     = ggml_view_2d(ctx, x, channels, 1, x->nb[1], static_cast<size_t>(frames - 1) * x->nb[1]);
            auto repeated = ggml_repeat_4d(ctx, last, channels, missing, 1, 1);
            padded        = ggml_concat(ctx, x, repeated, 1);
        }
        auto          grouped = ggml_reshape_3d(ctx, padded, channels, factor, groups);
        ggml_tensor * result  = nullptr;
        for (int64_t i = 0; i < factor; ++i) {
            auto slice = ggml_view_3d(ctx, grouped, channels, 1, groups, grouped->nb[1], grouped->nb[2],
                                      static_cast<size_t>(i) * grouped->nb[1]);
            auto term  = ggml_scale(ctx, slice, weights[static_cast<size_t>(i)]);
            result     = result == nullptr ? term : ggml_add(ctx, result, term);
        }
        return ggml_reshape_2d(ctx, ggml_cont(ctx, result), channels, groups);
    }

    ggml_tensor * convert_channels(ggml_tensor * x, int64_t channels) {
        const int64_t current = x->ne[0];
        if (current == channels) {
            return x;
        }
        if (current > channels) {
            auto slice = ggml_view_2d(ctx, x, channels, x->ne[1], x->nb[1], 0);
            return ggml_cont(ctx, slice);
        }
        return ggml_pad_ext(ctx, x, 0, channels - current, 0, 0, 0, 0, 0, 0);
    }

    // Conv2dSubsampling + ConvNeXt, returning [2432, frames] columns.
    ggml_tensor * embed(ggml_tensor * features) {
        auto conv = [&](ggml_tensor * x, const std::string & name, int sW, int sH, int pW, int pH) {
            ggml_tensor * w    = tensor(name + ".weight");
            ggml_tensor * b    = tensor(name + ".bias");
            auto          y    = ggml_conv_2d_direct(ctx, w, x, sW, sH, pW, pH, 1, 1);
            auto          bias = ggml_reshape_4d(ctx, b, 1, 1, y->ne[2], 1);
            y                  = ggml_add(ctx, y, bias);
            return swoosh_r(y);
        };
        auto x         = conv(features, "encoder_embed.conv.0", 1, 1, 1, 0);
        x              = conv(x, "encoder_embed.conv.4", 2, 2, 0, 0);
        x              = conv(x, "encoder_embed.conv.7", 2, 1, 0, 0);
        auto conv7_out = x;

        {
            ggml_tensor * w = f32_weight(tensor("encoder_embed.convnext.depthwise_conv.weight"));
            ggml_tensor * b = tensor("encoder_embed.convnext.depthwise_conv.bias");
            if (stream != nullptr) {
                x = stream->convnext_context(ctx, x, &conv7_out);
            }
            auto y    = ggml_conv_2d_dw_direct(ctx, w, x, 1, 1, 3, stream != nullptr ? 0 : 3, 1, 1);
            auto bias = ggml_reshape_4d(ctx, b, 1, 1, y->ne[2], 1);
            y         = ggml_add(ctx, y, bias);
            x         = y;
        }
        const int64_t width     = x->ne[0];
        const int64_t height    = x->ne[1];
        const int64_t channels  = x->ne[2];
        const int64_t positions = width * height;
        // [W, H, C, 1] -> [C, W, H] -> [C, P] (channel fastest per position).
        auto          flat_pos  = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        flat_pos                = ggml_reshape_2d(ctx, flat_pos, channels, positions);
        auto h                  = linear(flat_pos, "encoder_embed.convnext.pointwise_conv1");
        h                       = swoosh_l(h);
        auto z                  = linear(h, "encoder_embed.convnext.pointwise_conv2");
        // Back to [W, H, C, 1] layout and residual.
        auto z3                 = ggml_reshape_3d(ctx, z, channels, width, height);
        auto z4                 = ggml_cont(ctx, ggml_permute(ctx, z3, 2, 0, 1, 3));
        x                       = ggml_add(ctx, conv7_out, z4);

        // [W=F, H=T, C] -> [F, C, T] -> [F*C, T]. The GGUF
        // encoder_embed.out weight expects PyTorch's (c, f) flatten order.
        auto ordered = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        ordered      = ggml_reshape_2d(ctx, ordered, channels * width, height);
        auto out     = linear(ordered, "encoder_embed.out");
        return bias_norm(out, "encoder_embed.out_norm");
    }

    // Rows cover key - query from -(history + seq - 1) to seq - 1.
    std::vector<float> relative_positions(int64_t history, int64_t seq, int64_t position_dim) const {
        constexpr double   pi     = 3.14159265358979323846;
        const int64_t      length = history + 2 * seq - 1;
        std::vector<float> result(static_cast<size_t>(length * position_dim), 0.0f);
        const float        compression  = std::sqrt(static_cast<float>(position_dim));
        const float        length_scale = static_cast<float>(position_dim) / (2.0f * static_cast<float>(pi));
        for (int64_t row = 0; row < length; ++row) {
            const float x    = static_cast<float>(row - (history + seq - 1));
            const float sign = x < 0.0f ? -1.0f : (x > 0.0f ? 1.0f : 0.0f);
            const float compressed =
                compression * sign * (std::log(std::fabs(x) + compression) - std::log(compression));
            const float angle = std::atan(compressed / length_scale);
            for (int64_t dim = 0; dim < position_dim / 2; ++dim) {
                const float frequency                                         = static_cast<float>(dim + 1);
                result[static_cast<size_t>(row * position_dim + 2 * dim)]     = std::cos(angle * frequency);
                result[static_cast<size_t>(row * position_dim + 2 * dim + 1)] = std::sin(angle * frequency);
            }
            result[static_cast<size_t>(row * position_dim + position_dim - 1)] = 1.0f;
        }
        return result;
    }

    // Split `width` channels per head, starting at channel `first`, out of a
    // [channels, frames] matrix: [width, frames, heads].
    ggml_tensor * split_heads(ggml_tensor * x, int64_t first, int64_t width, int64_t heads) {
        auto view = ggml_view_3d(ctx, x, width, heads, x->ne[1], static_cast<size_t>(width) * x->nb[0], x->nb[1],
                                 static_cast<size_t>(first) * x->nb[0]);
        return ggml_cont(ctx, ggml_permute(ctx, view, 0, 2, 1, 3));
    }

    // Attention-weighted sum of [heads * width, sources] values, joined back to
    // [heads * width, queries]. `attention` is [sources, queries, heads].
    ggml_tensor * attend(ggml_tensor * values, ggml_tensor * attention, int64_t width, int64_t heads) {
        auto view   = ggml_view_3d(ctx, values, width, heads, values->ne[1], static_cast<size_t>(width) * values->nb[0],
                                   values->nb[1], 0);
        auto by_dim = ggml_cont(ctx, ggml_permute(ctx, view, 1, 2, 0, 3));  // [sources, width, heads]
        auto out    = ggml_mul_mat(ctx, by_dim, attention);                 // [width, queries, heads]
        return ggml_cont_2d(ctx, ggml_permute(ctx, out, 0, 2, 1, 3), heads * width, attention->ne[1]);
    }

    // Attention weights [source, query, head].
    ggml_tensor * relative_attention(ggml_tensor * input, const std::string & prefix, size_t stack) {
        const int64_t              seq               = input->ne[1];
        const int64_t              heads             = hp.num_heads[stack];
        const int64_t              qdim              = hp.query_head_dims[stack];
        const int64_t              pdim              = hp.pos_head_dims[stack];
        const int64_t              pos_dim           = hp.pos_dim;
        const int64_t              query_channels    = heads * qdim;
        const int64_t              position_channels = heads * pdim;
        auto                       projected         = linear(input, prefix + ".in_proj");
        const int64_t              R                 = left + 2 * seq - 1;
        const int64_t              sources           = left + seq;
        const std::vector<float>   position          = relative_positions(left, seq, pos_dim);
        const std::vector<float> & linear_pos        = host(prefix + ".linear_pos.weight");
        const size_t               expected          = static_cast<size_t>(position_channels * pos_dim);
        if (linear_pos.size() != expected) {
            throw std::runtime_error("tinyasr: linear_pos size mismatch " + prefix);
        }
        auto keys  = prepend_history(ggml_cont(ctx, ggml_view_2d(ctx, projected, query_channels, seq, projected->nb[1],
                                                                 static_cast<size_t>(query_channels) * sizeof(float))),
                                     left);
        auto query = split_heads(projected, 0, qdim, heads);
        auto key   = split_heads(keys, 0, qdim, heads);
        auto pos_query = split_heads(projected, 2 * query_channels, pdim, heads);

        std::vector<float> pos_values(static_cast<size_t>(pdim * R * heads));
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t r = 0; r < R; ++r) {
                const float * pos_row = position.data() + static_cast<size_t>(r * pos_dim);
                for (int64_t d = 0; d < pdim; ++d) {
                    const float * weight_row = linear_pos.data() + static_cast<size_t>((h * pdim + d) * pos_dim);
                    double        sum        = 0.0;
                    for (int64_t p = 0; p < pos_dim; ++p) {
                        sum += static_cast<double>(pos_row[p]) * weight_row[p];
                    }
                    pos_values[static_cast<size_t>((h * R + r) * pdim + d)] = static_cast<float>(sum);
                }
            }
        }
        auto pos_constant = ggml_reshape_3d(ctx, constant2d(pdim, R * heads, std::move(pos_values)), pdim, R, heads);
        auto pos_all      = ggml_mul_mat(ctx, pos_constant, pos_query);  // [R, query, head]
        auto pos_view = ggml_view_3d(ctx, pos_all, sources, seq, heads, pos_all->nb[1] - pos_all->nb[0], pos_all->nb[2],
                                     static_cast<size_t>(seq - 1) * pos_all->nb[0]);
        auto summed   = ggml_add(ctx, ggml_mul_mat(ctx, key, query), pos_view);
        if (mask != nullptr) {
            summed = ggml_add(ctx, summed, mask);
        }
        return ggml_soft_max(ctx, summed);
    }

    ggml_tensor * self_attention(ggml_tensor * x, ggml_tensor * attention, size_t stack, const std::string & prefix) {
        auto values = prepend_history(linear(x, prefix + ".in_proj"), left);
        auto joined = attend(values, attention, hp.value_head_dims[stack], hp.num_heads[stack]);
        return ggml_add(ctx, x, linear(joined, prefix + ".out_proj"));
    }

    ggml_tensor * nonlinear_attention(ggml_tensor * x, ggml_tensor * attention, const std::string & prefix) {
        auto          projected = linear(x, prefix + ".in_proj");
        const int64_t hidden    = projected->ne[0] / 3;
        auto          gate_in   = ggml_cont(ctx, ggml_view_2d(ctx, projected, hidden, x->ne[1], projected->nb[1], 0));
        auto          value     = ggml_cont(ctx, ggml_view_2d(ctx, projected, hidden, x->ne[1], projected->nb[1],
                                                              static_cast<size_t>(hidden) * sizeof(float)));
        auto          out_gate  = ggml_cont(ctx, ggml_view_2d(ctx, projected, hidden, x->ne[1], projected->nb[1],
                                                              static_cast<size_t>(2 * hidden) * sizeof(float)));
        value                   = prepend_history(ggml_mul(ctx, value, ggml_tanh(ctx, gate_in)), left);
        auto value_t            = ggml_cont(ctx, ggml_transpose(ctx, value));  // [T, hidden]
        auto joined             = ggml_mul_mat(ctx, value_t, attention);       // [hidden, T]
        joined                  = ggml_mul(ctx, joined, out_gate);
        return linear(joined, prefix + ".out_proj");
    }

    ggml_tensor * feed_forward(ggml_tensor * x, const std::string & prefix) {
        auto y = linear(x, prefix + ".in_proj");
        y      = swoosh_l(y);
        y      = linear(y, prefix + ".out_proj");
        return ggml_add(ctx, x, y);
    }

    ggml_tensor * convolution(ggml_tensor * x, const std::string & prefix, int64_t kernel) {
        const int64_t channels  = x->ne[0];
        const int64_t frames    = x->ne[1];
        auto          projected = linear(x, prefix + ".in_proj");
        auto          value     = ggml_cont(ctx, ggml_view_2d(ctx, projected, channels, frames, projected->nb[1], 0));
        auto          gate      = ggml_cont(ctx, ggml_view_2d(ctx, projected, channels, frames, projected->nb[1],
                                                              static_cast<size_t>(channels) * sizeof(float)));
        value                   = ggml_mul(ctx, value, ggml_sigmoid(ctx, gate));
        // [C, T] -> [T, C] (channel-major time sequences).
        auto          value_tc  = ggml_cont(ctx, ggml_permute(ctx, value, 1, 0, 2, 3));
        const int64_t past      = kernel / 2;

        // Causal depthwise convolution over [past, value] with kernel past+1.
        // Past frames are zeros in the full-context graph.
        auto causal_w              = f32_weight(tensor(prefix + ".causal_conv.weight"));
        causal_w                   = ggml_reshape_4d(ctx, ggml_cont(ctx, causal_w), past + 1, 1, 1, channels);
        ggml_tensor * causal_input = nullptr;
        if (stream != nullptr) {
            causal_input = ggml_cont(ctx, ggml_transpose(ctx, prepend_history(value, past)));
        } else {
            std::vector<float> zeros(static_cast<size_t>(past * channels), 0.0f);
            causal_input = ggml_concat(ctx, constant2d(past, channels, std::move(zeros)), value_tc, 0);
        }
        auto causal_in4  = ggml_reshape_4d(ctx, causal_input, past + frames, 1, channels, 1);
        auto causal      = ggml_conv_2d_dw_direct(ctx, causal_w, causal_in4, 1, 1, 0, 0, 1, 1);
        causal           = ggml_reshape_2d(ctx, ggml_cont(ctx, causal), frames, channels);
        auto causal_bias = ggml_reshape_2d(ctx, tensor(prefix + ".causal_conv.bias"), 1, channels);
        causal           = ggml_add(ctx, causal, causal_bias);

        // Chunkwise depthwise convolution with padding kernel/2.
        auto chunk_w    = f32_weight(tensor(prefix + ".chunkwise_conv.weight"));
        chunk_w         = ggml_reshape_4d(ctx, ggml_cont(ctx, chunk_w), kernel, 1, 1, channels);
        auto chunk_in4  = ggml_reshape_4d(ctx, value_tc, frames, 1, channels, 1);
        auto chunk      = ggml_conv_2d_dw_direct(ctx, chunk_w, chunk_in4, 1, 1, static_cast<int>(past), 0, 1, 1);
        chunk           = ggml_reshape_2d(ctx, ggml_cont(ctx, chunk), frames, channels);
        auto chunk_bias = ggml_reshape_2d(ctx, tensor(prefix + ".chunkwise_conv.bias"), 1, channels);
        chunk           = ggml_add(ctx, chunk, chunk_bias);

        // Chunkwise scale (1 + edge terms).
        const std::vector<float> & edges = host(prefix + ".chunkwise_conv_scale");
        if (static_cast<int64_t>(edges.size()) != 2 * channels * kernel) {
            throw std::runtime_error("tinyasr: chunkwise scale size mismatch " + prefix);
        }
        std::vector<float> scale(static_cast<size_t>(frames * channels), 1.0f);
        for (int64_t c = 0; c < channels; ++c) {
            const float * left_edge  = edges.data() + static_cast<size_t>(c * kernel);
            const float * right_edge = edges.data() + static_cast<size_t>(channels * kernel + c * kernel);
            for (int64_t t = 0; t < frames; ++t) {
                float edge = 0.0f;
                if (frames < kernel) {
                    edge += left_edge[t];
                    edge += right_edge[kernel - frames + t];
                } else {
                    if (t < kernel) {
                        edge += left_edge[t];
                    }
                    if (t >= frames - kernel) {
                        edge += right_edge[t - (frames - kernel)];
                    }
                }
                scale[static_cast<size_t>(c * frames + t)] = 1.0f + edge;
            }
        }
        auto chunk_scale = constant2d(frames, channels, std::move(scale));
        chunk            = ggml_mul(ctx, chunk, chunk_scale);
        auto combined    = swoosh_r(ggml_add(ctx, causal, chunk));

        auto back = ggml_cont(ctx, ggml_permute(ctx, combined, 1, 0, 2, 3));  // [T, C] -> [C, T]
        auto out  = linear(back, prefix + ".out_proj");
        return ggml_add(ctx, x, out);
    }

    ggml_tensor * layer(ggml_tensor * input, size_t stack, const std::string & prefix) {
        auto attention       = relative_attention(input, prefix + ".self_attn_weights", stack);
        auto first_head      = ggml_view_2d(ctx, attention, attention->ne[0], attention->ne[1], attention->nb[1], 0);
        const int64_t kernel = hp.cnn_module_kernels[stack];
        auto          x      = feed_forward(input, prefix + ".feed_forward1");
        auto          nl     = nonlinear_attention(x, first_head, prefix + ".nonlin_attention");
        x                    = ggml_add(ctx, x, nl);
        x                    = self_attention(x, attention, stack, prefix + ".self_attn1");
        x                    = convolution(x, prefix + ".conv_module1", kernel);
        x                    = feed_forward(x, prefix + ".feed_forward2");
        x                    = bypass(input, x, prefix + ".bypass_mid");
        x                    = self_attention(x, attention, stack, prefix + ".self_attn2");
        x                    = convolution(x, prefix + ".conv_module2", kernel);
        x                    = feed_forward(x, prefix + ".feed_forward3");
        auto normed          = bias_norm(x, prefix + ".norm");
        return bypass(input, normed, prefix + ".bypass");
    }

    BuildResult build(int64_t mel_frames) {
        auto mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kMels, mel_frames, 1, 1);
        ggml_set_input(mel_in);
        constants.push_back({ mel_in, {} });

        auto language_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.encoder_dims.front());
        ggml_set_input(language_tensor);

        auto embed_out = embed(mel_in);
        transcribe::debug::mark_tensor_for_dump(mel_in);
        transcribe::debug::mark_tensor_for_dump(embed_out);
        auto x = ggml_add(ctx, embed_out, language_tensor);

        std::vector<ggml_tensor *> outputs;
        for (size_t stack = 0; stack < hp.encoder_dims.size(); ++stack) {
            const std::string prefix = "encoder." + std::to_string(stack);
            const int64_t     factor = hp.downsampling_factors[stack];
            x                        = convert_channels(x, hp.encoder_dims[stack]);
            const auto input         = x;
            if (factor > 1) {
                x = downsample(x, prefix + ".downsample.bias", factor);
            }
            if (stream != nullptr) {
                left = hp.left_context / factor;
                mask = stream->position(ctx, TinyAsrStreamPosition::Kind::Mask, left + x->ne[1], factor);
            }
            for (int64_t i = 0; i < hp.num_encoder_layers[stack]; ++i) {
                x = layer(x, stack, prefix + ".layer." + std::to_string(i));
            }
            if (factor > 1) {
                x = bypass(input, x, prefix + ".out_combiner", factor);
            }
            transcribe::debug::mark_tensor_for_dump(x);
            outputs.push_back(x);
        }
        x = outputs.back();
        for (size_t i = outputs.size() - 1; i-- > 0;) {
            const int64_t have  = x->ne[0];
            const int64_t width = hp.encoder_dims[i];
            if (width > have) {
                auto extra = ggml_cont(ctx, ggml_view_2d(ctx, outputs[i], width - have, x->ne[1], outputs[i]->nb[1],
                                                         static_cast<size_t>(have) * sizeof(float)));
                x          = ggml_concat(ctx, x, extra, 0);
            }
        }
        x = downsample(x, "encoder.downsample_output.bias", 2);
        transcribe::debug::mark_tensor_for_dump(x);

        auto projected = linear(x, "joiner.encoder_proj");
        ggml_set_output(projected);

        BuildResult result;
        result.values    = x;
        result.projected = projected;
        result.embed_out = embed_out;
        result.stages    = std::move(outputs);
        result.lang_in   = language_tensor;
        return result;
    }
};

}  // namespace

transcribe_status run_tinyasr_encoder(TinyAsrSession & session,
                                      TinyAsrModel &   model,
                                      const float *    mel,
                                      int              n_frames,
                                      int32_t          language) {
    if (model.hp.zapformer) {
        return run_tinyasr_zapformer_encoder(session, model, mel, n_frames, language);
    }
    if (n_frames < 25) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (session.compute_ctx != nullptr) {
        ggml_free(session.compute_ctx);
        session.compute_ctx = nullptr;
    }
    ggml_init_params params{};
    params.mem_size     = 64 * 1024 * 1024;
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

    BuildResult outputs;
    try {
        Builder builder(model, session.constants, session.compute_ctx);
        outputs             = builder.build(n_frames);
        session.lang_in     = outputs.lang_in;
        ggml_cgraph * graph = ggml_new_graph_custom(session.compute_ctx, 16384, false);
        ggml_build_forward_expand(graph, outputs.projected);
        if (session.sched == nullptr) {
            session.sched = ggml_backend_sched_new(model.plan.scheduler_list.data(), nullptr,
                                                   static_cast<int>(model.plan.scheduler_list.size()),
                                                   /*graph_size=*/16384, /*parallel=*/false, /*op_offload=*/true);
            if (session.sched == nullptr) {
                return TRANSCRIBE_ERR_BACKEND;
            }
        }
        ggml_backend_sched_reset(session.sched);
        if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(session.sched, graph, "tinyasr")) {
            return TRANSCRIBE_ERR_OOM;
        }
        configure_sched_n_threads(session.sched, session.n_threads);

        // Upload mel features: fbank is time-major [frames, 80], matching
        // ne0=80 fastest, ne1=frames.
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
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: encoder graph compute failed");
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
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: encoder build failed: %s", e.what());
        return TRANSCRIBE_ERR_GGUF;
    }
}

ggml_tensor * TinyAsrStreamGraph::position(ggml_context *              ctx,
                                           TinyAsrStreamPosition::Kind kind,
                                           int64_t                     size,
                                           int64_t                     factor) {
    ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    ggml_set_input(tensor);
    positions.push_back({ kind, tensor, factor });
    return tensor;
}

void TinyAsrStreamGraph::carry(ggml_context * ctx, ggml_tensor * previous, ggml_tensor * next) {
    TinyAsrStreamCache cache;
    cache.previous = previous;
    cache.next     = ggml_cont(ctx, next);
    caches.push_back(cache);
}

ggml_tensor * TinyAsrStreamGraph::prepend(ggml_context * ctx, ggml_tensor * x, int64_t rows) {
    if (rows == 0) {
        return x;
    }
    ggml_tensor * previous = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, x->ne[0], rows);
    ggml_set_input(previous);
    ggml_tensor * joined = ggml_concat(ctx, previous, x, 1);
    carry(ctx, previous,
          ggml_view_2d(ctx, joined, x->ne[0], rows, joined->nb[1], static_cast<size_t>(x->ne[1]) * joined->nb[1]));
    return joined;
}

ggml_tensor * TinyAsrStreamGraph::convnext_context(ggml_context * ctx, ggml_tensor * x, ggml_tensor ** residual) {
    constexpr int64_t kContext = 3;
    ggml_tensor *     previous = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, x->ne[0], kContext, x->ne[2], 1);
    ggml_set_input(previous);
    ggml_tensor * joined = ggml_concat(ctx, previous, x, 1);
    const int64_t frames = x->ne[1] - kContext;
    const auto    rows   = [&](int64_t first, int64_t count) {
        return ggml_view_4d(ctx, joined, joined->ne[0], count, joined->ne[2], 1, joined->nb[1], joined->nb[2],
                            joined->nb[3], static_cast<size_t>(first) * joined->nb[1]);
    };
    carry(ctx, previous, rows(frames, kContext));
    *residual = ggml_cont(ctx, rows(kContext, frames));
    return joined;
}

// The chunk shape never changes, so the graph is built once and owns its
// scheduler; cost and memory per chunk are constant. Inputs, constants and
// caches live in `buffer`, outside the graph allocator, so constants are
// uploaded once and caches never leave the backend.
struct TinyAsrStreamEncoder {
    ggml_context *               ctx    = nullptr;
    ggml_backend_sched_t         sched  = nullptr;
    ggml_backend_buffer_t        buffer = nullptr;
    ggml_cgraph *                graph  = nullptr;
    std::vector<TinyAsrConstant> constants;
    TinyAsrStreamGraph           stream;
    bool                         history_full = false;  // the masks no longer hide anything
    int64_t                      processed    = 0;      // 50 Hz frames encoded so far

    ~TinyAsrStreamEncoder() {
        safe_sched_free(sched);
        safe_buffer_free(buffer);
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

namespace {

// Allocate everything that outlives one chunk, zero the caches and upload the
// constants.
bool place_stream_tensors(TinyAsrStreamEncoder & encoder, ggml_backend_t backend, const float * language) {
    std::vector<ggml_tensor *> tensors{ encoder.stream.lang_in };
    for (const TinyAsrConstant & constant : encoder.constants) {
        tensors.push_back(constant.tensor);
    }
    for (const TinyAsrStreamCache & cache : encoder.stream.caches) {
        tensors.push_back(cache.previous);
    }
    for (const TinyAsrStreamPosition & position : encoder.stream.positions) {
        tensors.push_back(position.tensor);
    }
    ggml_backend_buffer_type_t buft  = ggml_backend_get_default_buffer_type(backend);
    const size_t               align = ggml_backend_buft_get_alignment(buft);
    size_t                     size  = align;
    for (const ggml_tensor * tensor : tensors) {
        size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, tensor), align);
    }
    encoder.buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (encoder.buffer == nullptr) {
        return false;
    }
    ggml_backend_buffer_clear(encoder.buffer, 0);
    ggml_tallocr place = ggml_tallocr_new(encoder.buffer);
    for (ggml_tensor * tensor : tensors) {
        if (ggml_tallocr_alloc(&place, tensor) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    ggml_backend_tensor_set(encoder.stream.lang_in, language, 0, ggml_nbytes(encoder.stream.lang_in));
    for (TinyAsrConstant & constant : encoder.constants) {
        if (!constant.values.empty()) {
            ggml_backend_tensor_set(constant.tensor, constant.values.data(), 0, constant.values.size() * sizeof(float));
            constant.values = {};
        }
    }
    return true;
}

}  // namespace

void tinyasr_stream_encoder_free(TinyAsrStreamEncoder * encoder) {
    delete encoder;
}

transcribe_status tinyasr_stream_encoder_new(TinyAsrModel & model, int32_t language, TinyAsrStreamEncoder ** out) {
    *out         = nullptr;
    auto encoder = std::make_unique<TinyAsrStreamEncoder>();

    ggml_init_params params{};
    params.mem_size = 128 * 1024 * 1024;
    params.no_alloc = true;
    encoder->ctx    = ggml_init(params);
    if (encoder->ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    const size_t edim = static_cast<size_t>(model.hp.encoder_dims.front());
    try {
        if (model.hp.zapformer) {
            build_zapformer_stream_graph(model, encoder->constants, encoder->ctx, encoder->stream);
        } else {
            Builder           builder(model, encoder->constants, encoder->ctx, &encoder->stream);
            const BuildResult outputs = builder.build(tinyasr_stream_window(model.hp));
            encoder->stream.lang_in   = outputs.lang_in;
            encoder->stream.projected = outputs.projected;
        }
    } catch (const std::exception & e) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: stream encoder build failed: %s", e.what());
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!place_stream_tensors(*encoder, model.plan.primary,
                              model.language_embeddings.data() + static_cast<size_t>(language) * edim)) {
        return TRANSCRIBE_ERR_OOM;
    }
    encoder->graph = ggml_new_graph_custom(encoder->ctx, 32768, false);
    ggml_build_forward_expand(encoder->graph, encoder->stream.projected);
    for (const TinyAsrStreamCache & cache : encoder->stream.caches) {
        ggml_build_forward_expand(encoder->graph, cache.next);
    }
    // Overwrite the caches only after every node that reads them.
    for (const TinyAsrStreamCache & cache : encoder->stream.caches) {
        ggml_build_forward_expand(encoder->graph, ggml_cpy(encoder->ctx, cache.next, cache.previous));
    }
    encoder->sched = ggml_backend_sched_new(model.plan.scheduler_list.data(), nullptr,
                                            static_cast<int>(model.plan.scheduler_list.size()),
                                            /*graph_size=*/32768, /*parallel=*/false, /*op_offload=*/true);
    if (encoder->sched == nullptr) {
        return TRANSCRIBE_ERR_BACKEND;
    }
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(encoder->sched, encoder->graph, "tinyasr-stream")) {
        return TRANSCRIBE_ERR_OOM;
    }
    *out = encoder.release();
    return TRANSCRIBE_OK;
}

transcribe_status tinyasr_stream_encoder_run(TinyAsrStreamEncoder & encoder,
                                             TinyAsrSession &       session,
                                             const TinyAsrModel &   model,
                                             const float *          mel) {
    const int64_t t0 = ggml_time_us();
    // A chunk is too small to feed more than a few threads; the rest only spin.
    configure_sched_n_threads(encoder.sched, session.n_threads > 0 ? session.n_threads : default_n_threads(/*cap=*/4));

    ggml_tensor * mel_in = encoder.constants.front().tensor;
    ggml_backend_tensor_set(mel_in, mel, 0, ggml_nbytes(mel_in));
    const int64_t missing = std::max<int64_t>(0, model.hp.left_context - encoder.processed);
    for (const TinyAsrStreamPosition & position : encoder.stream.positions) {
        if (position.kind == TinyAsrStreamPosition::Kind::Mask && encoder.history_full) {
            continue;
        }
        std::vector<float> values(static_cast<size_t>(position.tensor->ne[0]), 0.0f);
        for (size_t i = 0; i < values.size(); ++i) {
            const int64_t index = static_cast<int64_t>(i);
            const int64_t count = encoder.processed / position.factor + index + 1;
            switch (position.kind) {
                case TinyAsrStreamPosition::Kind::Mask:
                    values[i] = index * position.factor < missing ? -std::numeric_limits<float>::infinity() : 0.0f;
                    break;
                case TinyAsrStreamPosition::Kind::Count:
                    values[i] = static_cast<float>(count);
                    break;
                case TinyAsrStreamPosition::Kind::InvCount:
                    values[i] = 1.0f / static_cast<float>(count);
                    break;
            }
        }
        ggml_backend_tensor_set(position.tensor, values.data(), 0, values.size() * sizeof(float));
    }

    if (ggml_backend_sched_graph_compute(encoder.sched, encoder.graph) != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: stream encoder graph compute failed");
        return TRANSCRIBE_ERR_BACKEND;
    }
    encoder.history_full = missing == 0;
    encoder.processed += model.hp.chunk;

    const ggml_tensor * projected = encoder.stream.projected;
    session.enc_frames            = static_cast<int32_t>(projected->ne[1]);
    session.enc_projected.resize(static_cast<size_t>(ggml_nelements(projected)));
    ggml_backend_tensor_get(projected, session.enc_projected.data(), 0, session.enc_projected.size() * sizeof(float));
    session.t_encode_us += ggml_time_us() - t0;
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::tinyasr
