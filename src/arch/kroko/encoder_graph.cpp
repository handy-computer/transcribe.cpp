// arch/kroko/encoder_graph.cpp - GGML encoder graph for CPU_ACCEL and GPU backends.
#include "encoder_graph.h"

#include "position.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transcribe::kroko {
namespace {

constexpr size_t  k_graph_nodes = 32768;
constexpr size_t  k_ctx_bytes   = 128ull * 1024ull * 1024ull;
constexpr int64_t k_pos_dim     = 48;
constexpr int64_t k_pos_head    = 4;

struct Graph {
    ggml_context *       ctx    = nullptr;
    ggml_backend_sched_t sched  = nullptr;
    ggml_cgraph *        cgraph = nullptr;

    ~Graph() {
        if (sched != nullptr) {
            safe_sched_free(sched);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

const Tensor & tensor(const Model & m, const std::string & name) {
    return m.w.at(name);
}

ggml_tensor * weight(const Model & m, const std::string & name) {
    const Tensor & t = tensor(m, name);
    if (t.tensor == nullptr) {
        throw std::runtime_error("Kroko graph weight is not backend-resident: " + name);
    }
    return t.tensor;
}

ggml_tensor * repeat_to(ggml_context * ctx, ggml_tensor * a, ggml_tensor * target) {
    return ggml_repeat(ctx, a, target);
}

ggml_tensor * reshape2d(ggml_context * ctx, ggml_tensor * a, int64_t ne0, int64_t ne1) {
    if (ggml_nelements(a) != ne0 * ne1) {
        throw std::runtime_error("Kroko invalid reshape2d");
    }
    return ggml_reshape_2d(ctx, a, ne0, ne1);
}

ggml_tensor * add_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, int64_t channels) {
    auto * view = reshape2d(ctx, bias, channels, 1);
    return ggml_add(ctx, x, repeat_to(ctx, view, x));
}

ggml_tensor * matmul(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    return ggml_mul_mat(ctx, a, b);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * bias) {
    auto * y = matmul(ctx, w, x);
    if (bias != nullptr) {
        y = add_bias(ctx, y, bias, y->ne[0]);
    }
    return y;
}

ggml_tensor * slice_channels(ggml_context * ctx, ggml_tensor * x, int64_t offset, int64_t width) {
    auto * view = ggml_view_2d(ctx, x, width, x->ne[1], x->nb[1], size_t(offset) * sizeof(float));
    return ggml_cont(ctx, view);
}

ggml_tensor * reshape_heads(ggml_context * ctx, ggml_tensor * x, int64_t heads, int64_t head_dim) {
    auto * r = ggml_reshape_3d(ctx, x, head_dim, heads, x->ne[1]);
    return ggml_cont(ctx, ggml_permute(ctx, r, 0, 2, 1, 3));
}

ggml_tensor * reshape_values(ggml_context * ctx, ggml_tensor * x, int64_t heads, int64_t head_dim) {
    auto * r = ggml_reshape_3d(ctx, x, head_dim, heads, x->ne[1]);
    return ggml_cont(ctx, ggml_permute(ctx, r, 1, 2, 0, 3));
}

ggml_tensor * add(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    return ggml_add(ctx, a, b);
}

ggml_tensor * mul(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    return ggml_mul(ctx, a, b);
}

ggml_tensor * scale(ggml_context * ctx, ggml_tensor * a, float value) {
    return ggml_scale(ctx, a, value);
}

ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, float offset, float constant) {
    auto * sub    = ggml_scale_bias(ctx, x, 1.0F, -offset);
    auto * sp     = ggml_softplus(ctx, sub);
    auto * linear = ggml_scale(ctx, x, -0.08F);
    auto * out    = ggml_add(ctx, sp, linear);
    return ggml_scale_bias(ctx, out, 1.0F, constant);
}

ggml_tensor * conv2d(ggml_context * ctx,
                     ggml_tensor *  x,
                     ggml_tensor *  w,
                     ggml_tensor *  bias,
                     int64_t        stride_t,
                     int64_t        stride_f,
                     int64_t        pad_t,
                     int64_t        pad_f) {
    auto * y = ggml_conv_2d(ctx, w, x, int(stride_f), int(stride_t), int(pad_f), int(pad_t), 1, 1);
    if (bias != nullptr) {
        auto * b = ggml_reshape_4d(ctx, bias, 1, 1, y->ne[2], 1);
        y        = ggml_add(ctx, y, repeat_to(ctx, b, y));
    }
    return y;
}

ggml_tensor * depthwise_conv2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * bias) {
    auto * y = ggml_conv_2d_dw(ctx, w, x, 1, 1, 3, 3, 1, 1);
    if (bias != nullptr) {
        auto * b = ggml_reshape_4d(ctx, bias, 1, 1, y->ne[2], 1);
        y        = ggml_add(ctx, y, repeat_to(ctx, b, y));
    }
    return y;
}

ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, float log_scale) {
    auto * b        = reshape2d(ctx, bias, x->ne[0], 1);
    auto * centered = ggml_sub(ctx, x, repeat_to(ctx, b, x));
    auto * squared  = ggml_sqr(ctx, centered);
    auto * mean     = ggml_mean(ctx, squared);
    auto * denom    = ggml_sqrt(ctx, ggml_scale_bias(ctx, mean, 1.0F, 1e-12F));
    auto * normed   = ggml_div(ctx, x, repeat_to(ctx, denom, x));
    return ggml_scale(ctx, normed, std::exp(log_scale));
}

ggml_tensor * scaled_bypass(ggml_context * ctx,
                            ggml_tensor *  original,
                            ggml_tensor *  transformed,
                            ggml_tensor *  channel_scale) {
    auto * s     = reshape2d(ctx, channel_scale, original->ne[0], 1);
    auto * delta = ggml_sub(ctx, transformed, original);
    return ggml_add(ctx, original, ggml_mul(ctx, delta, repeat_to(ctx, s, original)));
}

std::vector<float> projected_position(const Model & m, const std::string & prefix, int64_t seq, int64_t heads) {
    const std::string  key = prefix + ".self_attn_weights.linear_pos.weight";
    const Tensor &     lpw = tensor(m, key);
    const auto         rel = relative_position(seq, k_pos_dim);
    std::vector<float> out(size_t(heads * (2 * seq - 1) * k_pos_head), 0.0F);
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t r = 0; r < 2 * seq - 1; ++r) {
            for (int64_t p = 0; p < k_pos_head; ++p) {
                double sum = 0.0;
                for (int64_t d = 0; d < k_pos_dim; ++d) {
                    sum += double(rel[size_t(r * k_pos_dim + d)]) *
                           double(lpw[size_t((h * k_pos_head + p) * k_pos_dim + d)]);
                }
                out[size_t((h * (2 * seq - 1) + r) * k_pos_head + p)] = float(sum);
            }
        }
    }
    return out;
}

ggml_tensor * relative_attention(const Model &                                               m,
                                 ggml_context *                                              ctx,
                                 const std::string &                                         prefix,
                                 ggml_tensor *                                               x,
                                 int64_t                                                     heads,
                                 int64_t                                                     query_dim,
                                 std::vector<std::pair<ggml_tensor *, std::vector<float>>> & constants) {
    const int64_t qch    = heads * query_dim;
    const int64_t pch    = heads * k_pos_head;
    auto *        proj   = linear(ctx, x, weight(m, prefix + ".self_attn_weights.in_proj.weight"),
                                  weight(m, prefix + ".self_attn_weights.in_proj.bias"));
    auto *        q      = reshape_heads(ctx, slice_channels(ctx, proj, 0, qch), heads, query_dim);
    auto *        k      = reshape_heads(ctx, slice_channels(ctx, proj, qch, qch), heads, query_dim);
    auto *        pq     = reshape_heads(ctx, slice_channels(ctx, proj, 2 * qch, pch), heads, k_pos_head);
    auto *        scores = matmul(ctx, k, q);

    auto   pos_values = projected_position(m, prefix, x->ne[1], heads);
    auto * pos        = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_pos_head, 2 * x->ne[1] - 1, heads);
    ggml_set_input(pos);
    constants.emplace_back(pos, std::move(pos_values));
    auto * pos_scores = matmul(ctx, pos, pq);
    auto * diagonal   = ggml_view_3d(ctx, pos_scores, x->ne[1], x->ne[1], heads, pos_scores->nb[1] - pos_scores->nb[0],
                                     pos_scores->nb[2], size_t(x->ne[1] - 1) * pos_scores->nb[0]);
    scores            = ggml_add(ctx, scores, diagonal);
    return ggml_soft_max(ctx, scores);
}

ggml_tensor * nonlinear_attention(const Model &       m,
                                  ggml_context *      ctx,
                                  const std::string & prefix,
                                  ggml_tensor *       x,
                                  ggml_tensor *       attn) {
    const int64_t hidden = tensor(m, prefix + ".nonlin_attention.in_proj.bias").size() / 3;
    auto *        proj   = linear(ctx, x, weight(m, prefix + ".nonlin_attention.in_proj.weight"),
                                  weight(m, prefix + ".nonlin_attention.in_proj.bias"));
    auto *        gate   = slice_channels(ctx, proj, 0, hidden);
    auto *        value  = slice_channels(ctx, proj, hidden, hidden);
    auto *        ogate  = slice_channels(ctx, proj, 2 * hidden, hidden);
    value                = mul(ctx, value, ggml_tanh(ctx, gate));
    auto * attn0         = ggml_view_2d(ctx, attn, attn->ne[0], attn->ne[1], attn->nb[1], 0);
    auto * value_t       = ggml_cont(ctx, ggml_permute(ctx, value, 1, 0, 2, 3));
    auto * joined        = matmul(ctx, attn0, value_t);
    joined               = ggml_cont(ctx, ggml_permute(ctx, joined, 1, 0, 2, 3));
    joined               = mul(ctx, joined, ogate);
    return linear(ctx, joined, weight(m, prefix + ".nonlin_attention.out_proj.weight"),
                  weight(m, prefix + ".nonlin_attention.out_proj.bias"));
}

ggml_tensor * self_attention(const Model &       m,
                             ggml_context *      ctx,
                             const std::string & prefix,
                             ggml_tensor *       x,
                             ggml_tensor *       attn,
                             int64_t             heads,
                             int64_t             value_dim) {
    auto * val    = linear(ctx, x, weight(m, prefix + ".in_proj.weight"), weight(m, prefix + ".in_proj.bias"));
    auto * values = reshape_values(ctx, val, heads, value_dim);
    auto * joined = matmul(ctx, attn, values);
    joined        = ggml_cont(ctx, ggml_permute(ctx, joined, 2, 0, 1, 3));
    joined        = reshape2d(ctx, joined, heads * value_dim, joined->ne[2]);
    return linear(ctx, joined, weight(m, prefix + ".out_proj.weight"), weight(m, prefix + ".out_proj.bias"));
}

ggml_tensor * depthwise_conv1d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) {
    const int64_t channels = x->ne[0];
    const int64_t frames   = x->ne[1];
    auto *        wc       = ggml_cont(ctx, ggml_permute(ctx, w, 1, 2, 0, 3));
    const int64_t taps     = wc->ne[1];
    auto *        padded   = ggml_pad_ext(ctx, x, 0, 0, int(taps / 2), int(taps / 2), 0, 0, 0, 0);
    ggml_tensor * out      = nullptr;
    for (int64_t k = 0; k < taps; ++k) {
        auto * phase = ggml_view_2d(ctx, padded, channels, frames, padded->nb[1], size_t(k) * padded->nb[1]);
        auto * wk    = ggml_view_2d(ctx, wc, channels, 1, wc->nb[1], size_t(k) * wc->nb[1]);
        phase        = mul(ctx, phase, repeat_to(ctx, wk, phase));
        out          = out == nullptr ? phase : add(ctx, out, phase);
    }
    return out;
}

ggml_tensor * conv_module(const Model & m, ggml_context * ctx, const std::string & prefix, ggml_tensor * x) {
    const int64_t channels = x->ne[0];
    auto *        proj     = linear(ctx, x, weight(m, prefix + ".in_proj.weight"), weight(m, prefix + ".in_proj.bias"));
    auto *        value    = slice_channels(ctx, proj, 0, channels);
    auto *        gate     = slice_channels(ctx, proj, channels, channels);
    value                  = mul(ctx, value, ggml_sigmoid(ctx, gate));
    auto * conv            = depthwise_conv1d(ctx, value, weight(m, prefix + ".depthwise_conv.weight"));
    conv                   = add_bias(ctx, conv, weight(m, prefix + ".depthwise_conv.bias"), channels);
    conv                   = swoosh(ctx, conv, 1.0F, -0.313261687F);
    return linear(ctx, conv, weight(m, prefix + ".out_proj.weight"), weight(m, prefix + ".out_proj.bias"));
}

ggml_tensor * feed_forward(const Model & m, ggml_context * ctx, const std::string & prefix, ggml_tensor * x) {
    auto * h = linear(ctx, x, weight(m, prefix + ".in_proj.weight"), weight(m, prefix + ".in_proj.bias"));
    h        = swoosh(ctx, h, 4.0F, -0.035F);
    return linear(ctx, h, weight(m, prefix + ".out_proj.weight"), weight(m, prefix + ".out_proj.bias"));
}

ggml_tensor * convert_channels(ggml_context * ctx, ggml_tensor * x, int64_t channels) {
    if (x->ne[0] == channels) {
        return x;
    }
    if (x->ne[0] > channels) {
        return slice_channels(ctx, x, 0, channels);
    }
    return ggml_pad_ext(ctx, x, 0, channels - x->ne[0], 0, 0, 0, 0, 0, 0);
}

ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & weights) {
    const int64_t factor     = int64_t(weights.size());
    const int64_t in_frames  = x->ne[1];
    const int64_t out_frames = (in_frames + factor - 1) / factor;
    const int64_t rem        = in_frames % factor;
    if (rem != 0) {
        auto * last = ggml_view_2d(ctx, x, x->ne[0], 1, x->nb[1], size_t(in_frames - 1) * x->nb[1]);
        auto * tail = ggml_repeat_4d(ctx, last, x->ne[0], factor - rem, 1, 1);
        x           = ggml_concat(ctx, x, tail, 1);
    }
    ggml_tensor * out = nullptr;
    for (int64_t k = 0; k < factor; ++k) {
        auto * phase = ggml_view_2d(ctx, x, x->ne[0], out_frames, size_t(factor) * x->nb[1], size_t(k) * x->nb[1]);
        phase        = scale(ctx, phase, weights[size_t(k)]);
        out          = out == nullptr ? phase : add(ctx, out, phase);
    }
    return out;
}

ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int64_t factor, int64_t target_frames) {
    auto * r = ggml_reshape_3d(ctx, x, x->ne[0], 1, x->ne[1]);
    r        = ggml_repeat_4d(ctx, r, x->ne[0], factor, x->ne[1], 1);
    r        = reshape2d(ctx, r, x->ne[0], x->ne[1] * factor);
    if (r->ne[1] > target_frames) {
        r = ggml_view_2d(ctx, r, r->ne[0], target_frames, r->nb[1], 0);
    }
    return ggml_cont(ctx, r);
}

ggml_tensor * concat_channels(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    return ggml_concat(ctx, a, b, 0);
}

ggml_tensor * encoder_embed(const Model & m, ggml_context * ctx, ggml_tensor * input) {
    auto * cur = input;

    struct Step {
        const char * w;
        const char * b;
        int64_t      stride_t, stride_f, pad_t, pad_f;
    };

    const Step steps[] = {
        { "enc.embed.conv.0.weight", "enc.embed.conv.0.bias", 1, 1, 0, 1 },
        { "enc.embed.conv.4.weight", "enc.embed.conv.4.bias", 2, 2, 0, 0 },
        { "enc.embed.conv.7.weight", "enc.embed.conv.7.bias", 1, 2, 0, 0 },
    };

    for (const auto & step : steps) {
        cur = conv2d(ctx, cur, weight(m, step.w), weight(m, step.b), step.stride_t, step.stride_f, step.pad_t,
                     step.pad_f);
        cur = swoosh(ctx, cur, 1.0F, -0.313261687F);
    }
    auto * bypass = cur;
    cur           = depthwise_conv2d(ctx, cur, weight(m, "enc.embed.convnext.depthwise_conv.weight"),
                                     weight(m, "enc.embed.convnext.depthwise_conv.bias"));
    cur           = conv2d(ctx, cur, weight(m, "enc.embed.convnext.pointwise_conv1.weight"),
                           weight(m, "enc.embed.convnext.pointwise_conv1.bias"), 1, 1, 0, 0);
    cur           = swoosh(ctx, cur, 4.0F, -0.035F);
    cur           = conv2d(ctx, cur, weight(m, "enc.embed.convnext.pointwise_conv2.weight"),
                           weight(m, "enc.embed.convnext.pointwise_conv2.bias"), 1, 1, 0, 0);
    cur           = add(ctx, cur, bypass);
    cur           = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
    cur           = reshape2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
    cur           = linear(ctx, cur, weight(m, "enc.embed.out.weight"), weight(m, "enc.embed.out.bias"));
    return bias_norm(ctx, cur, weight(m, "enc.embed.out_norm.bias"), tensor(m, "enc.embed.out_norm.log_scale")[0]);
}

}  // namespace

std::vector<float> encode_graph(const Model &              m,
                                const std::vector<float> & fbank,
                                int64_t &                  out_frames,
                                Session &                  session,
                                int                        threads) {
    if (session.poll_abort()) {
        return {};
    }
    const int64_t    input_frames = int64_t(fbank.size()) / 80;
    Graph            graph;
    ggml_init_params init{};
    init.mem_size = k_ctx_bytes;
    init.no_alloc = true;
    graph.ctx     = ggml_init(init);
    if (graph.ctx == nullptr) {
        throw std::bad_alloc();
    }
    auto * ctx   = graph.ctx;
    auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 80, input_frames, 1, 1);
    ggml_set_input(input);
    auto * cur = encoder_embed(m, ctx, input);

    std::vector<std::pair<ggml_tensor *, std::vector<float>>> constants;
    std::vector<ggml_tensor *>                                stack_outputs;
    int64_t                                                   layer_index = 0;
    for (int s = 0; s < m.hp.n_stacks; ++s) {
        const int64_t channels = m.hp.encoder_dims[size_t(s)];
        cur                    = convert_channels(ctx, cur, channels);
        auto *  stack_input    = cur;
        int64_t factor         = 1;
        if (s > 0) {
            factor = int64_t(tensor(m, "enc.s" + std::to_string(s) + ".downsample.weights").size());
            cur    = downsample(ctx, cur, tensor(m, "enc.s" + std::to_string(s) + ".downsample.weights").host);
        }
        const std::string & base  = m.hp.layer_prefixes[size_t(layer_index)];
        const int64_t       heads = s == 3 ? 8 : 4;
        const int64_t       query_dim =
            (tensor(m, "enc." + base + ".self_attn_weights.in_proj.bias").size() - heads * 4) / (2 * heads);
        const int64_t value_dim = tensor(m, "enc." + base + ".self_attn1.in_proj.bias").size() / heads;
        for (int l = 0; l < m.hp.num_encoder_layers[size_t(s)]; ++l, ++layer_index) {
            if (session.poll_abort()) {
                return {};
            }
            const std::string prefix   = "enc." + m.hp.layer_prefixes[size_t(layer_index)];
            auto *            original = cur;
            auto *            attn     = relative_attention(m, ctx, prefix, cur, heads, query_dim, constants);
            cur                        = add(ctx, cur, feed_forward(m, ctx, prefix + ".feed_forward1", cur));
            cur                        = add(ctx, cur, nonlinear_attention(m, ctx, prefix, cur, attn));
            cur = add(ctx, cur, self_attention(m, ctx, prefix + ".self_attn1", cur, attn, heads, value_dim));
            cur = add(ctx, cur, conv_module(m, ctx, prefix + ".conv_module1", cur));
            cur = add(ctx, cur, feed_forward(m, ctx, prefix + ".feed_forward2", cur));
            cur = scaled_bypass(ctx, original, cur, weight(m, prefix + ".bypass_mid.bypass_scale"));
            cur = add(ctx, cur, self_attention(m, ctx, prefix + ".self_attn2", cur, attn, heads, value_dim));
            cur = add(ctx, cur, conv_module(m, ctx, prefix + ".conv_module2", cur));
            cur = add(ctx, cur, feed_forward(m, ctx, prefix + ".feed_forward3", cur));
            cur = bias_norm(ctx, cur, weight(m, prefix + ".norm.bias"), tensor(m, prefix + ".norm.log_scale")[0]);
            cur = scaled_bypass(ctx, original, cur, weight(m, prefix + ".bypass.bypass_scale"));
        }
        if (factor > 1) {
            cur = upsample(ctx, cur, factor, stack_input->ne[1]);
            cur = scaled_bypass(ctx, stack_input, cur,
                                weight(m, "enc.s" + std::to_string(s) + ".out_combiner.bypass_scale"));
        }
        stack_outputs.push_back(cur);
    }

    auto *  combined    = stack_outputs.back();
    int64_t current_dim = m.hp.encoder_dims.back();
    for (int s = m.hp.n_stacks - 2; s >= 0; --s) {
        const int64_t dim = m.hp.encoder_dims[size_t(s)];
        if (dim > current_dim) {
            auto * piece = slice_channels(ctx, stack_outputs[size_t(s)], current_dim, dim - current_dim);
            combined     = concat_channels(ctx, combined, piece);
            current_dim  = dim;
        }
    }
    combined   = downsample(ctx, combined, tensor(m, "enc.out_downsample.weights").host);
    auto * out = linear(ctx, combined, weight(m, "enc.proj.weight"), weight(m, "enc.proj.bias"));
    ggml_set_output(out);
    graph.cgraph = ggml_new_graph_custom(ctx, k_graph_nodes, false);
    ggml_build_forward_expand(graph.cgraph, out);

    std::vector<ggml_backend_t> backends = m.plan.scheduler_list;
    graph.sched = ggml_backend_sched_new(backends.data(), nullptr, int(backends.size()), k_graph_nodes, false, true);
    if (graph.sched == nullptr) {
        throw std::bad_alloc();
    }
    configure_sched_n_threads(graph.sched, threads);
    ggml_backend_sched_reset(graph.sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(graph.sched, graph.cgraph, "kroko")) {
        throw std::runtime_error("Kroko graph allocation failed");
    }
    ggml_backend_tensor_set(input, fbank.data(), 0, fbank.size() * sizeof(float));
    for (const auto & constant : constants) {
        ggml_backend_tensor_set(constant.first, constant.second.data(), 0, constant.second.size() * sizeof(float));
    }
    if (ggml_backend_sched_graph_compute(graph.sched, graph.cgraph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Kroko graph compute failed");
    }
    std::vector<float> result(size_t(out->ne[0] * out->ne[1]));
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    out_frames = out->ne[1];
    return result;
}

}  // namespace transcribe::kroko
