// arch/kroko/encoder.cpp - Kroko non-causal Zipformer2 encoder.
// Portions adapted from audio.cpp (Copyright 2026 ShugoAI LLC).
// Modified for the pinned Kroko offline graph and transcribe.cpp.
// Licensed under Apache-2.0 for these portions. See LICENSE.audio.cpp.txt.

#include "encoder.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace transcribe::kroko {
namespace {
float get_scalar(const Model & m, const std::string & n) {
    const Tensor & x = m.w.at(n);
    return x[0];
}

// Encoder projections are GGUF row-major [out, in]. The CPU backend can
// operate on borrowed host buffers without copying the model weights.
struct Projector {
    static constexpr size_t                                     graph_nodes = 8;
    std::unique_ptr<ggml_backend, decltype(&safe_backend_free)> backend{ nullptr, safe_backend_free };
    std::unique_ptr<ggml_context, decltype(&ggml_free)>         context{ nullptr, ggml_free };
    using free_pool = void (*)(ggml_threadpool_t);
    std::unique_ptr<ggml_threadpool, free_pool> pool{ nullptr, nullptr };
    int                                         threads;

    Projector(ggml_backend_dev_t device, int n_threads) : threads(n_threads) {
        if (device != nullptr) {
            backend.reset(ggml_backend_dev_init(device, nullptr));
        }
        if (!backend) {
            throw std::runtime_error("Kroko: failed to initialize the ggml CPU backend");
        }
        const auto registry    = ggml_backend_dev_backend_reg(device);
        auto *     set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads"));
        if (set_threads != nullptr) {
            set_threads(backend.get(), threads);
        }
        if (threads > 1) {
            using make_pool = ggml_threadpool_t (*)(ggml_threadpool_params *);
            using set_pool  = void (*)(ggml_backend_t, ggml_threadpool_t);
            const auto make =
                reinterpret_cast<make_pool>(ggml_backend_reg_get_proc_address(registry, "ggml_threadpool_new"));
            const auto release =
                reinterpret_cast<free_pool>(ggml_backend_reg_get_proc_address(registry, "ggml_threadpool_free"));
            const auto bind = reinterpret_cast<set_pool>(
                ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_set_threadpool"));
            if (make != nullptr && release != nullptr && bind != nullptr) {
                auto params = ggml_threadpool_params_default(threads);
                pool        = decltype(pool)(make(&params), release);
                if (pool) {
                    bind(backend.get(), pool.get());
                }
            }
        }
        const size_t bytes = ggml_tensor_overhead() * 3 + ggml_graph_overhead_custom(graph_nodes, false);
        context.reset(ggml_init({ bytes, nullptr, true }));
        if (!context) {
            throw std::bad_alloc();
        }
    }

    std::vector<float> matmul(const float * weight,
                              const float * input,
                              long long     width,
                              long long     channels,
                              long long     frames,
                              ggml_type     weight_type = GGML_TYPE_F32,
                              long long     groups      = 1) {
        auto * ctx = context.get();
        ggml_reset(ctx);
        auto * w             = ggml_new_tensor_3d(ctx, weight_type, width, channels, groups);
        auto * x             = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, frames, groups);
        w->data              = const_cast<float *>(weight);
        x->data              = const_cast<float *>(input);
        auto *             y = ggml_mul_mat(ctx, w, x);
        std::vector<float> output(size_t(frames * channels * groups));
        y->data      = output.data();
        auto * graph = ggml_new_graph_custom(ctx, graph_nodes, false);
        ggml_build_forward_expand(graph, y);
        const auto status = ggml_backend_graph_compute(backend.get(), graph);
        if (status == GGML_STATUS_ALLOC_FAILED) {
            throw std::bad_alloc();
        }
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Kroko: ggml CPU matrix multiplication failed");
        }
        return output;
    }

    std::vector<float> linear(const std::vector<float> & input,
                              long long                  frames,
                              long long                  width,
                              const Tensor &             weight,
                              const Tensor *             bias,
                              long long                  channels) {
        if (input.size() != size_t(frames * width) || weight.size() != size_t(width * channels) ||
            (bias != nullptr && bias->size() != size_t(channels))) {
            throw std::runtime_error("Kroko linear: invalid input or weight shape");
        }
        auto output = matmul(weight.values, input.data(), width, channels, frames, weight.type);
        if (bias != nullptr) {
            for (long long t = 0; t < frames; ++t) {
                for (long long c = 0; c < channels; ++c) {
                    output[size_t(t * channels + c)] += (*bias)[size_t(c)];
                }
            }
        }
        return output;
    }
};

std::vector<float> add(const std::vector<float> & a, const std::vector<float> & b) {
    std::vector<float> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + b[i];
    }
    return out;
}

inline float softplus(float x) {
    return x > 20.0F ? x : std::log1p(std::exp(x));
}

inline float swoosh(float x, float offset, float constant) {
    return softplus(x - offset) - 0.08F * x + constant;
}

inline float swoosh_l(float x) {
    return swoosh(x, 4.0F, -0.035F);
}

inline float swoosh_r(float x) {
    return swoosh(x, 1.0F, -0.313261687F);
}

void apply_unary(std::vector<float> & x, float (*fn)(float)) {
    for (float & v : x) {
        v = fn(v);
    }
}

std::vector<float> feed_forward(const std::vector<float> & in,
                                long long                  T,
                                long long                  C,
                                const Model &              m,
                                const std::string &        p,
                                Projector &                projector) {
    const Tensor & wi     = m.w.at(p + ".in_proj.weight");
    const Tensor & bi     = m.w.at(p + ".in_proj.bias");
    long long      hidden = (long long) bi.size();
    auto           h      = projector.linear(in, T, C, wi, &bi, hidden);
    apply_unary(h, swoosh_l);
    const Tensor & wo = m.w.at(p + ".out_proj.weight");
    const Tensor & bo = m.w.at(p + ".out_proj.bias");
    return projector.linear(h, T, hidden, wo, &bo, C);
}

std::vector<float> bias_norm(const std::vector<float> & in,
                             long long                  T,
                             long long                  C,
                             const Tensor &             bias,
                             float                      log_scale) {
    std::vector<float> out(in.size());
    const float        scale = std::exp(log_scale);
    for (long long t = 0; t < T; ++t) {
        double        sum = 0.0;
        const float * x   = in.data() + t * C;
        for (long long c = 0; c < C; ++c) {
            double d = double(x[c]) - double(bias[size_t(c)]);
            sum += d * d;
        }
        float inv = float(1.0 / std::sqrt(sum / double(C) + 1e-12));
        for (long long c = 0; c < C; ++c) {
            out[size_t(t * C + c)] = x[c] * inv * scale;
        }
    }
    return out;
}

void softmax_rows(std::vector<float> & x, long long rows, long long cols) {
    for (long long r = 0; r < rows; ++r) {
        float * row = x.data() + r * cols;
        float   mx  = row[0];
        for (long long c = 1; c < cols; ++c) {
            mx = std::max(mx, row[c]);
        }
        double s = 0.0;
        for (long long c = 0; c < cols; ++c) {
            row[c] = float(std::exp(double(row[c]) - mx));
            s += row[c];
        }
        for (long long c = 0; c < cols; ++c) {
            row[c] = float(double(row[c]) / s);
        }
    }
}

std::vector<float> relative_position(long long seq, long long pos_dim) {
    constexpr float    pi  = 3.14159265358979323846F;
    const long long    len = 2 * seq - 1;
    std::vector<float> out(size_t(len * pos_dim), 0.0F);
    const float        compression  = std::sqrt(float(pos_dim));
    const float        length_scale = float(pos_dim) / (2.0F * pi);
    for (long long row = 0; row < len; ++row) {
        float x          = float(row - (seq - 1));
        float sign       = x < 0 ? -1.0F : (x > 0 ? 1.0F : 0.0F);
        float compressed = compression * sign * (std::log(std::fabs(x) + compression) - std::log(compression));
        float angle      = std::atan(compressed / length_scale);
        for (long long d = 0; d < pos_dim / 2; ++d) {
            float f                                = float(d + 1);
            out[size_t(row * pos_dim + 2 * d)]     = std::cos(angle * f);
            out[size_t(row * pos_dim + 2 * d + 1)] = std::sin(angle * f);
        }
        out[size_t(row * pos_dim + pos_dim - 1)] = 1.0F;
    }
    return out;
}

void relative_attention(const Model &              m,
                        const std::string &        p,
                        const std::vector<float> & in,
                        long long                  T,
                        long long                  C,
                        long long                  H,
                        long long                  Q,
                        long long                  P,
                        long long                  D,
                        Projector &                projector,
                        std::vector<float> &       weights) {
    const Tensor &     wi  = m.w.at(p + ".self_attn_weights.in_proj.weight");
    const Tensor &     bi  = m.w.at(p + ".self_attn_weights.in_proj.bias");
    long long          qch = H * Q, pch = H * P;
    auto               proj          = projector.linear(in, T, C, wi, &bi, qch * 2 + pch);
    const Tensor &     lpw           = m.w.at(p + ".self_attn_weights.linear_pos.weight");
    auto               relpos        = relative_position(T, D);
    const auto         projected_pos = projector.linear(relpos, 2 * T - 1, D, lpw, nullptr, pch);
    std::vector<float> query(size_t(H * T * Q));
    std::vector<float> key(query.size());
    for (long long h = 0; h < H; ++h) {
        for (long long row = 0; row < T; ++row) {
            const float * src    = proj.data() + row * (qch * 2 + pch) + h * Q;
            const size_t  offset = size_t((h * T + row) * Q);
            std::copy_n(src, Q, query.data() + offset);
            std::copy_n(src + qch, Q, key.data() + offset);
        }
    }
    weights = projector.matmul(key.data(), query.data(), Q, T, T, GGML_TYPE_F32, H);
    parallel_for_all(int(H * T), projector.threads, [&](int row) {
        const long long h = row / T;
        const long long q = row % T;
        for (long long k = 0; k < T; ++k) {
            double score = weights[size_t(row * T + k)];
            for (long long pd = 0; pd < P; ++pd) {
                long long       output_row = h * P + pd;
                float           pq         = proj[size_t(q * (qch * 2 + pch) + 2 * qch + output_row)];
                const long long rel        = T - 1 - q + k;
                score += double(pq) * projected_pos[size_t(rel * pch + output_row)];
            }
            weights[size_t((h * T + q) * T + k)] = float(score);
        }
        return true;
    });
    softmax_rows(weights, H * T, T);
}

std::vector<float> self_attention(const Model &              m,
                                  const std::string &        p,
                                  const std::vector<float> & in,
                                  long long                  T,
                                  long long                  C,
                                  const std::vector<float> & attn,
                                  long long                  H,
                                  long long                  V,
                                  Projector &                projector) {
    const Tensor &     wi  = m.w.at(p + ".in_proj.weight");
    const Tensor &     bi  = m.w.at(p + ".in_proj.bias");
    auto               val = projector.linear(in, T, C, wi, &bi, H * V);
    const Tensor &     wo  = m.w.at(p + ".out_proj.weight");
    const Tensor &     bo  = m.w.at(p + ".out_proj.bias");
    std::vector<float> values(size_t(H * V * T));
    for (long long h = 0; h < H; ++h) {
        for (long long d = 0; d < V; ++d) {
            for (long long t = 0; t < T; ++t) {
                values[size_t((h * V + d) * T + t)] = val[size_t(t * H * V + h * V + d)];
            }
        }
    }
    const auto         heads = projector.matmul(values.data(), attn.data(), T, V, T, GGML_TYPE_F32, H);
    std::vector<float> joined(size_t(T * H * V));
    for (long long t = 0; t < T; ++t) {
        for (long long h = 0; h < H; ++h) {
            std::copy_n(heads.data() + (h * T + t) * V, V, joined.data() + (t * H + h) * V);
        }
    }
    return projector.linear(joined, T, H * V, wo, &bo, (long long) bo.size());
}

std::vector<float> nonlinear_attention(const Model &              m,
                                       const std::string &        p,
                                       const std::vector<float> & in,
                                       long long                  T,
                                       long long                  C,
                                       const std::vector<float> & attn,
                                       Projector &                projector) {
    const Tensor &     wi     = m.w.at(p + ".nonlin_attention.in_proj.weight");
    const Tensor &     bi     = m.w.at(p + ".nonlin_attention.in_proj.bias");
    long long          hidden = (long long) bi.size() / 3;
    auto               proj   = projector.linear(in, T, C, wi, &bi, hidden * 3);
    std::vector<float> gate(T * hidden), value(T * hidden), ogate(T * hidden);
    for (long long t = 0; t < T; ++t) {
        for (long long d = 0; d < hidden; ++d) {
            gate[size_t(t * hidden + d)]  = proj[size_t(t * hidden * 3 + d)];
            value[size_t(t * hidden + d)] = proj[size_t(t * hidden * 3 + hidden + d)];
            ogate[size_t(t * hidden + d)] = proj[size_t(t * hidden * 3 + 2 * hidden + d)];
        }
    }
    for (size_t i = 0; i < value.size(); ++i) {
        value[i] *= std::tanh(gate[i]);
    }
    const Tensor &     wo = m.w.at(p + ".nonlin_attention.out_proj.weight");
    const Tensor &     bo = m.w.at(p + ".nonlin_attention.out_proj.bias");
    long long          O  = (long long) bo.size();
    std::vector<float> values(size_t(hidden * T));
    for (long long d = 0; d < hidden; ++d) {
        for (long long t = 0; t < T; ++t) {
            values[size_t(d * T + t)] = value[size_t(t * hidden + d)];
        }
    }
    auto joined = projector.matmul(values.data(), attn.data(), T, hidden, T);
    for (size_t i = 0; i < joined.size(); ++i) {
        joined[i] *= ogate[i];
    }
    return projector.linear(joined, T, hidden, wo, &bo, O);
}

std::vector<float> conv_module(const Model &              m,
                               const std::string &        p,
                               const std::vector<float> & in,
                               long long                  T,
                               long long                  C,
                               long long                  K,
                               Projector &                projector) {
    const Tensor &     wi   = m.w.at(p + ".in_proj.weight");
    const Tensor &     bi   = m.w.at(p + ".in_proj.bias");
    auto               proj = projector.linear(in, T, C, wi, &bi, C * 2);
    std::vector<float> v(size_t(T * C)), g(size_t(T * C));
    for (long long t = 0; t < T; ++t) {
        for (long long c = 0; c < C; ++c) {
            v[size_t(t * C + c)] = proj[size_t(t * 2 * C + c)];
            g[size_t(t * C + c)] = 1.0F / (1.0F + std::exp(-proj[size_t(t * 2 * C + C + c)]));
        }
    }
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] *= g[i];
    }
    const Tensor & dw   = m.w.at(p + ".depthwise_conv.weight");
    const Tensor & db   = m.w.at(p + ".depthwise_conv.bias");
    auto           conv = v;
    for (long long t = 0; t < T; ++t) {
        for (long long c = 0; c < C; ++c) {
            double          s  = 0.0;
            const long long kw = K;
            for (long long k = 0; k < kw; ++k) {
                long long src = t - kw / 2 + k;
                if (src < 0 || src >= T) {
                    continue;
                }
                s += double(v[size_t(src * C + c)]) * double(dw[size_t(c * kw + k)]);
            }
            conv[size_t(t * C + c)] = float(s + (c < (long long) db.size() ? db[size_t(c)] : 0.0F));
        }
    }
    apply_unary(conv, swoosh_r);
    const Tensor & wo = m.w.at(p + ".out_proj.weight");
    const Tensor & bo = m.w.at(p + ".out_proj.bias");
    return projector.linear(conv, T, C, wo, &bo, C);
}

std::vector<float> downsample(const std::vector<float> & in, long long T, long long C, const Tensor & w) {
    long long          f    = (long long) w.size();
    long long          outT = (T + f - 1) / f;
    std::vector<float> out(size_t(outT * C), 0.0F);
    for (long long t = 0; t < outT; ++t) {
        for (long long k = 0; k < f; ++k) {
            long long src = t * f + k;
            if (src >= T) {
                src = T - 1;
            }
            for (long long c = 0; c < C; ++c) {
                out[size_t(t * C + c)] += in[size_t(src * C + c)] * w[size_t(k)];
            }
        }
    }
    return out;
}

std::vector<float> upsample(const std::vector<float> & in, long long T, long long C, long long f, long long target) {
    std::vector<float> out(size_t(target * C), 0.0F);
    for (long long t = 0; t < T; ++t) {
        for (long long k = 0; k < f; ++k) {
            long long dst = t * f + k;
            if (dst >= target) {
                break;
            }
            for (long long c = 0; c < C; ++c) {
                out[size_t(dst * C + c)] = in[size_t(t * C + c)];
            }
        }
    }
    return out;
}

// 2D convolution for the Zipformer subsampling frontend.
// Layout: [frames, channels, freq] row-major. Weight layout: [O, I/groups, kt, kf].
void conv2d(const std::vector<float> & in,
            long long                  T,
            long long                  Cin,
            long long                  Fin,
            long long                  Cout,
            long long                  groups,
            long long                  kt,
            long long                  kf,
            long long                  st,
            long long                  sf,
            long long                  pt,
            long long                  pf,
            const Tensor &             W,
            const Tensor *             b,
            std::vector<float> &       out,
            long long &                Tout,
            long long &                Fout,
            int                        threads) {
    Tout = (T + 2 * pt - kt) / st + 1;
    Fout = (Fin + 2 * pf - kf) / sf + 1;
    if (Tout <= 0 || Fout <= 0 || Cout % groups != 0 || Cin % groups != 0) {
        throw std::runtime_error("Kroko conv2d: invalid shape");
    }
    const long long cpg_in = Cin / groups, cpg_out = Cout / groups;
    out.assign(size_t(Tout * Cout * Fout), 0.0F);
    const size_t wcount = size_t(Cout * cpg_in * kt * kf);
    if (W.size() < wcount) {
        throw std::runtime_error("Kroko conv2d: weight too small");
    }
    // Pre-transpose weights from ONNX [O,I/groups,kt,kf] to [O,kt,kf,I/groups]
    // for a cache-friendly inner loop.
    std::vector<float> wt(wcount);
    for (long long o = 0; o < Cout; ++o) {
        for (long long ci = 0; ci < cpg_in; ++ci) {
            for (long long a = 0; a < kt; ++a) {
                for (long long f = 0; f < kf; ++f) {
                    wt[size_t(((o * kt + a) * kf + f) * cpg_in + ci)] =
                        W[size_t(((o * cpg_in + ci) * kt + a) * kf + f)];
                }
            }
        }
    }
    const long long iter_per_frame = Cout * Fout;
    parallel_for_all(int(Tout), threads, [&](int t) {
        long long ti = t * st - pt;
        for (long long c = 0; c < Cout; ++c) {
            long long g   = c / cpg_out;
            long long ci0 = g * cpg_in;
            for (long long fo = 0; fo < Fout; ++fo) {
                long long fi  = fo * sf - pf;
                double    acc = b && size_t(c) < b->size() ? (*b)[size_t(c)] : 0.0;
                for (long long a = 0; a < kt; ++a) {
                    long long ts = ti + a;
                    if (ts < 0 || ts >= T) {
                        continue;
                    }
                    for (long long f = 0; f < kf; ++f) {
                        long long fs = fi + f;
                        if (fs < 0 || fs >= Fin) {
                            continue;
                        }
                        const float * wp = wt.data() + size_t(((c * kt + a) * kf + f) * cpg_in);
                        const float * xp = in.data() + size_t((ts * Cin + ci0) * Fin + fs);
                        for (long long ci = 0; ci < cpg_in; ++ci) {
                            acc += double(wp[ci]) * double(xp[ci * Fin]);
                        }
                    }
                }
                out[size_t(t * iter_per_frame + c * Fout + fo)] = float(acc);
            }
        }
        return true;
    });
}

void apply_conv_activation(std::vector<float> & x, float (*fn)(float)) {
    for (long long i = 0; i < (long long) x.size(); ++i) {
        x[size_t(i)] = fn(x[size_t(i)]);
    }
}

// Exact encoder_embed from the pinned non-streaming Zipformer2 ONNX graph:
// Conv2d stack (1->8->32->128) with SwooshR, ConvNeXt (dw7x7 + pw 128->384->128)
// with SwooshL and residual, transpose/flatten to [T,2432], linear to 192, BiasNorm.
std::vector<float> encoder_embed(const Model &              m,
                                 const std::vector<float> & fbank,
                                 long long &                out_T,
                                 Projector &                projector) {
    long long          Tf = (long long) fbank.size() / 80;
    std::vector<float> cur(size_t(Tf * 80));
    for (long long t = 0; t < Tf; ++t) {
        for (long long f = 0; f < 80; ++f) {
            cur[size_t(t * 80 + f)] = fbank[size_t(t * 80 + f)];
        }
    }
    long long T = Tf, F = 80, C = 1;

    struct Step {
        const char * w;
        const char * b;
        long long    co, kt, kf, st, sf, pt, pf, g;
    };

    const Step steps[] = {
        { "enc.embed.conv.0.weight", "enc.embed.conv.0.bias", 8,   3, 3, 1, 1, 0, 1, 1 },
        { "enc.embed.conv.4.weight", "enc.embed.conv.4.bias", 32,  3, 3, 2, 2, 0, 0, 1 },
        { "enc.embed.conv.7.weight", "enc.embed.conv.7.bias", 128, 3, 3, 1, 2, 0, 0, 1 },
    };
    // ONNX weight layout [O, I/groups, kt, kf]; our conv2d expects that.
    for (const auto & st : steps) {
        std::vector<float> next;
        long long          nT, nF;
        conv2d(cur, T, C, F, st.co, st.g, st.kt, st.kf, st.st, st.sf, st.pt, st.pf, m.w.at(st.w), &m.w.at(st.b), next,
               nT, nF, projector.threads);
        cur = next;
        T   = nT;
        F   = nF;
        C   = st.co;
        apply_conv_activation(cur, swoosh_r);
    }
    auto residual = cur;
    // ConvNeXt depthwise 7x7
    {
        std::vector<float> next;
        long long          nT, nF;
        conv2d(cur, T, C, F, C, C, 7, 7, 1, 1, 3, 3, m.w.at("enc.embed.convnext.depthwise_conv.weight"),
               &m.w.at("enc.embed.convnext.depthwise_conv.bias"), next, nT, nF, projector.threads);
        cur = next;
        T   = nT;
        F   = nF;
    }
    // Pointwise convolutions are linear projections over each time/frequency
    // location. Pack channel-contiguous vectors for the matrix multiply.
    std::vector<float> locations(size_t(T * F * C));
    for (long long t = 0; t < T; ++t) {
        for (long long f = 0; f < F; ++f) {
            for (long long c = 0; c < C; ++c) {
                locations[size_t((t * F + f) * C + c)] = cur[size_t((t * C + c) * F + f)];
            }
        }
    }
    auto hidden = projector.linear(locations, T * F, C, m.w.at("enc.embed.convnext.pointwise_conv1.weight"),
                                   &m.w.at("enc.embed.convnext.pointwise_conv1.bias"), 384);
    apply_conv_activation(hidden, swoosh_l);
    locations = projector.linear(hidden, T * F, 384, m.w.at("enc.embed.convnext.pointwise_conv2.weight"),
                                 &m.w.at("enc.embed.convnext.pointwise_conv2.bias"), C);
    for (long long t = 0; t < T; ++t) {
        for (long long c = 0; c < C; ++c) {
            for (long long f = 0; f < F; ++f) {
                cur[size_t((t * C + c) * F + f)] = locations[size_t((t * F + f) * C + c)];
            }
        }
    }
    for (size_t i = 0; i < cur.size(); ++i) {
        cur[i] += residual[i];
    }
    const long long in_dim = F * C;  // 2432
    auto proj = projector.linear(cur, T, in_dim, m.w.at("enc.embed.out.weight"), &m.w.at("enc.embed.out.bias"), 192);
    proj  = bias_norm(proj, T, 192, m.w.at("enc.embed.out_norm.bias"), get_scalar(m, "enc.embed.out_norm.log_scale"));
    out_T = T;
    return proj;
}

void scaled_bypass(std::vector<float> &       x,
                   const std::vector<float> & orig,
                   long long                  T,
                   long long                  C,
                   const Tensor &             scale) {
    for (long long t = 0; t < T; ++t) {
        for (long long c = 0; c < C; ++c) {
            size_t i = size_t(t * C + c);
            float  s = scale.size() == 1 ? scale[0] : (size_t(c) < scale.size() ? scale[size_t(c)] : 1.0F);
            x[i]     = orig[i] + s * (x[i] - orig[i]);
        }
    }
}

}  // namespace

std::vector<float> encode(const Model &              m,
                          const std::vector<float> & fbank,
                          int64_t &                  out_frames,
                          Session &                  session,
                          int                        threads) {
    long long T = 0;
    Projector projector(ggml_backend_get_device(m.plan.primary), threads);
    auto      cur = encoder_embed(m, fbank, T, projector);
    long long C   = 192;

    const auto &                    hp = m.hp;
    std::vector<std::vector<float>> stack_outputs;
    long long                       li = 0;
    for (int s = 0; s < hp.n_stacks; ++s) {
        long long channels = hp.encoder_dims[size_t(s)];
        long long factor   = 1;
        if (s > 0) {
            std::string dkey = "enc.s" + std::to_string(s) + ".downsample.weights";
            auto        dit  = m.w.find(dkey);
            if (dit != m.w.end()) {
                factor = (long long) dit->second.size();
            }
        }
        // Convert channels (truncate or zero-pad).
        std::vector<float> adapted(size_t(T * channels), 0.0F);
        for (long long t = 0; t < T; ++t) {
            for (long long c = 0; c < channels && c < C; ++c) {
                adapted[size_t(t * channels + c)] = cur[size_t(t * C + c)];
            }
        }
        cur                = adapted;
        C                  = channels;
        auto      stack_in = cur;
        long long stack_T  = T;
        if (factor > 1) {
            std::string key = "enc.s" + std::to_string(s) + ".downsample.weights";
            cur             = downsample(cur, stack_T, C, m.w.at(key));
            T               = (stack_T + factor - 1) / factor;
        }

        const std::string base = "enc." + hp.layer_prefixes[size_t(li)];
        // Derive attention dims from tensor shapes.
        const Tensor &    lp   = m.w.at(base + ".self_attn_weights.linear_pos.weight");
        const Tensor &    bi   = m.w.at(base + ".self_attn_weights.in_proj.bias");
        const Tensor &    s1i  = m.w.at(base + ".self_attn1.in_proj.bias");
        long long         n0 = (long long) lp.ne[0], n1 = (long long) lp.ne[1];
        long long         D = std::max(n0, n1);
        long long         H = (long long) (lp.size() / size_t(D * 4));
        long long         Q = ((long long) bi.size() - H * 4) / (2 * H);
        long long         V = (long long) s1i.size() / H;
        long long         K = hp.cnn_module_kernels[size_t(s)];
        for (int l = 0; l < hp.num_encoder_layers[size_t(s)]; ++l, ++li) {
            if (session.poll_abort()) {
                return {};
            }
            const std::string  p        = "enc." + hp.layer_prefixes[size_t(li)];
            auto               original = cur;
            std::vector<float> attn;
            relative_attention(m, p, cur, T, C, H, Q, 4, D, projector, attn);
            cur = add(cur, feed_forward(cur, T, C, m, p + ".feed_forward1", projector));
            cur = add(cur, nonlinear_attention(m, p, cur, T, C, attn, projector));
            cur = add(cur, self_attention(m, p + ".self_attn1", cur, T, C, attn, H, V, projector));
            cur = add(cur, conv_module(m, p + ".conv_module1", cur, T, C, K, projector));
            cur = add(cur, feed_forward(cur, T, C, m, p + ".feed_forward2", projector));
            scaled_bypass(cur, original, T, C, m.w.at(p + ".bypass_mid.bypass_scale"));
            cur = add(cur, self_attention(m, p + ".self_attn2", cur, T, C, attn, H, V, projector));
            cur = add(cur, conv_module(m, p + ".conv_module2", cur, T, C, K, projector));
            cur = add(cur, feed_forward(cur, T, C, m, p + ".feed_forward3", projector));
            cur = bias_norm(cur, T, C, m.w.at(p + ".norm.bias"), get_scalar(m, p + ".norm.log_scale"));
            scaled_bypass(cur, original, T, C, m.w.at(p + ".bypass.bypass_scale"));
        }
        if (factor > 1 && s > 0) {
            cur             = upsample(cur, T, C, factor, stack_T);
            T               = stack_T;
            std::string key = "enc.s" + std::to_string(s) + ".out_combiner.bypass_scale";
            scaled_bypass(cur, stack_in, T, C, m.w.at(key));
        }
        stack_outputs.push_back(cur);
    }
    // Later stacks replace the channels they produce. Wider earlier stacks
    // supply the remaining channels of the encoder projection input.
    const long long    Ccur = *std::max_element(hp.encoder_dims.begin(), hp.encoder_dims.end());
    std::vector<float> combined(size_t(T * Ccur));
    for (int s = 0; s < hp.n_stacks; ++s) {
        const long long channels = hp.encoder_dims[size_t(s)];
        for (long long t = 0; t < T; ++t) {
            std::copy_n(stack_outputs[size_t(s)].data() + t * channels, channels, combined.data() + t * Ccur);
        }
    }
    const Tensor & dw  = m.w.at("enc.out_downsample.weights");
    combined           = downsample(combined, T, Ccur, dw);
    T                  = (long long) combined.size() / Ccur;
    const Tensor & pw  = m.w.at("enc.proj.weight");
    const Tensor & pb  = m.w.at("enc.proj.bias");
    auto           out = projector.linear(combined, T, Ccur, pw, &pb, hp.encoder_out_dim);
    out_frames         = T;
    return out;
}

}  // namespace transcribe::kroko
