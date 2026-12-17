// gigaam_stream_encoder_unit.cpp - one streaming chunk equals the offline
// encoder.
//
// With a single feed covering the whole utterance and a left context at least
// as long as the utterance, the streaming graph's band mask degenerates to
// full attention, the conv mean window covers every frame and the chunk-local
// future taps reproduce the offline symmetric padding. The two graphs must
// therefore agree; any difference points at the cache wiring, the RoPE
// positions or the conv assembly.

#include "arch/gigaam/encoder.h"
#include "arch/gigaam/weights.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

struct Lcg {
    unsigned state = 0x12345678u;

    float next() {
        state = state * 1664525u + 1013904223u;
        return (static_cast<float>((state >> 8) & 0xffffu) / 65535.0f - 0.5f);
    }
};

constexpr int64_t kMels     = 8;
constexpr int64_t kChannels = 4;  // frontend channels for the last conv
constexpr int64_t kDModel   = 8;
constexpr int64_t kStageDim = 8;
constexpr int64_t kHeads    = 2;
constexpr int64_t kQDim     = 4;
constexpr int64_t kVDim     = 4;
constexpr int64_t kFFDim    = 16;
constexpr int64_t kKernel   = 3;

struct Tensors {
    std::vector<ggml_tensor *> all;
    std::vector<size_t>        elems;
};

ggml_tensor * add_tensor(ggml_context * ctx, Tensors & t, int n_dims, const int64_t * ne) {
    ggml_tensor * x = nullptr;
    switch (n_dims) {
        case 1:
            x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            break;
        case 2:
            x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1]);
            break;
        case 3:
            x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
            break;
        default:
            x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
            break;
    }
    t.all.push_back(x);
    t.elems.push_back(static_cast<size_t>(ggml_nelements(x)));
    return x;
}

transcribe::gigaam::ZapformerFrontendWeights make_frontend(ggml_context * ctx, Tensors & t) {
    transcribe::gigaam::ZapformerFrontendWeights fe{};
    const int64_t                                c0         = 2;
    const int64_t                                c1         = 2;
    const int64_t                                conv0_w[4] = { 3, 3, 1, c0 };
    const int64_t                                conv1_w[4] = { 3, 3, c0, c1 };
    const int64_t                                conv2_w[4] = { 3, 3, c1, kChannels };
    const int64_t                                cn_dw[4]   = { 3, 3, 1, kChannels };
    const int64_t                                cn_pw1[4]  = { 1, 1, kChannels, 3 * kChannels };
    const int64_t                                cn_pw2[4]  = { 1, 1, 3 * kChannels, kChannels };
    const int64_t                                out_w[2]   = { kChannels, kDModel };
    const int64_t                                cn_pw1_b_n = 3 * kChannels;
    const int64_t                                c0n        = c0;
    const int64_t                                c1n        = c1;
    const int64_t                                cn_n       = kChannels;

    fe.conv0_w  = add_tensor(ctx, t, 4, conv0_w);
    fe.conv0_b  = add_tensor(ctx, t, 1, &c0n);
    fe.conv1_w  = add_tensor(ctx, t, 4, conv1_w);
    fe.conv1_b  = add_tensor(ctx, t, 1, &c1n);
    fe.conv2_w  = add_tensor(ctx, t, 4, conv2_w);
    fe.conv2_b  = add_tensor(ctx, t, 1, &cn_n);
    fe.cn_dw_w  = add_tensor(ctx, t, 4, cn_dw);
    fe.cn_dw_b  = add_tensor(ctx, t, 1, &cn_n);
    fe.cn_pw1_w = add_tensor(ctx, t, 4, cn_pw1);
    fe.cn_pw1_b = add_tensor(ctx, t, 1, &cn_pw1_b_n);
    fe.cn_pw2_w = add_tensor(ctx, t, 4, cn_pw2);
    fe.cn_pw2_b = add_tensor(ctx, t, 1, &cn_n);
    fe.out_w    = add_tensor(ctx, t, 2, out_w);
    fe.out_b    = add_tensor(ctx, t, 1, &kDModel);
    return fe;
}

transcribe::gigaam::ZapformerStageWeights make_stage(ggml_context * ctx, Tensors & t, int64_t in_dim, int64_t kernel) {
    transcribe::gigaam::ZapformerStageWeights sw{};
    const int64_t                             d           = kStageDim;
    const int64_t                             ffd         = kFFDim;
    const int64_t                             dq          = kHeads * kQDim;
    const int64_t                             dv          = kHeads * kVDim;
    const int64_t                             proj_in[2]  = { in_dim, d };
    const int64_t                             proj_out[2] = { d, in_dim };
    const int64_t                             ff_in[2]    = { d, ffd };
    const int64_t                             ff_out[2]   = { ffd, d };
    const int64_t                             qk[2]       = { d, 2 * dq };
    const int64_t                             vg[2]       = { d, 3 * dv };
    const int64_t                             ao[2]       = { dv, d };
    const int64_t                             cg[2]       = { d, 2 * d };
    const int64_t                             dw[4]       = { kernel, 1, 1, d };
    const int64_t                             co[2]       = { d, d };
    const int64_t                             qk_b_n      = 2 * dq;
    const int64_t                             vg_b_n      = 3 * dv;
    const int64_t                             cg_b_n      = 2 * d;

    sw.proj_w     = add_tensor(ctx, t, 2, proj_in);
    sw.proj_out_w = add_tensor(ctx, t, 2, proj_out);

    transcribe::gigaam::ZapformerLayerWeights lw{};
    lw.ff1_in_w             = add_tensor(ctx, t, 2, ff_in);
    lw.ff1_in_b             = add_tensor(ctx, t, 1, &ffd);
    lw.ff1_out_w            = add_tensor(ctx, t, 2, ff_out);
    lw.ff1_out_b            = add_tensor(ctx, t, 1, &d);
    lw.attn_in_norm_w       = add_tensor(ctx, t, 1, &d);
    lw.attn_qk_in_w         = add_tensor(ctx, t, 2, qk);
    lw.attn_qk_in_b         = add_tensor(ctx, t, 1, &qk_b_n);
    lw.attn_vg_in_w         = add_tensor(ctx, t, 2, vg);
    lw.attn_vg_in_b         = add_tensor(ctx, t, 1, &vg_b_n);
    lw.attn_out_w           = add_tensor(ctx, t, 2, ao);
    lw.attn_out_b           = add_tensor(ctx, t, 1, &d);
    lw.conv_in_w            = add_tensor(ctx, t, 2, cg);
    lw.conv_in_b            = add_tensor(ctx, t, 1, &cg_b_n);
    lw.conv_dw_w            = add_tensor(ctx, t, 4, dw);
    lw.conv_dw_b            = add_tensor(ctx, t, 1, &d);
    lw.conv_weighted_mean_w = add_tensor(ctx, t, 1, &d);
    lw.conv_out_w           = add_tensor(ctx, t, 2, co);
    lw.conv_out_b           = add_tensor(ctx, t, 1, &d);
    lw.ff2_in_w             = add_tensor(ctx, t, 2, ff_in);
    lw.ff2_in_b             = add_tensor(ctx, t, 1, &ffd);
    lw.ff2_out_w            = add_tensor(ctx, t, 2, ff_out);
    lw.ff2_out_b            = add_tensor(ctx, t, 1, &d);
    lw.out_norm_w           = add_tensor(ctx, t, 1, &d);

    sw.layers.push_back(lw);
    return sw;
}

void fill(Tensors & t, ggml_backend_t backend) {
    Lcg                rng;
    std::vector<float> buf;
    for (size_t i = 0; i < t.all.size(); ++i) {
        buf.resize(t.elems[i]);
        for (float & v : buf) {
            v = rng.next();
        }
        ggml_backend_tensor_set(t.all[i], buf.data(), 0, buf.size() * sizeof(float));
    }
}

transcribe::gigaam::GigaamHParams make_hparams() {
    using namespace transcribe::gigaam;
    GigaamHParams hp;
    hp.encoder_kind         = EncoderKind::Zapformer;
    hp.fe_num_mels          = static_cast<int32_t>(kMels);
    hp.zap_causal_frontend  = true;
    hp.zap_max_downsampling = 1;
    hp.zap_out_norm_scale   = 0.2f;
    hp.zap_out_norm_eps     = 0.1f;
    hp.zap_rope_base        = 10000.0f;

    ZapformerStageHParams st;
    st.n_layers        = 1;
    st.dim             = static_cast<int32_t>(kStageDim);
    st.n_heads         = static_cast<int32_t>(kHeads);
    st.qdim            = static_cast<int32_t>(kQDim);
    st.vdim            = static_cast<int32_t>(kVDim);
    st.ff_mult         = static_cast<int32_t>(kFFDim / kStageDim);
    st.conv_kernel     = static_cast<int32_t>(kKernel);
    st.downsampling    = 1;
    st.input_scale     = 1.0f;
    st.residual_scales = { 1.0f, 1.0f };
    hp.zap_stages.push_back(st);

    // Second stage downsamples by 2, which also pins the RoPE position grid:
    // rotations advance one per stage frame, not one per frontend frame.
    transcribe::gigaam::ZapformerStageHParams st2 = st;
    st2.downsampling                              = 2;
    hp.zap_stages.push_back(st2);
    hp.zap_max_downsampling = 2;
    return hp;
}

void make_stages(ggml_context *                            ctx,
                 Tensors &                                 t,
                 const transcribe::gigaam::GigaamHParams & hp,
                 transcribe::gigaam::GigaamWeights &       w) {
    for (size_t i = 0; i < hp.zap_stages.size(); ++i) {
        const int64_t in_dim = static_cast<int64_t>(hp.zap_stages[i].downsampling) * kDModel;
        const int64_t kernel = hp.zap_stages[i].conv_kernel > 0 ? hp.zap_stages[i].conv_kernel : 3;
        w.zapformer.stages.push_back(make_stage(ctx, t, in_dim, kernel));
    }
}

std::vector<float> make_mel(int64_t frames) {
    Lcg                rng;
    std::vector<float> mel(static_cast<size_t>(kMels * frames));
    for (float & v : mel) {
        v = rng.next();
    }
    return mel;
}

bool run_offline(const transcribe::gigaam::GigaamHParams & hp,
                 const std::vector<float> &                mel,
                 int64_t                                   frames,
                 std::vector<float> &                      out) {
    ggml_init_params params{ 128u * 1024 * 1024, nullptr, true };
    ggml_context *   ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }
    Tensors                           t{};
    transcribe::gigaam::GigaamWeights w{};
    w.zapformer.frontend = make_frontend(ctx, t);
    make_stages(ctx, t, hp, w);

    transcribe::gigaam::EncoderBuild eb =
        transcribe::gigaam::build_encoder_graph(ctx, w, hp, static_cast<int>(frames), GGML_TYPE_COUNT, "CPU", 1, false);
    if (eb.out == nullptr || eb.mel_in == nullptr) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_t        backend = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf     = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_backend_free(backend);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0);
    fill(t, backend);
    ggml_backend_tensor_set(eb.mel_in, mel.data(), 0, mel.size() * sizeof(float));
    transcribe::gigaam::fill_zapformer_rope_tables(eb, hp);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(graph, eb.out);
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(ggml_nelements(eb.out)));
        ggml_backend_tensor_get(eb.out, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

void fill_full_valid(const transcribe::gigaam::ZapStreamFrontend & fe, ggml_backend_t backend) {
    for (ggml_tensor * mask : fe.valid_in) {
        std::vector<float> v(static_cast<size_t>(mask->ne[1]), 1.0f);
        ggml_backend_tensor_set(mask, v.data(), 0, v.size() * sizeof(float));
    }
}

void fill_stream_inputs(const transcribe::gigaam::ZapStreamEncoder & se,
                        const transcribe::gigaam::GigaamHParams &    hp,
                        int64_t                                      chunk,
                        int64_t                                      left,
                        int64_t                                      position,
                        ggml_backend_t                               backend) {
    std::vector<float> valid(static_cast<size_t>(chunk), 1.0f);
    ggml_backend_tensor_set(se.valid_in, valid.data(), 0, valid.size() * sizeof(float));
    fill_full_valid(se.frontend, backend);
    for (size_t s = 0; s < se.stages.size(); ++s) {
        const auto &       st      = se.stages[s];
        const int64_t      ds      = hp.zap_stages[s].downsampling;
        const int64_t      n_past  = left / ds;
        const int64_t      past_ok = std::min(position / ds, n_past);
        std::vector<float> mask(static_cast<size_t>(st.n_keys * st.T_s));
        transcribe::gigaam::stream_attn_bias_f32(mask.data(), static_cast<int>(st.T_s), static_cast<int>(st.n_keys),
                                                 position, static_cast<int>(ds), static_cast<int>(n_past),
                                                 static_cast<int>(past_ok), static_cast<int>(st.T_s),
                                                 { static_cast<int>(chunk), static_cast<int>(left) });
        ggml_backend_tensor_set(st.attn_mask, mask.data(), 0, mask.size() * sizeof(float));
        transcribe::gigaam::fill_zapformer_stream_rope(st.rope, hp, position / ds - n_past, /*step=*/1);
    }
}

void copy_tensor(ggml_tensor * src, ggml_tensor * dst) {
    if (src == nullptr || dst == nullptr) {
        return;
    }
    std::vector<float> buf(static_cast<size_t>(ggml_nelements(src)));
    ggml_backend_tensor_get(src, buf.data(), 0, buf.size() * sizeof(float));
    ggml_backend_tensor_set(dst, buf.data(), 0, buf.size() * sizeof(float));
}

bool run_two_feeds(const transcribe::gigaam::GigaamHParams & hp,
                   const std::vector<float> &                mel_a,
                   const std::vector<float> &                mel_b,
                   int64_t                                   chunk,
                   int64_t                                   left,
                   std::vector<float> &                      out_b,
                   std::vector<float> &                      q_cache,
                   std::vector<float> &                      v_cache) {
    if (mel_a.size() != static_cast<size_t>(4 * chunk * kMels) || mel_b.size() != mel_a.size()) {
        return false;
    }
    ggml_init_params params{ 128u * 1024 * 1024, nullptr, true };
    ggml_context *   ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }
    Tensors                           t{};
    transcribe::gigaam::GigaamWeights w{};
    w.zapformer.frontend = make_frontend(ctx, t);
    make_stages(ctx, t, hp, w);
    const transcribe::gigaam::StreamContext geom{ static_cast<int>(chunk), static_cast<int>(left) };
    auto fa = transcribe::gigaam::build_zapformer_stream_encoder(ctx, w, hp, chunk, geom, false);
    auto fb = transcribe::gigaam::build_zapformer_stream_encoder(ctx, w, hp, chunk, geom, false);
    if (fa.out == nullptr || fb.out == nullptr) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_t        backend = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf     = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_backend_free(backend);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0);
    fill(t, backend);
    ggml_backend_tensor_set(fa.frontend.mel_in, mel_a.data(), 0, mel_a.size() * sizeof(float));
    ggml_backend_tensor_set(fb.frontend.mel_in, mel_b.data(), 0, mel_b.size() * sizeof(float));
    fill_stream_inputs(fa, hp, chunk, left, 0, backend);
    fill_stream_inputs(fb, hp, chunk, left, chunk, backend);

    auto make_graph = [&](const transcribe::gigaam::ZapStreamEncoder & se) {
        ggml_cgraph * g = ggml_new_graph_custom(ctx, 8192, false);
        ggml_build_forward_expand(g, se.out);
        for (ggml_tensor * c : se.frontend.cache_out) {
            ggml_build_forward_expand(g, c);
        }
        for (const auto & l : se.layers) {
            for (ggml_tensor * c : { l.query_out, l.value_out, l.mean_out, l.conv_out }) {
                if (c != nullptr) {
                    ggml_build_forward_expand(g, c);
                }
            }
        }
        return g;
    };

    bool ok   = ggml_backend_graph_compute(backend, make_graph(fa)) == GGML_STATUS_SUCCESS;
    auto read = [&](ggml_tensor * x, std::vector<float> & v) {
        if (x == nullptr) {
            v.clear();
            return;
        }
        v.resize(static_cast<size_t>(ggml_nelements(x)));
        ggml_backend_tensor_get(x, v.data(), 0, v.size() * sizeof(float));
    };
    if (ok) {
        read(fa.layers.front().query_out, q_cache);
        read(fa.layers.front().value_out, v_cache);
        for (int i = 0; i < 4; ++i) {
            copy_tensor(fa.frontend.cache_out[i], fb.frontend.cache_in[i]);
        }
        for (size_t l = 0; l < fa.layers.size(); ++l) {
            copy_tensor(fa.layers[l].query_out, fb.layers[l].query_in);
            copy_tensor(fa.layers[l].value_out, fb.layers[l].value_in);
            copy_tensor(fa.layers[l].mean_out, fb.layers[l].mean_in);
            copy_tensor(fa.layers[l].conv_out, fb.layers[l].conv_in);
        }
        ok = ggml_backend_graph_compute(backend, make_graph(fb)) == GGML_STATUS_SUCCESS;
        if (ok) {
            read(fb.out, out_b);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

void test_cache_is_carried() {
    const auto         hp     = make_hparams();
    const int64_t      chunk  = 4;
    const int64_t      left   = 8;
    std::vector<float> mel_a  = make_mel(4 * chunk);
    std::vector<float> mel_a2 = mel_a;
    for (float & v : mel_a2) {
        v += 0.5f;
    }
    const std::vector<float> mel_b = make_mel(4 * chunk);

    std::vector<float> out1, out2, q1, v1, q2, v2;
    CHECK(run_two_feeds(hp, mel_a, mel_b, chunk, left, out1, q1, v1));
    CHECK(run_two_feeds(hp, mel_a2, mel_b, chunk, left, out2, q2, v2));
    CHECK(!out1.empty() && out1.size() == out2.size());

    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        float d = 0.0f;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            d = std::max(d, std::fabs(a[i] - b[i]));
        }
        return d;
    };
    // The carried caches must change the next feed's output.
    CHECK(max_diff(out1, out2) > 1e-6f);
    // The query cache holds the pre-FF1 history, not the value history.
    CHECK(max_diff(q1, v1) > 1e-6f);
    // And it is the first feed's history: a different first feed changes it.
    CHECK(max_diff(q1, q2) > 1e-6f);

    // A context-free kernel has no conv cache; carrying the null caches into
    // the second feed must still work.
    auto hp1 = hp;
    hp1.zap_stages.resize(1);
    hp1.zap_stages[0].conv_kernel = 1;
    hp1.zap_max_downsampling      = 1;
    std::vector<float> out3, q3, v3;
    CHECK(run_two_feeds(hp1, mel_a, mel_b, chunk, left, out3, q3, v3));
}

bool run_streaming(const transcribe::gigaam::GigaamHParams & hp,
                   const std::vector<float> &                mel,
                   int64_t                                   frames,
                   int64_t                                   chunk,
                   int64_t                                   left,
                   std::vector<float> &                      out) {
    if (frames != 4 * chunk) {
        return false;
    }
    ggml_init_params params{ 128u * 1024 * 1024, nullptr, true };
    ggml_context *   ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }
    Tensors                           t{};
    transcribe::gigaam::GigaamWeights w{};
    w.zapformer.frontend = make_frontend(ctx, t);
    make_stages(ctx, t, hp, w);

    transcribe::gigaam::ZapStreamEncoder se = transcribe::gigaam::build_zapformer_stream_encoder(
        ctx, w, hp, chunk, transcribe::gigaam::StreamContext{ static_cast<int>(chunk), static_cast<int>(left) },
        /*direct_conv=*/false);
    if (se.out == nullptr) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_t        backend = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf     = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_backend_free(backend);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0);
    fill(t, backend);
    ggml_backend_tensor_set(se.frontend.mel_in, mel.data(), 0, mel.size() * sizeof(float));
    fill_stream_inputs(se, hp, chunk, left, /*position=*/0, backend);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(graph, se.out);
    for (ggml_tensor * c : se.frontend.cache_out) {
        ggml_build_forward_expand(graph, c);
    }
    for (const auto & layer : se.layers) {
        for (ggml_tensor * c : { layer.query_out, layer.value_out, layer.mean_out, layer.conv_out }) {
            if (c != nullptr) {
                ggml_build_forward_expand(graph, c);
            }
        }
    }
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(ggml_nelements(se.out)));
        ggml_backend_tensor_get(se.out, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

void test_single_chunk_matches_offline() {
    const auto               hp     = make_hparams();
    const int64_t            frames = 48;  // mel frames: 12 encoder frames
    const int64_t            chunk  = frames / 4;
    const std::vector<float> mel    = make_mel(frames);

    std::vector<float> offline;
    CHECK(run_offline(hp, mel, frames, offline));
    std::vector<float> streamed;
    CHECK(run_streaming(hp, mel, frames, chunk, /*left=*/16, streamed));

    CHECK(offline.size() == streamed.size());
    if (offline.size() != streamed.size()) {
        return;
    }
    float  max_abs = 0.0f;
    double sum_abs = 0.0;
    for (size_t i = 0; i < offline.size(); ++i) {
        const float d = std::fabs(offline[i] - streamed[i]);
        max_abs       = std::max(max_abs, d);
        sum_abs += d;
    }
    if (max_abs > 1e-6f) {
        std::fprintf(stderr, "FAIL single chunk vs offline: max abs %.3e (mean %.3e), %zu values\n", max_abs,
                     sum_abs / static_cast<double>(offline.size()), offline.size());
        ++g_failures;
    }
}

void test_kernel_one_matches_offline() {
    // A kernel of 1 has no context: no conv cache, no future taps. It is
    // loader-legal and the offline graph supports it, so the stream graph must
    // too (the null cache used to crash the builder).
    auto hp = make_hparams();
    hp.zap_stages.resize(1);
    hp.zap_stages[0].conv_kernel = 1;
    hp.zap_max_downsampling      = 1;

    const int64_t            frames = 48;
    const int64_t            chunk  = frames / 4;
    const std::vector<float> mel    = make_mel(frames);

    std::vector<float> offline;
    CHECK(run_offline(hp, mel, frames, offline));
    std::vector<float> streamed;
    CHECK(run_streaming(hp, mel, frames, chunk, /*left=*/16, streamed));
    CHECK(offline.size() == streamed.size());
    if (offline.size() != streamed.size()) {
        return;
    }
    float dmax = 0.0f;
    for (size_t i = 0; i < offline.size(); ++i) {
        dmax = std::max(dmax, std::fabs(offline[i] - streamed[i]));
    }
    if (dmax > 1e-6f) {
        std::fprintf(stderr, "FAIL kernel 1 vs offline: max abs %.3e\n", dmax);
        ++g_failures;
    }
}

void test_invalid_args() {
    ggml_init_params params{ 1024 * 1024, nullptr, true };
    ggml_context *   ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    Tensors                           t{};
    transcribe::gigaam::GigaamWeights w{};
    w.zapformer.frontend = make_frontend(ctx, t);
    const auto hp        = make_hparams();
    make_stages(ctx, t, hp, w);
    CHECK(transcribe::gigaam::build_zapformer_stream_encoder(ctx, w, hp, 0, { 4, 16 }, false).out == nullptr);
    CHECK(transcribe::gigaam::build_zapformer_stream_encoder(ctx, w, hp, 12, { 0, 16 }, false).out == nullptr);
    // A left window shorter than the stage downsampling leaves a zero-length
    // cache, which the graph does not support.
    CHECK(transcribe::gigaam::build_zapformer_stream_encoder(ctx, w, hp, 12, { 4, 1 }, false).out == nullptr);

    // Stage geometry the graph cannot honour: odd query heads and a conv
    // kernel longer than the feed.
    auto bad               = hp;
    bad.zap_stages[0].qdim = 3;
    CHECK(transcribe::gigaam::build_zapformer_stream_encoder(ctx, w, bad, 12, { 12, 16 }, false).out == nullptr);
    bad                           = hp;
    bad.zap_stages[0].conv_kernel = 15;  // radius 7 > the 4-frame feed
    CHECK(transcribe::gigaam::build_zapformer_stream_encoder(ctx, w, bad, 4, { 4, 16 }, false).out == nullptr);
    ggml_free(ctx);
}

}  // namespace

int main() {
    test_single_chunk_matches_offline();
    test_kernel_one_matches_offline();
    test_cache_is_carried();
    test_invalid_args();
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_stream_encoder_unit: %d failures\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "gigaam_stream_encoder_unit: ok\n");
    return 0;
}
