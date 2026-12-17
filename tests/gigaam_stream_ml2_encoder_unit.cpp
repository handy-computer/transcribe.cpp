// gigaam_stream_ml2_encoder_unit.cpp - the streaming Zapformer graph with the
// GigaAM-Multilingual-v2 geometry: SwishR/SwishL activations, FiLM language
// conditioning, late language fusion and a downsampling-2 middle stage with a
// kernel-3 conv and FF2 (conv_params 5,3,5).
//
// 1. One feed covering the whole utterance with a left context at least as
//    long equals the offline graph with the same language embedding.
// 2. Feeding chunks of 4, 8 and 16 frames with the caches carried on the host
//    equals an independent host implementation of the reference's
//    streaming-masked encoder (gigaam ZapformerEncoder._forward_chunk /
//    _stream_layer run over the whole utterance), including a zero-padded
//    final feed. The host implementation starts from the streaming frontend's
//    output, which gigaam_stream_frontend_unit already pins to the offline
//    causal frontend.
// 3. language_slot_weights parses hints as gigaam.language.LanguageEmbedding.

#include "arch/gigaam/encoder.h"
#include "arch/gigaam/language.h"
#include "arch/gigaam/stream.h"
#include "arch/gigaam/weights.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace {

namespace tg = transcribe::gigaam;

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

struct Lcg {
    unsigned state = 0x9e3779b9u;

    float next() {
        state = state * 1664525u + 1013904223u;
        return (static_cast<float>((state >> 8) & 0xffffu) / 65535.0f - 0.5f);
    }
};

constexpr int64_t kMels      = 8;
constexpr int64_t kFeChannel = 4;
constexpr int64_t kDModel    = 8;
constexpr int64_t kHeads     = 2;
constexpr int64_t kQDim      = 4;
constexpr int64_t kVDim      = 4;
constexpr int64_t kLangDim   = 4;
constexpr int64_t kSlots     = 6;  // auto + 3 codes + 2 unused rows
constexpr int64_t kFusionHid = 16;

// Synthetic model: tensors plus their host values.
struct Model {
    ggml_context *                                    ctx = nullptr;
    std::vector<ggml_tensor *>                        all;
    std::map<const ggml_tensor *, std::vector<float>> host;
    tg::GigaamHParams                                 hp;
    tg::GigaamWeights                                 w;
};

ggml_tensor * add(Model & m, std::vector<int64_t> ne) {
    ggml_tensor * x = nullptr;
    switch (ne.size()) {
        case 1:
            x = ggml_new_tensor_1d(m.ctx, GGML_TYPE_F32, ne[0]);
            break;
        case 2:
            x = ggml_new_tensor_2d(m.ctx, GGML_TYPE_F32, ne[0], ne[1]);
            break;
        default:
            x = ggml_new_tensor_4d(m.ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
            break;
    }
    m.all.push_back(x);
    return x;
}

tg::GigaamHParams make_hparams() {
    tg::GigaamHParams hp;
    hp.encoder_kind         = tg::EncoderKind::Zapformer;
    hp.fe_num_mels          = static_cast<int32_t>(kMels);
    hp.zap_causal_frontend  = true;
    hp.zap_swish            = true;
    hp.zap_out_norm_scale   = 0.2f;
    hp.zap_out_norm_eps     = 0.1f;
    hp.zap_rope_base        = 10000.0f;
    // Multilingual-v2 shape: ds 1/2/1, conv kernels 5/3/5, a wider middle
    // stage with a 3x FF.
    const int32_t layers[3] = { 2, 3, 2 };
    const int32_t dims[3]   = { 8, 12, 8 };
    const int32_t ffm[3]    = { 4, 3, 4 };
    const int32_t kern[3]   = { 5, 3, 5 };
    const int32_t ds[3]     = { 1, 2, 1 };
    int           n_total   = 0;
    for (int s = 0; s < 3; ++s) {
        tg::ZapformerStageHParams st;
        st.n_layers     = layers[s];
        st.dim          = dims[s];
        st.n_heads      = static_cast<int32_t>(kHeads);
        st.qdim         = static_cast<int32_t>(kQDim);
        st.vdim         = static_cast<int32_t>(kVDim);
        st.ff_mult      = ffm[s];
        st.conv_kernel  = kern[s];
        st.downsampling = ds[s];
        st.input_scale  = 0.9f;
        for (int l = 0; l <= layers[s]; ++l) {
            st.residual_scales.push_back(0.5f + 0.1f * static_cast<float>(l));
        }
        hp.zap_stages.push_back(st);
        n_total += layers[s];
    }
    hp.zap_max_downsampling = 2;
    hp.enc_n_layers         = n_total;
    hp.language_codes       = { "ru", "en", "nl" };
    hp.language_dim         = static_cast<int32_t>(kLangDim);
    hp.film_layers          = { 1, 3, 4, 6 };  // one per stage, two in the middle
    return hp;
}

void build_weights(Model & m) {
    auto &        fe = m.w.zapformer.frontend;
    const int64_t c0 = 2;
    const int64_t c1 = 2;
    fe.conv0_w       = add(m, { 3, 3, 1, c0 });
    fe.conv0_b       = add(m, { c0 });
    fe.conv1_w       = add(m, { 3, 3, c0, c1 });
    fe.conv1_b       = add(m, { c1 });
    fe.conv2_w       = add(m, { 3, 3, c1, kFeChannel });
    fe.conv2_b       = add(m, { kFeChannel });
    fe.cn_dw_w       = add(m, { 3, 3, 1, kFeChannel });
    fe.cn_dw_b       = add(m, { kFeChannel });
    fe.cn_pw1_w      = add(m, { 1, 1, kFeChannel, 3 * kFeChannel });
    fe.cn_pw1_b      = add(m, { 3 * kFeChannel });
    fe.cn_pw2_w      = add(m, { 1, 1, 3 * kFeChannel, kFeChannel });
    fe.cn_pw2_b      = add(m, { kFeChannel });
    // mels 8 -> F2 3 -> F3 1: frontend width kFeChannel * 1.
    fe.out_w         = add(m, { kFeChannel, kDModel });
    fe.out_b         = add(m, { kDModel });

    int global = 0;
    for (const auto & shp : m.hp.zap_stages) {
        tg::ZapformerStageWeights sw{};
        const int64_t             d   = shp.dim;
        const int64_t             in  = shp.downsampling * kDModel;
        const int64_t             ffd = shp.ff_mult * d;
        const int64_t             dq  = kHeads * kQDim;
        const int64_t             dv  = kHeads * kVDim;
        sw.proj_w                     = add(m, { in, d });
        sw.proj_out_w                 = add(m, { d, in });
        for (int l = 0; l < shp.n_layers; ++l, ++global) {
            tg::ZapformerLayerWeights lw{};
            lw.ff1_in_w             = add(m, { d, ffd });
            lw.ff1_in_b             = add(m, { ffd });
            lw.ff1_out_w            = add(m, { ffd, d });
            lw.ff1_out_b            = add(m, { d });
            lw.attn_in_norm_w       = add(m, { d });
            lw.attn_qk_in_w         = add(m, { d, 2 * dq });
            lw.attn_qk_in_b         = add(m, { 2 * dq });
            lw.attn_vg_in_w         = add(m, { d, 3 * dv });
            lw.attn_vg_in_b         = add(m, { 3 * dv });
            lw.attn_out_w           = add(m, { dv, d });
            lw.attn_out_b           = add(m, { d });
            lw.conv_in_w            = add(m, { d, 2 * d });
            lw.conv_in_b            = add(m, { 2 * d });
            lw.conv_dw_w            = add(m, { shp.conv_kernel, 1, 1, d });
            lw.conv_dw_b            = add(m, { d });
            lw.conv_weighted_mean_w = add(m, { d });
            lw.conv_out_w           = add(m, { d, d });
            lw.conv_out_b           = add(m, { d });
            lw.ff2_in_w             = add(m, { d, ffd });
            lw.ff2_in_b             = add(m, { ffd });
            lw.ff2_out_w            = add(m, { ffd, d });
            lw.ff2_out_b            = add(m, { d });
            lw.out_norm_w           = add(m, { d });
            if (std::find(m.hp.film_layers.begin(), m.hp.film_layers.end(), global) != m.hp.film_layers.end()) {
                lw.film_w = add(m, { kLangDim, 2 * d });
                lw.film_b = add(m, { 2 * d });
            }
            sw.layers.push_back(lw);
        }
        m.w.zapformer.stages.push_back(sw);
    }
    auto & z         = m.w.zapformer;
    z.language_embed = add(m, { kLangDim, kSlots });
    z.fusion_in_w    = add(m, { kDModel, kFusionHid });
    z.fusion_lang_w  = add(m, { kLangDim, kFusionHid });
    z.fusion_in_b    = add(m, { kFusionHid });
    z.fusion_out_w   = add(m, { kFusionHid, kDModel });
    z.fusion_out_b   = add(m, { kDModel });
}

void fill_weights(Model & m) {
    Lcg rng;
    for (ggml_tensor * t : m.all) {
        std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
        for (float & x : v) {
            x = rng.next();
        }
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        m.host[t] = std::move(v);
    }
}

std::vector<float> language_vector(const Model & m, const char * hint) {
    std::vector<float> weights;
    std::vector<float> out;
    if (!tg::language_slot_weights(m.hp.language_codes, hint, weights)) {
        return out;
    }
    tg::language_embedding_mix(m.host.at(m.w.zapformer.language_embed), static_cast<int>(kLangDim), weights, out);
    return out;
}

std::vector<float> make_mel(int64_t frames, unsigned seed) {
    Lcg rng;
    rng.state = seed;
    std::vector<float> mel(static_cast<size_t>(kMels * frames));
    for (float & v : mel) {
        v = rng.next();
    }
    return mel;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return 1e30f;
    }
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

// ---------------------------------------------------------------------------
// Graph runners
// ---------------------------------------------------------------------------

struct Session {
    Model                 m;
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t buf     = nullptr;

    ~Session() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
        if (m.ctx != nullptr) {
            ggml_free(m.ctx);
        }
    }
};

bool init_session(Session & s, const tg::GigaamHParams & hp) {
    ggml_init_params params{ 256u * 1024 * 1024, nullptr, true };
    s.m.ctx = ggml_init(params);
    s.m.hp  = hp;
    if (s.m.ctx == nullptr) {
        return false;
    }
    build_weights(s.m);
    return true;
}

bool alloc_session(Session & s) {
    s.backend = ggml_backend_cpu_init();
    s.buf     = ggml_backend_alloc_ctx_tensors(s.m.ctx, s.backend);
    if (s.buf == nullptr) {
        return false;
    }
    ggml_backend_buffer_clear(s.buf, 0);
    fill_weights(s.m);
    return true;
}

bool run_offline(const tg::GigaamHParams &  hp,
                 const std::vector<float> & mel,
                 int64_t                    frames,
                 const char *               lang,
                 std::vector<float> &       out) {
    Session s;
    if (!init_session(s, hp)) {
        return false;
    }
    tg::EncoderBuild eb = tg::build_encoder_graph(s.m.ctx, s.m.w, hp, static_cast<int>(frames), GGML_TYPE_COUNT, "CPU");
    if (eb.out == nullptr || eb.zap_language_in == nullptr || !alloc_session(s)) {
        return false;
    }
    ggml_backend_tensor_set(eb.mel_in, mel.data(), 0, mel.size() * sizeof(float));
    tg::fill_zapformer_rope_tables(eb, hp);
    const std::vector<float> language = language_vector(s.m, lang);
    if (language.size() != static_cast<size_t>(kLangDim)) {
        return false;
    }
    ggml_backend_tensor_set(eb.zap_language_in, language.data(), 0, language.size() * sizeof(float));
    ggml_cgraph * g = ggml_new_graph_custom(s.m.ctx, 8192, false);
    ggml_build_forward_expand(g, eb.out);
    if (ggml_backend_graph_compute(s.backend, g) != GGML_STATUS_SUCCESS) {
        return false;
    }
    out.resize(static_cast<size_t>(ggml_nelements(eb.out)));
    ggml_backend_tensor_get(eb.out, out.data(), 0, out.size() * sizeof(float));
    return true;
}

void set_valid(ggml_tensor * mask, int64_t n_valid) {
    std::vector<float> v(static_cast<size_t>(mask->ne[1]), 0.0f);
    for (int64_t i = 0; i < n_valid && i < mask->ne[1]; ++i) {
        v[static_cast<size_t>(i)] = 1.0f;
    }
    ggml_backend_tensor_set(mask, v.data(), 0, v.size() * sizeof(float));
}

struct StreamResult {
    std::vector<float> frontend;  // [T_pad, d_model] frame-major
    std::vector<float> encoded;   // [T_pad, d_model] frame-major
    int64_t            valid = 0;
};

// Feed `mel` (frame-major per band: [kMels][n_mel] band-major as the graph
// wants) in chunks, carrying every cache on the host exactly as model.cpp's
// stream_run_chunk does. `n_mel` need not be a multiple of 4 * chunk: the
// last feed is zero-padded with the frontend valid masks set.
bool run_stream(const tg::GigaamHParams &  hp,
                const std::vector<float> & mel,
                int64_t                    n_mel,
                int64_t                    chunk,
                int64_t                    left,
                const char *               lang,
                StreamResult &             res) {
    Session s;
    if (!init_session(s, hp)) {
        return false;
    }
    const tg::StreamContext geom{ static_cast<int>(chunk), static_cast<int>(left) };
    tg::ZapStreamEncoder    se = tg::build_zapformer_stream_encoder(s.m.ctx, s.m.w, hp, chunk, geom, false);
    if (se.out == nullptr || se.language_in == nullptr || !alloc_session(s)) {
        return false;
    }
    ggml_cgraph * g = ggml_new_graph_custom(s.m.ctx, 16384, false);
    ggml_build_forward_expand(g, se.out);
    ggml_build_forward_expand(g, se.frontend.out);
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

    // Host cache mirrors, zero at stream start.
    auto zeros = [](ggml_tensor * t) {
        return t == nullptr ? std::vector<float>() : std::vector<float>(static_cast<size_t>(ggml_nelements(t)), 0.0f);
    };
    std::vector<std::vector<float>> fe_cache;
    for (ggml_tensor * c : se.frontend.cache_in) {
        fe_cache.push_back(zeros(c));
    }

    struct LC {
        std::vector<float> q, v, mean, conv;
    };

    std::vector<LC> lc;
    for (const auto & l : se.layers) {
        lc.push_back({ zeros(l.query_in), zeros(l.value_in), zeros(l.mean_in), zeros(l.conv_in) });
    }
    const std::vector<float> language = language_vector(s.m, lang);
    if (language.size() != static_cast<size_t>(kLangDim)) {
        return false;
    }

    auto put = [](ggml_tensor * t, const std::vector<float> & v) {
        if (t != nullptr) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        }
    };
    auto get = [](ggml_tensor * t, std::vector<float> & v) {
        if (t != nullptr) {
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        }
    };

    const int64_t mel_per  = 4 * chunk;
    int64_t       position = 0;
    res                    = StreamResult{};
    for (int64_t start = 0; start < n_mel; start += mel_per) {
        const int64_t      take = std::min(mel_per, n_mel - start);
        std::vector<float> chunk_mel(static_cast<size_t>(mel_per * kMels), 0.0f);
        for (int64_t b = 0; b < kMels; ++b) {
            for (int64_t t = 0; t < take; ++t) {
                chunk_mel[static_cast<size_t>(b * mel_per + t)] = mel[static_cast<size_t>(b * n_mel + start + t)];
            }
        }
        const int valid_mel    = static_cast<int>(take);
        const int valid_frames = std::max(1, std::min(static_cast<int>(chunk), (valid_mel + 3) / 4));
        put(se.frontend.mel_in, chunk_mel);
        set_valid(se.frontend.valid_in[0], valid_mel);
        set_valid(se.frontend.valid_in[1], (valid_mel + 1) / 2);
        set_valid(se.frontend.valid_in[2], ((valid_mel + 1) / 2 + 1) / 2);
        set_valid(se.frontend.valid_in[3], ((valid_mel + 1) / 2 + 1) / 2);
        set_valid(se.valid_in, valid_frames);
        put(se.language_in, language);
        for (size_t st = 0; st < se.stages.size(); ++st) {
            const auto &       si         = se.stages[st];
            const int          ds         = hp.zap_stages[st].downsampling;
            const int          n_past     = static_cast<int>(left / ds);
            const int          past_valid = static_cast<int>(std::min<int64_t>(position / ds, n_past));
            const int          stage_ok   = (valid_frames + ds - 1) / ds;
            std::vector<float> mask(static_cast<size_t>(si.n_keys * si.T_s));
            tg::stream_attn_bias_f32(mask.data(), static_cast<int>(si.T_s), static_cast<int>(si.n_keys), position, ds,
                                     n_past, past_valid, stage_ok, geom);
            put(si.attn_mask, mask);
            tg::fill_zapformer_stream_rope(si.rope, hp, std::min<int64_t>(position / ds, n_past) - n_past, 1);
        }
        for (int i = 0; i < 4; ++i) {
            put(se.frontend.cache_in[i], fe_cache[static_cast<size_t>(i)]);
        }
        for (size_t l = 0; l < se.layers.size(); ++l) {
            put(se.layers[l].query_in, lc[l].q);
            put(se.layers[l].value_in, lc[l].v);
            put(se.layers[l].mean_in, lc[l].mean);
            put(se.layers[l].conv_in, lc[l].conv);
        }
        if (ggml_backend_graph_compute(s.backend, g) != GGML_STATUS_SUCCESS) {
            return false;
        }
        std::vector<float> fe_out(static_cast<size_t>(ggml_nelements(se.frontend.out)));
        std::vector<float> enc(static_cast<size_t>(ggml_nelements(se.out)));
        get(se.frontend.out, fe_out);
        get(se.out, enc);
        res.frontend.insert(res.frontend.end(), fe_out.begin(), fe_out.end());
        res.encoded.insert(res.encoded.end(), enc.begin(), enc.end());
        for (int i = 0; i < 4; ++i) {
            get(se.frontend.cache_out[i], fe_cache[static_cast<size_t>(i)]);
        }
        for (size_t l = 0; l < se.layers.size(); ++l) {
            get(se.layers[l].query_out, lc[l].q);
            get(se.layers[l].value_out, lc[l].v);
            get(se.layers[l].mean_out, lc[l].mean);
            get(se.layers[l].conv_out, lc[l].conv);
        }
        position += valid_frames;
        res.valid += valid_frames;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Host reference: the reference's streaming-masked encoder over the whole
// utterance (attention band + same chunk, chunk-local conv future taps, conv
// mean over the attention context, cache-relative RoPE positions).
// ---------------------------------------------------------------------------

using Vec = std::vector<double>;

struct Ref {
    const Model &             m;
    const tg::GigaamHParams & hp;
    int64_t                   chunk;
    int64_t                   left;

    const std::vector<float> & h(const ggml_tensor * t) const { return m.host.at(t); }

    // ggml_mul_mat(w ne=[in, out], x[in]) + b
    Vec linear(const ggml_tensor * w, const ggml_tensor * b, const Vec & x) const {
        const int64_t in  = w->ne[0];
        const int64_t out = w->ne[1];
        const auto &  W   = h(w);
        Vec           y(static_cast<size_t>(out), 0.0);
        for (int64_t o = 0; o < out; ++o) {
            double acc = 0.0;
            for (int64_t i = 0; i < in; ++i) {
                acc += static_cast<double>(W[static_cast<size_t>(i + in * o)]) * x[static_cast<size_t>(i)];
            }
            y[static_cast<size_t>(o)] = acc + (b != nullptr ? h(b)[static_cast<size_t>(o)] : 0.0);
        }
        return y;
    }

    static double act(double x, bool left_variant) {
        const double scale  = left_variant ? 0.639521598815918 : 0.683202862739563;
        const double shift  = left_variant ? -2.087040662765503 : -0.31602001190185547;
        const double slope  = left_variant ? -0.021007252857089043 : -0.012898006476461887;
        const double offset = left_variant ? 0.2303316444158554 : 0.133248575988922;
        const double z      = x * scale + shift;
        return z / (1.0 + std::exp(-z)) + slope * x + offset;
    }

    static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

    Vec rms(const Vec & x, const ggml_tensor * w, double eps) const {
        double ss = 0.0;
        for (double v : x) {
            ss += v * v;
        }
        const double r = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
        Vec          y(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            y[i] = x[i] * r * (w != nullptr ? h(w)[i] : 1.0);
        }
        return y;
    }

    Vec ff(const Vec &         x,
           const ggml_tensor * w1,
           const ggml_tensor * b1,
           const ggml_tensor * w2,
           const ggml_tensor * b2) const {
        Vec y = linear(w1, b1, x);
        for (double & v : y) {
            v = act(v, false);
        }
        return linear(w2, b2, y);
    }

    // RoPE angle tables rounded through F16, as fill_zapformer_stream_rope.
    void rope(double * lanes, int64_t pos) const {
        const int64_t half = kQDim / 2;
        for (int64_t i = 0; i < half; ++i) {
            const float inv_freq =
                1.0f / std::pow(hp.zap_rope_base, static_cast<float>(2 * i) / static_cast<float>(kQDim));
            const float  angle = static_cast<float>(pos) * inv_freq;
            const double c     = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::cos(angle)));
            const double s     = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::sin(angle)));
            const double a     = lanes[2 * i];
            const double b     = lanes[2 * i + 1];
            lanes[2 * i]       = a * c - b * s;
            lanes[2 * i + 1]   = a * s + b * c;
        }
    }

    // Encode frontend frames x[T][d_model] (T a multiple of chunk) with the
    // first `valid` frames real.
    std::vector<Vec> encode(std::vector<Vec> x, int64_t valid, const Vec & lang) const {
        const int64_t T = static_cast<int64_t>(x.size());
        for (size_t si = 0; si < hp.zap_stages.size(); ++si) {
            const auto &      shp = hp.zap_stages[si];
            const auto &      sw  = m.w.zapformer.stages[si];
            const int64_t     ds  = shp.downsampling;
            const int64_t     Ts  = T / ds;
            const int64_t     D   = shp.dim;
            const int64_t     np  = left / ds;
            // group frames
            std::vector<Vec>  g(static_cast<size_t>(Ts));
            std::vector<bool> ok(static_cast<size_t>(Ts));
            for (int64_t t = 0; t < Ts; ++t) {
                for (int64_t j = 0; j < ds; ++j) {
                    const int64_t f = t * ds + j;
                    for (double v : x[static_cast<size_t>(f)]) {
                        g[static_cast<size_t>(t)].push_back(ds > 1 && f >= valid ? 0.0 : v);
                    }
                }
                ok[static_cast<size_t>(t)] = t * ds < valid;
            }
            // allowed(q, k) over stage frames, as the band mask
            auto allowed = [&](int64_t q, int64_t k) {
                if (!ok[static_cast<size_t>(k)]) {
                    return false;
                }
                const int64_t qa = q * ds;
                const int64_t ka = k * ds;
                const int64_t q0 = qa / chunk * chunk / ds;  // first stage frame of q's feed
                if (k < q0 - np) {
                    return false;                            // outside the cache window
                }
                return qa / chunk == ka / chunk || (ka <= qa && ka >= qa - left);
            };
            auto pos_of = [&](int64_t q, int64_t k) {
                const int64_t q0 = q * ds / chunk * chunk / ds;
                const int64_t ws = std::max<int64_t>(0, q0 - np);
                return std::max<int64_t>(0, k - ws);
            };

            std::vector<Vec> cur(static_cast<size_t>(Ts));
            std::vector<Vec> bypass(static_cast<size_t>(Ts));
            for (int64_t t = 0; t < Ts; ++t) {
                Vec p = linear(sw.proj_w, nullptr, g[static_cast<size_t>(t)]);
                bypass[static_cast<size_t>(t)].resize(static_cast<size_t>(D));
                cur[static_cast<size_t>(t)].resize(static_cast<size_t>(D));
                for (int64_t i = 0; i < D; ++i) {
                    bypass[static_cast<size_t>(t)][static_cast<size_t>(i)] =
                        shp.residual_scales[0] * p[static_cast<size_t>(i)];
                    cur[static_cast<size_t>(t)][static_cast<size_t>(i)] = shp.input_scale * p[static_cast<size_t>(i)];
                }
            }
            for (int l = 0; l < shp.n_layers; ++l) {
                const auto &     lw = sw.layers[static_cast<size_t>(l)];
                std::vector<Vec> r  = cur;
                std::vector<Vec> xv(static_cast<size_t>(Ts));
                for (int64_t t = 0; t < Ts; ++t) {
                    Vec f = ff(r[static_cast<size_t>(t)], lw.ff1_in_w, lw.ff1_in_b, lw.ff1_out_w, lw.ff1_out_b);
                    xv[static_cast<size_t>(t)] = r[static_cast<size_t>(t)];
                    for (int64_t i = 0; i < D; ++i) {
                        xv[static_cast<size_t>(t)][static_cast<size_t>(i)] += f[static_cast<size_t>(i)];
                    }
                }
                // attention: qk from r, v/gates from xv
                const int64_t    dq = kHeads * kQDim;
                const int64_t    dv = kHeads * kVDim;
                std::vector<Vec> qk(static_cast<size_t>(Ts));
                std::vector<Vec> vg(static_cast<size_t>(Ts));
                for (int64_t t = 0; t < Ts; ++t) {
                    qk[static_cast<size_t>(t)] = linear(lw.attn_qk_in_w, lw.attn_qk_in_b,
                                                        rms(r[static_cast<size_t>(t)], lw.attn_in_norm_w, 1e-6));
                    vg[static_cast<size_t>(t)] = linear(lw.attn_vg_in_w, lw.attn_vg_in_b, xv[static_cast<size_t>(t)]);
                }
                std::vector<Vec> x2 = xv;
                const double     sc = 1.0 / std::sqrt(static_cast<double>(kQDim));
                for (int64_t q = 0; q < Ts; ++q) {
                    Vec o(static_cast<size_t>(dv), 0.0);
                    for (int64_t hh = 0; hh < kHeads; ++hh) {
                        Vec qv(qk[static_cast<size_t>(q)].begin() + hh * kQDim,
                               qk[static_cast<size_t>(q)].begin() + (hh + 1) * kQDim);
                        rope(qv.data(), pos_of(q, q));
                        std::vector<double>  sco;
                        std::vector<int64_t> keys;
                        for (int64_t k = 0; k < Ts; ++k) {
                            if (!allowed(q, k)) {
                                continue;
                            }
                            Vec kv(qk[static_cast<size_t>(k)].begin() + dq + hh * kQDim,
                                   qk[static_cast<size_t>(k)].begin() + dq + (hh + 1) * kQDim);
                            rope(kv.data(), pos_of(q, k));
                            double d = 0.0;
                            for (int64_t i = 0; i < kQDim; ++i) {
                                d += qv[static_cast<size_t>(i)] * kv[static_cast<size_t>(i)];
                            }
                            sco.push_back(d * sc);
                            keys.push_back(k);
                        }
                        if (keys.empty()) {
                            continue;  // padded query, output unused
                        }
                        const double mx = *std::max_element(sco.begin(), sco.end());
                        double       z  = 0.0;
                        for (double & v : sco) {
                            v = std::exp(v - mx);
                            z += v;
                        }
                        for (size_t n = 0; n < keys.size(); ++n) {
                            const Vec & kvg = vg[static_cast<size_t>(keys[n])];
                            for (int64_t i = 0; i < kVDim; ++i) {
                                const size_t vi = static_cast<size_t>(hh * kVDim + i);
                                o[vi] += sco[n] / z * kvg[vi] * sigm(kvg[vi + static_cast<size_t>(dv)]);
                            }
                        }
                    }
                    for (int64_t i = 0; i < dv; ++i) {
                        o[static_cast<size_t>(i)] *= sigm(vg[static_cast<size_t>(q)][static_cast<size_t>(i + 2 * dv)]);
                    }
                    Vec a = linear(lw.attn_out_w, lw.attn_out_b, o);
                    for (int64_t i = 0; i < D; ++i) {
                        x2[static_cast<size_t>(q)][static_cast<size_t>(i)] += a[static_cast<size_t>(i)];
                    }
                }
                // conv module
                const int64_t    K      = shp.conv_kernel;
                const int64_t    rad    = (K - 1) / 2;
                const int64_t    cchunk = chunk / ds;
                std::vector<Vec> cx(static_cast<size_t>(Ts));
                std::vector<Vec> gate(static_cast<size_t>(Ts));
                for (int64_t t = 0; t < Ts; ++t) {
                    Vec cg = linear(lw.conv_in_w, lw.conv_in_b, x2[static_cast<size_t>(t)]);
                    cx[static_cast<size_t>(t)].assign(cg.begin(), cg.begin() + D);
                    gate[static_cast<size_t>(t)].assign(cg.begin() + D, cg.end());
                    if (!ok[static_cast<size_t>(t)]) {
                        std::fill(cx[static_cast<size_t>(t)].begin(), cx[static_cast<size_t>(t)].end(), 0.0);
                    }
                }
                const auto &     dw  = h(lw.conv_dw_w);
                const auto &     dwb = h(lw.conv_dw_b);
                const auto &     wm  = h(lw.conv_weighted_mean_w);
                std::vector<Vec> x3  = x2;
                for (int64_t t = 0; t < Ts; ++t) {
                    Vec     mean(static_cast<size_t>(D), 0.0);
                    int64_t cnt = 0;
                    for (int64_t k = 0; k < Ts; ++k) {
                        if (allowed(t, k)) {
                            ++cnt;
                            for (int64_t i = 0; i < D; ++i) {
                                mean[static_cast<size_t>(i)] += cx[static_cast<size_t>(k)][static_cast<size_t>(i)];
                            }
                        }
                    }
                    const int64_t phase = t % cchunk;
                    Vec           y(static_cast<size_t>(D));
                    for (int64_t i = 0; i < D; ++i) {
                        double acc = dwb[static_cast<size_t>(i)];
                        for (int64_t j = -rad; j <= rad; ++j) {
                            const int64_t src = t + j;
                            if (src < 0 || src >= Ts || (j > 0 && phase + j >= cchunk)) {
                                continue;
                            }
                            acc += dw[static_cast<size_t>((j + rad) + K * i)] *
                                   cx[static_cast<size_t>(src)][static_cast<size_t>(i)];
                        }
                        const double mv = mean[static_cast<size_t>(i)] /
                                          static_cast<double>(std::max<int64_t>(cnt, 1)) * wm[static_cast<size_t>(i)];
                        y[static_cast<size_t>(i)] =
                            act((acc + mv) * sigm(gate[static_cast<size_t>(t)][static_cast<size_t>(i)]), false);
                    }
                    Vec c = linear(lw.conv_out_w, lw.conv_out_b, y);
                    for (int64_t i = 0; i < D; ++i) {
                        x3[static_cast<size_t>(t)][static_cast<size_t>(i)] += c[static_cast<size_t>(i)];
                    }
                }
                for (int64_t t = 0; t < Ts; ++t) {
                    Vec & xt = x3[static_cast<size_t>(t)];
                    Vec   f  = ff(xt, lw.ff2_in_w, lw.ff2_in_b, lw.ff2_out_w, lw.ff2_out_b);
                    for (int64_t i = 0; i < D; ++i) {
                        xt[static_cast<size_t>(i)] += f[static_cast<size_t>(i)];
                    }
                    const Vec & rt = r[static_cast<size_t>(t)];
                    Vec         bl(static_cast<size_t>(D));
                    for (int64_t i = 0; i < D; ++i) {
                        bl[static_cast<size_t>(i)] = rt[static_cast<size_t>(i)] +
                                                     0.25 * (xt[static_cast<size_t>(i)] - rt[static_cast<size_t>(i)]);
                    }
                    Vec out = rms(bl, lw.out_norm_w, 1e-6);
                    if (lw.film_w != nullptr) {
                        Vec fl = linear(lw.film_w, lw.film_b, lang);
                        for (int64_t i = 0; i < D; ++i) {
                            out[static_cast<size_t>(i)] =
                                out[static_cast<size_t>(i)] * (1.0 + fl[static_cast<size_t>(i)]) +
                                fl[static_cast<size_t>(i + D)];
                        }
                    }
                    cur[static_cast<size_t>(t)] = out;
                    for (int64_t i = 0; i < D; ++i) {
                        bypass[static_cast<size_t>(t)][static_cast<size_t>(i)] +=
                            shp.residual_scales[static_cast<size_t>(l + 1)] * out[static_cast<size_t>(i)];
                    }
                }
            }
            // proj_out back and ungroup
            for (int64_t t = 0; t < Ts; ++t) {
                Vec po = linear(sw.proj_out_w, nullptr, bypass[static_cast<size_t>(t)]);
                for (int64_t j = 0; j < ds; ++j) {
                    Vec & xf = x[static_cast<size_t>(t * ds + j)];
                    for (int64_t i = 0; i < kDModel; ++i) {
                        xf[static_cast<size_t>(i)] = g[static_cast<size_t>(t)][static_cast<size_t>(j * kDModel + i)] +
                                                     po[static_cast<size_t>(j * kDModel + i)];
                    }
                }
            }
        }
        // out norm + late fusion
        const auto & z = m.w.zapformer;
        for (Vec & xf : x) {
            Vec n = rms(xf, nullptr, static_cast<double>(hp.zap_out_norm_eps) * hp.zap_out_norm_eps);
            for (double & v : n) {
                v *= hp.zap_out_norm_scale;
            }
            Vec hid = linear(z.fusion_in_w, z.fusion_in_b, n);
            Vec el  = linear(z.fusion_lang_w, nullptr, lang);
            for (size_t i = 0; i < hid.size(); ++i) {
                hid[i] = std::max(0.0, hid[i] + el[i]);
            }
            Vec y = linear(z.fusion_out_w, z.fusion_out_b, hid);
            for (size_t i = 0; i < n.size(); ++i) {
                xf[i] = n[i] + y[i];
            }
        }
        return x;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_single_chunk_matches_offline() {
    const auto               hp     = make_hparams();
    // 48 mel frames = 12 encoder frames; the middle stage sees 6 frames, so
    // its kernel-3 conv runs with future taps inside the feed.
    const int64_t            frames = 48;
    const int64_t            chunk  = frames / 4;
    const std::vector<float> mel    = make_mel(frames, 0x1234u);
    for (const char * lang : { "auto", "nl", "ru-en" }) {
        std::vector<float> offline;
        CHECK(run_offline(hp, mel, frames, lang, offline));
        StreamResult sr;
        CHECK(run_stream(hp, mel, frames, chunk, /*left=*/16, lang, sr));
        const float d = max_abs_diff(offline, sr.encoded);
        if (d > 1e-5f) {
            std::fprintf(stderr, "FAIL single chunk vs offline (lang=%s): max abs %.3e\n", lang, d);
            ++g_failures;
        }
    }
    // The language must matter (FiLM + fusion are wired).
    std::vector<float> a, b;
    CHECK(run_offline(hp, mel, frames, "nl", a));
    CHECK(run_offline(hp, mel, frames, "ru", b));
    CHECK(max_abs_diff(a, b) > 1e-3f);
}

void test_v4_activations_unchanged() {
    // swish off + no language: the stream graph must still equal the offline
    // SiLU graph (the GigaAM-v4 path).
    auto hp                         = make_hparams();
    hp.zap_swish                    = false;
    const int64_t            frames = 32;
    const std::vector<float> mel    = make_mel(frames, 0x55u);
    std::vector<float>       offline;
    CHECK(run_offline(hp, mel, frames, "auto", offline));
    StreamResult sr;
    CHECK(run_stream(hp, mel, frames, frames / 4, 16, "auto", sr));
    CHECK(max_abs_diff(offline, sr.encoded) <= 1e-5f);
}

void test_chunks_match_reference(int64_t chunk, int64_t left, int64_t n_mel, const char * lang) {
    const auto               hp  = make_hparams();
    const std::vector<float> mel = make_mel(n_mel, 0xabcdu + static_cast<unsigned>(chunk));
    StreamResult             sr;
    if (!run_stream(hp, mel, n_mel, chunk, left, lang, sr)) {
        std::fprintf(stderr, "FAIL stream run (chunk=%lld)\n", static_cast<long long>(chunk));
        ++g_failures;
        return;
    }
    const int64_t T = static_cast<int64_t>(sr.frontend.size()) / kDModel;
    // Rebuild the synthetic model on the host (same LCG order).
    Session       s;
    CHECK(init_session(s, hp));
    CHECK(alloc_session(s));
    std::vector<Vec> x(static_cast<size_t>(T));
    for (int64_t t = 0; t < T; ++t) {
        x[static_cast<size_t>(t)].assign(sr.frontend.begin() + t * kDModel, sr.frontend.begin() + (t + 1) * kDModel);
    }
    const std::vector<float> lf = language_vector(s.m, lang);
    const Vec                lang_vec(lf.begin(), lf.end());
    const Ref                ref{ s.m, hp, chunk, left };
    const std::vector<Vec>   want = ref.encode(x, sr.valid, lang_vec);

    double max_abs = 0.0;
    double max_ref = 0.0;
    for (int64_t t = 0; t < sr.valid; ++t) {
        for (int64_t i = 0; i < kDModel; ++i) {
            const double w = want[static_cast<size_t>(t)][static_cast<size_t>(i)];
            const double g = sr.encoded[static_cast<size_t>(t * kDModel + i)];
            max_abs        = std::max(max_abs, std::fabs(w - g));
            max_ref        = std::max(max_ref, std::fabs(w));
        }
    }
    std::fprintf(stdout, "chunk=%lld left=%lld frames=%lld/%lld lang=%s: max abs %.3e (max |ref| %.3f)\n",
                 static_cast<long long>(chunk), static_cast<long long>(left), static_cast<long long>(sr.valid),
                 static_cast<long long>(T), lang, max_abs, max_ref);
    if (!(max_abs <= 2e-5 * std::max(1.0, max_ref))) {
        std::fprintf(stderr, "FAIL chunked stream vs reference (chunk=%lld)\n", static_cast<long long>(chunk));
        ++g_failures;
    }
}

void test_language_hints() {
    const std::vector<std::string> codes = { "ru", "en", "kk", "nl" };
    std::vector<float>             w;
    auto                           is = [&](std::vector<float> want) {
        return w == want;
    };
    CHECK(tg::language_slot_weights(codes, nullptr, w) && is({ 1, 0, 0, 0, 0 }));
    CHECK(tg::language_slot_weights(codes, "auto", w) && is({ 1, 0, 0, 0, 0 }));
    CHECK(tg::language_slot_weights(codes, "nl", w) && is({ 0, 0, 0, 0, 1 }));
    CHECK(tg::language_slot_weights(codes, " NL ", w) && is({ 0, 0, 0, 0, 1 }));
    CHECK(tg::language_slot_weights(codes, "ru-en", w) && is({ 0, 0.5f, 0.5f, 0, 0 }));
    CHECK(tg::language_slot_weights(codes, "en-en", w) && is({ 0, 0, 1, 0, 0 }));
    CHECK(tg::language_slot_weights(codes, "kz", w) && is({ 0, 0, 0, 1, 0 }));
    // Distinct raw parts both map to kk: counted twice, as the reference's dict.
    CHECK(tg::language_slot_weights(codes, "kz-kk-ru", w) && is({ 0, 1.0f / 3.0f, 0, 2.0f / 3.0f, 0 }));
    CHECK(tg::language_slot_weights(codes, "auto-ru", w) && is({ 0.5f, 0.5f, 0, 0, 0 }));
    CHECK(!tg::language_slot_weights(codes, "xx", w));
    CHECK(!tg::language_slot_weights(codes, "ru-", w));
    CHECK(!tg::language_slot_weights(codes, "", w));
    CHECK(!tg::language_slot_weights(codes, "[\"ru\"]", w));

    // A single slot copies its row exactly.
    const std::vector<float> table = { 1.5f, -2.25f, 0.1f, 0.2f, 0.3f, 0.4f };
    std::vector<float>       out;
    tg::language_embedding_mix(table, 2, { 0, 1, 0 }, out);
    CHECK(out == std::vector<float>({ 0.1f, 0.2f }));
    tg::language_embedding_mix(table, 2, { 0.5f, 0, 0.5f }, out);
    CHECK(std::fabs(out[0] - 0.9f) < 1e-6f && std::fabs(out[1] + 0.925f) < 1e-6f);
}

}  // namespace

int main() {
    test_language_hints();
    test_single_chunk_matches_offline();
    test_v4_activations_unchanged();
    // The Multilingual-v2 presets: chunk 4/8/16 frames (160/320/640 ms),
    // left 32. 4 * 40 + 6 mel frames leave a padded final feed with an odd
    // valid count, so the middle stage groups one real and one padded frame.
    for (int64_t chunk : { 4, 8, 16 }) {
        test_chunks_match_reference(chunk, 32, 4 * 40 + 6, "nl");
    }
    // A short left window exercises the band edge and the cache roll.
    test_chunks_match_reference(4, 8, 4 * 24, "auto");
    test_chunks_match_reference(8, 8, 4 * 37, "ru-en");
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_stream_ml2_encoder_unit: %d failures\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "gigaam_stream_ml2_encoder_unit: ok\n");
    return 0;
}
