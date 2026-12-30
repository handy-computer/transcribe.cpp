// arch/tinylid/model.cpp - TinyLID family handler (LANGID role):
// load, forward pass, and the LANGID ops table.
//
// Ported from TinyASR's TinyLID implementation
// (https://github.com/dkaraush/tinyasr, Apache-2.0, pinned commit
// c2e03f26442ab2e4b9e14c3919a85eede2f86d84). The upstream TinyASR sources
// were also consulted while porting; this is not a clean-room implementation.

#include "conformer/conformer.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "tinylid.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-path.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace transcribe::tinylid {

namespace {

constexpr const char * kTag                = "tinylid";
constexpr const char   k_default_variant[] = "tinylid";
constexpr size_t       k_compute_ctx_bytes = 32u * 1024u * 1024u;
constexpr int          kGraphSize          = 32768;

struct GgufGuard {
    gguf_context * ctx = nullptr;
    GgufGuard()        = default;

    ~GgufGuard() {
        if (ctx != nullptr) {
            gguf_free(ctx);
        }
    }

    GgufGuard(const GgufGuard &)             = delete;
    GgufGuard & operator=(const GgufGuard &) = delete;
};

transcribe_status read_labels(const gguf_context * gguf, LangidLabels & out) {
    std::vector<std::string> codes;
    std::vector<std::string> names;
    std::vector<std::string> aliases;
    if (read_string_array_kv(gguf, "stt.langid.labels.codes", codes) != KvResult::Ok ||
        read_string_array_kv(gguf, "stt.langid.labels.names", names) != KvResult::Ok) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: stt.langid.labels.codes / names missing or not string arrays", kTag);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (read_string_array_kv(gguf, "stt.langid.labels.aliases", aliases) == KvResult::BadType) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: stt.langid.labels.aliases is not a string array", kTag);
        return TRANSCRIBE_ERR_GGUF;
    }
    return build_langid_labels(std::move(codes), std::move(names), aliases, kTag, out);
}

ggml_tensor * named(ggml_tensor * t, const char * name) {
    if (t != nullptr && name != nullptr) {
        ggml_set_name(t, name);
    }
    return t;
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (w->type == GGML_TYPE_F16) {
        ggml_prec_set_acc(y, GGML_PREC_F32);
    }
    if (b != nullptr) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}

ggml_tensor * add_conv1d_bias(ggml_context * ctx, ggml_tensor * conv_out, ggml_tensor * bias) {
    if (bias == nullptr) {
        return conv_out;
    }
    const int64_t channels = bias->ne[0];
    ggml_tensor * b        = ggml_reshape_4d(ctx, bias, 1, channels, 1, 1);
    return ggml_add(ctx, conv_out, b);
}

ggml_tensor * mha(ggml_context * ctx,
                  ggml_tensor *  x,
                  ggml_tensor *  qkv_w,
                  ggml_tensor *  qkv_b,
                  ggml_tensor *  o_w,
                  ggml_tensor *  o_b,
                  int            n_heads,
                  int            d_model) {
    const int64_t dh = d_model / n_heads;
    const int64_t T  = x->ne[1];

    ggml_tensor * qkv = linear(ctx, qkv_w, x, qkv_b);  // [3d, T]
    const size_t  off = static_cast<size_t>(d_model) * qkv->nb[0];
    ggml_tensor * q   = ggml_cont(ctx, ggml_view_2d(ctx, qkv, d_model, T, qkv->nb[1], 0));
    ggml_tensor * k   = ggml_cont(ctx, ggml_view_2d(ctx, qkv, d_model, T, qkv->nb[1], off));
    ggml_tensor * v   = ggml_cont(ctx, ggml_view_2d(ctx, qkv, d_model, T, qkv->nb[1], 2 * off));

    q = ggml_permute(ctx, ggml_reshape_3d(ctx, q, dh, n_heads, T), 0, 2, 1, 3);
    k = ggml_permute(ctx, ggml_reshape_3d(ctx, k, dh, n_heads, T), 0, 2, 1, 3);
    v = ggml_permute(ctx, ggml_reshape_3d(ctx, v, dh, n_heads, T), 0, 2, 1, 3);

    // q already carries 1/sqrt(dh) from the converter's fused QKV weights.
    ggml_tensor * kq  = ggml_mul_mat(ctx, ggml_cont(ctx, k), ggml_cont(ctx, q));
    ggml_tensor * kqs = ggml_soft_max(ctx, kq);
    ggml_tensor * vt  = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));
    ggml_tensor * o   = ggml_mul_mat(ctx, vt, kqs);
    o                 = ggml_permute(ctx, o, 0, 2, 1, 3);
    o                 = ggml_reshape_2d(ctx, ggml_cont(ctx, o), d_model, T);
    return linear(ctx, o_w, o, o_b);
}

struct GraphBuild {
    ggml_cgraph *              graph    = nullptr;
    ggml_tensor *              mel_in   = nullptr;
    ggml_tensor *              pos_in   = nullptr;
    ggml_tensor *              stem_out = nullptr;
    std::vector<ggml_tensor *> layer_outs;
    ggml_tensor *              norm_out   = nullptr;
    ggml_tensor *              pool_score = nullptr;
    ggml_tensor *              pooled     = nullptr;
    ggml_tensor *              logits     = nullptr;
};

GraphBuild build_graph(ggml_context * ctx, const Model & m, int n_frames, int t_enc, int valid) {
    GraphBuild      gb{};
    const HParams & hp = m.hparams;
    const Weights & w  = m.weights;
    const int       d  = hp.d_model;

    gb.graph = ggml_new_graph_custom(ctx, kGraphSize, /*grads=*/false);

    gb.mel_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.mel_n_mels, n_frames);
    named(gb.mel_in, "enc.mel.in");
    ggml_set_input(gb.mel_in);
    debug::mark_tensor_for_dump(gb.mel_in);

    gb.pos_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t_enc);
    named(gb.pos_in, "enc.pos.in");
    ggml_set_input(gb.pos_in);

    // Conv stem: mel [n_mels, T] -> conv1 -> conv2 (stride 2) [d, t_enc].
    ggml_tensor * x = ggml_cont(ctx, ggml_transpose(ctx, gb.mel_in));
    x               = conformer::conv_1d_f32(ctx, w.conv1_w, x, 1, 1, 1);
    x               = add_conv1d_bias(ctx, x, w.conv1_b);
    x               = ggml_gelu_erf(ctx, x);
    x               = ggml_cont(ctx, ggml_transpose(ctx, x));
    x               = ggml_cont(ctx, ggml_transpose(ctx, x));
    x               = conformer::conv_1d_f32(ctx, w.conv2_w, x, 2, 1, 1);
    x               = add_conv1d_bias(ctx, x, w.conv2_b);
    x               = ggml_gelu_erf(ctx, x);
    x               = ggml_cont(ctx, ggml_transpose(ctx, x));  // [d, t_enc]
    x               = ggml_add(ctx, x, gb.pos_in);
    named(x, "enc.stem.out");
    debug::mark_tensor_for_dump(x);
    gb.stem_out = x;

    gb.layer_outs.reserve(w.layers.size());
    for (size_t i = 0; i < w.layers.size(); ++i) {
        const LayerWeights & l = w.layers[i];
        ggml_tensor *        h = conformer::layer_norm(ctx, x, l.norm1_w, l.norm1_b);
        x                      = ggml_add(ctx, x, mha(ctx, h, l.qkv_w, l.qkv_b, l.o_w, l.o_b, hp.n_heads, d));
        h                      = conformer::layer_norm(ctx, x, l.norm2_w, l.norm2_b);
        h                      = linear(ctx, l.fc1_w, h, l.fc1_b);
        h                      = ggml_gelu_erf(ctx, h);
        h                      = linear(ctx, l.fc2_w, h, l.fc2_b);
        x                      = ggml_add(ctx, x, h);
        // The last layer is only needed for the valid rows; parity dumps stop
        // at the pre-last layer so both sides have the same full [t_enc, d].
        if (i + 1 < w.layers.size()) {
            char name[64];
            std::snprintf(name, sizeof(name), "enc.layer.%zu.out", i);
            named(x, name);
            debug::mark_tensor_for_dump(x);
            gb.layer_outs.push_back(x);
        }
    }

    // Only the first `valid` encoder frames saw real audio (Fast mode pads
    // the clip to whole 20 ms frames); pool over those.
    ggml_tensor * xv = ggml_cont(ctx, ggml_view_2d(ctx, x, d, valid, x->nb[1], 0));
    xv               = conformer::layer_norm(ctx, xv, w.norm_out_w, w.norm_out_b);
    named(xv, "enc.norm.out");
    debug::mark_tensor_for_dump(xv);
    gb.norm_out = xv;

    ggml_tensor * score = linear(ctx, w.pool_w, xv, w.pool_b);                             // [1, valid]
    score               = ggml_soft_max(ctx, ggml_cont(ctx, ggml_transpose(ctx, score)));  // [valid, 1]
    named(score, "enc.pool.score");
    debug::mark_tensor_for_dump(score);
    gb.pool_score        = score;
    ggml_tensor * xT     = ggml_cont(ctx, ggml_transpose(ctx, xv));                // [valid, d]
    ggml_tensor * pooled = ggml_reshape_1d(ctx, ggml_mul_mat(ctx, xT, score), d);  // [d]
    pooled               = conformer::layer_norm(ctx, pooled, w.pool_norm_w, w.pool_norm_b);
    named(pooled, "enc.pooled");
    debug::mark_tensor_for_dump(pooled);
    gb.pooled = pooled;

    ggml_tensor * logits = linear(ctx, w.head_w, pooled, w.head_b);
    named(logits, "enc.logits");
    gb.logits = logits;
    ggml_set_output(gb.logits);
    debug::mark_tensor_for_dump(gb.logits);
    ggml_build_forward_expand(gb.graph, gb.logits);
    return gb;
}

void dump_stages(const GraphBuild & gb) {
    if (!debug::enabled()) {
        return;
    }
    auto try_dump = [](const char * name, ggml_tensor * t, const char * stage) {
        if (t != nullptr) {
            debug::dump_tensor(name, t, stage);
        }
    };
    try_dump("enc.mel.in", gb.mel_in, "encoder.mel");
    try_dump("enc.stem.out", gb.stem_out, "encoder.stem");
    for (size_t i = 0; i < gb.layer_outs.size(); ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "enc.layer.%zu.out", i);
        try_dump(name, gb.layer_outs[i], "encoder.layer");
    }
    try_dump("enc.norm.out", gb.norm_out, "encoder.norm");
    try_dump("enc.pool.score", gb.pool_score, "encoder.pool");
    try_dump("enc.pooled", gb.pooled, "encoder.pool");
    try_dump("enc.logits", gb.logits, "classifier");
}

transcribe_status load_header(Loader &                             loader,
                              const transcribe_model_load_params * params,
                              transcribe_model **                  out_model) {
    (void) params;
    auto m     = std::make_unique<Model>();
    m->arch    = &arch;
    m->variant = loader.variant().empty() ? k_default_variant : loader.variant();

    if (auto st = read_hparams(loader.gguf(), m->hparams); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_labels(loader.gguf(), m->labels); st != TRANSCRIBE_OK) {
        return st;
    }
    m->hparams.n_labels = static_cast<int32_t>(m->labels.codes.size());
    m->roles            = TRANSCRIBE_ROLE_LANGID;
    set_feature(m.get(), TRANSCRIBE_FEATURE_CANCELLATION, true);
    *out_model = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto *          m  = static_cast<Model *>(model);
    const HParams & hp = m->hparams;

    {
        const size_t expected = static_cast<size_t>(hp.mel_n_mels) * static_cast<size_t>(hp.n_freq());
        MelConfig    cfg;
        cfg.sample_rate   = hp.sample_rate;
        cfg.num_mels      = hp.mel_n_mels;
        cfg.n_fft         = hp.mel_n_fft;
        cfg.win_length    = hp.mel_win;
        cfg.hop_length    = hp.mel_hop;
        cfg.pre_emphasis  = 0.0f;
        cfg.window_type   = hp.mel_window;
        cfg.pad_mode      = hp.mel_pad_mode;
        cfg.log_clamp_min = hp.mel_log_floor;
        cfg.top_db        = hp.mel_top_db;
        cfg.normalize     = hp.mel_normalize;
        const auto rr = load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.mel_filterbank",
                                                             expected, kTag, cfg.filterbank);
        if (rr != load_common::ReadF32Result::Ok) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: frontend.mel_filterbank missing or unreadable", kTag);
            return TRANSCRIBE_ERR_GGUF;
        }
        m->mel = std::make_unique<MelFrontend>(cfg);
    }

    GgufGuard guard;
    {
        gguf_init_params init_params{};
        init_params.no_alloc = true;
        init_params.ctx      = &m->ctx_meta;
        guard.ctx            = gguf_init_from_file(loader.path().c_str(), init_params);
        if (guard.ctx == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: failed to reopen \"%s\" for tensor data", kTag,
                    loader.path().c_str());
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    if (auto st = build_weights(m->ctx_meta, hp, m->weights); st != TRANSCRIBE_OK) {
        return st;
    }

    const transcribe_backend_request backend_req = params != nullptr ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (auto st = load_common::init_backends(backend_req, params != nullptr ? params->device : nullptr, kTag, m->plan);
        st != TRANSCRIBE_OK) {
        return st;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;

    if (auto st = load_common::allocate_weights(loader.path(), guard.ctx, m->ctx_meta, m->plan, params, kTag,
                                                m->weight_storage);
        st != TRANSCRIBE_OK) {
        return st;
    }
    return TRANSCRIBE_OK;
}

transcribe_status forward(Session & s, const Model & m, const float * pcm, int n_samples, std::vector<float> & logits) {
    debug::init();
    const HParams & hp        = m.hparams;
    const int       n_threads = s.n_threads > 0 ? s.n_threads : default_n_threads();

    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    // Fast mode: pad to whole 20 ms encoder frames (upstream Mode::Fast).
    const int padded = ((n_samples + 319) / 320) * 320;
    if (padded <= 0) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }
    std::vector<float> audio(static_cast<size_t>(padded), 0.0f);
    std::copy(pcm, pcm + n_samples, audio.begin());

    const int64_t t_mel_start = ggml_time_us();
    int           n_mels      = 0;
    int           frames      = 0;
    if (auto st = m.mel->compute(audio.data(), static_cast<size_t>(padded), s.mel_raw, n_mels, frames, n_threads);
        st != TRANSCRIBE_OK) {
        return st;
    }
    s.t_mel_us = ggml_time_us() - t_mel_start;
    if (n_mels != hp.mel_n_mels || frames < 2 || frames % 2 != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s run: unexpected mel geometry (%d x %d)", kTag, n_mels, frames);
        return TRANSCRIBE_ERR_BACKEND;
    }
    const int t_enc = frames / 2;
    if (t_enc > hp.max_positions) {
        return TRANSCRIBE_ERR_INPUT_TOO_LONG;
    }
    int valid = n_samples / 320;
    valid     = std::max(1, std::min(valid, t_enc));

    s.mel_buf.resize(static_cast<size_t>(frames) * static_cast<size_t>(n_mels));
    for (int mi = 0; mi < n_mels; ++mi) {
        const float * src = s.mel_raw.data() + static_cast<size_t>(mi) * static_cast<size_t>(frames);
        for (int t = 0; t < frames; ++t) {
            s.mel_buf[static_cast<size_t>(t) * static_cast<size_t>(n_mels) + static_cast<size_t>(mi)] = src[t];
        }
    }

    const int    d    = hp.d_model;
    const int    half = d / 2;
    const double inc  = half > 1 ? std::log(10000.0) / static_cast<double>(half - 1) : 0.0;
    s.pos.resize(static_cast<size_t>(t_enc) * static_cast<size_t>(d));
    for (int t = 0; t < t_enc; ++t) {
        for (int i = 0; i < half; ++i) {
            const double a = static_cast<double>(t) * std::exp(-inc * static_cast<double>(i));
            s.pos[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(i)] =
                static_cast<float>(std::sin(a));
            s.pos[static_cast<size_t>(t) * static_cast<size_t>(d) + static_cast<size_t>(half + i)] =
                static_cast<float>(std::cos(a));
        }
    }

    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    if (s.compute_ctx != nullptr) {
        ggml_free(s.compute_ctx);
        s.compute_ctx = nullptr;
    }
    {
        ggml_init_params ip{};
        ip.mem_size   = k_compute_ctx_bytes;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;
        s.compute_ctx = ggml_init(ip);
        if (s.compute_ctx == nullptr) {
            return TRANSCRIBE_ERR_OOM;
        }
    }

    GraphBuild gb = build_graph(s.compute_ctx, m, frames, t_enc, valid);

    if (s.sched == nullptr) {
        auto & backends = const_cast<std::vector<ggml_backend_t> &>(m.plan.scheduler_list);
        s.sched = ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()), kGraphSize,
                                         /*parallel=*/false, /*op_offload=*/true);
        if (s.sched == nullptr) {
            return TRANSCRIBE_ERR_OOM;
        }
    }
    configure_sched_n_threads(s.sched, n_threads);
    ggml_backend_sched_reset(s.sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s.sched, gb.graph, "tinylid")) {
        return TRANSCRIBE_ERR_OOM;
    }

    ggml_backend_tensor_set(gb.mel_in, s.mel_buf.data(), 0, s.mel_buf.size() * sizeof(float));
    ggml_backend_tensor_set(gb.pos_in, s.pos.data(), 0, s.pos.size() * sizeof(float));

    const int64_t t_enc_start = ggml_time_us();
    if (const ggml_status gs = ggml_backend_sched_graph_compute(s.sched, gb.graph); gs != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s run: graph compute failed (%d)", kTag, static_cast<int>(gs));
        return TRANSCRIBE_ERR_BACKEND;
    }
    s.t_encode_us = ggml_time_us() - t_enc_start;

    dump_stages(gb);

    logits.assign(static_cast<size_t>(m.hparams.n_labels), 0.0f);
    ggml_backend_tensor_get(gb.logits, logits.data(), 0, logits.size() * sizeof(float));
    return TRANSCRIBE_OK;
}

const LangidLabels & langid_labels(const transcribe_model * model) {
    return static_cast<const Model *>(model)->labels;
}

transcribe_langid_session * langid_new_session() {
    return new Session();
}

transcribe_status langid_run(transcribe_langid_session * session,
                             const float *               pcm,
                             int                         n_samples,
                             std::vector<float> &        logits) {
    auto &       s = static_cast<Session &>(*session);
    const auto & m = static_cast<const Model &>(*session->model);
    return forward(s, m, pcm, n_samples, logits);
}

const LangidOps k_langid_ops = { langid_labels, langid_new_session, langid_run };

}  // namespace

Model::~Model() {
    if (ctx_meta != nullptr) {
        ggml_free(ctx_meta);
        ctx_meta = nullptr;
    }
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary = nullptr;
}

const Arch arch = {
    /* .name             = */ "tinylid",
    /* .load_header      = */ load_header,
    /* .load_weights     = */ load_weights,
    /* .init_context     = */ nullptr,
    /* .run              = */ nullptr,
    /* .run_batch        = */ nullptr,
    /* .stream_validate  = */ nullptr,
    /* .stream_begin     = */ nullptr,
    /* .stream_feed      = */ nullptr,
    /* .stream_finalize  = */ nullptr,
    /* .stream_reset     = */ nullptr,
    /* .accepts_ext_kind = */ nullptr,
    /* .run_validate     = */ nullptr,
    /* .diarize          = */ nullptr,
    /* .langid           = */ &k_langid_ops,
};

}  // namespace transcribe::tinylid
