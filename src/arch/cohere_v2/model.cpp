// arch/cohere_v2/model.cpp - Cohere Transcribe 2 family handler: load,
// session, single-utterance run (with the reference's long-form chunking),
// and the offline batch (encoder per utterance, decoder batched).
//
// Reference: Transformers (cohere_asr_v2 modeling /
// processing, cohere_asr feature extraction). See cohere_v2.h for the
// precision regime and docs/porting/families/cohere_v2.md for the family.

#include "align.h"
#include "cohere_v2.h"
#include "decoder.h"
#include "encoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "longform.h"
#include "text.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-env.h"
#include "transcribe-load-common.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-mel.h"
#include "transcribe-meta.h"
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace transcribe::cohere_v2 {

extern const Arch arch;

static_assert(std::is_base_of_v<transcribe_model, CohereV2Model>);
static_assert(std::is_base_of_v<transcribe_session, CohereV2Session>);

CohereV2Model::~CohereV2Model() {
    if (f32_ctx != nullptr) {
        ggml_free(f32_ctx);
        f32_ctx = nullptr;
    }
    if (f32_buffer != nullptr) {
        safe_buffer_free(f32_buffer);
        f32_buffer = nullptr;
    }
    if (bn_ctx != nullptr) {
        ggml_free(bn_ctx);
        bn_ctx = nullptr;
    }
    if (pack_buffer != nullptr) {
        safe_buffer_free(pack_buffer);
        pack_buffer = nullptr;
    }
    if (pack_ctx != nullptr) {
        ggml_free(pack_ctx);
        pack_ctx = nullptr;
    }
    if (bn_buffer != nullptr) {
        safe_buffer_free(bn_buffer);
        bn_buffer = nullptr;
    }
    if (ctx_meta != nullptr) {
        ggml_free(ctx_meta);
        ctx_meta = nullptr;
    }
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary      = nullptr;
    plan.primary_kind = transcribe::BackendKind::Unknown;
}

CohereV2Session::~CohereV2Session() {
    if (pf_valid && pf_future.valid()) {
        pf_future.wait();
        pf_valid = false;
    }
    caches.clear();  // frees the KV buffers before the base frees sched / compute_ctx
    if (enc_out_buffer != nullptr) {
        safe_buffer_free(enc_out_buffer);
        enc_out_buffer = nullptr;
    }
    if (enc_out_ctx != nullptr) {
        ggml_free(enc_out_ctx);
        enc_out_ctx = nullptr;
    }
}

namespace {

constexpr const char * kTag = "cohere_v2";

// ggml-cpu's llamafile sgemm (F32 x F32, contiguous src1) needs >= 4 src1
// rows on these targets and handles any row count elsewhere; with fewer rows
// it falls back to the per-element vec_dot kernel, which accumulates in a
// different order (see DecodeOptions::force_vec_dot).
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__VXE__) || defined(__VXE2__)
constexpr int kSgemmMinRows = 4;
#else
constexpr int kSgemmMinRows = 1;
#endif

// Whether the CPU backend was built with llamafile sgemm (ggml-cpu.c drops it
// on ARM with SVE or i8mm, e.g. Apple M4, where every F32 mul_mat takes
// vec_dot). Asked through the registry (GGML_BACKEND_DL safe).
bool cpu_has_llamafile() {
    static const bool has = []() {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        if (reg == nullptr) {
            return false;
        }
        auto get = reinterpret_cast<ggml_backend_get_features_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
        if (get == nullptr) {
            return true;  // unknown: assume it may be used
        }
        for (const ggml_backend_feature * f = get(reg); f != nullptr && f->name != nullptr; ++f) {
            if (std::strcmp(f->name, "LLAMAFILE") == 0) {
                return true;
            }
        }
        return false;
    }();
    return has;
}

// ---------------------------------------------------------------------------
// Load-time weight transforms (new tensors in their own buffers; the GGUF
// tensors may be a read-only memory map and are never written).
// ---------------------------------------------------------------------------

// Promote every BF16 / F16 weight to F32 (exact upcast) and repoint its slot,
// on host backends only (CPU, and BLAS whose small matmuls fall back to the
// CPU backend). That is the reference-dtype parity regime: ggml-cpu's BF16 /
// F16 mul_mat rounds the activations to the weight type (vec_dot_type), F32 x
// F32 is its only exact-upcast path. GPU backends (Metal, Vulkan, ...) run
// the BF16 / F16 weights natively (half the weight memory; their kernels round
// the activations to bf16 / f16 inside the matmul, an accepted trade-off);
// quantized types are kept as stored everywhere.
// True when the file is a quantized preset (Q8_0, Q6_K, Q5_K_M, Q4_K_M or any
// other block quant): some encoder projection is block-quantized. It selects
// the CPU form of the pre-encode depthwise convs (EncoderConfig::dw_direct).
// Their own kernels are F32 in every file, so the choice keys on the main
// linear weights' type instead; BF16 / F16 / F32 files are the reference-dtype
// parity regime and keep the exact im2col form.
bool weights_are_quantized(const Weights & w) {
    for (const auto & b : w.blocks) {
        for (const ggml_tensor * t :
             { b.ff1_gate_w, b.ff1_up_w, b.ff1_down_w, b.attn_q_w, b.attn_k_w, b.attn_v_w, b.attn_out_w, b.conv_pw1_w,
               b.conv_pw2_w, b.ff2_gate_w, b.ff2_up_w, b.ff2_down_w }) {
            if (t != nullptr && ggml_is_quantized(t->type)) {
                return true;
            }
        }
    }
    return false;
}

bool promotes_weights(const CohereV2Model & m) {
    using transcribe::BackendKind;
    const BackendKind k = m.plan.primary_kind;
    return k == BackendKind::Cpu || k == BackendKind::Accel || k == BackendKind::Unknown;
}

transcribe_status promote_weights_to_f32(CohereV2Model & m) {
    if (!promotes_weights(m)) {
        return TRANSCRIBE_OK;
    }
    std::vector<ggml_tensor **> slots;
    for (ggml_tensor ** s : m.weights.all_slots()) {
        if ((*s)->type == GGML_TYPE_BF16 || (*s)->type == GGML_TYPE_F16) {
            slots.push_back(s);
        }
    }
    if (slots.empty()) {
        return TRANSCRIBE_OK;
    }
    ggml_init_params ip{};
    ip.mem_size   = (slots.size() + 1) * ggml_tensor_overhead() + 256;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    m.f32_ctx     = ggml_init(ip);
    if (m.f32_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    std::vector<ggml_tensor *> dst(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        const ggml_tensor * src = *slots[i];
        dst[i]                  = ggml_new_tensor(m.f32_ctx, GGML_TYPE_F32, ggml_n_dims(src), src->ne);
        ggml_set_name(dst[i], ggml_get_name(src));
    }
    m.f32_buffer = ggml_backend_alloc_ctx_tensors(m.f32_ctx, m.plan.primary);
    if (m.f32_buffer == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: F32 weight buffer allocation failed", kTag);
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_backend_buffer_set_usage(m.f32_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> raw;
    std::vector<float>   f32;
    size_t               n_params = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        ggml_tensor * src = *slots[i];
        const int64_t n   = ggml_nelements(src);
        raw.resize(ggml_nbytes(src));
        f32.resize(static_cast<size_t>(n));
        ggml_backend_tensor_get(src, raw.data(), 0, raw.size());
        if (src->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), f32.data(), n);
        } else {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), f32.data(), n);
        }
        ggml_backend_tensor_set(dst[i], f32.data(), 0, f32.size() * sizeof(float));
        *slots[i] = dst[i];
        n_params += static_cast<size_t>(n);
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: promoted %zu BF16/F16 weights (%.1f M params) to F32", kTag, slots.size(),
            static_cast<double>(n_params) / 1e6);
    return TRANSCRIBE_OK;
}

// BatchNorm1d eval as y = x * alpha + beta, with torch's CPU formula
// (batch_norm_cpu_collect_linear_and_constant_terms): invstd = 1 /
// sqrt(var + eps), alpha = invstd * weight, beta = bias - mean * alpha (f32).
transcribe_status prepare_batch_norm(CohereV2Model & m) {
    const size_t     n_blocks = m.weights.blocks.size();
    const int        d        = m.hparams.enc_d_model;
    ggml_init_params ip{};
    ip.mem_size   = (2 * n_blocks + 1) * ggml_tensor_overhead() + 256;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    m.bn_ctx      = ggml_init(ip);
    if (m.bn_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    for (auto & b : m.weights.blocks) {
        b.conv_bn_alpha = ggml_new_tensor_1d(m.bn_ctx, GGML_TYPE_F32, d);
        b.conv_bn_beta  = ggml_new_tensor_1d(m.bn_ctx, GGML_TYPE_F32, d);
    }
    m.bn_buffer = ggml_backend_alloc_ctx_tensors(m.bn_ctx, m.plan.primary);
    if (m.bn_buffer == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_backend_buffer_set_usage(m.bn_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t       nb = static_cast<size_t>(d) * sizeof(float);
    std::vector<float> w(d), bias(d), rm(d), rv(d), alpha(d), beta(d);
    const float        eps = m.hparams.enc_bn_eps;
    for (auto & b : m.weights.blocks) {
        ggml_backend_tensor_get(b.conv_bn_w, w.data(), 0, nb);
        ggml_backend_tensor_get(b.conv_bn_b, bias.data(), 0, nb);
        ggml_backend_tensor_get(b.conv_bn_rm, rm.data(), 0, nb);
        ggml_backend_tensor_get(b.conv_bn_rv, rv.data(), 0, nb);
        for (int c = 0; c < d; ++c) {
            const float invstd = 1.0f / std::sqrt(rv[c] + eps);
            alpha[c]           = invstd * w[c];
            beta[c]            = bias[c] - rm[c] * alpha[c];
        }
        ggml_backend_tensor_set(b.conv_bn_alpha, alpha.data(), 0, nb);
        ggml_backend_tensor_set(b.conv_bn_beta, beta.data(), 0, nb);
    }
    return TRANSCRIBE_OK;
}

// A [k, sum of rows] (or [sum of n] for vectors) view over parts that sit
// back to back in one backend buffer (same type and row size), aliasing their
// bytes: nothing is copied. Null when the parts are not laid out that way.
ggml_tensor * alias_concat(ggml_context * ctx, std::initializer_list<ggml_tensor *> parts) {
    ggml_tensor * first = *parts.begin();
    if (first == nullptr || first->buffer == nullptr) {
        return nullptr;
    }
    const bool vec  = ggml_n_dims(first) == 1;
    int64_t    n    = 0;
    char *     want = static_cast<char *>(first->data);
    for (ggml_tensor * t : parts) {
        if (t == nullptr || t->type != first->type || t->buffer != first->buffer || !ggml_is_contiguous(t) ||
            t->ne[2] != 1 || t->ne[3] != 1 || static_cast<char *>(t->data) != want ||
            (vec ? ggml_n_dims(t) != 1 : t->ne[0] != first->ne[0])) {
            return nullptr;
        }
        want += ggml_nbytes(t);
        n += vec ? t->ne[0] : t->ne[1];
    }
    ggml_tensor * p =
        vec ? ggml_new_tensor_1d(ctx, first->type, n) : ggml_new_tensor_2d(ctx, first->type, first->ne[0], n);
    if (p == nullptr || ggml_nbytes(p) != static_cast<size_t>(want - static_cast<char *>(first->data)) ||
        ggml_backend_tensor_alloc(first->buffer, p, first->data) != GGML_STATUS_SUCCESS) {
        return nullptr;
    }
    return p;
}

// Concat parts as one tensor: alias when they are already back-to-back in one
// buffer, otherwise allocate a fused tensor and copy at load. Supports 2D
// row-wise weights and 1D biases. Returns null (leave that group unfused) when
// the parts cannot be represented by one tensor of their common type.
struct PackCopy {
    ggml_tensor *              dst = nullptr;
    std::vector<ggml_tensor *> parts;
};

ggml_tensor * pack_parts(ggml_context *                       ctx,
                         std::initializer_list<ggml_tensor *> parts,
                         std::vector<PackCopy> &              copies,
                         bool *                               copied) {
    if (copied != nullptr) {
        *copied = false;
    }
    if (ggml_tensor * alias = alias_concat(ctx, parts)) {
        return alias;
    }

    ggml_tensor * first = *parts.begin();
    if (first == nullptr) {
        return nullptr;
    }
    const bool vec   = ggml_n_dims(first) == 1;
    int64_t    n     = 0;
    size_t     bytes = 0;
    for (ggml_tensor * t : parts) {
        if (t == nullptr || t->type != first->type || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1 ||
            (vec ? ggml_n_dims(t) != 1 : (ggml_n_dims(t) != 2 || t->ne[0] != first->ne[0]))) {
            return nullptr;
        }
        n += vec ? t->ne[0] : t->ne[1];
        bytes += ggml_nbytes(t);
    }

    ggml_tensor * p =
        vec ? ggml_new_tensor_1d(ctx, first->type, n) : ggml_new_tensor_2d(ctx, first->type, first->ne[0], n);
    if (p == nullptr || ggml_nbytes(p) != bytes) {
        return nullptr;
    }
    copies.push_back(PackCopy{ p, std::vector<ggml_tensor *>(parts.begin(), parts.end()) });
    if (copied != nullptr) {
        *copied = true;
    }
    return p;
}

// Load-time packing, as causal_lm's pack_gate_up: q || k || v and gate || up
// (+ the encoder's gate || up biases) become one matmul each. Groups that are
// back-to-back in the GGUF alias the existing bytes (no copy); groups laid out
// otherwise are copied into pack_buffer once at load. Rows are independent, so
// the fused math is equivalent; GPU reduction order can still differ, hence the
// WER check (1.58% vs the 1.59% baseline on test-clean).
transcribe_status pack_weights(CohereV2Model & m) {
    ggml_init_params ip{};
    ip.mem_size = (10 * m.weights.blocks.size() + 4 * m.weights.dec_blocks.size() + 16) * ggml_tensor_overhead() + 4096;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    m.pack_ctx    = ggml_init(ip);
    if (m.pack_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_context *        ctx   = m.pack_ctx;
    int                   n_qkv = 0, n_gu = 0, n_dqkv = 0, n_dgu = 0, n_dkv = 0;
    size_t                n_qkv_copy = 0, n_gu_copy = 0;
    std::vector<PackCopy> copies;
    for (auto & b : m.weights.blocks) {
        bool qkv_copy = false;
        b.attn_qkv_w  = pack_parts(ctx, { b.attn_q_w, b.attn_k_w, b.attn_v_w }, copies, &qkv_copy);
        if (b.attn_qkv_w != nullptr) {
            ++n_qkv;
            n_qkv_copy += qkv_copy ? 1 : 0;
        }
        bool          w1_copy = false, b1_copy = false, w2_copy = false, b2_copy = false;
        ggml_tensor * w1 = pack_parts(ctx, { b.ff1_gate_w, b.ff1_up_w }, copies, &w1_copy);
        ggml_tensor * b1 = pack_parts(ctx, { b.ff1_gate_b, b.ff1_up_b }, copies, &b1_copy);
        ggml_tensor * w2 = pack_parts(ctx, { b.ff2_gate_w, b.ff2_up_w }, copies, &w2_copy);
        ggml_tensor * b2 = pack_parts(ctx, { b.ff2_gate_b, b.ff2_up_b }, copies, &b2_copy);
        if (w1 != nullptr && b1 != nullptr) {
            b.ff1_gu_w = w1;
            b.ff1_gu_b = b1;
            ++n_gu;
            n_gu_copy += (w1_copy || b1_copy) ? 1 : 0;
        }
        if (w2 != nullptr && b2 != nullptr) {
            b.ff2_gu_w = w2;
            b.ff2_gu_b = b2;
            ++n_gu;
            n_gu_copy += (w2_copy || b2_copy) ? 1 : 0;
        }
    }
    for (auto & b : m.weights.dec_blocks) {
        b.self_qkv_w = pack_parts(ctx, { b.self_q_w, b.self_k_w, b.self_v_w }, copies, nullptr);
        n_dqkv += b.self_qkv_w != nullptr;
        b.ff_gu_w = pack_parts(ctx, { b.ff_gate_w, b.ff_up_w }, copies, nullptr);
        n_dgu += b.ff_gu_w != nullptr;
        b.cross_kv_w = pack_parts(ctx, { b.cross_k_w, b.cross_v_w }, copies, nullptr);
        n_dkv += b.cross_kv_w != nullptr;
    }

    size_t copied_bytes = 0;
    for (const PackCopy & c : copies) {
        copied_bytes += ggml_nbytes(c.dst);
    }
    if (!copies.empty()) {
        m.pack_buffer = ggml_backend_alloc_ctx_tensors(ctx, m.plan.primary);
        if (m.pack_buffer == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: packed weight buffer allocation failed", kTag);
            return TRANSCRIBE_ERR_OOM;
        }
        ggml_backend_buffer_set_usage(m.pack_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<uint8_t> buf;
        for (const PackCopy & c : copies) {
            size_t off = 0;
            for (ggml_tensor * part : c.parts) {
                const size_t nbytes = ggml_nbytes(part);
                buf.resize(nbytes);
                ggml_backend_tensor_get(part, buf.data(), 0, nbytes);
                ggml_backend_tensor_set(c.dst, buf.data(), off, nbytes);
                off += nbytes;
            }
        }
    }

    const size_t ne = m.weights.blocks.size(), nd = m.weights.dec_blocks.size();
    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG,
            "%s: packed: encoder qkv %d/%zu (copied %zu), gate+up %d/%zu (copied %zu); decoder qkv %d/%zu, gate+up "
            "%d/%zu, cross-kv %d/%zu",
            kTag, n_qkv, ne, n_qkv_copy, n_gu, 2 * ne, n_gu_copy, n_dqkv, nd, n_dgu, nd, n_dkv, nd);
    if (n_qkv_copy != 0 || n_gu_copy != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO,
                "%s: encoder horizontal fusion: qkv %zu/%zu, gate+up %zu/%zu (copied %.1f MiB at load)", kTag,
                n_qkv_copy, ne, n_gu_copy, 2 * ne, static_cast<double>(copied_bytes) / (1024.0 * 1024.0));
    }
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Load / session
// ---------------------------------------------------------------------------

extern transcribe_status load_header(Loader &, const transcribe_model_load_params *, transcribe_model **);
extern transcribe_status load_weights(Loader &, const transcribe_model_load_params *, transcribe_model *);
extern transcribe_status init_context(transcribe_model *, const transcribe_session_params *, transcribe_session **);
extern transcribe_status run(transcribe_session *, const float *, int, const transcribe_run_params *);
extern transcribe_status run_batch(transcribe_session *,
                                   const float * const *,
                                   const int *,
                                   int,
                                   const transcribe_run_params *);

transcribe_status load_header(Loader &                             loader,
                              const transcribe_model_load_params * params,
                              transcribe_model **                  out_model) {
    (void) params;
    auto m     = std::make_unique<CohereV2Model>();
    m->arch    = &arch;
    m->variant = loader.variant().empty() ? std::string("cohere-transcribe-2.0") : loader.variant();
    m->backend.clear();

    apply_family_invariants(*m);
    m->caps.n_languages = 0;
    m->caps.languages   = nullptr;
    if (const auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = read_hparams(loader.gguf(), m->hparams); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = m->text.load(loader.gguf()); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->text.n_tokens() != m->hparams.vocab_size) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: tokenizer has %d tokens, decoder vocab_size %d", kTag,
                m->text.n_tokens(), m->hparams.vocab_size);
        return TRANSCRIBE_ERR_GGUF;
    }
    // Input contract (docs/input-limits.md, bucket 1 "chunked"): long audio is
    // cut by the reference energy chunker, so there is no input bound
    // (caps.max_audio_ms = 0) and the LimitsBasis stays zero (no context cap
    // on the audio). The decoder context (generation max_length, prompt
    // included; lowered, never raised, by the session n_ctx) bounds each
    // piece's transcript; reaching it is reported as OUTPUT_TRUNCATED.

    *out_model = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto * m = static_cast<CohereV2Model *>(model);

    // Mel frontend (the reference CohereAsrFeatureExtractor, dither off).
    {
        const HParams &       hp = m->hparams;
        transcribe::MelConfig cfg{};
        cfg.sample_rate       = hp.fe_sample_rate;
        cfg.num_mels          = hp.n_mels;
        cfg.n_fft             = hp.fe_n_fft;
        cfg.win_length        = hp.fe_win_length;
        cfg.hop_length        = hp.fe_hop_length;
        cfg.pre_emphasis      = hp.fe_pre_emphasis;
        cfg.f_min             = hp.fe_f_min;
        cfg.f_max             = hp.fe_f_max;
        cfg.pad_mode          = hp.fe_pad_mode;
        cfg.window_type       = "hann_symmetric";
        cfg.normalize         = "per_feature";
        using R               = load_common::ReadF32Result;
        const size_t fb_elems = static_cast<size_t>(cfg.num_mels) * static_cast<size_t>(cfg.n_fft / 2 + 1);
        if (load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.mel_filterbank", fb_elems,
                                                 kTag, cfg.filterbank) != R::Ok ||
            load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.window",
                                                 static_cast<size_t>(cfg.win_length), kTag, cfg.window) != R::Ok) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: frontend.mel_filterbank / frontend.window missing or malformed",
                    kTag);
            return TRANSCRIBE_ERR_GGUF;
        }
        m->mel.emplace(cfg);
    }

    gguf_init_params gp{};
    gp.no_alloc              = true;
    gp.ctx                   = &m->ctx_meta;
    gguf_context * gguf_data = gguf_init_from_file(loader.path().c_str(), gp);
    if (gguf_data == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (const auto st = build_weights(m->ctx_meta, m->hparams, m->weights); st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    const transcribe_backend_request req = (params != nullptr) ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (const auto st = load_common::init_backends(req, (params != nullptr) ? params->device : nullptr, kTag, m->plan);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;
    if (const auto st =
            load_common::load_weights(loader.path(), gguf_data, m->ctx_meta, m->plan, params, kTag, m->weight_storage);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    gguf_free(gguf_data);

    m->quantized_weights = weights_are_quantized(m->weights);
    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: %s weights: pre-encode depthwise convs %s on the CPU", kTag,
            m->quantized_weights ? "quantized" : "reference-dtype",
            m->quantized_weights ? "use the direct op" : "keep the im2col form");
    if (const auto st = promote_weights_to_f32(*m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = prepare_batch_norm(*m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = pack_weights(*m); st != TRANSCRIBE_OK) {
        return st;
    }
    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out_ctx) {
    if (model == nullptr || model->arch != &arch || params == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto s       = std::make_unique<CohereV2Session>();
    s->model     = model;
    s->n_threads = params->n_threads;
    s->kv_type   = params->kv_type;
    s->n_ctx     = transcribe_session_params_n_ctx(params);
    *out_ctx     = s.release();
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Per-run configuration
// ---------------------------------------------------------------------------

struct RunConfig {
    std::vector<int32_t>      prompt;
    std::string               language;  // a code, or "auto"
    transcribe_timestamp_kind ts_kind = TRANSCRIBE_TIMESTAMPS_WORD;
    DumpLevel                 dump    = DumpLevel::None;
    int                       cap     = 0;  // total sequence cap (prompt included)
    ggml_type                 kv_type = GGML_TYPE_F32;

    bool want_words() const { return ts_kind == TRANSCRIBE_TIMESTAMPS_WORD; }
};

DumpLevel resolve_dump_level() {
    if (!transcribe::debug::enabled()) {
        return DumpLevel::None;
    }
    const char * v = transcribe::env::str("TRANSCRIBE_COHERE_V2_DUMP_LEVEL");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "full") == 0) {
        return DumpLevel::Full;
    }
    if (std::strcmp(v, "light") == 0) {
        return DumpLevel::Light;
    }
    if (std::strcmp(v, "decoder") == 0) {
        return DumpLevel::Decoder;
    }
    if (std::strcmp(v, "none") != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: unknown TRANSCRIBE_COHERE_V2_DUMP_LEVEL=%s; dumping nothing", kTag, v);
    }
    return DumpLevel::None;
}

transcribe_status make_run_config(CohereV2Session *             s,
                                  CohereV2Model *               m,
                                  const transcribe_run_params * params,
                                  RunConfig &                   rc) {
    const HParams & hp = m->hparams;

    // Prompt: prefix + style + language (P apply_transcription_request).
    rc.prompt = hp.prompt_prefix_ids;
    std::string style;
    switch (params != nullptr ? params->transcript_style : TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT) {
        case TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM:
            style = "verbatim";
            break;
        case TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN:
            style = "clean";
            break;
        default:
            style = hp.prompt_default_style;
            break;
    }
    int32_t style_id = -1;
    for (size_t i = 0; i < hp.prompt_styles.size(); ++i) {
        if (hp.prompt_styles[i] == style) {
            style_id = hp.prompt_style_ids[i];
        }
    }
    if (style_id < 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: transcript style \"%s\" is not in the model's prompt", kTag,
                style.c_str());
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    rc.prompt.push_back(style_id);
    if (params == nullptr || params->language == nullptr || params->language[0] == '\0') {
        rc.language = "auto";
        rc.prompt.push_back(hp.prompt_auto_language_id);
    } else {
        rc.language     = params->language;
        int32_t lang_id = -1;
        for (size_t i = 0; i < hp.prompt_languages.size(); ++i) {
            if (hp.prompt_languages[i] == rc.language) {
                lang_id = hp.prompt_language_ids[i];
            }
        }
        if (lang_id < 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: unsupported language \"%s\"", kTag, rc.language.c_str());
            return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
        }
        rc.prompt.push_back(lang_id);
    }

    // AUTO resolves to the finest supported kind (WORD).
    const transcribe_timestamp_kind req = params != nullptr ? params->timestamps : TRANSCRIBE_TIMESTAMPS_AUTO;
    rc.ts_kind =
        (req == TRANSCRIBE_TIMESTAMPS_AUTO || req == TRANSCRIBE_TIMESTAMPS_TOKEN) ? TRANSCRIBE_TIMESTAMPS_WORD : req;
    rc.dump = resolve_dump_level();

    // Sequence cap: generation_config.max_length (prompt included); the
    // session n_ctx knob may only lower it.
    rc.cap = hp.gen_max_length;
    if (s->n_ctx > 0 && s->n_ctx < rc.cap) {
        rc.cap = s->n_ctx;
    }
    if (rc.cap < static_cast<int>(rc.prompt.size()) + 1) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: n_ctx %d leaves no room for the %zu-token prompt", kTag, rc.cap,
                rc.prompt.size());
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    rc.kv_type = (s->kv_type == TRANSCRIBE_KV_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Compute helpers
// ---------------------------------------------------------------------------

bool primary_is_cpu(const CohereV2Model * m) {
    return m->plan.primary_kind == transcribe::BackendKind::Cpu;
}

transcribe_status new_compute_ctx(CohereV2Session * s, size_t n_tensors, size_t graph_size) {
    if (s->compute_ctx != nullptr) {
        ggml_free(s->compute_ctx);
        s->compute_ctx = nullptr;
    }
    ggml_init_params ip{};
    ip.mem_size    = n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false) + 4096;
    ip.mem_buffer  = nullptr;
    ip.no_alloc    = true;
    s->compute_ctx = ggml_init(ip);
    return s->compute_ctx != nullptr ? TRANSCRIBE_OK : TRANSCRIBE_ERR_OOM;
}

transcribe_status ensure_sched(CohereV2Session * s, CohereV2Model * m) {
    if (s->sched == nullptr) {
        s->sched = ggml_backend_sched_new(m->plan.scheduler_list.data(), nullptr,
                                          static_cast<int>(m->plan.scheduler_list.size()), 32768, false, true);
        if (s->sched == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: ggml_backend_sched_new failed", kTag);
            return TRANSCRIBE_ERR_BACKEND;
        }
    }
    transcribe::configure_sched_n_threads(s->sched, s->n_threads);
    return TRANSCRIBE_OK;
}

// Serial decode path scratch: a session-owned [D, cap] F32 tensor on the
// primary device. The encoder copies its valid frames into it with an async
// D2D copy; the decoder consumes a [D, T_valid] view directly, so enc_dec never
// makes the D2H -> H2D trip through the host. Capacity is sized once from the
// chunk limit (and grown if a longer piece appears).
transcribe_status ensure_enc_out_gpu(CohereV2Session * s, CohereV2Model * m, int T) {
    if (s->enc_out_gpu != nullptr && s->enc_out_cap_T >= T) {
        return TRANSCRIBE_OK;
    }
    const HParams & hp  = m->hparams;
    int             cap = T;
    if (hp.chunk_max_audio_clip_s > 0.0f && hp.fe_sample_rate > 0 && hp.fe_hop_length > 0) {
        const int64_t max_samples = static_cast<int64_t>(hp.chunk_max_audio_clip_s * hp.fe_sample_rate);
        const int     max_L       = static_cast<int>(max_samples / hp.fe_hop_length);
        cap                       = std::max(cap, subsample_length(max_L, hp));
    }
    cap = std::max(cap, 1);

    if (s->enc_out_gpu != nullptr) {
        // Growth is rare (only when a longer piece arrives); drain queued work
        // before releasing the old buffer. The normal path never synchronizes.
        ggml_backend_synchronize(m->plan.primary);
        safe_buffer_free(s->enc_out_buffer);
        s->enc_out_buffer = nullptr;
        ggml_free(s->enc_out_ctx);
        s->enc_out_ctx   = nullptr;
        s->enc_out_gpu   = nullptr;
        s->enc_out_cap_T = 0;
    }

    ggml_init_params ip{};
    ip.mem_size    = ggml_tensor_overhead() + 4096;
    ip.mem_buffer  = nullptr;
    ip.no_alloc    = true;
    s->enc_out_ctx = ggml_init(ip);
    if (s->enc_out_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    s->enc_out_gpu = ggml_new_tensor_2d(s->enc_out_ctx, GGML_TYPE_F32, hp.dec_d_model, cap);
    if (s->enc_out_gpu == nullptr) {
        ggml_free(s->enc_out_ctx);
        s->enc_out_ctx = nullptr;
        return TRANSCRIBE_ERR_OOM;
    }
    s->enc_out_buffer = ggml_backend_alloc_ctx_tensors(s->enc_out_ctx, m->plan.primary);
    if (s->enc_out_buffer == nullptr) {
        ggml_free(s->enc_out_ctx);
        s->enc_out_ctx = nullptr;
        s->enc_out_gpu = nullptr;
        return TRANSCRIBE_ERR_OOM;
    }
    s->enc_out_cap_T = cap;
    return TRANSCRIBE_OK;
}

transcribe_status alloc_and_compute(CohereV2Session *             s,
                                    ggml_cgraph *                 g,
                                    const std::function<void()> & fill,
                                    const char *                  what,
                                    bool                          sync = true) {
    ggml_backend_sched_reset(s->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s->sched, g, kTag)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s graph allocation failed (out of memory)", kTag, what);
        return TRANSCRIBE_ERR_OOM;
    }
    fill();
    const ggml_status gs =
        sync ? ggml_backend_sched_graph_compute(s->sched, g) : ggml_backend_sched_graph_compute_async(s->sched, g);
    if (gs != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s compute failed (%d)", kTag, what, static_cast<int>(gs));
        return TRANSCRIBE_ERR_BACKEND;
    }
    return TRANSCRIBE_OK;
}

void dump_list(const std::vector<std::pair<std::string, ggml_tensor *>> & dumps) {
    for (const auto & kv : dumps) {
        transcribe::debug::dump_tensor(kv.first.c_str(), kv.second, kTag);
    }
}

// ---------------------------------------------------------------------------
// Encoder pass of one piece of audio
// ---------------------------------------------------------------------------

struct Encoded {
    int                n_mel_valid = 0;  // L
    int                T_full      = 0;
    int                T_valid     = 0;
    std::vector<float> enc_dec;  // [T_valid, D] row-major (host path)
    // Session-owned [D, cap] GPU tensor when gpu_enc_out is used. The valid
    // frame count is T_valid; the decoder makes a [D, T_valid] view.
    ggml_tensor *      enc_dec_gpu = nullptr;
    std::vector<float> ctc;  // [T_full, n_classes] (heads)
    std::vector<float> wbh;  // [L, 2] (heads)
    int64_t            mel_us = 0;
    int64_t            enc_us = 0;
};

struct EncodeOptions {
    bool         heads         = false;
    DumpLevel    dump          = DumpLevel::None;
    bool         long_form     = false;
    // Keep the encoder's enc_dec projection on the primary device and hand
    // the decoder a GPU tensor (serial path). Only set when no host-side
    // consumer (word alignment, debug dumps) needs the enc_dec contents.
    bool         gpu_enc_out   = false;
    // Batch parity dumps: "" = single path (dec.enc_out, wbh.logits),
    // ".b<i>" = batched utterance i; nullptr = none.
    const char * parity_suffix = nullptr;
};

transcribe_status encode_piece(CohereV2Session *          s,
                               CohereV2Model *            m,
                               const float *              pcm,
                               size_t                     n_samples,
                               const EncodeOptions &      opt,
                               Encoded &                  out,
                               const std::vector<float> * pre_mel    = nullptr,
                               int64_t                    pre_mel_us = 0) {
    const HParams & hp = m->hparams;
    if (n_samples < static_cast<size_t>(2 * hp.fe_hop_length)) {
        // Per-feature normalization needs >= 2 valid mel frames (variance /
        // (L - 1)); the reference produces NaN features below that.
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: audio too short (%zu samples, need >= %d)", kTag, n_samples,
                2 * hp.fe_hop_length);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    int           n_mels    = 0;
    int           T_mel     = 0;
    const float * mel_data  = nullptr;
    size_t        mel_elems = 0;
    if (pre_mel != nullptr) {
        // Mel already computed on the prefetch thread (run_batch pipeline).
        n_mels          = hp.n_mels;
        T_mel           = static_cast<int>(n_samples / static_cast<size_t>(hp.fe_hop_length)) + 1;
        out.n_mel_valid = T_mel - 1;
        out.mel_us      = pre_mel_us;
        if (pre_mel->size() != static_cast<size_t>(n_mels) * static_cast<size_t>(T_mel)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: prefetched mel has %zu floats, expected %d x %d", kTag,
                    pre_mel->size(), n_mels, T_mel);
            return TRANSCRIBE_ERR_BACKEND;
        }
        mel_data  = pre_mel->data();
        mel_elems = pre_mel->size();
    } else {
        const int64_t t_mel0 = ggml_time_us();
        if (const auto st = m->mel->compute(pcm, n_samples, s->mel_buf, n_mels, T_mel); st != TRANSCRIBE_OK) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: mel frontend failed (%s)", kTag, transcribe_status_string(st));
            return st;
        }
        out.mel_us      = ggml_time_us() - t_mel0;
        out.n_mel_valid = static_cast<int>(n_samples / static_cast<size_t>(hp.fe_hop_length));
        mel_data        = s->mel_buf.data();
        mel_elems       = s->mel_buf.size();
    }
    if (n_mels != hp.n_mels || T_mel != out.n_mel_valid + 1) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: unexpected mel shape [%d, %d] for %zu samples", kTag, n_mels, T_mel,
                n_samples);
        return TRANSCRIBE_ERR_BACKEND;
    }
#ifdef TRANSCRIBE_ENABLE_VALIDATION_HOOKS
    // Validation hook (compiled in only with -DTRANSCRIBE_ENABLE_VALIDATION_HOOKS):
    // TRANSCRIBE_MEL_FROM_REF=<ref dir> replaces the C++ mel of a single-piece
    // run with the reference's enc.mel.in (same shape), so graph drift can be
    // measured apart from the C++ frontend's. Long-form pieces are not
    // supported (each chunk has its own mel).
    if (pre_mel == nullptr) {
        if (const char * ref_dir = transcribe::env::str("TRANSCRIBE_MEL_FROM_REF"); ref_dir != nullptr && ref_dir[0]) {
            if (opt.long_form) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: TRANSCRIBE_MEL_FROM_REF supports single-piece runs only",
                        kTag);
                return TRANSCRIBE_ERR_INVALID_ARG;
            }
            const std::string path = std::string(ref_dir) + "/enc.mel.in.f32";
            std::ifstream     f(path, std::ios::binary);
            const size_t      n_bytes = s->mel_buf.size() * sizeof(float);
            if (!f || !f.read(reinterpret_cast<char *>(s->mel_buf.data()), static_cast<std::streamsize>(n_bytes)) ||
                f.peek() != std::char_traits<char>::eof()) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: cannot read %zu bytes of reference mel from '%s'", kTag,
                        n_bytes, path.c_str());
                return TRANSCRIBE_ERR_FILE_NOT_FOUND;
            }
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: TRANSCRIBE_MEL_FROM_REF: using the reference mel from '%s'", kTag,
                    path.c_str());
        }
    }
#endif
    const bool dump_mel =
        (opt.long_form && opt.dump != DumpLevel::None) || (!opt.long_form && opt.dump >= DumpLevel::Light);
    if (dump_mel) {
        const long long shape[2] = { hp.n_mels, T_mel };
        transcribe::debug::dump_host_f32("enc.mel.in", mel_data, static_cast<long long>(mel_elems), shape, 2, kTag);
    }

    if (const auto st = new_compute_ctx(s, 65536, 32768); st != TRANSCRIBE_OK) {
        return st;
    }
    EncoderConfig cfg;
    cfg.n_mel_frames = T_mel;
    cfg.n_mel_valid  = out.n_mel_valid;
    cfg.heads        = opt.heads;
    cfg.dump_level   = opt.dump;
    cfg.long_form    = opt.long_form;
    {
        using transcribe::BackendKind;
        const BackendKind k = m->plan.primary_kind;
        cfg.metal           = (k == BackendKind::Metal);
        cfg.gpu = cfg.metal || k == BackendKind::Vulkan || k == BackendKind::Cuda || k == BackendKind::Rocm ||
                  k == BackendKind::Sycl || k == BackendKind::OtherGpu;
    }
    cfg.dw_direct   = cfg.gpu || m->quantized_weights;
    cfg.rope_ext    = cfg.gpu || m->quantized_weights;
    EncoderGraph eg = build_encoder_graph(s->compute_ctx, m->weights, hp, cfg);
    out.T_full      = eg.T_full;
    out.T_valid     = eg.T_valid;
    if (eg.T_valid < 1) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: audio too short for the encoder", kTag);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (hp.enc_max_pos > 0 && eg.T_full > hp.enc_max_pos) {
        // Soft limit: RoPE extends past the trained span, quality may drop.
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                "%s: %d encoder frames exceed the trained %d (max_position_embeddings); proceeding (RoPE, soft window)",
                kTag, eg.T_full, hp.enc_max_pos);
    }
    if (const auto st = ensure_sched(s, m); st != TRANSCRIBE_OK) {
        return st;
    }
    const bool gpu_enc = opt.gpu_enc_out && !primary_is_cpu(m);
    if (gpu_enc) {
        if (const auto st = ensure_enc_out_gpu(s, m, out.T_valid); st != TRANSCRIBE_OK) {
            return st;
        }
    }
    std::vector<float> cos_tab, sin_tab;
    const bool         dump_rope = !opt.long_form && opt.dump >= DumpLevel::Full;
    const int64_t      t_enc0    = ggml_time_us();
    if (const auto st = alloc_and_compute(
            s, eg.graph,
            [&]() {
                ggml_backend_tensor_set(eg.mel_in, mel_data, 0, mel_elems * sizeof(float));
                fill_encoder_inputs(eg, hp, dump_rope ? &cos_tab : nullptr, dump_rope ? &sin_tab : nullptr);
            },
            "encoder", !gpu_enc);
        st != TRANSCRIBE_OK) {
        return st;
    }
    out.enc_us = ggml_time_us() - t_enc0;

    const int D = hp.dec_d_model;
    if (gpu_enc) {
        // Async D2D copy: the decoder can build its cross-KV graph while the
        // encoder is still running, and enc_dec never returns to the host.
        ggml_tensor * src = ggml_view_2d(s->compute_ctx, eg.enc_dec_out, D, out.T_valid, eg.enc_dec_out->nb[1], 0);
        ggml_tensor * dst = ggml_view_2d(s->compute_ctx, s->enc_out_gpu, D, out.T_valid, s->enc_out_gpu->nb[1], 0);
        ggml_backend_tensor_copy_async(m->plan.primary, m->plan.primary, src, dst);
        out.enc_dec_gpu = s->enc_out_gpu;
        out.enc_dec.clear();
    } else {
        out.enc_dec.resize(static_cast<size_t>(D) * out.T_valid);
        ggml_backend_tensor_get(eg.enc_dec_out, out.enc_dec.data(), 0, out.enc_dec.size() * sizeof(float));
    }
    if (opt.heads) {
        out.ctc.resize(static_cast<size_t>(hp.ctc_n_classes) * out.T_full);
        ggml_backend_tensor_get(eg.ctc_logits, out.ctc.data(), 0, out.ctc.size() * sizeof(float));
        out.wbh.resize(static_cast<size_t>(2) * out.n_mel_valid);
        ggml_backend_tensor_get(eg.wbh_logits, out.wbh.data(), 0, out.wbh.size() * sizeof(float));
    } else {
        out.ctc.clear();
        out.wbh.clear();
    }

    if (dump_rope) {
        const long long shape[2] = { out.T_full, hp.enc_head_dim };
        transcribe::debug::dump_host_f32("enc.rope.cos", cos_tab.data(), static_cast<long long>(cos_tab.size()), shape,
                                         2, kTag);
        transcribe::debug::dump_host_f32("enc.rope.sin", sin_tab.data(), static_cast<long long>(sin_tab.size()), shape,
                                         2, kTag);
    }
    dump_list(eg.dumps);
    if (opt.parity_suffix != nullptr && transcribe::debug::enabled()) {
        const std::string sfx       = opt.parity_suffix;
        const long long   eshape[2] = { out.T_valid, D };
        transcribe::debug::dump_host_f32(("dec.enc_out" + sfx).c_str(), out.enc_dec.data(),
                                         static_cast<long long>(out.enc_dec.size()), eshape, 2, kTag);
        if (!sfx.empty() && opt.heads) {
            const long long wshape[2] = { out.n_mel_valid, 2 };
            transcribe::debug::dump_host_f32(("wbh.logits" + sfx).c_str(), out.wbh.data(),
                                             static_cast<long long>(out.wbh.size()), wshape, 2, kTag);
        }
    }
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Decoder: greedy generation over one or more streams
// ---------------------------------------------------------------------------

struct StreamOut {
    std::vector<int32_t> generated;  // without eos
    bool                 eos       = false;
    bool                 truncated = false;
};

struct DecodeRequest {
    const std::vector<int32_t> * prompt    = nullptr;
    int                          cap       = 0;
    ggml_type                    kv_type   = GGML_TYPE_F32;
    DumpLevel                    dump      = DumpLevel::None;  // single stream only
    bool                         long_form = false;
};

KvCache * ensure_cache(CohereV2Session * s, CohereV2Model * m, size_t idx, int n_ctx, int T, ggml_type type) {
    if (s->caches.size() <= idx) {
        s->caches.resize(idx + 1);
    }
    auto & c = s->caches[idx];
    if (!c) {
        c = std::make_unique<KvCache>();
    }
    if (c->buffer == nullptr || c->n_ctx != n_ctx || c->T != T || c->type != type) {
        if (!c->init(m->plan.primary, m->hparams, n_ctx, T, type)) {
            return nullptr;
        }
    }
    return c.get();
}

// Runs the prompt prefill and greedy steps for every stream (encs[i] ->
// cache i). Stops a stream at eos or when its sequence reaches req.cap
// (truncated). Polls cancellation between steps; on abort returns
// TRANSCRIBE_ERR_ABORTED with the tokens generated so far in `outs`.
//
// No repetition stop (transcribe::stop_on_repetition): the reference
// generate() has none, and parity comes first; a looping transcript runs to
// the cap and is reported as truncated.
transcribe_status decode_streams(CohereV2Session *                    s,
                                 CohereV2Model *                      m,
                                 const std::vector<const Encoded *> & encs,
                                 const DecodeRequest &                req,
                                 std::vector<StreamOut> &             outs) {
    const HParams &              hp     = m->hparams;
    const std::vector<int32_t> & prompt = *req.prompt;
    const int                    B      = static_cast<int>(encs.size());
    const int                    P      = static_cast<int>(prompt.size());
    const int                    eos    = hp.eos_id;
    const bool                   single = (B == 1);
    outs.assign(B, StreamOut{});

    if (const auto st = ensure_sched(s, m); st != TRANSCRIBE_OK) {
        return st;
    }
    std::vector<DecStream> streams(B);
    for (int b = 0; b < B; ++b) {
        KvCache * c = ensure_cache(s, m, static_cast<size_t>(b), req.cap, encs[b]->T_valid, req.kv_type);
        if (c == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: KV cache allocation failed (out of memory)", kTag);
            return TRANSCRIBE_ERR_OOM;
        }
        streams[b].cache  = c;
        streams[b].n_past = 0;
        // Cross K/V from the enc_dec projection of the valid frames.
        if (const auto st = new_compute_ctx(s, 4096, 1024); st != TRANSCRIBE_OK) {
            return st;
        }
        ggml_tensor * enc_in_gpu = nullptr;
        if (encs[b]->enc_dec_gpu != nullptr) {
            enc_in_gpu = ggml_view_2d(s->compute_ctx, encs[b]->enc_dec_gpu, hp.dec_d_model, encs[b]->T_valid,
                                      encs[b]->enc_dec_gpu->nb[1], 0);
        }
        CrossKvGraph cg = build_cross_kv_graph(s->compute_ctx, m->weights, hp, *c, enc_in_gpu);
        if (const auto st = alloc_and_compute(
                s, cg.graph,
                [&]() {
                    if (enc_in_gpu == nullptr) {
                        ggml_backend_tensor_set(cg.enc_in, encs[b]->enc_dec.data(), 0,
                                                encs[b]->enc_dec.size() * sizeof(float));
                    }
                },
                "cross-kv");
            st != TRANSCRIBE_OK) {
            return st;
        }
    }

    // Batched rows must take the kernel a single stream's rows take (see
    // DecodeOptions::force_vec_dot): only where llamafile would pick sgemm
    // for the batch but not for one stream.
    const bool sgemm_split = primary_is_cpu(m) && kSgemmMinRows > 1 && cpu_has_llamafile();
    auto       force_for   = [&](int n_tok, int n_streams) {
        return sgemm_split && n_tok < kSgemmMinRows && n_streams > 1;
    };

    // ---- prefill (step 0) ----
    std::vector<int32_t> next(B, 0);
    {
        DecodeOptions opt;
        opt.n_tok         = P;
        opt.force_vec_dot = force_for(P, B);
        opt.dumps_decoder = single && !req.long_form && req.dump >= DumpLevel::Decoder;
        opt.dumps_full    = single && !req.long_form && req.dump >= DumpLevel::Full;
        if (const auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
            return st;
        }
        DecodeGraph          dg = build_decode_graph(s->compute_ctx, m->weights, hp, streams, opt);
        std::vector<int32_t> toks;
        toks.reserve(static_cast<size_t>(P) * B);
        for (int b = 0; b < B; ++b) {
            toks.insert(toks.end(), prompt.begin(), prompt.end());
        }
        if (const auto st = alloc_and_compute(
                s, dg.graph, [&]() { fill_decode_inputs(dg, hp, streams, P, toks); }, "prefill");
            st != TRANSCRIBE_OK) {
            return st;
        }
        dump_list(dg.dumps);
        if (single && req.long_form && req.dump != DumpLevel::None) {
            transcribe::debug::dump_tensor("dec.logits_raw", dg.logits, kTag);
        }
        std::vector<int32_t> am(static_cast<size_t>(P) * B);
        ggml_backend_tensor_get(dg.argmax, am.data(), 0, am.size() * sizeof(int32_t));
        for (int b = 0; b < B; ++b) {
            next[b]           = am[static_cast<size_t>(b) * P + (P - 1)];
            streams[b].n_past = P;
        }
    }

    // ---- greedy steps ----
    std::vector<int> active;
    for (int b = 0; b < B; ++b) {
        if (next[b] == eos) {
            outs[b].eos = true;
        } else {
            outs[b].generated.push_back(next[b]);
            if (P + 1 >= req.cap) {
                outs[b].truncated = true;  // the sequence is full without eos
            } else {
                active.push_back(b);
            }
        }
    }
    bool             reserved     = false;
    int              step         = 0;
    // GPU: one position-independent step graph per set of active streams
    // (DecodeOptions::static_kv), built and allocated once and refilled each
    // step; rebuilt only when a stream finishes. CPU: the exact-length graph
    // of every step (the reference-dtype parity path).
    const bool       static_steps = !primary_is_cpu(m) || m->quantized_weights;
    DecodeGraph      sg;
    std::vector<int> sg_active;
    int              sg_window = 0;

    // GPU decode block: chain K greedy steps in one graph. The token feedback
    // is an on-device dependency (argmax -> next embedding), so the host no
    // longer has to synchronize once per token. This is still entirely inside
    // one utterance; no batching/grouping of files or streams is involved.
    if (single && static_steps && !primary_is_cpu(m) && req.dump == DumpLevel::None && !req.long_form &&
        active.size() == 1 && active[0] == 0) {
        constexpr int            kBlock = 2;
        std::vector<DecodeGraph> bsteps;
        ggml_cgraph *            bgraph        = nullptr;
        int                      bwin          = 0;
        auto                     rebuild_block = [&](int win) {
            if (new_compute_ctx(s, 65536, 16384) != TRANSCRIBE_OK) {
                return false;
            }
            bgraph = ggml_new_graph_custom(s->compute_ctx, 16384, false);
            bsteps.clear();
            bsteps.reserve(kBlock);
            DecodeOptions bopt;
            bopt.n_tok         = 1;
            bopt.force_vec_dot = force_for(1, 1);
            bopt.static_kv     = req.cap;
            bopt.static_window = win;
            std::vector<DecStream> bstream{ streams[0] };
            ggml_tensor *          prev = nullptr;
            for (int j = 0; j < kBlock; ++j) {
                DecodeGraph dg = build_decode_graph(s->compute_ctx, m->weights, hp, bstream, bopt, prev, bgraph);
                bsteps.push_back(std::move(dg));
                prev = bsteps.back().argmax;
            }
            ggml_backend_sched_reset(s->sched);
            if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s->sched, bgraph, kTag)) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: block decode graph allocation failed (out of memory)", kTag);
                return false;
            }
            bwin = win;
            return true;
        };
        while (!active.empty() && active.size() == 1 && active[0] == 0 && streams[0].n_past + kBlock <= req.cap) {
            const int need = streams[0].n_past + kBlock;
            int       win  = 64;
            while (win < need) {
                win *= 2;
            }
            win = std::min(win, req.cap);
            if (bgraph == nullptr || win != bwin) {
                if (!rebuild_block(win)) {
                    return TRANSCRIBE_ERR_OOM;
                }
            }
            const std::vector<int32_t> prefill_tok{ outs[0].generated.back() };
            for (int j = 0; j < kBlock; ++j) {
                DecStream aj = streams[0];
                aj.n_past    = streams[0].n_past + j;
                const std::vector<DecStream> one{ aj };
                fill_static_step_inputs(bsteps[j], hp, one, prefill_tok, /*set_tokens=*/j == 0);
            }
            const ggml_status gs = ggml_backend_sched_graph_compute(s->sched, bgraph);
            if (gs != GGML_STATUS_SUCCESS) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: block decode compute failed (%d)", kTag, static_cast<int>(gs));
                return TRANSCRIBE_ERR_BACKEND;
            }
            std::vector<int32_t> block_tok(static_cast<size_t>(kBlock));
            for (int j = 0; j < kBlock; ++j) {
                ggml_backend_tensor_get(bsteps[j].argmax, &block_tok[j], 0, sizeof(int32_t));
            }
            for (int j = 0; j < kBlock && !active.empty(); ++j) {
                streams[0].n_past += 1;
                const int cur_len = streams[0].n_past + 1;
                if (block_tok[j] == eos) {
                    outs[0].eos = true;
                    active.clear();
                    break;
                }
                outs[0].generated.push_back(block_tok[j]);
                if (cur_len >= req.cap) {
                    outs[0].truncated = true;
                    active.clear();
                    break;
                }
            }
        }
    }
    while (!active.empty()) {
        ++step;
        if (s->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        std::vector<DecStream> act;
        std::vector<int32_t>   toks;
        for (int b : active) {
            act.push_back(streams[b]);
            toks.push_back(outs[b].generated.back());
        }
        const int     nb = static_cast<int>(act.size());
        DecodeOptions opt;
        opt.n_tok         = 1;
        opt.force_vec_dot = force_for(1, nb);
        DecodeGraph dg;
        if (static_steps) {
            // Self-attention spans a power-of-two window (>= every active
            // stream's n_past + 1, at least 64 rows, at most the cache) instead
            // of the whole cache; the step graph is rebuilt when it grows.
            int need = 0;
            for (const auto & a : act) {
                need = std::max(need, a.n_past + 1);
            }
            int win = 64;
            while (win < need) {
                win *= 2;
            }
            win = std::min(win, req.cap);
            if (sg.graph == nullptr || sg_active != active || need > sg_window) {
                opt.static_kv     = req.cap;
                opt.static_window = win;
                sg_window         = win;
                if (const auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
                    return st;
                }
                sg        = build_decode_graph(s->compute_ctx, m->weights, hp, act, opt);
                sg_active = active;
                ggml_backend_sched_reset(s->sched);
                if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s->sched, sg.graph, kTag)) {
                    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: decode step graph allocation failed (out of memory)",
                            kTag);
                    return TRANSCRIBE_ERR_OOM;
                }
            }
            dg = sg;
            fill_static_step_inputs(dg, hp, act, toks);
            if (const ggml_status gs = ggml_backend_sched_graph_compute(s->sched, dg.graph);
                gs != GGML_STATUS_SUCCESS) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: decode step compute failed (%d)", kTag, static_cast<int>(gs));
                return TRANSCRIBE_ERR_BACKEND;
            }
        } else {
            if (!reserved) {
                // Reserve the scheduler for the longest step of this decode so
                // the per-step allocations never regrow the compute buffer.
                std::vector<DecStream> worst = act;
                for (auto & ws : worst) {
                    ws.n_past = req.cap - 2;
                }
                if (new_compute_ctx(s, 65536, 16384) == TRANSCRIBE_OK) {
                    DecodeGraph wg = build_decode_graph(s->compute_ctx, m->weights, hp, worst, opt);
                    ggml_backend_sched_reset(s->sched);
                    ggml_backend_sched_reserve(s->sched, wg.graph);
                }
                reserved = true;
            }
            if (const auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
                return st;
            }
            dg = build_decode_graph(s->compute_ctx, m->weights, hp, act, opt);
            if (const auto st = alloc_and_compute(
                    s, dg.graph, [&]() { fill_decode_inputs(dg, hp, act, 1, toks); }, "decode step");
                st != TRANSCRIBE_OK) {
                return st;
            }
        }
        if (single && step == 8 && !req.long_form && req.dump >= DumpLevel::Full) {
            // dec.logits_raw.gen8: decode step 8 (step 0 = prefill; step k
            // feeds generated token k-1 at position P + k - 1).
            std::vector<float> lg(static_cast<size_t>(hp.vocab_size));
            ggml_backend_tensor_get(dg.logits, lg.data(), 0, lg.size() * sizeof(float));
            const long long shape[2] = { 1, hp.vocab_size };
            transcribe::debug::dump_host_f32("dec.logits_raw.gen8", lg.data(), static_cast<long long>(lg.size()), shape,
                                             2, kTag);
        }
        std::vector<int32_t> am(static_cast<size_t>(nb));
        ggml_backend_tensor_get(dg.argmax, am.data(), 0, am.size() * sizeof(int32_t));
        std::vector<int> still;
        for (int i = 0; i < nb; ++i) {
            const int b = active[i];
            streams[b].n_past += 1;
            const int cur_len = streams[b].n_past + 1;  // sequence length incl. this token
            if (am[i] == eos) {
                outs[b].eos = true;
                continue;
            }
            outs[b].generated.push_back(am[i]);
            if (cur_len >= req.cap) {
                outs[b].truncated = true;
                continue;
            }
            still.push_back(b);
        }
        active.swap(still);
    }

    // ---- teacher-forced logits (debug, full level, single stream) ----
    if (single && !req.long_form && req.dump >= DumpLevel::Full) {
        // One prefill pass over sequence[:-1], sequence = prompt + generated
        // (+ eos when generation ended on it).
        std::vector<int32_t> seq = prompt;
        seq.insert(seq.end(), outs[0].generated.begin(), outs[0].generated.end());
        if (!outs[0].eos) {
            seq.pop_back();
        }
        if (!seq.empty() && static_cast<int>(seq.size()) <= req.cap) {
            std::vector<DecStream> one{
                DecStream{ streams[0].cache, 0 }
            };
            DecodeOptions opt;
            opt.n_tok = static_cast<int>(seq.size());
            if (new_compute_ctx(s, 65536, 16384) == TRANSCRIBE_OK) {
                DecodeGraph dg = build_decode_graph(s->compute_ctx, m->weights, hp, one, opt);
                if (alloc_and_compute(
                        s, dg.graph, [&]() { fill_decode_inputs(dg, hp, one, opt.n_tok, seq); }, "teacher-forced") ==
                    TRANSCRIBE_OK) {
                    transcribe::debug::dump_tensor("dec.forced.logits_raw", dg.logits, kTag);
                }
            }
        }
    }
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

// One decoded piece of audio (the whole input, or one long-form chunk).
struct PieceResult {
    std::string              text;   // stripped
    std::vector<AlignedWord> words;  // frames relative to the piece
    std::string              align_error;
    int                      n_mel_valid = 0;
    bool                     truncated   = false;
};

void align_piece(CohereV2Model * m, const RunConfig & rc, const Encoded & e, bool dump, PieceResult & pr) {
    const HParams &      hp = m->hparams;
    std::vector<CtcWord> words;
    bool                 label_error = false;
    m->text.map_to_ctc_labels(pr.text, rc.language, words, label_error);
    AlignParams ap;
    ap.subsampling_factor  = hp.ts_sub_factor;
    ap.window_frames       = hp.ts_window_frames;
    ap.penalty             = hp.ts_penalty;
    ap.min_duration_frames = hp.ts_min_duration;
    AlignOutput ao         = align_row(words, label_error, e.ctc.data(), e.T_full, hp.ctc_n_classes, hp.ctc_blank_id,
                                       e.wbh.data(), e.n_mel_valid, ap);
    pr.words               = std::move(ao.words);
    pr.align_error         = ao.error;
    if (dump && !ao.frame_labels.empty()) {
        std::vector<float> lab(ao.frame_labels.begin(), ao.frame_labels.end());
        const long long    n = static_cast<long long>(lab.size());
        transcribe::debug::dump_host_f32("ctc.align.labels", lab.data(), n, &n, 1, kTag);
        transcribe::debug::dump_host_f32("ctc.align.scores", ao.frame_scores.data(), n, &n, 1, kTag);
    }
}

// Joins pieces into the session's result slot (or a ResultSet; same member
// names): P decode(audio_chunk_index) / _reassemble_chunk_texts and
// align_word_timestamps(audio_chunk_index).
template <typename Result>
void assemble_result(CohereV2Model * m, const RunConfig & rc, const std::vector<PieceResult> & pieces, Result & out) {
    const HParams &          hp = m->hparams;
    std::vector<std::string> texts;
    std::string              concat;
    for (const auto & p : pieces) {
        if (!p.text.empty()) {
            texts.push_back(p.text);
            concat += p.text;
        }
    }
    bool no_space = false;
    for (const auto & l : hp.no_space_languages) {
        no_space = no_space || l == rc.language;
    }
    if (rc.language == "auto") {
        no_space = is_chinese_or_japanese_script(concat);
    }
    std::string full;
    for (size_t i = 0; i < texts.size(); ++i) {
        if (i != 0 && !no_space) {
            full.push_back(' ');
        }
        full += texts[i];
    }
    out.full_text   = full;
    out.raw_text    = full;
    out.result_kind = rc.ts_kind;
    out.has_result  = true;
    out.segments.clear();
    out.words.clear();
    out.tokens.clear();

    const int64_t ms_per_frame = static_cast<int64_t>(hp.fe_hop_length) * 1000 / hp.fe_sample_rate;
    if (rc.ts_kind == TRANSCRIBE_TIMESTAMPS_NONE) {
        if (!full.empty()) {
            transcribe_session::SegmentEntry seg{};
            seg.text = full;
            out.segments.push_back(std::move(seg));
        }
        return;
    }
    int64_t offset_frames = 0;
    for (const auto & p : pieces) {
        const int64_t t0 = offset_frames * ms_per_frame;
        const int64_t t1 = (offset_frames + p.n_mel_valid) * ms_per_frame;
        if (!p.text.empty()) {
            transcribe_session::SegmentEntry seg{};
            seg.text       = p.text;
            seg.t0_ms      = t0;
            seg.t1_ms      = t1;
            seg.first_word = static_cast<int>(out.words.size());
            if (rc.ts_kind == TRANSCRIBE_TIMESTAMPS_WORD) {
                for (const auto & w : p.words) {
                    transcribe_session::WordEntry we{};
                    we.text      = w.text;
                    we.t0_ms     = (offset_frames + w.start_frame) * ms_per_frame;
                    we.t1_ms     = (offset_frames + w.end_frame) * ms_per_frame;
                    we.seg_index = static_cast<int>(out.segments.size());
                    out.words.push_back(std::move(we));
                }
            }
            seg.n_words = static_cast<int>(out.words.size()) - seg.first_word;
            out.segments.push_back(std::move(seg));
        }
        offset_frames += p.n_mel_valid;
    }
}

void log_alignment_errors(const std::vector<PieceResult> & pieces) {
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (!pieces[i].align_error.empty()) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: word alignment of piece %zu failed (%s); its words are missing",
                    kTag, i, pieces[i].align_error.c_str());
        }
    }
}

// ---------------------------------------------------------------------------
// Single utterance
// ---------------------------------------------------------------------------

// Transcribes one recording (chunked when long) into the session's result
// slot. Returns OK, ABORTED (partial result kept), OUTPUT_TRUNCATED (result
// kept), or an error.
transcribe_status transcribe_one(CohereV2Session *         s,
                                 CohereV2Model *           m,
                                 const float *             pcm,
                                 size_t                    n_samples,
                                 const RunConfig &         rc,
                                 bool                      allow_dumps,
                                 const MelPrefetchResult * pre = nullptr) {
    const HParams & hp = m->hparams;
    ChunkerParams   cp;
    cp.sample_rate      = hp.fe_sample_rate;
    cp.max_audio_clip_s = hp.chunk_max_audio_clip_s;
    cp.overlap_s        = hp.chunk_overlap_s;
    cp.energy_window    = hp.chunk_energy_window;

    std::vector<ChunkSpan> spans;
    bool                   long_form = false;
    if (fits_single_pass(n_samples, cp)) {
        spans.push_back({ 0, n_samples });
    } else {
        long_form = true;
        spans     = split_audio_chunks_energy(pcm, n_samples, cp);
        std::string desc;
        for (const auto & sp : spans) {
            desc += " [" + std::to_string(sp.start) + ", " + std::to_string(sp.end) + ")";
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: long form: %zu samples -> %zu piece(s):%s", kTag, n_samples,
                spans.size(), desc.c_str());
    }
    const DumpLevel dump = allow_dumps ? rc.dump : DumpLevel::None;

    std::vector<PieceResult> pieces;
    bool                     aborted = false;
    transcribe_status        err     = TRANSCRIBE_OK;
    int64_t                  mel_us = 0, enc_us = 0, dec_us = 0;
    for (size_t ci = 0; ci < spans.size(); ++ci) {
        if (s->poll_abort()) {
            aborted = true;
            break;
        }
        const ChunkSpan & sp = spans[ci];
        PieceResult       pr;
        pr.n_mel_valid = static_cast<int>((sp.end - sp.start) / static_cast<size_t>(hp.fe_hop_length));
        if (long_form && dump != DumpLevel::None) {
            const std::string pfx = "chunk." + std::to_string(ci) + ".";
            transcribe::debug::push_name_prefix(pfx.c_str());
        }
        Encoded       enc;
        EncodeOptions eo;
        eo.heads             = rc.want_words() || (dump >= (long_form ? DumpLevel::Decoder : DumpLevel::Light));
        eo.dump              = dump;
        eo.long_form         = long_form;
        eo.parity_suffix     = (!long_form && dump != DumpLevel::None) ? "" : nullptr;
        // No host consumer of enc_dec in the plain decode path: keep it on GPU.
        eo.gpu_enc_out       = !rc.want_words() && dump == DumpLevel::None && !primary_is_cpu(m);
        transcribe_status st = (pre != nullptr && !long_form) ?
                                   encode_piece(s, m, pcm, n_samples, eo, enc, &pre->mel, pre->us) :
                                   encode_piece(s, m, pcm + sp.start, sp.end - sp.start, eo, enc);
        if (st == TRANSCRIBE_ERR_INVALID_ARG && long_form && pieces.size() > 0) {
            // A trailing sliver shorter than two mel frames: nothing to
            // transcribe (the reference would feed NaN features).
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: skipping %zu-sample long-form piece %zu (too short)", kTag,
                    static_cast<size_t>(sp.end - sp.start), ci);
            pieces.push_back(pr);
            if (long_form && dump != DumpLevel::None) {
                transcribe::debug::pop_name_prefix();
            }
            continue;
        }
        if (st != TRANSCRIBE_OK) {
            if (long_form && dump != DumpLevel::None) {
                transcribe::debug::pop_name_prefix();
            }
            err = st;
            break;
        }
        mel_us += enc.mel_us;
        enc_us += enc.enc_us;

        const int64_t          t_dec0 = ggml_time_us();
        std::vector<StreamOut> outs;
        DecodeRequest          dr;
        dr.prompt    = &rc.prompt;
        dr.cap       = rc.cap;
        dr.kv_type   = rc.kv_type;
        dr.dump      = dump;
        dr.long_form = long_form;
        st           = decode_streams(s, m, { &enc }, dr, outs);
        if (!outs.empty()) {
            pr.text      = m->text.decode(outs[0].generated.data(), outs[0].generated.size());
            pr.truncated = outs[0].truncated;
        }
        if (st == TRANSCRIBE_OK && rc.want_words()) {
            align_piece(m, rc, enc, !long_form && dump >= DumpLevel::Light, pr);
        }
        dec_us += ggml_time_us() - t_dec0;
        if (long_form && dump != DumpLevel::None) {
            transcribe::debug::pop_name_prefix();
        }
        pieces.push_back(std::move(pr));
        if (st == TRANSCRIBE_ERR_ABORTED) {
            aborted = true;
            break;
        }
        if (st != TRANSCRIBE_OK) {
            err = st;
            break;
        }
    }
    s->t_mel_us    = mel_us;
    s->t_encode_us = enc_us;
    s->t_decode_us = dec_us;
    if (err != TRANSCRIBE_OK && pieces.empty()) {
        return err;
    }
    for (const auto & p : pieces) {
        if (p.truncated) {
            s->was_truncated = true;
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                    "%s: output truncated at the %d-token sequence cap before end-of-text; transcript may be "
                    "incomplete",
                    kTag, rc.cap);
        }
    }
    log_alignment_errors(pieces);
    assemble_result(m, rc, pieces, *s);
    if (err != TRANSCRIBE_OK) {
        return err;
    }
    if (aborted) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    return s->truncation_status();
}

// Serial lookahead mel prefetch (see transcribe_run_params::next_pcm). It is
// the same CPU frontend the batch path already runs on a worker; the serial
// path uses it while the current utterance's GPU work is in flight. No batch
// grouping is involved: each run remains one transcribe_run.
static MelPrefetchResult compute_mel_prefetch(CohereV2Model * m, const float * pcm, size_t n_samples) {
    MelPrefetchResult r;
    const int64_t     t0 = ggml_time_us();
    r.st                 = m->mel->compute(pcm, n_samples, r.mel, r.n_mels, r.T_mel);
    r.us                 = ggml_time_us() - t0;
    return r;
}

static void start_mel_prefetch(CohereV2Session * s,
                               CohereV2Model *   m,
                               const float *     pcm,
                               int               n_samples,
                               const RunConfig & rc) {
    if (s->pf_valid && s->pf_future.valid()) {
        s->pf_future.wait();
        s->pf_valid = false;
    }
    if (pcm == nullptr || n_samples <= 0 || primary_is_cpu(m) || transcribe::debug::enabled() ||
        rc.dump != DumpLevel::None) {
        return;
    }
    const HParams & hp = m->hparams;
    ChunkerParams   cp;
    cp.sample_rate      = hp.fe_sample_rate;
    cp.max_audio_clip_s = hp.chunk_max_audio_clip_s;
    cp.overlap_s        = hp.chunk_overlap_s;
    cp.energy_window    = hp.chunk_energy_window;
    if (!fits_single_pass(static_cast<size_t>(n_samples), cp)) {
        return;  // long-form runs compute their own per-chunk mel
    }
    s->pf_expected_pcm = pcm;
    s->pf_expected_n   = n_samples;
    s->pf_future       = std::async(std::launch::async, [m, pcm, n_samples]() {
        return compute_mel_prefetch(m, pcm, static_cast<size_t>(n_samples));
    });
    s->pf_valid        = true;
}

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<CohereV2Session *>(session);
    auto * m = static_cast<CohereV2Model *>(s->model);
    if (m == nullptr || m->plan.scheduler_list.empty() || !m->mel.has_value()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (s->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    transcribe::debug::init();
    RunConfig rc;
    if (const auto st = make_run_config(s, m, params, rc); st != TRANSCRIBE_OK) {
        return st;
    }
    s->clear_result();

    MelPrefetchResult pre;
    bool              have_pre = false;
    if (s->pf_valid) {
        MelPrefetchResult r = s->pf_future.get();
        s->pf_valid         = false;
        const bool match    = r.st == TRANSCRIBE_OK && s->pf_expected_pcm == pcm && s->pf_expected_n == n_samples;
        s->pf_expected_pcm  = nullptr;
        s->pf_expected_n    = 0;
        if (match) {
            pre      = std::move(r);
            have_pre = true;
        }
    }
    if (params != nullptr && params->next_pcm != nullptr && params->next_n_samples > 0) {
        start_mel_prefetch(s, m, params->next_pcm, params->next_n_samples, rc);
    }
    return transcribe_one(s, m, pcm, static_cast<size_t>(n_samples), rc, /*allow_dumps=*/true,
                          have_pre ? &pre : nullptr);
}

// ---------------------------------------------------------------------------
// Offline batch: encoder (+ heads) per utterance, serially (the single path's
// code, so bit-identical); decoder batched across the utterances (row ops
// batched, attention per stream with single-path shapes; see decoder.h).
// Recordings longer than the single-pass limit take the long-form path one
// by one.
// ---------------------------------------------------------------------------

transcribe_status run_batch(transcribe_session *          session,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples == nullptr || n <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<CohereV2Session *>(session);
    auto * m = static_cast<CohereV2Model *>(s->model);
    if (m == nullptr || m->plan.scheduler_list.empty() || !m->mel.has_value()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    transcribe::debug::init();
    RunConfig rc;
    if (const auto st = make_run_config(s, m, params, rc); st != TRANSCRIBE_OK) {
        return st;
    }
    const HParams & hp = m->hparams;
    ChunkerParams   cp;
    cp.sample_rate      = hp.fe_sample_rate;
    cp.max_audio_clip_s = hp.chunk_max_audio_clip_s;
    cp.overlap_s        = hp.chunk_overlap_s;
    cp.energy_window    = hp.chunk_energy_window;

    std::vector<transcribe_session::ResultSet> results(n);
    std::vector<char>                          done(n, 0);
    std::vector<int>                           short_idx;
    bool                                       any_trunc = false;

    auto finish = [&](int upto_inclusive_count) {
        for (int i = 0; i < upto_inclusive_count; ++i) {
            s->batch_results.push_back(std::move(results[i]));
        }
        if (!s->batch_results.empty()) {
            const auto & r0      = s->batch_results[0];
            s->segments          = r0.segments;
            s->words             = r0.words;
            s->tokens            = r0.tokens;
            s->full_text         = r0.full_text;
            s->raw_text          = r0.raw_text;
            s->result_kind       = r0.result_kind;
            s->has_result        = r0.has_result;
            s->detected_language = r0.detected_language;
        }
        s->was_truncated = any_trunc;
    };

    // Pass 1: classify; long recordings go through the long-form path.
    for (int b = 0; b < n; ++b) {
        if (pcm[b] == nullptr || n_samples[b] <= 0) {
            results[b].status = TRANSCRIBE_ERR_INVALID_ARG;
            done[b]           = 1;
            continue;
        }
        if (!fits_single_pass(static_cast<size_t>(n_samples[b]), cp)) {
            continue;  // long form, below
        }
        short_idx.push_back(b);
    }

    // Pass 2: encoder per short utterance. On the GPU the per-utterance host
    // work (mel on the previous one's GPU encode, ~2 ms) otherwise leaves the
    // device idle between pieces: prefetch the next utterance's mel on a worker
    // thread while the current encoder graph computes. The mel frontend is
    // const and documented thread-safe; worth it only when there is no dump
    // (validation runs need their exact single-piece path).
    struct MelPre {
        transcribe_status  st = TRANSCRIBE_OK;
        std::vector<float> mel;
        int                n_mels = 0;
        int                T_mel  = 0;
        int64_t            us     = 0;
    };

    const bool prefetch_mel =
        rc.dump == DumpLevel::None && !transcribe::debug::enabled() && !primary_is_cpu(m) && short_idx.size() > 1;
    auto can_prefetch = [&](int b) {
        return prefetch_mel && pcm[b] != nullptr &&
               static_cast<size_t>(n_samples[b]) >= static_cast<size_t>(2 * hp.fe_hop_length);
    };
    auto prefetch_one = [&](int b) {
        return std::async(std::launch::async, [&, b]() {
            MelPre        mp;
            const int64_t t0 = ggml_time_us();
            mp.st            = m->mel->compute(pcm[b], static_cast<size_t>(n_samples[b]), mp.mel, mp.n_mels, mp.T_mel);
            mp.us            = ggml_time_us() - t0;
            return mp;
        });
    };
    std::vector<Encoded> encs(n);
    std::vector<int>     ok_idx;
    std::future<MelPre>  pre_cur;
    std::future<MelPre>  pre_nxt;
    if (!short_idx.empty() && can_prefetch(short_idx[0])) {
        pre_cur = prefetch_one(short_idx[0]);
    }
    for (size_t si = 0; si < short_idx.size(); ++si) {
        const int b = short_idx[si];
        if (si + 1 < short_idx.size() && can_prefetch(short_idx[si + 1])) {
            pre_nxt = prefetch_one(short_idx[si + 1]);
        }
        if (s->poll_abort()) {
            finish(0);
            return TRANSCRIBE_ERR_ABORTED;
        }
        EncodeOptions eo;
        eo.heads                   = rc.want_words();
        const std::string sf       = ".b" + std::to_string(b);
        eo.parity_suffix           = sf.c_str();
        transcribe_status st       = TRANSCRIBE_OK;
        bool              used_pre = false;
        if (pre_cur.valid()) {
            MelPre       mp   = pre_cur.get();
            const size_t want = static_cast<size_t>(hp.n_mels) *
                                (static_cast<size_t>(n_samples[b]) / static_cast<size_t>(hp.fe_hop_length) + 1);
            if (mp.st == TRANSCRIBE_OK && mp.n_mels == hp.n_mels && mp.mel.size() == want) {
                st       = encode_piece(s, m, pcm[b], static_cast<size_t>(n_samples[b]), eo, encs[b], &mp.mel, mp.us);
                used_pre = true;
            }
        }
        if (!used_pre) {
            st = encode_piece(s, m, pcm[b], static_cast<size_t>(n_samples[b]), eo, encs[b]);
        }
        pre_cur = std::move(pre_nxt);
        if (st != TRANSCRIBE_OK) {
            results[b].status = st;
            done[b]           = 1;
            continue;
        }
        ok_idx.push_back(b);
    }

    // Pass 3: one batched decode over the short utterances.
    if (!ok_idx.empty()) {
        std::vector<const Encoded *> ep;
        for (int b : ok_idx) {
            ep.push_back(&encs[b]);
        }
        const int64_t          t_dec0 = ggml_time_us();
        std::vector<StreamOut> outs;
        DecodeRequest          dr;
        dr.prompt          = &rc.prompt;
        dr.cap             = rc.cap;
        dr.kv_type         = rc.kv_type;
        const auto    st   = decode_streams(s, m, ep, dr, outs);
        const int64_t dt   = ggml_time_us() - t_dec0;
        const int64_t dper = dt / static_cast<int64_t>(ok_idx.size());
        for (size_t i = 0; i < ok_idx.size(); ++i) {
            const int b = ok_idx[i];
            if (i >= outs.size()) {
                break;
            }
            PieceResult pr;
            pr.n_mel_valid = encs[b].n_mel_valid;
            pr.text        = m->text.decode(outs[i].generated.data(), outs[i].generated.size());
            pr.truncated   = outs[i].truncated;
            if (st == TRANSCRIBE_OK && rc.want_words()) {
                align_piece(m, rc, encs[b], false, pr);
            }
            std::vector<PieceResult> pieces{ std::move(pr) };
            log_alignment_errors(pieces);
            auto & rs = results[b];
            assemble_result(m, rc, pieces, rs);
            rs.t_mel_us    = encs[b].mel_us;
            rs.t_encode_us = encs[b].enc_us;
            rs.t_decode_us = dper;
            if (st == TRANSCRIBE_ERR_ABORTED) {
                rs.status = TRANSCRIBE_ERR_ABORTED;
            } else if (st != TRANSCRIBE_OK) {
                rs.status     = st;
                rs.has_result = false;
            } else if (pieces[0].truncated) {
                rs.status = TRANSCRIBE_ERR_OUTPUT_TRUNCATED;
                any_trunc = true;
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                        "%s: utterance %d truncated at the %d-token sequence cap before end-of-text", kTag, b, rc.cap);
            }
            done[b] = 1;
        }
        if (st == TRANSCRIBE_ERR_ABORTED) {
            // Keep results in order up to the first unfinished utterance.
            int k = 0;
            while (k < n && done[k]) {
                ++k;
            }
            finish(k);
            return TRANSCRIBE_ERR_ABORTED;
        }
        if (st != TRANSCRIBE_OK && st != TRANSCRIBE_ERR_ABORTED) {
            finish(0);
            return st;
        }
    }

    // Pass 4: long recordings, one by one through the long-form path.
    for (int b = 0; b < n; ++b) {
        if (done[b]) {
            continue;
        }
        if (s->poll_abort()) {
            int k = 0;
            while (k < n && done[k]) {
                ++k;
            }
            finish(k);
            return TRANSCRIBE_ERR_ABORTED;
        }
        s->clear_result();
        s->was_truncated         = false;
        s->stopped_on_repetition = false;
        const auto st = transcribe_one(s, m, pcm[b], static_cast<size_t>(n_samples[b]), rc, /*allow_dumps=*/false);
        any_trunc     = any_trunc || st == TRANSCRIBE_ERR_OUTPUT_TRUNCATED;
        if (st == TRANSCRIBE_OK || s->has_result) {
            results[b] = s->capture_result(st);
        } else {
            results[b].status = st;
        }
        done[b] = 1;
        if (st == TRANSCRIBE_ERR_ABORTED) {
            int k = 0;
            while (k < n && done[k]) {
                ++k;
            }
            finish(k);
            return TRANSCRIBE_ERR_ABORTED;
        }
    }
    s->clear_result();
    finish(n);
    return TRANSCRIBE_OK;
}

}  // namespace

extern const Arch arch = {
    /* .name             = */ "cohere_v2",
    /* .load_header      = */ load_header,
    /* .load_weights     = */ load_weights,
    /* .init_context     = */ init_context,
    /* .run              = */ run,
    /* .run_batch        = */ run_batch,
    /* .stream_validate  = */ nullptr,
    /* .stream_begin     = */ nullptr,
    /* .stream_feed      = */ nullptr,
    /* .stream_finalize  = */ nullptr,
    /* .stream_reset     = */ nullptr,
    /* .accepts_ext_kind = */ nullptr,
};

}  // namespace transcribe::cohere_v2
