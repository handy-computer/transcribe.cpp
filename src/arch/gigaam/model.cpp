// arch/gigaam/model.cpp - GigaAM family handler.
//
// load() reads hparams, validates the tensor catalog, streams weights into a
// backend buffer, and builds the mel frontend + host decoder mirror. run()
// drives the mel -> encoder graph -> host RNN-T/CTC greedy decode pipeline.

#include "decoder.h"
#include "encoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "gigaam.h"
#include "language.h"
#include "stream_caps.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-env.h"
#include "transcribe-load-common.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "weights.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace transcribe::gigaam {

extern const Arch arch;

static_assert(std::is_base_of_v<transcribe_model, GigaamModel>);
static_assert(std::is_base_of_v<transcribe_session, GigaamSession>);

GigaamSession::~GigaamSession() = default;

namespace {

// Host scratch above this many floats (4 MiB, about twice one 25 s window of
// encoder output) is freed after a run instead of being kept.
constexpr size_t k_host_scratch_keep_floats = size_t{ 1 } << 20;

void release_if_oversized(std::vector<float> & v) noexcept {
    if (v.capacity() > k_host_scratch_keep_floats) {
        std::vector<float>().swap(v);
    }
}

}  // namespace

// Base release_scratch has freed sched/compute_ctx; drop what pointed into
// them. The mel and stitched encoder buffers are sized by the whole
// utterance, so release them after a long one rather than pinning them.
void GigaamSession::on_scratch_released() noexcept {
    encoder_out = nullptr;
    release_if_oversized(mel_buf);
    release_if_oversized(mel_win);
    release_if_oversized(enc_host);
}

GigaamModel::~GigaamModel() {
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

namespace {

constexpr const char k_default_variant[] = "gigaam-v3-e2e-rnnt";

// Input-length contract (see docs/input-limits.md). Every published GigaAM
// variant was trained on utterances up to ~25 s. Upstream rejects longer
// audio; we encode it in windows of at most this length (plan_windows), so
// there is no practical input limit. No hparam encodes the window, so
// hardcode the upstream 25 s limit.
constexpr int64_t k_safe_audio_ms = 25000;

// Generic language gate hook: mixed hints ("ru-en") and the "kz" alias are
// valid for a language-conditioned model but cannot be listed as aliases.
bool accepts_language_hint(const transcribe_model & model, const char * lang) {
    const auto &       gm = static_cast<const GigaamModel &>(model);
    std::vector<float> weights;
    return !gm.hparams.language_codes.empty() && language_slot_weights(gm.hparams.language_codes, lang, weights);
}

// The language embedding for a run or a stream: empty for a model without
// language conditioning, else the mix language.h describes (null = auto).
transcribe_status resolve_language(const GigaamModel & gm, const char * lang, std::vector<float> & out) {
    out.clear();
    if (gm.hparams.language_codes.empty() || gm.language_table.empty()) {
        return TRANSCRIBE_OK;
    }
    std::vector<float> weights;
    if (!language_slot_weights(gm.hparams.language_codes, lang, weights)) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    language_embedding_mix(gm.language_table, gm.hparams.language_dim, weights, out);
    return TRANSCRIBE_OK;
}

transcribe_status load_header(Loader &                             loader,
                              const transcribe_model_load_params * params,
                              transcribe_model **                  out_model) {
    auto m       = std::make_unique<GigaamModel>();
    m->arch      = &arch;
    m->t_load_us = 0;

    m->variant = loader.variant().empty() ? k_default_variant : loader.variant();
    m->backend.clear();

    apply_family_invariants(*m);
    m->caps.n_languages = 0;
    m->caps.languages   = nullptr;

    if (auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = m->tok.load(loader.gguf()); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_gigaam_hparams(loader.gguf(), m->hparams); st != TRANSCRIBE_OK) {
        return st;
    }
    // A Multilingual-v2 GGUF streams only when this runtime implements its
    // streaming graph; a v4 GGUF keeps stt.capability.streaming as is.
    m->caps.supports_streaming = stream_capability(m->hparams, m->caps.supports_streaming);
    if (!m->hparams.language_codes.empty()) {
        m->set_languages(m->hparams.language_codes);
        // "auto" selects the default embedding slot, the same one a null hint
        // does. The model conditions on it; it does not identify a language.
        m->set_language_aliases({ "auto" });
        m->set_language_predicate(accepts_language_hint);
        m->caps.supports_language_detect = false;
    }

    // Long audio is windowed internally (plan_windows): no practical limit.
    m->caps.max_audio_ms = 0;

    *out_model = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto * m = static_cast<GigaamModel *>(model);

    // Reopen for tensor metadata.
    gguf_init_params init_params{};
    init_params.no_alloc     = true;
    init_params.ctx          = &m->ctx_meta;
    gguf_context * gguf_data = gguf_init_from_file(loader.path().c_str(), init_params);
    if (gguf_data == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }

    if (auto st = build_gigaam_weights(m->ctx_meta, m->hparams, m->weights); st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }

    const transcribe_backend_request backend_req = (params != nullptr) ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (auto st = transcribe::load_common::init_backends(backend_req, (params != nullptr) ? params->device : nullptr,
                                                         "gigaam", m->plan);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;

    if (const transcribe_status st = transcribe::load_common::load_weights(
            loader.path(), gguf_data, m->ctx_meta, m->plan, params, "gigaam", m->weight_storage);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    gguf_free(gguf_data);

    // Build host mirror of the predictor + joint (RNN-T) or CTC head (CTC).
    if (auto st = build_host_decoder_weights(m->weights, m->hparams, m->host_decoder); st != TRANSCRIBE_OK) {
        return st;
    }

    // Initialize the family mel frontend. The Hann window and HTK
    // filterbank are baked into the GGUF by the converter; mel.init
    // copies them out of backend memory rather than recomputing.
    m->mel.init(m->hparams, m->weights);

    // Host copy of the language embedding table (F32, checked by the loader).
    if (const ggml_tensor * embed = m->weights.zapformer.language_embed; embed != nullptr) {
        m->language_table.resize(static_cast<size_t>(ggml_nelements(embed)));
        ggml_backend_tensor_get(embed, m->language_table.data(), 0, m->language_table.size() * sizeof(float));
    }

    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out_ctx) {
    if (model->arch != &arch) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    auto gc       = std::make_unique<GigaamSession>();
    gc->model     = model;
    gc->n_threads = params->n_threads;
    gc->kv_type   = params->kv_type;

    *out_ctx = gc.release();
    return TRANSCRIBE_OK;
}

namespace {

// Load reference mel sidecar from <dir>/frontend.mel.out.f32. Disk
// layout is row-major (n_mels, T_mel) — byte i is at numpy
// (m=i/T_mel, t=i%T_mel). The encoder mel_in tensor has
// ne=[T_mel, n_mels] (fast=T_mel, slow=n_mels), and ggml's
// fast-to-slow layout maps byte i to ne_index (t=i%T_mel, m=i/T_mel).
// Both byte orders are identical — just a memcpy is needed.
#ifdef TRANSCRIBE_ENABLE_VALIDATION_HOOKS
transcribe_status load_ref_mel(const std::string & dir, int n_mels, int & n_mel_frames, std::vector<float> & out) {
    std::string path = dir;
    if (!path.empty() && path.back() != '/') {
        path += '/';
    }
    path += "frontend.mel.out.f32";

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: cannot open mel ref '%s'", path.c_str());
        return TRANSCRIBE_ERR_FILE_NOT_FOUND;
    }
    const std::streamsize total_bytes = f.tellg();
    f.seekg(0, std::ios::beg);
    if (total_bytes <= 0 || (static_cast<size_t>(total_bytes) % (sizeof(float) * n_mels)) != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "gigaam: mel ref '%s' size %lld not divisible by "
                "n_mels=%d * 4",
                path.c_str(), static_cast<long long>(total_bytes), n_mels);
        return TRANSCRIBE_ERR_GGUF;
    }

    const size_t n_elems = static_cast<size_t>(total_bytes) / sizeof(float);
    n_mel_frames         = static_cast<int>(n_elems / n_mels);
    out.assign(n_elems, 0.0f);
    f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(total_bytes));
    if (static_cast<std::streamsize>(f.gcount()) != total_bytes) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: short read on mel ref");
        return TRANSCRIBE_ERR_GGUF;
    }
    return TRANSCRIBE_OK;
}
#endif  // TRANSCRIBE_ENABLE_VALIDATION_HOOKS

// Replace the per-call graph context (the scheduler, if any, is kept).
transcribe_status reset_compute_ctx(GigaamSession * gc) {
    if (gc->compute_ctx != nullptr) {
        ggml_free(gc->compute_ctx);
        gc->compute_ctx = nullptr;
    }
    gc->encoder_out = nullptr;

    ggml_init_params ip{};
    ip.mem_size     = 4 * 1024 * 1024;
    ip.mem_buffer   = nullptr;
    ip.no_alloc     = true;
    gc->compute_ctx = ggml_init(ip);
    if (gc->compute_ctx == nullptr) {
        transcribe::log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: compute context allocation failed — out of memory.");
        return TRANSCRIBE_ERR_OOM;
    }
    return TRANSCRIBE_OK;
}

// Create the scheduler on first use, then allocate `graph` on it and apply
// the session thread count to the CPU backend.
transcribe_status alloc_encoder_graph(GigaamSession * gc, GigaamModel * gm, ggml_cgraph * graph) {
    if (gc->sched == nullptr) {
        gc->sched = ggml_backend_sched_new(gm->plan.scheduler_list.data(), nullptr,
                                           static_cast<int>(gm->plan.scheduler_list.size()),
                                           /*graph_size=*/8192, /*parallel=*/false, /*op_offload=*/true);
        if (gc->sched == nullptr) {
            transcribe::log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: ggml_backend_sched_new failed");
            return TRANSCRIBE_ERR_BACKEND;
        }
    }
    ggml_backend_sched_reset(gc->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(gc->sched, graph, "gigaam")) {
        transcribe::log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: encoder graph allocation failed — out of memory.");
        return TRANSCRIBE_ERR_OOM;
    }
    transcribe::configure_sched_n_threads(gc->sched, gc->n_threads);
    return TRANSCRIBE_OK;
}

// Encoder frames produced from n mel frames: two stride-2 convs with
// symmetric (k-1)/2 padding, floor((in-1)/2)+1 each (matches encoder.cpp).
int enc_frames_for_mel(int n_mel) {
    int t = (n_mel - 1) / 2 + 1;
    return (t - 1) / 2 + 1;
}

// Windowed-encode plan over T encoder frames. Full-utterance attention past
// the 25 s training window degrades accuracy and grows the encoder workspace
// with the input (Handy #2000), so longer audio is encoded in windows of at
// most k_window_frames. k_window_ctx_frames are encoded on each side of a
// window's kept span and then discarded, so every kept frame sees at least
// that much real audio on both sides. `bounds` holds the kept spans as
// consecutive [bounds[i], bounds[i+1]) ranges covering [0, T); empty means a
// single full-utterance pass.
struct WindowPlan {
    std::vector<int> bounds;

    int n_windows() const { return bounds.empty() ? 1 : static_cast<int>(bounds.size()) - 1; }
};

constexpr int k_window_frames     = static_cast<int>(k_safe_audio_ms / 40);  // 625 frames of 40 ms
constexpr int k_window_ctx_frames = 50;                                      // 2 s

//
// align: windows start on a multiple of it (Zapformer: its largest
// downsampling factor; 1 for Conformer). The run loop rounds a window's
// start down by up to align - 1 frames, so the kept stride gives those
// frames up and a window still encodes at most k_window_frames.
WindowPlan plan_windows(int T, int align) {
    WindowPlan p;
    if (T <= k_window_frames) {
        return p;
    }
    // Equal spans (no short tail window), each at most max_stride.
    const int max_stride = k_window_frames - 2 * k_window_ctx_frames - (align - 1);
    const int n          = (T + max_stride - 1) / max_stride;
    for (int i = 0; i <= n; ++i) {
        p.bounds.push_back(static_cast<int>(static_cast<int64_t>(T) * i / n));
    }
    return p;
}

// Keeps one host core busy while a GPU backend computes the encoder graph.
// The calling thread otherwise sleeps in the backend's synchronize for the
// whole encode, macOS clocks its core down (or moves it to an efficiency
// core), and the host work right after it (RNN-T decode, next call's mel)
// runs 2-6x slower until the clock ramps back up: measured on M1, decode of
// 11 s of audio 25-30 ms instead of 5 ms. TRANSCRIBE_GIGAAM_NO_KEEP_WARM=1
// disables it (one core spins for the length of the GPU encode).
class HostKeepWarm {
  public:
    explicit HostKeepWarm(bool enable) {
        if (!enable) {
            return;
        }
        try {
            thread_ = std::thread([this] {
                while (!stop_.load(std::memory_order_relaxed)) {
                }
            });
        } catch (...) {
            // No thread: run without it.
        }
    }

    ~HostKeepWarm() {
        stop_.store(true, std::memory_order_relaxed);
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    HostKeepWarm(const HostKeepWarm &)             = delete;
    HostKeepWarm & operator=(const HostKeepWarm &) = delete;

  private:
    std::atomic<bool> stop_{ false };
    std::thread       thread_;
};

// Encode one contiguous mel slice (channel-major [n_mels, n_frames]) and
// copy the pre-transpose encoder output (T-major [T_enc * D]) to `out`.
// Rebuilds the graph each call; the scheduler is reused, so its allocator
// grows to the largest slice of the run and no further.
transcribe_status encode_mel_slice(GigaamSession *            gc,
                                   GigaamModel *              gm,
                                   const float *              mel,
                                   int                        n_frames,
                                   const std::vector<float> & language,
                                   bool                       dumps,
                                   std::vector<float> &       out,
                                   int &                      T_enc,
                                   int &                      D) {
    if (auto st = reset_compute_ctx(gc); st != TRANSCRIBE_OK) {
        return st;
    }

    EncoderBuild eb = build_encoder_graph(gc->compute_ctx, gm->weights, gm->hparams, n_frames,
                                          /*kv_type=*/GGML_TYPE_F32, gm->backend.c_str());
    if (eb.mel_in == nullptr || eb.out == nullptr || eb.graph == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (auto st = alloc_encoder_graph(gc, gm, eb.graph); st != TRANSCRIBE_OK) {
        return st;
    }

    ggml_backend_tensor_set(eb.mel_in, mel, 0, static_cast<size_t>(n_frames) * gm->hparams.fe_num_mels * sizeof(float));
    if (eb.zap_language_in != nullptr) {
        if (language.size() != static_cast<size_t>(ggml_nelements(eb.zap_language_in))) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        ggml_backend_tensor_set(eb.zap_language_in, language.data(), 0, language.size() * sizeof(float));
    }
    if (dumps) {
        transcribe::debug::dump_tensor("enc.mel.in", eb.mel_in, "encoder.mel");
    }

    // Rotary positions [0, 1, ..., T_enc-1] as int32. Window-local: the
    // rotary attention depends only on relative offsets inside the window.
    if (eb.dumps.pos_emb != nullptr) {
        const int64_t        T = eb.dumps.pos_emb->ne[0];
        std::vector<int32_t> pos(T);
        for (int64_t i = 0; i < T; ++i) {
            pos[i] = static_cast<int32_t>(i);
        }
        ggml_backend_tensor_set(eb.dumps.pos_emb, pos.data(), 0, pos.size() * sizeof(int32_t));
    }

    // Zapformer odd-length tail masks (when T_orig was padded to T_pad).
    if (eb.zap_valid_mask_in != nullptr) {
        const int64_t      T_pad = eb.zap_valid_mask_in->ne[1];
        std::vector<float> vm(static_cast<size_t>(T_pad), 0.0f);
        for (int i = 0; i < eb.zap_T_orig && i < T_pad; ++i) {
            vm[static_cast<size_t>(i)] = 1.0f;
        }
        ggml_backend_tensor_set(eb.zap_valid_mask_in, vm.data(), 0, vm.size() * sizeof(float));
    }
    if (eb.zap_attn_mask_in != nullptr) {
        const int64_t      T_pad = eb.zap_attn_mask_in->ne[0];
        std::vector<float> am(static_cast<size_t>(T_pad), -std::numeric_limits<float>::infinity());
        for (int i = 0; i < eb.zap_T_orig && i < T_pad; ++i) {
            am[static_cast<size_t>(i)] = 0.0f;
        }
        ggml_backend_tensor_set(eb.zap_attn_mask_in, am.data(), 0, am.size() * sizeof(float));
    }
    fill_zapformer_rope_tables(eb, gm->hparams);

    const int64_t t_enc_start = ggml_time_us();
    {
        const transcribe::BackendKind kind = gm->plan.primary_kind;
        const bool   on_gpu = kind != transcribe::BackendKind::Cpu && kind != transcribe::BackendKind::Accel &&
                              kind != transcribe::BackendKind::Unknown;
        HostKeepWarm keep_warm(on_gpu && !transcribe::env::flag("TRANSCRIBE_GIGAAM_NO_KEEP_WARM"));
        if (ggml_backend_sched_graph_compute(gc->sched, eb.graph) != GGML_STATUS_SUCCESS) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: graph_compute failed");
            return TRANSCRIBE_ERR_BACKEND;
        }
    }
    gc->t_encode_us = ggml_time_us() - t_enc_start;

    if (dumps) {
        if (eb.dumps.pre_encode_out) {
            transcribe::debug::dump_tensor("enc.subsample.out", eb.dumps.pre_encode_out, "encoder.subsample");
        }
        if (eb.dumps.block0_after_attn) {
            transcribe::debug::dump_tensor("enc.block.0.after_attn", eb.dumps.block0_after_attn, "encoder.block.0");
        }
        if (eb.dumps.block0_after_conv) {
            transcribe::debug::dump_tensor("enc.block.0.after_conv", eb.dumps.block0_after_conv, "encoder.block.0");
        }
        if (eb.dumps.block0_out) {
            transcribe::debug::dump_tensor("enc.block.0.out", eb.dumps.block0_out, "encoder.block.0");
        }
        if (eb.dumps.mid_block_out && eb.dumps.mid_block_idx >= 0) {
            char nm[32];
            std::snprintf(nm, sizeof(nm), "enc.block.%d.out", eb.dumps.mid_block_idx);
            transcribe::debug::dump_tensor(nm, eb.dumps.mid_block_out, "encoder.block.mid");
        }
        if (eb.dumps.last_block_out && eb.dumps.last_block_idx >= 0) {
            char nm[32];
            std::snprintf(nm, sizeof(nm), "enc.block.%d.out", eb.dumps.last_block_idx);
            transcribe::debug::dump_tensor(nm, eb.dumps.last_block_out, "encoder.block.last");
        }
        for (size_t s = 0; s < eb.dumps.zap_stage_outs.size(); ++s) {
            char nm[32];
            std::snprintf(nm, sizeof(nm), "enc.stage.%zu.out", s);
            transcribe::debug::dump_tensor(nm, eb.dumps.zap_stage_outs[s], "encoder.stage");
        }
        if (eb.dumps.final_out) {
            transcribe::debug::dump_tensor("enc.out", eb.dumps.final_out, "encoder.out");
        }
    }
    gc->encoder_out = eb.out;

    // Both heads consume the pre-final-transpose encoder tensor
    // (ne=[d_model, T_enc, 1]), named `rnnt.encoded` on the graph.
    ggml_tensor * enc_t = eb.dumps.rnnt_encoded;
    if (enc_t == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: rnnt.encoded missing");
        return TRANSCRIBE_ERR_GGUF;
    }
    T_enc = static_cast<int>(enc_t->ne[1]);
    D     = static_cast<int>(enc_t->ne[0]);
    out.resize(static_cast<size_t>(T_enc) * D);
    ggml_backend_tensor_get(enc_t, out.data(), 0, out.size() * sizeof(float));
    return TRANSCRIBE_OK;
}

// Host-side RNN-T / CTC greedy decode of one utterance's encoder slice,
// publishing the transcript into the session scratch slot (full_text /
// tokens / has_result / result_kind / t_decode_us). `encoded` is the
// pre-final-transpose encoder output for a single utterance, laid out
// T-major [T_enc * d_enc] (element (t, d) at offset t*d_enc + d) — the
// same layout the graph's `rnnt.encoded` tensor materializes and that
// decode_{rnnt,ctc}_greedy expect. `utt_index` tags the per-utterance
// `dec.enc_out` dump for the batch parity gate: -1 (single-shot) writes
// `dec.enc_out`, b >= 0 writes `dec.enc_out.b{b}`. Shared by run() and
// run_batch_encode().
transcribe_status decode_and_populate(GigaamSession * gc,
                                      GigaamModel *   gm,
                                      const float *   encoded,
                                      int             T_enc,
                                      int             d_enc,
                                      int             utt_index) {
    const int64_t t_dec_start = ggml_time_us();

    // Per-utterance encoder-output dump (single-shot == reference; batched ==
    // batched-equals-single-shot gate). Matches parakeet's `dec.enc_out`.
    if (transcribe::debug::enabled()) {
        std::string dump_name = "dec.enc_out";
        if (utt_index >= 0) {
            dump_name += ".b" + std::to_string(utt_index);
        }
        const long long enc_shape[2] = { T_enc, d_enc };
        transcribe::debug::dump_host_f32(dump_name.c_str(), encoded, static_cast<long long>(T_enc) * d_enc, enc_shape,
                                         2, "decoder.enc_out");
    }

    std::vector<int> tokens;
    std::vector<int> frames;

    if (gm->hparams.head_kind == HeadKind::RNNT) {
        if (auto st = decode_rnnt_greedy(gm->host_decoder, gm->hparams, encoded, T_enc, gm->hparams.rnnt_max_symbols,
                                         tokens, frames);
            st != TRANSCRIBE_OK) {
            return st;
        }
    } else {  // CTC
        if (auto st = decode_ctc_greedy(gm->host_decoder, gm->hparams, encoded, T_enc, tokens, frames);
            st != TRANSCRIBE_OK) {
            return st;
        }
    }
    gc->t_decode_us = ggml_time_us() - t_dec_start;

    std::string text = gm->tok.decode(tokens.data(), static_cast<int>(tokens.size()));
    gc->raw_text     = text;  // pre-trim decode, via transcribe_raw_text
    // SentencePiece convention: the first token's leading ▁ is stripped on
    // decode. Our shared SP detokenizer maps every ▁ to a space, so trim a
    // single leading space here. Mirrors parakeet's post-decode.
    if (!text.empty() && text.front() == ' ') {
        text.erase(text.begin());
    }

    gc->full_text   = text;
    gc->has_result  = true;
    gc->result_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;

    // Tokens. Subsampling factor 4 + hop 160 + sample_rate 16000 gives
    // 40 ms per encoder frame. Token spans one frame.
    gc->tokens.clear();
    gc->tokens.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        transcribe_session::TokenEntry te{};
        te.id    = tokens[i];
        te.text  = gm->tok.token(tokens[i]);
        te.t0_ms = static_cast<int64_t>(frames[i]) * 40;
        te.t1_ms = te.t0_ms + 40;
        gc->tokens.push_back(te);
    }
    return TRANSCRIBE_OK;
}

}  // namespace

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    auto * gc = static_cast<GigaamSession *>(session);
    auto * gm = static_cast<GigaamModel *>(gc->model);
    if (gm == nullptr || gm->plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    std::vector<float> language;
    if (auto st = resolve_language(*gm, params != nullptr ? params->language : nullptr, language);
        st != TRANSCRIBE_OK) {
        return st;
    }

    transcribe::debug::init();

    // Mel acquisition: the family mel (HTK + power=2 + log-clamp +
    // center=False + periodic Hann). The env-var injection is a debug knob
    // for tensor-parity isolation.
    int           mel_n_frames = 0;
    bool          mel_from_ref = false;
    const int64_t t_mel_start  = ggml_time_us();
#ifdef TRANSCRIBE_ENABLE_VALIDATION_HOOKS
    if (const char * ref_dir = transcribe::env::str("TRANSCRIBE_MEL_FROM_REF")) {
        if (auto st = load_ref_mel(ref_dir, gm->hparams.fe_num_mels, mel_n_frames, gc->mel_buf); st != TRANSCRIBE_OK) {
            return st;
        }
        mel_from_ref = true;
    }
#endif
    if (!mel_from_ref) {
        if (auto st = gm->mel.compute(pcm, static_cast<size_t>(n_samples), gc->mel_buf, mel_n_frames, gc->n_threads);
            st != TRANSCRIBE_OK) {
            return st;
        }
    }
    gc->t_mel_us = ggml_time_us() - t_mel_start;

    {
        const long long mel_shape[2] = { gm->hparams.fe_num_mels, mel_n_frames };
        transcribe::debug::dump_host_f32("frontend.mel.out", gc->mel_buf.data(),
                                         static_cast<long long>(gc->mel_buf.size()), mel_shape, 2, "frontend.mel");
    }

    if (mel_n_frames <= 0) {
        return TRANSCRIBE_ERR_GGUF;
    }

    // Audio that fits one window runs single-shot. Longer audio is encoded
    // window by window (plan_windows); each window's kept frames are
    // stitched into one encoder sequence that the greedy decoder consumes in
    // a single pass, so the RNN-T state stays continuous across windows.
    const int n_mels  = gm->hparams.fe_num_mels;
    const int T_total = enc_frames_for_mel(mel_n_frames);
    int       D       = 0;

    // Zapformer stages with downsampling > 1 group frames from the start of
    // the window, so a window must start on a multiple of the largest factor
    // for its frame groups to match whole-clip inference.
    const int        ws_align = gm->hparams.zap_max_downsampling;
    const WindowPlan wp       = plan_windows(T_total, ws_align);
    if (wp.n_windows() <= 1) {
        int T_enc = 0;
        if (auto st = encode_mel_slice(gc, gm, gc->mel_buf.data(), mel_n_frames, language, /*dumps=*/true, gc->enc_host,
                                       T_enc, D);
            st != TRANSCRIBE_OK) {
            return st;
        }
        // CTC variants skip the `rnnt.encoded` dump (the reference dumper does
        // not emit it for CTC).
        if (gm->hparams.head_kind == HeadKind::RNNT) {
            const long long enc_shape[2] = { T_enc, D };
            transcribe::debug::dump_host_f32("rnnt.encoded", gc->enc_host.data(),
                                             static_cast<long long>(gc->enc_host.size()), enc_shape, 2,
                                             "decoder.rnnt.encoded");
        }
        return decode_and_populate(gc, gm, gc->enc_host.data(), T_enc, D, /*utt_index=*/-1);
    }

    const int64_t      t_enc_start = ggml_time_us();
    std::vector<float> win_out;
    std::vector<float> stitched;
    for (int w = 0; w < wp.n_windows(); ++w) {
        if (gc->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        // Kept frames [a, b); encoded frames [ws, we) add context each side.
        const int a      = wp.bounds[w];
        const int b      = wp.bounds[w + 1];
        const int ws_ctx = std::max(0, a - k_window_ctx_frames);
        const int ws     = ws_ctx - ws_ctx % ws_align;
        const int we     = std::min(T_total, b + k_window_ctx_frames);

        // Encoder frame g is centred on mel frame 4g, so a window starting
        // at encoder frame ws starts at mel frame 4*ws. A window that ends
        // before the last frame takes exactly 4*(we-ws) mel frames, which
        // yields we-ws encoder frames; the last window takes the remainder.
        const int m0    = 4 * ws;
        const int m_len = (we == T_total) ? (mel_n_frames - m0) : 4 * (we - ws);

        // Channel-major [n_mels, T_mel] -> [n_mels, m_len] slice.
        gc->mel_win.resize(static_cast<size_t>(n_mels) * m_len);
        for (int m = 0; m < n_mels; ++m) {
            std::memcpy(gc->mel_win.data() + static_cast<size_t>(m) * m_len,
                        gc->mel_buf.data() + static_cast<size_t>(m) * mel_n_frames + m0,
                        static_cast<size_t>(m_len) * sizeof(float));
        }

        int T_win = 0;
        if (auto st = encode_mel_slice(gc, gm, gc->mel_win.data(), m_len, language, /*dumps=*/false, win_out, T_win, D);
            st != TRANSCRIBE_OK) {
            return st;
        }
        if (T_win != we - ws) {
            transcribe::log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam: window %d produced %d frames, expected %d", w,
                                T_win, we - ws);
            return TRANSCRIBE_ERR_GGUF;
        }
        if (stitched.empty()) {
            stitched.assign(static_cast<size_t>(T_total) * D, 0.0f);
        }
        std::memcpy(stitched.data() + static_cast<size_t>(a) * D, win_out.data() + static_cast<size_t>(a - ws) * D,
                    static_cast<size_t>(b - a) * D * sizeof(float));
    }
    gc->t_encode_us = ggml_time_us() - t_enc_start;
    gc->enc_host    = std::move(stitched);

    return decode_and_populate(gc, gm, gc->enc_host.data(), T_total, D, /*utt_index=*/-1);
}

// Offline batch (transcribe_run_batch): B utterances through ONE Conformer
// encoder dispatch (batch on the activation's ne[2] axis), then host-decode
// each utterance's RNN-T / CTC slice. Same-length batches run mask-free
// (bit-identical to single-shot per utterance); variable-length batches pad
// to T_max and apply per-utterance masks. Full-read encoder output +
// host-slice (NOT per-utt offset reads, which are unreliable across backends).

// One stride-2 conv with symmetric (k-1)/2 padding (matches encoder.cpp).
static int batch_pre_encode_t_out(int in) {
    return (in - 1) / 2 + 1;
}

transcribe_status run_batch_encode(GigaamSession *                         gc,
                                   GigaamModel *                           gm,
                                   const std::vector<std::vector<float>> & mels,
                                   const std::vector<int> &                nf,
                                   int                                     n_mels,
                                   int                                     T_max,
                                   int64_t                                 total_mel_us) {
    const int n       = static_cast<int>(mels.size());
    bool      var_len = false;
    for (int b = 0; b < n; ++b) {
        if (nf[b] != T_max) {
            var_len = true;
            break;
        }
    }

    // Pack mels into [T_max, n_mels, n], zero-padding each along time
    // (channel-major source [n_mels, nf[b]] -> per-utterance [T_max, n_mels]).
    transcribe::pack_pad_channel_major(gc->mel_buf, mels, nf, n_mels, T_max);

    if (auto st = reset_compute_ctx(gc); st != TRANSCRIBE_OK) {
        return st;
    }

    EncoderBuild eb = build_encoder_graph(gc->compute_ctx, gm->weights, gm->hparams, T_max,
                                          /*kv_type=*/GGML_TYPE_F32, gm->backend.c_str(),
                                          /*n_batch=*/n, /*batch_var_len=*/var_len);
    if (eb.mel_in == nullptr || eb.out == nullptr || eb.graph == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (auto st = alloc_encoder_graph(gc, gm, eb.graph); st != TRANSCRIBE_OK) {
        return st;
    }

    ggml_backend_tensor_set(eb.mel_in, gc->mel_buf.data(), 0, gc->mel_buf.size() * sizeof(float));

    ggml_tensor * enc_t = eb.dumps.rnnt_encoded;  // [d_enc, T_enc, n]
    if (enc_t == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    const int d_enc = static_cast<int>(enc_t->ne[0]);
    const int T_enc = static_cast<int>(enc_t->ne[1]);
    if (d_enc <= 0 || T_enc <= 0) {
        return TRANSCRIBE_ERR_GGUF;
    }

    // Per-utterance valid encoder-frame count (two stride-2 pre-encode convs).
    std::vector<int> real_tenc(static_cast<size_t>(n), T_enc);
    if (var_len) {
        for (int b = 0; b < n; ++b) {
            int t        = batch_pre_encode_t_out(nf[b]);
            t            = batch_pre_encode_t_out(t);
            real_tenc[b] = std::min(t, T_enc);
        }
        // Attention key-padding mask [T_enc, 1, 1, n] (0 real / -INF padded)
        // and conv valid-frame mask [T_enc, 1, n, 1] (1 real / 0 padded).
        transcribe::fill_keypad_mask(eb.attn_pad_mask_in, real_tenc, T_enc, n);
        transcribe::fill_valid_frame_mask(eb.conv_pad_mask_in, real_tenc, T_enc, n);
        // Pre-encode masked-subsampling masks [T_stage, 1, n]: one per
        // conv-relu stage, valid time = mel length downsampled k times.
        auto fill_pe_mask = [&](ggml_tensor * mask, int n_down) {
            if (mask == nullptr) {
                return;
            }
            const int          H = static_cast<int>(mask->ne[0]);
            std::vector<float> mb(static_cast<size_t>(H) * n, 0.0f);
            for (int b = 0; b < n; ++b) {
                int v = nf[b];
                for (int d = 0; d < n_down; ++d) {
                    v = batch_pre_encode_t_out(v);
                }
                if (v > H) {
                    v = H;
                }
                for (int t = 0; t < v; ++t) {
                    mb[static_cast<size_t>(b) * H + t] = 1.0f;
                }
            }
            ggml_backend_tensor_set(mask, mb.data(), 0, mb.size() * sizeof(float));
        };
        fill_pe_mask(eb.pre_encode_mask_s1_in, 1);  // after conv0 relu
        fill_pe_mask(eb.pre_encode_mask_s2_in, 2);  // after conv2 relu
    }

    // Rotary positions [0, 1, ..., T_enc-1] (batch-independent).
    if (eb.dumps.pos_emb != nullptr) {
        std::vector<int32_t> pos(static_cast<size_t>(T_enc));
        for (int i = 0; i < T_enc; ++i) {
            pos[i] = i;
        }
        ggml_backend_tensor_set(eb.dumps.pos_emb, pos.data(), 0, pos.size() * sizeof(int32_t));
    }

    const int64_t t_enc_start = ggml_time_us();
    if (ggml_backend_sched_graph_compute(gc->sched, eb.graph) != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam run_batch: graph_compute failed");
        return TRANSCRIBE_ERR_BACKEND;
    }
    gc->t_encode_us = ggml_time_us() - t_enc_start;

    // Debug-only full [d, T, n] intermediates, gated on the env var.
    if (transcribe::debug::enabled() && transcribe::debug::dump_all_blocks_requested()) {
        if (eb.dumps.pre_encode_out != nullptr) {
            transcribe::debug::dump_tensor("enc.subsample.out", eb.dumps.pre_encode_out, "encoder.subsample");
        }
        if (eb.dumps.block0_after_attn != nullptr) {
            transcribe::debug::dump_tensor("enc.block.0.after_attn", eb.dumps.block0_after_attn, "encoder.block.0");
        }
        if (eb.dumps.block0_after_conv != nullptr) {
            transcribe::debug::dump_tensor("enc.block.0.after_conv", eb.dumps.block0_after_conv, "encoder.block.0");
        }
        for (size_t i = 0; i < eb.dumps.all_block_outs.size(); ++i) {
            ggml_tensor * t = eb.dumps.all_block_outs[i];
            if (t == nullptr) {
                continue;
            }
            char nm[64];
            std::snprintf(nm, sizeof(nm), "enc.block.%zu.out", i);
            transcribe::debug::dump_tensor(nm, t, "encoder.block.bisect");
        }
    }

    // Full-read the encoder output, then host-slice per utterance (non-zero
    // offset reads are unreliable across backends).
    const size_t utt_elems = static_cast<size_t>(d_enc) * static_cast<size_t>(T_enc);
    gc->enc_host.assign(utt_elems * static_cast<size_t>(n), 0.0f);
    ggml_backend_tensor_get(enc_t, gc->enc_host.data(), 0, gc->enc_host.size() * sizeof(float));

    // Host-slice the shared encoder output and decode each utterance, with the
    // single shared encode + total mel cost amortized across the batch.
    return transcribe::decode_batch_slices(gc, n, gc->enc_host.data(), utt_elems, gc->t_encode_us, total_mel_us,
                                           [&](int b, const float * enc_b) {
                                               return decode_and_populate(gc, gm, enc_b, real_tenc[b], d_enc,
                                                                          /*utt_index=*/b);
                                           });
}

// Runs each utterance through run() and appends one result per utterance to
// batch_results; an utterance with null PCM or no samples gets TRANSCRIBE_ERR_INVALID_ARG.
transcribe_status run_batch_per_utterance(transcribe_session *          session,
                                          const float * const *         pcm,
                                          const int *                   n_samples,
                                          int                           n,
                                          const transcribe_run_params * params) {
    auto * gc = static_cast<GigaamSession *>(session);
    for (int i = 0; i < n; ++i) {
        if (gc->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        if (pcm[i] == nullptr || n_samples[i] <= 0) {
            transcribe_session::ResultSet rs;
            rs.status = TRANSCRIBE_ERR_INVALID_ARG;
            gc->batch_results.push_back(std::move(rs));
            continue;
        }
        gc->clear_result();
        const transcribe_status st = run(session, pcm[i], n_samples[i], params);
        gc->batch_results.push_back(gc->capture_result(st));
    }
    return TRANSCRIBE_OK;
}

transcribe_status run_batch(transcribe_session *          session,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples == nullptr || n <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * gc = static_cast<GigaamSession *>(session);
    auto * gm = static_cast<GigaamModel *>(gc->model);
    if (gm == nullptr || gm->plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    transcribe::debug::init();

    // Zapformer has no packed batch encode, so its batches run the per-utterance loop.
    // Dispatch before the batch mel pass, which only the packed path uses.
    if (gm->hparams.encoder_kind == EncoderKind::Zapformer) {
        return run_batch_per_utterance(session, pcm, n_samples, n, params);
    }

    // Compute each utterance's mel in parallel (pure host code, no
    // cross-utterance state). A malformed/failed utterance drops the whole
    // call to the per-utterance fallback so the batch tensor stays
    // rectangular and the masks stay well-defined.
    const int                       n_mels = gm->hparams.fe_num_mels;
    std::vector<std::vector<float>> mels(static_cast<size_t>(n));
    std::vector<int>                nf(static_cast<size_t>(n), 0);

    // Share one bounded thread budget between utterance-level and frame-level
    // parallelism. This keeps batch execution from nesting n_threads full mel
    // pools while still using the budget when the batch contains one clip.
    const int total_threads = gc->n_threads > 0 ? gc->n_threads : transcribe::default_n_threads();
    const int outer_threads = std::max(1, std::min(n, total_threads));
    const int mel_threads   = std::max(1, total_threads / outer_threads);

    const int64_t t_mel_start  = ggml_time_us();
    const bool    all_ok       = transcribe::parallel_for_all(n, outer_threads, [&](int i) -> bool {
        if (pcm[i] == nullptr || n_samples[i] <= 0) {
            return false;
        }
        int                     this_frames = 0;
        const transcribe_status st =
            gm->mel.compute(pcm[i], static_cast<size_t>(n_samples[i]), mels[i], this_frames, mel_threads);
        if (st != TRANSCRIBE_OK || this_frames <= 0) {
            return false;
        }
        nf[i] = this_frames;
        return true;
    });
    const int64_t total_mel_us = ggml_time_us() - t_mel_start;

    if (all_ok) {
        int T_max = 0;
        for (int i = 0; i < n; ++i) {
            T_max = std::max(T_max, nf[i]);
        }
        // A batch whose longest clip needs more than one encoder window takes
        // the per-utterance path below, which windows each clip, so the
        // batched workspace stays bounded by n x one window.
        if (plan_windows(enc_frames_for_mel(T_max), gm->hparams.zap_max_downsampling).n_windows() <= 1) {
            return run_batch_encode(gc, gm, mels, nf, n_mels, T_max, total_mel_us);
        }
    }

    // Per-utterance path: clips longer than one encoder window, and the
    // malformed-input fallback.
    return run_batch_per_utterance(session, pcm, n_samples, n, params);
}

}  // namespace

// ---------------------------------------------------------------------------
// Streaming (GigaAM-v4 chunked Zapformer)
// ---------------------------------------------------------------------------
//
// The reference's stateful stream: feeds of `chunk` frontend frames (the
// largest future-context preset), per-layer attention/conv caches, and the
// RNN-T decoder state kept across chunks (decode_rnnt_stream). All caches are
// host mirrors of graph input/output tensors; the graph is rebuilt per feed
// with static shapes.

namespace {

transcribe_status stream_context(const GigaamHParams & hp, StreamContext & out) {
    if (!hp.has_streaming() || hp.stream_frame_ms <= 0 || hp.stream_future_context_ms.empty() ||
        hp.stream_left_context.size() != hp.stream_future_context_ms.size()) {
        return TRANSCRIBE_ERR_UNSUPPORTED_VARIANT;
    }
    // Never run a Multilingual-v2 GGUF through a graph without its swish,
    // FiLM and fusion (stream_caps.h): the output would be silently wrong.
    if (!stream_graph_supported(hp)) {
        return TRANSCRIBE_ERR_UNSUPPORTED_VARIANT;
    }
    // #310 specifies the smallest advertised context by default (the
    // reference's own default is the largest); a GGUF may name its own
    // default (default_context_ms), and a debug knob selects another
    // advertised preset.
    const size_t best = stream_context_index(hp, transcribe::env::str("TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS"));
    out.chunk         = hp.stream_future_context_ms[best] / hp.stream_frame_ms;
    out.left          = hp.stream_left_context[best];
    return (out.chunk > 0 && out.left > 0) ? TRANSCRIBE_OK : TRANSCRIBE_ERR_GGUF;
}

// Build the graph once to learn the cache shapes and zero the host mirrors.
transcribe_status stream_alloc_caches(GigaamSession * gc, GigaamModel * gm) {
    auto & st = gc->stream;
    if (auto status = reset_compute_ctx(gc); status != TRANSCRIBE_OK) {
        return status;
    }
    const ZapStreamEncoder se = build_zapformer_stream_encoder(gc->compute_ctx, gm->weights, gm->hparams, st.geom.chunk,
                                                               st.geom, /*direct_conv=*/false);
    if (se.out == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    for (int i = 0; i < 4; ++i) {
        st.fe_cache[i].assign(static_cast<size_t>(ggml_nelements(se.frontend.cache_in[i])), 0.0f);
    }
    st.layers.assign(se.layers.size(), GigaamStreamState::LayerCache{});
    for (size_t l = 0; l < se.layers.size(); ++l) {
        auto & lc = st.layers[l];
        lc.query.assign(static_cast<size_t>(ggml_nelements(se.layers[l].query_in)), 0.0f);
        lc.value.assign(static_cast<size_t>(ggml_nelements(se.layers[l].value_in)), 0.0f);
        if (se.layers[l].mean_in != nullptr) {
            lc.mean.assign(static_cast<size_t>(ggml_nelements(se.layers[l].mean_in)), 0.0f);
        }
        if (se.layers[l].conv_in != nullptr) {
            lc.conv.assign(static_cast<size_t>(ggml_nelements(se.layers[l].conv_in)), 0.0f);
        }
    }
    return TRANSCRIBE_OK;
}

// Turn new PCM into mel frames. Frames are computed from the first sample not
// yet covered by a frame start, so nothing is recomputed.
transcribe_status stream_append_mel(GigaamSession * gc, GigaamModel * gm, const float * pcm, int n_samples) {
    auto & st = gc->stream;
    st.pcm_tail.insert(st.pcm_tail.end(), pcm, pcm + n_samples);
    const int n_new = gm->mel.n_frames_for(st.pcm_tail.size());
    if (n_new <= 0) {
        return TRANSCRIBE_OK;
    }
    std::vector<float> mel;
    int                got = 0;
    if (auto status = gm->mel.compute(st.pcm_tail.data(), st.pcm_tail.size(), mel, got, gc->n_threads);
        status != TRANSCRIBE_OK) {
        return status;
    }
    // Band-major mel frames, the layout the graph's ne=[frames, mels] input
    // reads.
    if (!st.mel.append(mel.data(), got)) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const size_t drop = std::min<size_t>(static_cast<size_t>(got) * gm->mel.hop_length, st.pcm_tail.size());
    st.pcm_tail.erase(st.pcm_tail.begin(), st.pcm_tail.begin() + static_cast<ptrdiff_t>(drop));
    return TRANSCRIBE_OK;
}

// Run one feed through the streaming graph, carry the caches and decode the
// new frames. `mel_chunk` is frame-fastest [4 * chunk, mels], zero-padded.
void stream_fill_valid(ggml_tensor * mask, int64_t n_valid) {
    std::vector<float> v(static_cast<size_t>(mask->ne[1]), 0.0f);
    for (int64_t i = 0; i < n_valid && i < mask->ne[1]; ++i) {
        v[static_cast<size_t>(i)] = 1.0f;
    }
    ggml_backend_tensor_set(mask, v.data(), 0, v.size() * sizeof(float));
}

// Debug: with TRANSCRIBE_GIGAAM_STREAM_DUMP_DIR set to an existing directory,
// every feed writes its frontend output, per-layer norm / FiLM outputs, the
// out_norm output and the fused encoder output as raw little-endian F32
// (<dir>/chunk<N>.<name>.f32, frame-major [T, dim]), named after the
// reference hooks (encoder_embed.output, layerNN.norm, language_film.NN,
// out_norm, language_fusion) for chunk-by-chunk comparison.
const char * stream_dump_dir() {
    const char * dir = transcribe::env::str("TRANSCRIBE_GIGAAM_STREAM_DUMP_DIR");
    return dir != nullptr && dir[0] != '\0' ? dir : nullptr;
}

void stream_dump_tensor(const char * dir, int64_t feed, const char * name, ggml_tensor * t) {
    if (t == nullptr) {
        return;
    }
    std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    char path[1024];
    std::snprintf(path, sizeof(path), "%s/chunk%lld.%s.f32", dir, static_cast<long long>(feed), name);
    if (FILE * f = std::fopen(path, "wb"); f != nullptr) {
        std::fwrite(v.data(), sizeof(float), v.size(), f);
        std::fclose(f);
    }
}

void stream_mark_dumps(const ZapStreamEncoder & se) {
    ggml_set_output(se.frontend.out);
    for (ggml_tensor * t : se.layer_norm_taps) {
        ggml_set_output(t);
    }
    for (ggml_tensor * t : se.film_taps) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    if (se.out_norm_tap != nullptr) {
        ggml_set_output(se.out_norm_tap);
    }
}

void stream_write_dumps(const char * dir, int64_t feed, const ZapStreamEncoder & se) {
    char name[64];
    stream_dump_tensor(dir, feed, "encoder_embed.output", se.frontend.out);
    for (size_t l = 0; l < se.layer_norm_taps.size(); ++l) {
        std::snprintf(name, sizeof(name), "layer%02zu.norm", l);
        stream_dump_tensor(dir, feed, name, se.layer_norm_taps[l]);
        if (l < se.film_taps.size() && se.film_taps[l] != nullptr) {
            std::snprintf(name, sizeof(name), "language_film.%02zu", l);
            stream_dump_tensor(dir, feed, name, se.film_taps[l]);
        }
    }
    stream_dump_tensor(dir, feed, "out_norm", se.out_norm_tap);
    stream_dump_tensor(dir, feed, "language_fusion", se.out);
}

transcribe_status stream_run_chunk(GigaamSession * gc,
                                   GigaamModel *   gm,
                                   const float *   mel_chunk,
                                   int             chunk,
                                   int             valid_mel) {
    auto & st = gc->stream;
    if (auto status = reset_compute_ctx(gc); status != TRANSCRIBE_OK) {
        return status;
    }
    const ZapStreamEncoder se = build_zapformer_stream_encoder(gc->compute_ctx, gm->weights, gm->hparams, chunk,
                                                               st.geom, /*direct_conv=*/false);
    if (se.out == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }

    ggml_cgraph * graph = ggml_new_graph_custom(gc->compute_ctx, 8192, false);
    if (graph == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam stream: graph allocation failed");
        return TRANSCRIBE_ERR_OOM;
    }
    const char * dump_dir = stream_dump_dir();
    if (dump_dir != nullptr) {
        stream_mark_dumps(se);
    }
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
    if (auto status = alloc_encoder_graph(gc, gm, graph); status != TRANSCRIBE_OK) {
        return status;
    }

    const int64_t mels         = gm->hparams.fe_num_mels;
    const int     valid_frames = std::max(1, std::min(chunk, (valid_mel + 3) / 4));
    ggml_backend_tensor_set(se.frontend.mel_in, mel_chunk, 0, static_cast<size_t>(4 * chunk) * mels * sizeof(float));
    // The frontend zeroes padded rows after every conv (the reference's
    // valid-length masks), so the final padded feed matches it.
    stream_fill_valid(se.frontend.valid_in[0], valid_mel);
    stream_fill_valid(se.frontend.valid_in[1], (valid_mel + 1) / 2);
    stream_fill_valid(se.frontend.valid_in[2], ((valid_mel + 1) / 2 + 1) / 2);
    stream_fill_valid(se.frontend.valid_in[3], ((valid_mel + 1) / 2 + 1) / 2);
    std::vector<float> valid(static_cast<size_t>(chunk), 0.0f);
    for (int i = 0; i < valid_frames && i < chunk; ++i) {
        valid[i] = 1.0f;
    }
    ggml_backend_tensor_set(se.valid_in, valid.data(), 0, valid.size() * sizeof(float));
    if (se.language_in != nullptr) {
        if (st.language.size() != static_cast<size_t>(ggml_nelements(se.language_in))) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        ggml_backend_tensor_set(se.language_in, st.language.data(), 0, st.language.size() * sizeof(float));
    }

    for (size_t s = 0; s < se.stages.size(); ++s) {
        const auto &       shp         = gm->hparams.zap_stages[s];
        const auto &       si          = se.stages[s];
        const int          ds          = shp.downsampling;
        const int          n_past      = static_cast<int>(st.geom.left / ds);
        const int          past_valid  = static_cast<int>(std::min<int64_t>(st.position / ds, n_past));
        const int          stage_valid = (valid_frames + ds - 1) / ds;
        std::vector<float> mask(static_cast<size_t>(si.n_keys * si.T_s));
        stream_attn_bias_f32(mask.data(), static_cast<int>(si.T_s), static_cast<int>(si.n_keys), st.position, ds,
                             n_past, past_valid, stage_valid, st.geom);
        ggml_backend_tensor_set(si.attn_mask, mask.data(), 0, mask.size() * sizeof(float));
        // Cache-relative, clamped positions as the reference builds them:
        // only relative q-k offsets matter and bounded angles stay inside the
        // F16 table's precision.
        const int64_t first = std::min<int64_t>(st.position / ds, n_past) - n_past;
        fill_zapformer_stream_rope(si.rope, gm->hparams, first, /*step=*/1);
    }

    for (int i = 0; i < 4; ++i) {
        ggml_backend_tensor_set(se.frontend.cache_in[i], st.fe_cache[i].data(), 0,
                                st.fe_cache[i].size() * sizeof(float));
    }
    for (size_t l = 0; l < se.layers.size(); ++l) {
        auto & lc = st.layers[l];
        ggml_backend_tensor_set(se.layers[l].query_in, lc.query.data(), 0, lc.query.size() * sizeof(float));
        ggml_backend_tensor_set(se.layers[l].value_in, lc.value.data(), 0, lc.value.size() * sizeof(float));
        if (se.layers[l].mean_in != nullptr) {
            ggml_backend_tensor_set(se.layers[l].mean_in, lc.mean.data(), 0, lc.mean.size() * sizeof(float));
        }
        if (se.layers[l].conv_in != nullptr) {
            ggml_backend_tensor_set(se.layers[l].conv_in, lc.conv.data(), 0, lc.conv.size() * sizeof(float));
        }
    }

    if (ggml_backend_sched_graph_compute(gc->sched, graph) != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "gigaam stream: graph_compute failed");
        return TRANSCRIBE_ERR_BACKEND;
    }
    gc->encoder_out = se.out;
    if (dump_dir != nullptr) {
        stream_write_dumps(dump_dir, st.n_feeds, se);
    }
    ++st.n_feeds;

    std::vector<float> encoded(static_cast<size_t>(ggml_nelements(se.out)));
    ggml_backend_tensor_get(se.out, encoded.data(), 0, encoded.size() * sizeof(float));

    for (int i = 0; i < 4; ++i) {
        ggml_backend_tensor_get(se.frontend.cache_out[i], st.fe_cache[i].data(), 0,
                                st.fe_cache[i].size() * sizeof(float));
    }
    for (size_t l = 0; l < se.layers.size(); ++l) {
        auto & lc = st.layers[l];
        ggml_backend_tensor_get(se.layers[l].query_out, lc.query.data(), 0, lc.query.size() * sizeof(float));
        ggml_backend_tensor_get(se.layers[l].value_out, lc.value.data(), 0, lc.value.size() * sizeof(float));
        if (se.layers[l].mean_out != nullptr) {
            ggml_backend_tensor_get(se.layers[l].mean_out, lc.mean.data(), 0, lc.mean.size() * sizeof(float));
        }
        if (se.layers[l].conv_out != nullptr) {
            ggml_backend_tensor_get(se.layers[l].conv_out, lc.conv.data(), 0, lc.conv.size() * sizeof(float));
        }
    }

    // The final feed is zero-padded to a whole chunk; decode only the real
    // rows so token frames match the audio (the reference truncates to
    // encoded_len before decoding).
    const int decode_frames = std::max(1, std::min(chunk, valid_frames));
    // The checkpoint's max_symbols_per_step (stt.gigaam.rnnt.max_symbols:
    // 10 for v3/v4, 3 for Multilingual-v2), as the offline decode uses.
    if (auto status = decode_rnnt_stream(gm->host_decoder, gm->hparams, encoded.data(), decode_frames,
                                         gm->hparams.rnnt_max_symbols, st.dec, st.tokens, st.frames);
        status != TRANSCRIBE_OK) {
        return status;
    }
    // The reference advances by the valid frames (the final feed is padded).
    st.position += valid_frames;
    return TRANSCRIBE_OK;
}

// Publish the transcript so far. Greedy RNN-T streaming is append-only: a
// token, once emitted, is never revised, so full_text only ever grows (it is
// the concatenation of GigaAMStreaming's per-packet deltas, minus the
// leading word-boundary space). committed_text / tentative_text are derived
// from full_text by the dispatcher's commit policy (transcribe-asr.cpp):
// GigaAM has no native commit rule, so COMMIT_AUTO falls back to generic text
// agreement and committed_text lags full_text by a few feeds. A UI that wants
// the newest text with no lag (Handy's live overlay) should show full_text;
// committed_text is for consumers that must never see a retraction.
void stream_publish(GigaamSession * gc, GigaamModel * gm) {
    auto &      st   = gc->stream;
    std::string text = gm->tok.decode(st.tokens.data(), static_cast<int>(st.tokens.size()));
    gc->raw_text     = text;
    if (!text.empty() && text.front() == ' ') {
        text.erase(text.begin());
    }
    gc->full_text   = text;
    gc->has_result  = true;
    gc->result_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;

    gc->tokens.clear();
    gc->tokens.reserve(st.tokens.size());
    for (size_t i = 0; i < st.tokens.size(); ++i) {
        transcribe_session::TokenEntry te{};
        te.id    = st.tokens[i];
        te.text  = gm->tok.token(st.tokens[i]);
        te.t0_ms = static_cast<int64_t>(st.frames[i]) * gm->hparams.stream_frame_ms;
        te.t1_ms = te.t0_ms + gm->hparams.stream_frame_ms;
        gc->tokens.push_back(te);
    }
}

transcribe_status stream_drain(GigaamSession * gc, GigaamModel * gm, bool final, bool & changed) {
    auto &    st      = gc->stream;
    const int chunk   = st.geom.chunk;
    const int mel_per = 4 * chunk;
    const int mels    = gm->hparams.fe_num_mels;
    while (st.mel.frames >= mel_per || (final && st.mel.frames > 0)) {
        if (gc->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        const int          take = std::min(st.mel.frames, mel_per);
        std::vector<float> mel_chunk(static_cast<size_t>(mel_per) * mels, 0.0f);
        st.mel.pop(mel_chunk.data(), take, mel_per);

        const size_t before = st.tokens.size();
        if (auto status = stream_run_chunk(gc, gm, mel_chunk.data(), chunk, take); status != TRANSCRIBE_OK) {
            return status;
        }
        changed = changed || st.tokens.size() != before;
    }
    if (changed || final) {
        stream_publish(gc, gm);
    }
    return TRANSCRIBE_OK;
}

transcribe_status stream_validate(const transcribe_session *    session,
                                  const transcribe_run_params * run_params,
                                  const transcribe_stream_params * /*stream_params*/) {
    const auto * gc = static_cast<const GigaamSession *>(session);
    const auto * gm = gc != nullptr ? static_cast<const GigaamModel *>(gc->model) : nullptr;
    if (gm == nullptr || gm->plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    StreamContext geom{};
    if (auto status = stream_context(gm->hparams, geom); status != TRANSCRIBE_OK) {
        return status;
    }
    std::vector<float> language;
    return resolve_language(*gm, run_params != nullptr ? run_params->language : nullptr, language);
}

// The language hint (run_params.language) is resolved once here and
// conditions the whole stream, as GigaAMStreaming.reset_state computes the
// embedding once; a new language needs a new stream.
transcribe_status stream_begin(transcribe_session *          session,
                               const transcribe_run_params * run_params,
                               const transcribe_stream_params * /*stream_params*/) {
    auto * gc = static_cast<GigaamSession *>(session);
    auto * gm = gc != nullptr ? static_cast<GigaamModel *>(gc->model) : nullptr;
    if (gm == nullptr || gm->plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    StreamContext geom{};
    if (auto status = stream_context(gm->hparams, geom); status != TRANSCRIBE_OK) {
        return status;
    }
    std::vector<float> language;
    if (auto status = resolve_language(*gm, run_params != nullptr ? run_params->language : nullptr, language);
        status != TRANSCRIBE_OK) {
        return status;
    }
    gc->stream          = GigaamStreamState{};
    gc->stream.language = std::move(language);
    gc->stream.mel.reset(gm->hparams.fe_num_mels);
    gc->stream.geom               = geom;
    gc->stream.active             = true;
    gc->stream_audio_input_us     = 0;
    gc->stream_audio_committed_us = 0;
    transcribe::debug::init();
    return stream_alloc_caches(gc, gm);
}

transcribe_status stream_feed(transcribe_session *       session,
                              const float *              pcm,
                              int                        n_samples,
                              transcribe_stream_update * update) {
    auto * gc = static_cast<GigaamSession *>(session);
    auto * gm = gc != nullptr ? static_cast<GigaamModel *>(gc->model) : nullptr;
    if (gm == nullptr || !gc->stream.active) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    gc->stream.samples_received += n_samples;
    if (auto status = stream_append_mel(gc, gm, pcm, n_samples); status != TRANSCRIBE_OK) {
        return status;
    }
    bool changed = false;
    if (auto status = stream_drain(gc, gm, /*final=*/false, changed); status != TRANSCRIBE_OK) {
        return status;
    }

    const int     frame_us        = gm->hparams.stream_frame_ms * 1000;
    const int64_t sr              = std::max(1, gm->hparams.fe_sample_rate);
    gc->stream_audio_input_us     = gc->stream.samples_received * 1000000 / sr;
    gc->stream_audio_committed_us = gc->stream.position * frame_us;
    if (update != nullptr) {
        update->result_changed     = changed;
        update->revision           = gc->stream_revision;
        update->input_received_ms  = gc->stream_audio_input_us / 1000;
        update->audio_committed_ms = gc->stream_audio_committed_us / 1000;
        update->buffered_ms        = (static_cast<int64_t>(gc->stream.mel.frames) * gm->mel.hop_length +
                                      static_cast<int64_t>(gc->stream.pcm_tail.size())) *
                                     1000 / sr;
    }
    return TRANSCRIBE_OK;
}

transcribe_status stream_finalize(transcribe_session * session, transcribe_stream_update * update) {
    auto * gc = static_cast<GigaamSession *>(session);
    auto * gm = gc != nullptr ? static_cast<GigaamModel *>(gc->model) : nullptr;
    if (gm == nullptr || !gc->stream.active) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    bool changed = false;
    if (auto status = stream_drain(gc, gm, /*final=*/true, changed); status != TRANSCRIBE_OK) {
        return status;
    }
    const int     frame_us        = gm->hparams.stream_frame_ms * 1000;
    const int64_t sr              = std::max(1, gm->hparams.fe_sample_rate);
    gc->stream_audio_input_us     = gc->stream.samples_received * 1000000 / sr;
    gc->stream_audio_committed_us = gc->stream.position * frame_us;
    if (update != nullptr) {
        update->result_changed     = true;
        update->revision           = gc->stream_revision;
        update->input_received_ms  = gc->stream_audio_input_us / 1000;
        update->audio_committed_ms = gc->stream_audio_committed_us / 1000;
        update->buffered_ms        = 0;
    }
    // The stream is finished; caches and buffers are only needed by the next
    // begin, which resets them. The text snapshot stays in the session.
    for (auto & cache : gc->stream.fe_cache) {
        std::vector<float>().swap(cache);
    }
    std::vector<GigaamStreamState::LayerCache>().swap(gc->stream.layers);
    std::vector<float>().swap(gc->stream.mel.data);
    gc->stream.mel = StreamMelBuffer{};
    std::vector<float>().swap(gc->stream.pcm_tail);
    std::vector<int>().swap(gc->stream.tokens);
    std::vector<int>().swap(gc->stream.frames);
    gc->stream.active = false;
    return TRANSCRIBE_OK;
}

void stream_reset(transcribe_session * session) {
    auto * gc = static_cast<GigaamSession *>(session);
    if (gc == nullptr) {
        return;
    }
    // Keep the allocations (the dispatcher's reset contract): clear, do not
    // release.
    auto & st           = gc->stream;
    st.active           = false;
    st.geom             = {};
    st.position         = 0;
    st.samples_received = 0;
    st.n_feeds          = 0;
    st.pcm_tail.clear();
    st.mel.start  = 0;
    st.mel.frames = 0;
    for (auto & cache : st.fe_cache) {
        cache.clear();
    }
    st.layers.clear();
    st.dec = RnntDecodeState{};
    st.tokens.clear();
    st.frames.clear();
    st.language.clear();
}

}  // namespace

const Arch arch = {
    /*.name             =*/"gigaam",
    /* .load_header      = */ load_header,
    /* .load_weights     = */ load_weights,
    /*.init_context     =*/init_context,
    /*.run              =*/run,
    /*.run_batch        =*/run_batch,
    /*.stream_validate  =*/stream_validate,
    /*.stream_begin     =*/stream_begin,
    /*.stream_feed      =*/stream_feed,
    /*.stream_finalize  =*/stream_finalize,
    /*.stream_reset     =*/stream_reset,
    /*.accepts_ext_kind =*/nullptr,
};

}  // namespace transcribe::gigaam
