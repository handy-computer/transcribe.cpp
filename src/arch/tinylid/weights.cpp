// arch/tinylid/weights.cpp - read_hparams + build_weights.
//
// Ported from TinyASR's TinyLID implementation
// (https://github.com/dkaraush/tinyasr, Apache-2.0, pinned commit
// c2e03f26442ab2e4b9e14c3919a85eede2f86d84). The upstream TinyASR sources
// were also consulted while porting; this is not a clean-room implementation.

#include "ggml.h"
#include "gguf.h"
#include "tinylid.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-weights-util.h"

#include <string>
#include <vector>

namespace transcribe::tinylid {

namespace {

constexpr const char * kTag = "tinylid";

using transcribe::weights::find_tensor;

#define GET_F32(slot, name, ...)                                                                    \
    do {                                                                                            \
        ggml_tensor * _t = find_tensor(ctx_meta, (name), { GGML_TYPE_F32 }, { __VA_ARGS__ }, kTag); \
        if (_t == nullptr) {                                                                        \
            return TRANSCRIBE_ERR_GGUF;                                                             \
        }                                                                                           \
        (slot) = _t;                                                                                \
    } while (0)

#define GET_CONV(slot, name, ...)                                                                                 \
    do {                                                                                                          \
        ggml_tensor * _t = find_tensor(ctx_meta, (name), { TRANSCRIBE_QUANT_CONV_TYPES }, { __VA_ARGS__ }, kTag); \
        if (_t == nullptr) {                                                                                      \
            return TRANSCRIBE_ERR_GGUF;                                                                           \
        }                                                                                                         \
        (slot) = _t;                                                                                              \
    } while (0)

#define GET_LIN(slot, name, ...)                                                                                    \
    do {                                                                                                            \
        ggml_tensor * _t = find_tensor(ctx_meta, (name), { TRANSCRIBE_QUANT_LINEAR_TYPES }, { __VA_ARGS__ }, kTag); \
        if (_t == nullptr) {                                                                                        \
            return TRANSCRIBE_ERR_GGUF;                                                                             \
        }                                                                                                           \
        (slot) = _t;                                                                                                \
    } while (0)

}  // namespace

transcribe_status read_hparams(const gguf_context * gguf, HParams & hp) {
    if (gguf == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

#define REQ(expr)                             \
    do {                                      \
        const transcribe_status _st = (expr); \
        if (_st != TRANSCRIBE_OK) {           \
            return _st;                       \
        }                                     \
    } while (0)

    REQ(read_required_u32_kv(gguf, "stt.frontend.sample_rate", kTag, hp.sample_rate));
    REQ(read_required_u32_kv(gguf, "stt.frontend.n_fft", kTag, hp.mel_n_fft));
    REQ(read_required_u32_kv(gguf, "stt.frontend.hop_length", kTag, hp.mel_hop));
    REQ(read_required_u32_kv(gguf, "stt.frontend.win_length", kTag, hp.mel_win));
    REQ(read_required_u32_kv(gguf, "stt.frontend.num_mels", kTag, hp.mel_n_mels));
    REQ(read_required_string_kv(gguf, "stt.frontend.window", kTag, hp.mel_window));
    REQ(read_required_string_kv(gguf, "stt.frontend.pad_mode", kTag, hp.mel_pad_mode));
    REQ(read_required_f32_kv(gguf, "stt.frontend.log_clamp_min", kTag, hp.mel_log_floor));
    REQ(read_required_f32_kv(gguf, "stt.frontend.top_db", kTag, hp.mel_top_db));
    REQ(read_required_string_kv(gguf, "stt.frontend.normalize", kTag, hp.mel_normalize));

    REQ(read_required_u32_kv(gguf, "stt.tinylid.d_model", kTag, hp.d_model));
    REQ(read_required_u32_kv(gguf, "stt.tinylid.n_heads", kTag, hp.n_heads));
    REQ(read_required_u32_kv(gguf, "stt.tinylid.n_layers", kTag, hp.n_layers));
    REQ(read_required_u32_kv(gguf, "stt.tinylid.max_positions", kTag, hp.max_positions));
    if (read_int32_array_kv(gguf, "stt.tinylid.ffn_dims", hp.ffn_dims) != KvResult::Ok) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: stt.tinylid.ffn_dims missing or not an int32 array", kTag);
        return TRANSCRIBE_ERR_GGUF;
    }
#undef REQ

    if (hp.sample_rate != 16000 || hp.mel_n_fft != 400 || hp.mel_hop != 160 || hp.mel_win != 400) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "%s: TinyLID requires 16 kHz / 400-point / hop 160 front end (got rate=%d n_fft=%d hop=%d win=%d)",
                kTag, hp.sample_rate, hp.mel_n_fft, hp.mel_hop, hp.mel_win);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (hp.mel_n_mels <= 0 || hp.d_model <= 0 || hp.n_heads <= 0 || hp.n_layers <= 0 || hp.max_positions <= 0 ||
        hp.d_model % hp.n_heads != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "%s: invalid geometry (n_mels=%d d_model=%d n_heads=%d n_layers=%d max_positions=%d)", kTag,
                hp.mel_n_mels, hp.d_model, hp.n_heads, hp.n_layers, hp.max_positions);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (static_cast<int32_t>(hp.ffn_dims.size()) != hp.n_layers) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: ffn_dims has %zu entries, expected %d", kTag, hp.ffn_dims.size(),
                hp.n_layers);
        return TRANSCRIBE_ERR_GGUF;
    }
    for (const int32_t f : hp.ffn_dims) {
        if (f <= 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: ffn_dims must be positive", kTag);
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    if (hp.mel_window != "hann_periodic" || hp.mel_pad_mode != "reflect" || hp.mel_normalize != "per_utterance") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: unsupported front end (window=%s pad_mode=%s normalize=%s)", kTag,
                hp.mel_window.c_str(), hp.mel_pad_mode.c_str(), hp.mel_normalize.c_str());
        return TRANSCRIBE_ERR_GGUF;
    }
    return TRANSCRIBE_OK;
}

transcribe_status build_weights(ggml_context * ctx_meta, const HParams & hp, Weights & w) {
    if (ctx_meta == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const int64_t d      = hp.d_model;
    const int64_t n_mels = hp.mel_n_mels;
    const int64_t n_lab  = hp.n_labels;

    GET_CONV(w.conv1_w, "enc.conv.0.weight", 3, n_mels, d);
    GET_F32(w.conv1_b, "enc.conv.0.bias", d);
    GET_CONV(w.conv2_w, "enc.conv.1.weight", 3, d, d);
    GET_F32(w.conv2_b, "enc.conv.1.bias", d);

    w.layers.resize(static_cast<size_t>(hp.n_layers));
    for (int i = 0; i < hp.n_layers; ++i) {
        LayerWeights &    l = w.layers[static_cast<size_t>(i)];
        const std::string p = "enc.layers." + std::to_string(i);
        const int64_t     f = hp.ffn_dims[static_cast<size_t>(i)];
        GET_F32(l.norm1_w, (p + ".norm1.weight").c_str(), d);
        GET_F32(l.norm1_b, (p + ".norm1.bias").c_str(), d);
        GET_LIN(l.qkv_w, (p + ".qkv.weight").c_str(), d, 3 * d);
        GET_F32(l.qkv_b, (p + ".qkv.bias").c_str(), 3 * d);
        GET_LIN(l.o_w, (p + ".o.weight").c_str(), d, d);
        GET_F32(l.o_b, (p + ".o.bias").c_str(), d);
        GET_F32(l.norm2_w, (p + ".norm2.weight").c_str(), d);
        GET_F32(l.norm2_b, (p + ".norm2.bias").c_str(), d);
        GET_LIN(l.fc1_w, (p + ".fc1.weight").c_str(), d, f);
        GET_F32(l.fc1_b, (p + ".fc1.bias").c_str(), f);
        GET_LIN(l.fc2_w, (p + ".fc2.weight").c_str(), f, d);
        GET_F32(l.fc2_b, (p + ".fc2.bias").c_str(), d);
    }

    GET_F32(w.norm_out_w, "enc.norm_out.weight", d);
    GET_F32(w.norm_out_b, "enc.norm_out.bias", d);
    GET_F32(w.pool_w, "enc.pool.weight", d);
    GET_F32(w.pool_b, "enc.pool.bias", 1);
    GET_F32(w.pool_norm_w, "enc.pool_norm.weight", d);
    GET_F32(w.pool_norm_b, "enc.pool_norm.bias", d);
    GET_LIN(w.head_w, "enc.head.weight", d, n_lab);
    GET_F32(w.head_b, "enc.head.bias", n_lab);
    return TRANSCRIBE_OK;
}

#undef GET_F32
#undef GET_CONV
#undef GET_LIN

}  // namespace transcribe::tinylid
