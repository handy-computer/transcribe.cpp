// arch/tinylid/tinylid.h - TinyLID spoken-language identification family
// (Whisper-tiny encoder + attention pooling + linear head, LANGID role).
//
// Ported from TinyASR's TinyLID implementation
// (https://github.com/dkaraush/tinyasr, Apache-2.0, pinned commit
// c2e03f26442ab2e4b9e14c3919a85eede2f86d84). The upstream TinyASR sources
// were also consulted while porting; this is not a clean-room implementation.
//
// INTERNAL to src/arch/tinylid/.

#pragma once

#include "transcribe-backend.h"
#include "transcribe-langid.h"
#include "transcribe-load-common.h"
#include "transcribe-mel.h"
#include "transcribe-model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace transcribe {
struct Arch;
}

namespace transcribe::tinylid {

struct HParams {
    // Front end (stt.frontend.*).
    int32_t     sample_rate = 0;
    int32_t     mel_n_fft   = 0;
    int32_t     mel_hop     = 0;
    int32_t     mel_win     = 0;
    int32_t     mel_n_mels  = 0;
    std::string mel_window;
    std::string mel_pad_mode;
    float       mel_log_floor = 0.0f;
    float       mel_top_db    = 0.0f;
    std::string mel_normalize;

    // Encoder (stt.tinylid.*).
    int32_t              d_model       = 0;
    int32_t              n_heads       = 0;
    int32_t              n_layers      = 0;
    int32_t              max_positions = 0;
    std::vector<int32_t> ffn_dims;

    // Set by load() from the label table.
    int32_t n_labels = 0;

    int32_t n_freq() const { return mel_n_fft / 2 + 1; }
};

struct LayerWeights {
    ggml_tensor * norm1_w = nullptr;
    ggml_tensor * norm1_b = nullptr;
    ggml_tensor * qkv_w   = nullptr;
    ggml_tensor * qkv_b   = nullptr;
    ggml_tensor * o_w     = nullptr;
    ggml_tensor * o_b     = nullptr;
    ggml_tensor * norm2_w = nullptr;
    ggml_tensor * norm2_b = nullptr;
    ggml_tensor * fc1_w   = nullptr;
    ggml_tensor * fc1_b   = nullptr;
    ggml_tensor * fc2_w   = nullptr;
    ggml_tensor * fc2_b   = nullptr;
};

struct Weights {
    ggml_tensor * conv1_w = nullptr;  // ne=[3, n_mels, d_model]
    ggml_tensor * conv1_b = nullptr;
    ggml_tensor * conv2_w = nullptr;  // ne=[3, d_model, d_model]
    ggml_tensor * conv2_b = nullptr;

    std::vector<LayerWeights> layers;

    ggml_tensor * norm_out_w  = nullptr;
    ggml_tensor * norm_out_b  = nullptr;
    ggml_tensor * pool_w      = nullptr;  // ne=[d_model, 1]
    ggml_tensor * pool_b      = nullptr;  // [1]
    ggml_tensor * pool_norm_w = nullptr;
    ggml_tensor * pool_norm_b = nullptr;
    ggml_tensor * head_w      = nullptr;  // ne=[d_model, n_labels]
    ggml_tensor * head_b      = nullptr;  // [n_labels]
};

struct Model final : public transcribe_model {
    HParams hparams;
    Weights weights;

    ggml_context *             ctx_meta = nullptr;
    load_common::WeightStorage weight_storage;
    BackendPlan                plan;

    LangidLabels                 labels;
    std::unique_ptr<MelFrontend> mel;

    Model() = default;
    ~Model() override;
};

struct Session final : public transcribe_langid_session {
    std::vector<float> mel_raw;  // [n_mels, frames], mel-major (MelFrontend)
    std::vector<float> mel_buf;  // [frames, n_mels], frame-major
    std::vector<float> pos;      // [t * d_model]
};

transcribe_status read_hparams(const gguf_context * gguf, HParams & hp);
transcribe_status build_weights(ggml_context * ctx_meta, const HParams & hp, Weights & w);

extern const Arch arch;

}  // namespace transcribe::tinylid
