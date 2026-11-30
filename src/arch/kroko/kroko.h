// arch/kroko/kroko.h - Kroko Zipformer2/RNN-T internal model types.
#pragma once

#include "transcribe-load-common.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace transcribe::kroko {

struct HParams {
    int32_t                  n_stacks           = 6;
    int32_t                  n_layers           = 19;
    int32_t                  encoder_out_dim    = 512;
    int32_t                  subsampling_factor = 4;
    int32_t                  predictor_context  = 2;
    int32_t                  vocab_size         = 1000;
    int32_t                  joiner_dim         = 512;
    std::vector<int32_t>     encoder_dims;
    std::vector<int32_t>     num_encoder_layers;
    std::vector<int32_t>     cnn_module_kernels;
    std::vector<std::string> layer_prefixes;  // stack/layer ordered (19)
};

struct Tensor {
    std::array<int64_t, 4> ne;
    const float *          values = nullptr;
    size_t                 count  = 0;
    ggml_type              type   = GGML_TYPE_F32;
    ggml_tensor *          tensor = nullptr;
    std::vector<float>     host;

    const float & operator[](size_t index) const { return host.empty() ? values[index] : host[index]; }

    size_t size() const { return count; }
};

using Weights = std::unordered_map<std::string, Tensor>;

struct Model final : transcribe_model {
    Tokenizer                  tok;
    HParams                    hp;
    bool                       synthetic = false;
    Weights                    w;
    ggml_context *             ctx_meta = nullptr;
    BackendPlan                plan;
    load_common::WeightStorage weight_storage;

    ~Model() override;

    const transcribe::Tokenizer * tokenizer() const override { return &tok; }
};

// The highest-rate stack retains four square attention-score matrices.
constexpr int64_t k_max_audio_ms = 60000;

struct Session final : transcribe_session {};

extern const Arch arch;

void apply_family_invariants(transcribe_model & m);

}  // namespace transcribe::kroko
