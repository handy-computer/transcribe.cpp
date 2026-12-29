#pragma once

#include "weights.h"

#include <vector>

namespace transcribe::tinyasr {

// Shared by the convolutional subsampler and Zipformer layers.
ggml_tensor * swoosh_l(ggml_context * ctx, ggml_tensor * x);
ggml_tensor * swoosh_r(ggml_context * ctx, ggml_tensor * x);
ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, ggml_tensor * log_scale);

struct EncoderInputs {
    ggml_tensor * positions             = nullptr;
    ggml_tensor * stacks[k_stage_count] = {};
    ggml_tensor * masks[k_stage_count]  = {};

    struct Cache {
        ggml_tensor * previous;
        ggml_tensor * joined;
    };

    std::vector<Cache> cache;
};

struct EncoderState {
    // Time-major K, nonlinear value, V1, Conv1, V2, Conv2 for each layer.
    std::vector<std::vector<float>> cache;
    int                             left = 0;
};

// Language-conditioned [192, S] -> [512, ceil(S/2)] in ggml dimension order.
// Streaming feeds complete chunks, reusing the graph and updating state after each run.
ggml_tensor * encode(ggml_context *  ctx,
                     const Weights & w,
                     ggml_tensor *   x,
                     EncoderInputs & inputs,
                     bool            streaming = false);
void          set_encoder_inputs(const EncoderInputs & inputs, const EncoderState * state = nullptr);
void          get_encoder_state(const EncoderInputs & inputs, EncoderState & state);

}  // namespace transcribe::tinyasr
