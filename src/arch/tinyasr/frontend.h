#pragma once

#include "weights.h"

#include <vector>

namespace transcribe::tinyasr {

// Mono 16 kHz PCM -> T rows of 80 log-mel bins. Returns T.
int compute_fbank(const float * samples, int n_samples, std::vector<float> & mel);

// The streaming stem consumes chunk*2 mel frames plus 13 frames of lookahead
// (7 for subsampling and 6 for the ConvNeXt kernel).
inline int chunk_mels(int chunk) {
    return 2 * (chunk + 3) + 7;
}

// The stem needs 7 extra mel frames, plus 3 frames of ConvNeXt lookahead at half rate.
constexpr int k_subsample_cache = 19 * 3 * 128;

struct SubsampleCache {
    ggml_tensor * input  = nullptr;
    ggml_tensor * output = nullptr;
};

// Offline: [80, T] -> [encoder_dim[0], (T - 7) / 2] before language conditioning. Requires T >= 9.
// Streaming: [80, chunk_mels(chunk)] -> [encoder_dim[0], chunk]. Start with a zero cache.
ggml_tensor * subsample(ggml_context * ctx, const Weights & w, ggml_tensor * mel, SubsampleCache * cache = nullptr);

}  // namespace transcribe::tinyasr
