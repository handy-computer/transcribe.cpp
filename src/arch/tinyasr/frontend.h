#pragma once

#include "weights.h"

#include <vector>

namespace transcribe::tinyasr {

// Mono 16 kHz PCM -> T rows of 80 log-mel bins. Returns T.
int compute_fbank(const float * samples, int n_samples, std::vector<float> & mel);

// The stem needs 7 extra mel frames, plus 3 frames of ConvNeXt lookahead at half rate.
constexpr int k_chunk_mels      = 2 * (k_chunk + 3) + 7;
constexpr int k_subsample_cache = 19 * 3 * 128;

struct SubsampleCache {
    ggml_tensor * input  = nullptr;
    ggml_tensor * output = nullptr;
};

// Offline: [80, T] -> [192, (T - 7) / 2] before language conditioning. Requires T >= 9.
// Streaming: [80, k_chunk_mels] -> [192, k_chunk]. Start with a zero cache.
ggml_tensor * subsample(ggml_context * ctx, const Weights & w, ggml_tensor * mel, SubsampleCache * cache = nullptr);

}  // namespace transcribe::tinyasr
