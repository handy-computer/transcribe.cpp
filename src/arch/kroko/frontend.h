// arch/kroko/frontend.h - Kaldi Povey fbank, 80 mels, 16 kHz.
#pragma once

#include <cstdint>
#include <vector>

namespace transcribe::kroko {

std::vector<float> compute_fbank(const float * pcm, int64_t n_samples, int64_t & n_frames);

}  // namespace transcribe::kroko
