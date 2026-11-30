// arch/kroko/encoder.h - Kroko non-causal Zipformer2 encoder.
#pragma once

#include "kroko.h"

#include <vector>

namespace transcribe::kroko {

// Input: fbank [T,80]. Output: encoder frames [T_out, 512].
std::vector<float> encode(const Model &              m,
                          const std::vector<float> & fbank,
                          int64_t &                  out_frames,
                          Session &                  session,
                          int                        threads);

}  // namespace transcribe::kroko
