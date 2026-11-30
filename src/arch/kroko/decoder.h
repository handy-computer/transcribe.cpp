// arch/kroko/decoder.h - stateless RNN-T predictor, joiner, greedy decode.
#pragma once

#include "kroko.h"

#include <vector>

namespace transcribe::kroko {

// encoder_out [frames,512]. Returns token IDs (blank 0 excluded).
std::vector<int> greedy_decode(const Model &              m,
                               const std::vector<float> & enc,
                               long long                  frames,
                               Session &                  session,
                               bool                       dump);

}  // namespace transcribe::kroko
