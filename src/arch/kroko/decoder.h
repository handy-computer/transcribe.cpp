// arch/kroko/decoder.h - RNN-T predictor/joiner and decode modes.
#pragma once

#include "kroko.h"
#include "transcribe-phrase-boost.h"

#include <vector>

namespace transcribe::kroko {

enum class DecodeMode {
    Greedy,
    ModifiedBeam,
    PrefixBeam,
};

struct DecodeOptions {
    DecodeMode                      mode    = DecodeMode::Greedy;
    int                             beam    = 4;
    int                             nbest   = 1;
    float                           boost   = 2.0F;
    const transcribe::PhraseBoost * phrases = nullptr;
};

struct DecodeResult {
    std::vector<int>              tokens;
    std::vector<std::vector<int>> nbest;
    std::vector<float>            confidences;
};

// Input: encoder output [frames,512]. Blank 0 and unknown 2 are excluded
// from emitted token IDs.
DecodeResult decode(const Model &              m,
                    const std::vector<float> & enc,
                    long long                  frames,
                    Session &                  session,
                    const DecodeOptions &      options,
                    bool                       dump);

}  // namespace transcribe::kroko
