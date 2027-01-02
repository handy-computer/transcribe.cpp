#pragma once

#include "transcribe.h"

#include <cstdint>
#include <string>
#include <vector>

namespace transcribe {
class Tokenizer;
}

namespace transcribe::tinyasr {

struct Weights;

// v5tok uses the old double-quote slot as an end-of-utterance marker.
constexpr bool is_text_token(int id) {
    constexpr int eou = 12;
    return id >= 3 && id != eou;
}

struct DecoderState {
    static constexpr int dim            = 512;
    float                hidden[dim]    = {};
    float                cell[dim]      = {};
    float                projected[dim] = {};
    int                  last_token     = 0;
    int                  skip           = 0;
    bool                 started        = false;
};

// Consume only newly encoded frames. Append emissions to ids, carrying both
// the predictor and any part of the last duration beyond the chunk boundary.
transcribe_status decode_chunk(const Weights &        w,
                               const float *          encoded,
                               int                    frames,
                               int                    language,
                               transcribe_session *   session,
                               DecoderState &         state,
                               std::vector<int32_t> & ids);

// Greedy TDT on [frames, 512] host floats. IDs include the end-of-utterance
// marker, which participates in prediction but is omitted from display.
// Parallel batch workers pass a null session to skip abort polling and dumps.
transcribe_status decode(const Weights &        w,
                         const float *          encoded,
                         int                    frames,
                         int                    language,
                         transcribe_session *   session,
                         std::vector<int32_t> & ids);

std::string render(const Tokenizer & tokenizer, const std::vector<int32_t> & ids);

}  // namespace transcribe::tinyasr
