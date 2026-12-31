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
constexpr int k_eou_id = 12;

constexpr bool is_text_token(int id) {
    return id >= 3 && id != k_eou_id;
}

struct DecoderState {
    int                  dim        = 0;
    int                  joiner_dim = 0;
    std::vector<float>   hidden;
    std::vector<float>   cell;
    std::vector<float>   projected;
    std::vector<float>   gates;
    std::vector<float>   recurrent;
    std::vector<float>   prediction;
    std::vector<int32_t> history;
    int                  last_token   = 0;
    int                  skip         = 0;
    bool                 started      = false;
    bool                 dumped_probe = false;  // set once debug probes belong to an earlier segment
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

// Greedy TDT on [frames, encoder_width] host floats. IDs include the
// end-of-utterance marker, which participates in prediction but is omitted
// from display. Parallel batch workers pass a null session to skip abort
// polling and dumps.
transcribe_status decode(const Weights &        w,
                         const float *          encoded,
                         int                    frames,
                         int                    language,
                         transcribe_session *   session,
                         std::vector<int32_t> & ids);

std::string render(const Tokenizer & tokenizer, const std::vector<int32_t> & ids);

}  // namespace transcribe::tinyasr
