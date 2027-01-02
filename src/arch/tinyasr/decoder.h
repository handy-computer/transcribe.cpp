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

// Encoder frames are 40 ms apart (25 Hz) in both architectures.
constexpr int k_frame_ms = 40;

// Where greedy search emitted a token: the emitting frame, extended by the
// predicted duration (one frame for packs without a duration head).
struct TokenTime {
    int64_t t0_ms = 0;
    int64_t t1_ms = 0;
};

// A duration can run past the decoded audio, and stream finalization decodes
// padded silence. Keep times inside the audio that ends at end_ms.
inline void clamp_times(std::vector<TokenTime> & times, int64_t end_ms) {
    for (auto & t : times) {
        t.t0_ms = t.t0_ms < end_ms ? t.t0_ms : end_ms;
        t.t1_ms = t.t1_ms < end_ms ? t.t1_ms : end_ms;
    }
}

struct DecoderState {
    int64_t              time_ms    = 0;  // audio time of the next chunk's first frame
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

// Consume only newly encoded frames. Append emissions to ids and times, carrying
// the predictor and any part of the last duration beyond the chunk boundary.
transcribe_status decode_chunk(const Weights &          w,
                               const float *            encoded,
                               int                      frames,
                               int                      language,
                               transcribe_session *     session,
                               DecoderState &           state,
                               std::vector<int32_t> &   ids,
                               std::vector<TokenTime> & times);

// Greedy TDT on [frames, encoder_width] host floats. IDs include the
// end-of-utterance marker, which participates in prediction but is omitted
// from display. Parallel batch workers pass a null session to skip abort
// polling and dumps. beam_width > 0 selects the EXPERIMENTAL beam search of
// beam.h instead (no dumps); 0 is greedy.
transcribe_status decode(const Weights &          w,
                         const float *            encoded,
                         int                      frames,
                         int                      language,
                         transcribe_session *     session,
                         int64_t                  offset_ms,
                         std::vector<int32_t> &   ids,
                         std::vector<TokenTime> & times,
                         int                      beam_width = 0);

std::string render(const Tokenizer & tokenizer, const std::vector<int32_t> & ids);

}  // namespace transcribe::tinyasr
