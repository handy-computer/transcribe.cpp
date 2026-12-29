#include "tinyasr.h"

namespace transcribe::tinyasr {

void apply_family_invariants(transcribe_model & model) {
    model.caps.native_sample_rate = 16000;
    // Full-context attention allocates quadratic score matrices. Bound
    // scratch per utterance at 1750 subsampled frames (30 s training
    // window plus 5 s of headroom for untrimmed recordings).
    model.caps.max_audio_ms       = 35000;
    model.caps.max_timestamp_kind = TRANSCRIBE_TIMESTAMPS_NONE;
    set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);
}

}  // namespace transcribe::tinyasr
