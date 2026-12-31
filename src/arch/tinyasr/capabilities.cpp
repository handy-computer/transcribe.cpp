#include "tinyasr.h"

namespace transcribe::tinyasr {

void apply_family_invariants(transcribe_model & model) {
    model.caps.native_sample_rate = 16000;
    // One full-context pass is bounded by k_full_context_max_ms (quadratic
    // attention, ~30 s training window). Longer input is cut at pauses into
    // pieces decoded the same way, so there is no input limit
    // (max_audio_ms == 0, as in the other long-form families).
    model.caps.max_audio_ms       = 0;
    model.caps.max_timestamp_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;
    set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);
    set_feature(&model, TRANSCRIBE_FEATURE_LONG_FORM, true);
}

}  // namespace transcribe::tinyasr
