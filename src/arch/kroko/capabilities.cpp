// arch/kroko/capabilities.cpp - Kroko XL EN offline capability defaults.
#include "kroko.h"

namespace transcribe::kroko {

void apply_family_invariants(transcribe_model & model) {
    transcribe_capabilities & caps = model.caps;

    caps.native_sample_rate       = 16000;
    caps.supports_language_detect = false;
    caps.supports_translate       = false;
    caps.supports_streaming       = false;
    caps.max_timestamp_kind       = TRANSCRIBE_TIMESTAMPS_NONE;
    caps.max_audio_ms             = k_max_audio_ms;

    transcribe::set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);
}

}  // namespace transcribe::kroko
