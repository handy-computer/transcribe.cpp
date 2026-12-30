// arch/tinyasr/capabilities.cpp - TinyASR capability defaults.
//
// Family-default capabilities applied before transcribe::read_capability_kv
// runs. KV present in the GGUF overrides; KV absent leaves the default in
// place. See arch/parakeet/capabilities.cpp for the long-form rationale.

#include "tinyasr.h"

namespace transcribe::tinyasr {

void apply_tinyasr_invariants(transcribe_model & model) {
    transcribe_capabilities & caps = model.caps;

    // TinyASR's frontend is a fixed 16 kHz, 80-bin Povey fbank. The offline
    // encoder accepts at most one 30 s window; streaming keeps a sliding
    // left-context window and finalizes with one full-context pass.
    caps.native_sample_rate       = kSampleRate;
    caps.supports_language_detect = false;
    caps.supports_translate       = false;
    caps.supports_streaming       = true;
    caps.max_timestamp_kind       = TRANSCRIBE_TIMESTAMPS_TOKEN;
    caps.max_audio_ms             = kMaxAudioMs;
    set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);
}

}  // namespace transcribe::tinyasr
