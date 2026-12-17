// arch/gigaam/stream_caps.h - which GigaAM GGUFs this runtime may stream, and
// with which context preset.
//
// GigaAM-v4 and GigaAM-Multilingual-v2 share the streaming geometry
// (stt.gigaam.streaming.*), but Multilingual-v2 also needs swish activations,
// FiLM and late language fusion inside the chunked encoder. A runtime whose
// streaming graph lacks those would stream such a model and return wrong text
// without any error, so a language-conditioned or swish GGUF streams only when
// the runtime implements the graph version the file asks for
// (stt.gigaam.streaming.ml2_graph_version; absent means 1).

#pragma once

#include "weights.h"

#include <cstddef>
#include <cstdint>

namespace transcribe::gigaam {

// Multilingual-v2 streaming graph version this runtime implements. 0 would
// mean the chunked encoder lacks swish, FiLM or late fusion (Multilingual-v2
// GGUFs then stay offline). 1: build_zapformer_stream_encoder runs the
// Multilingual-v2 graph (SwishR/SwishL, FiLM, late fusion, the ds=2 conv
// stage) with the language embedding from run_params.language.
inline constexpr int32_t kMl2StreamGraphVersion = 1;

// True for GGUFs whose streaming needs the Multilingual-v2 graph: language
// conditioning or swish activations.
bool stream_needs_ml2_graph(const GigaamHParams & hp);

// True when the runtime's streaming graph can run this model. Always true for
// GGUFs that do not need the Multilingual-v2 graph.
bool stream_graph_supported(const GigaamHParams & hp, int32_t runtime_version = kMl2StreamGraphVersion);

// caps.supports_streaming for a loaded GGUF. `capability_kv` is what
// stt.capability.streaming said (or the family default). GigaAM-v4 keeps it
// unchanged. A Multilingual-v2 GGUF streams only with the streaming hparams,
// a streaming claim (stt.capability.streaming=true, or the graph-version KV
// the converter writes with stt.capability.streaming=false so that runtimes
// without this guard keep the file offline) and a supported graph.
bool stream_capability(const GigaamHParams & hp,
                       bool                  capability_kv,
                       int32_t               runtime_version = kMl2StreamGraphVersion);

// Index into hp.stream_future_context_ms of the preset to stream with.
// `requested` (TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS) wins when it names an
// advertised preset; otherwise the GGUF default (default_context_ms), else
// the smallest preset. hp.has_streaming() must hold.
size_t stream_context_index(const GigaamHParams & hp, const char * requested);

}  // namespace transcribe::gigaam
