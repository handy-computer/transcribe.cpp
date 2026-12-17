// arch/gigaam/stream_caps.cpp - streaming capability guard and context preset
// selection. See stream_caps.h.

#include "stream_caps.h"

#include <algorithm>
#include <cstdlib>

namespace transcribe::gigaam {

bool stream_needs_ml2_graph(const GigaamHParams & hp) {
    return hp.zap_swish || !hp.language_codes.empty();
}

bool stream_graph_supported(const GigaamHParams & hp, int32_t runtime_version) {
    if (!stream_needs_ml2_graph(hp)) {
        return true;
    }
    // A Multilingual-v2 GGUF without the version KV (e.g. one written by a
    // converter that predates it) still needs the first graph version.
    const int32_t required = std::max<int32_t>(1, hp.stream_ml2_graph_version);
    return required <= runtime_version;
}

bool stream_capability(const GigaamHParams & hp, bool capability_kv, int32_t runtime_version) {
    if (!stream_needs_ml2_graph(hp)) {
        return capability_kv;
    }
    return hp.has_streaming() && (capability_kv || hp.stream_ml2_graph_version > 0) &&
           stream_graph_supported(hp, runtime_version);
}

size_t stream_context_index(const GigaamHParams & hp, const char * requested) {
    const auto & futures = hp.stream_future_context_ms;
    size_t       best    = 0;
    for (size_t i = 1; i < futures.size(); ++i) {
        if (futures[i] < futures[best]) {
            best = i;
        }
    }
    if (hp.stream_default_context_ms > 0) {
        for (size_t i = 0; i < futures.size(); ++i) {
            if (futures[i] == hp.stream_default_context_ms) {
                best = i;
                break;
            }
        }
    }
    if (requested != nullptr && requested[0] != '\0') {
        const long want = std::strtol(requested, nullptr, 10);
        for (size_t i = 0; i < futures.size(); ++i) {
            if (futures[i] == want) {
                return i;
            }
        }
    }
    return best;
}

}  // namespace transcribe::gigaam
