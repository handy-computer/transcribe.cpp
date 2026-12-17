// arch/gigaam/language.cpp - GigaAM-Multilingual-v2 language hints. See
// language.h.

#include "language.h"

#include <algorithm>
#include <cctype>
#include <cstddef>

namespace transcribe::gigaam {

namespace {

std::string trim_lower(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b])) != 0) {
        ++b;
    }
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])) != 0) {
        --e;
    }
    std::string out = s.substr(b, e - b);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

}  // namespace

bool language_slot_weights(const std::vector<std::string> & codes, const char * hint, std::vector<float> & weights) {
    weights.assign(codes.size() + 1, 0.0f);
    const std::string tag = trim_lower(hint != nullptr ? std::string(hint) : std::string("auto"));
    // JSON lists and weighted dicts are Python-API forms; not accepted here.
    if (tag.empty() || tag.front() == '[' || tag.front() == '{') {
        return false;
    }
    // Split on '-' and keep the first occurrence of each raw part (the
    // reference builds a dict keyed by the split parts).
    std::vector<std::string> parts;
    size_t                   start = 0;
    while (true) {
        const size_t      dash = tag.find('-', start);
        const std::string part = tag.substr(start, dash == std::string::npos ? std::string::npos : dash - start);
        if (std::find(parts.begin(), parts.end(), part) == parts.end()) {
            parts.push_back(part);
        }
        if (dash == std::string::npos) {
            break;
        }
        start = dash + 1;
    }
    float total = 0.0f;
    for (const std::string & raw : parts) {
        std::string code = trim_lower(raw);
        if (code == "kz") {
            code = "kk";
        }
        size_t slot = 0;
        if (code != "auto") {
            const auto it = std::find(codes.begin(), codes.end(), code);
            if (code.empty() || it == codes.end()) {
                weights.assign(codes.size() + 1, 0.0f);
                return false;
            }
            slot = static_cast<size_t>(it - codes.begin()) + 1;
        }
        weights[slot] += 1.0f;
        total += 1.0f;
    }
    for (float & w : weights) {
        w /= total;
    }
    return true;
}

void language_embedding_mix(const std::vector<float> & table,
                            int                        dim,
                            const std::vector<float> & weights,
                            std::vector<float> &       out) {
    out.assign(static_cast<size_t>(std::max(dim, 0)), 0.0f);
    if (dim <= 0) {
        return;
    }
    const size_t rows = table.size() / static_cast<size_t>(dim);
    for (size_t s = 0; s < weights.size() && s < rows; ++s) {
        if (weights[s] == 0.0f) {
            continue;
        }
        const float * row = table.data() + s * static_cast<size_t>(dim);
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] += weights[s] * row[i];
        }
    }
}

}  // namespace transcribe::gigaam
