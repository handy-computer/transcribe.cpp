// kaldi_fbank_unit.cpp - lhotse mode of the shared Kaldi fbank: frame count,
// thread-count independence, and agreement of compute_range() with compute().

#include "transcribe-kaldi-fbank.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

constexpr int kMels = 80;
constexpr int kWin  = 400;
constexpr int kHop  = 160;
constexpr int kPad  = (kWin - kHop) / 2;

transcribe::KaldiFbankParams params(bool lhotse) {
    transcribe::KaldiFbankParams p;
    p.n_mels          = kMels;
    p.sample_rate     = 16000;
    p.win_length      = kWin;
    p.hop_length      = kHop;
    p.lfr_m           = 1;
    p.lfr_n           = 1;
    p.d_input         = kMels;
    p.upscale_samples = false;
    p.lhotse          = lhotse;
    return p;
}

// Deterministic noise in [-0.5, 0.5).
std::vector<float> noise(size_t n) {
    std::vector<float> pcm(n);
    uint32_t           state = 1;
    for (float & v : pcm) {
        state = state * 1664525u + 1013904223u;
        v     = static_cast<float>(state >> 8) / 16777216.0f - 0.5f;
    }
    return pcm;
}

}  // namespace

int main() {
    const transcribe::KaldiFbankFrontend fbank(params(true));
    const std::vector<float>             pcm = noise(16037);

    std::vector<float> full;
    std::vector<float> threaded;
    const int          frames = fbank.compute(pcm.data(), pcm.size(), full);
    CHECK(frames == static_cast<int>((pcm.size() + kHop / 2) / kHop));
    CHECK(full.size() == static_cast<size_t>(frames) * kMels);
    CHECK(fbank.compute(pcm.data(), pcm.size(), threaded, 7) == frames);
    CHECK(threaded == full);

    // Stream the clip in uneven packets, dropping samples no later frame reads.
    std::vector<float> streamed;
    const int          complete = static_cast<int>((pcm.size() - (kWin - kPad)) / kHop) + 1;
    for (int begin = 0, step = 1; begin < complete; begin += step, step = step % 9 + 1) {
        const int          end  = std::min(complete, begin + step);
        const int64_t      base = std::max(0, begin * kHop - kPad);
        const size_t       stop = static_cast<size_t>((end - 1) * kHop - kPad + kWin);
        std::vector<float> rows;
        CHECK(fbank.compute_range(pcm.data() + base, base, stop - static_cast<size_t>(base), begin, end, 2, rows) ==
              end - begin);
        streamed.insert(streamed.end(), rows.begin(), rows.end());
        // One sample short on either side is refused, not read out of bounds.
        CHECK(fbank.compute_range(pcm.data() + base, base, stop - static_cast<size_t>(base) - 1, begin, end, 1, rows) ==
              0);
        if (base > 0) {
            CHECK(fbank.compute_range(pcm.data() + base + 1, base + 1, stop - static_cast<size_t>(base) - 1, begin, end,
                                      1, rows) == 0);
        }
    }
    CHECK(streamed.size() == static_cast<size_t>(complete) * kMels);
    CHECK(std::equal(streamed.begin(), streamed.end(), full.begin()));

    // Mirroring is explicit: writing one hop of mirrored samples around the
    // clip shifts the rows by one and leaves both edge rows unchanged.
    std::vector<float> mirrored(pcm.begin(), pcm.begin() + kHop);
    std::reverse(mirrored.begin(), mirrored.end());
    mirrored.insert(mirrored.end(), pcm.begin(), pcm.end());
    mirrored.insert(mirrored.end(), pcm.rbegin(), pcm.rbegin() + kHop);
    std::vector<float> shifted;
    CHECK(fbank.compute(mirrored.data(), mirrored.size(), shifted) == frames + 2);
    CHECK(shifted.size() >= full.size() + kMels && std::equal(full.begin(), full.end(), shifted.begin() + kMels));

    // Snip-edges framing has no streaming range.
    const transcribe::KaldiFbankFrontend snip(params(false));
    std::vector<float>                   rows;
    CHECK(snip.compute(pcm.data(), pcm.size(), rows) == static_cast<int>((pcm.size() - kWin) / kHop) + 1);
    CHECK(snip.compute_range(pcm.data(), 0, pcm.size(), 0, 1, 1, rows) == 0);

    if (failures == 0) {
        std::printf("kaldi_fbank_unit: ok\n");
    }
    return failures == 0 ? 0 : 1;
}
