// arch/tinyasr/fbank.cpp - TinyASR frontend: 80-bin log-mel fbank.
//
// Mirrors audio.cpp's zipformer_fbank: Kaldi snip_edges=false framing,
// mean removal + 0.97 pre-emphasis, Povey window, 512-point FFT, 20..7600 Hz
// triangular mel filters (1127*ln(1+hz/700)), log(max(energy, FLT_EPSILON)).
//
// Ported from audio.cpp's TinyASR implementation
// (https://github.com/0xShug0/audio.cpp, Copyright 2026 ShugoAI LLC,
// Apache-2.0). The upstream TinyASR sources were also consulted while
// porting; this is not a clean-room implementation.

#include "tinyasr.h"
#include "transcribe-batch-util.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

namespace transcribe::tinyasr {
namespace {

constexpr int   kWindow      = 400;
constexpr int   kHop         = 160;
constexpr int   kNfft        = 512;
constexpr int   kBins        = kNfft / 2;
constexpr int   kBands       = 80;
constexpr float kLowFreq     = 20.0f;
constexpr float kHighFreq    = 7600.0f;
constexpr float kPreemphasis = 0.97f;

int64_t reflect_index(int64_t index, int64_t size) {
    while (index < 0 || index >= size) {
        index = index < 0 ? -index - 1 : 2 * size - 1 - index;
    }
    return index;
}

float mel_scale(float hz) {
    return 1127.0f * std::log(1.0f + hz / 700.0f);
}

struct Filterbank {
    std::vector<float> weights;  // [kMels, kBins]

    Filterbank() : weights(static_cast<size_t>(kBands * kBins), 0.0f) {
        const float low   = mel_scale(kLowFreq);
        const float high  = mel_scale(kHighFreq);
        const float delta = (high - low) / static_cast<float>(kBands + 1);
        for (int band = 0; band < kBands; ++band) {
            const float left   = low + static_cast<float>(band) * delta;
            const float center = low + static_cast<float>(band + 1) * delta;
            const float right  = low + static_cast<float>(band + 2) * delta;
            for (int bin = 0; bin < kBins; ++bin) {
                const float point = mel_scale(static_cast<float>(bin * kSampleRate) / static_cast<float>(kNfft));
                if (point > left && point < right) {
                    weights[static_cast<size_t>(band * kBins + bin)] =
                        point <= center ? (point - left) / (center - left) : (right - point) / (right - center);
                }
            }
        }
    }
};

const Filterbank & filterbank() {
    static const Filterbank bank;
    return bank;
}

std::vector<float> povey_window() {
    std::vector<float> window(kWindow);
    for (int i = 0; i < kWindow; ++i) {
        const float hann               = 0.5f - 0.5f * std::cos(2.0f * 3.14159265358979323846f * static_cast<float>(i) /
                                                                static_cast<float>(kWindow - 1));
        window[static_cast<size_t>(i)] = std::pow(hann, 0.85f);
    }
    return window;
}

void fft_radix2(std::complex<double> * data, int n) {
    // Bit-reversal permutation.
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double               angle = -2.0 * 3.14159265358979323846 / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(angle), std::sin(angle));
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (int j = 0; j < len / 2; ++j) {
                const std::complex<double> u = data[i + j];
                const std::complex<double> v = data[i + j + len / 2] * w;
                data[i + j]                  = u + v;
                data[i + j + len / 2]        = u - v;
                w *= wlen;
            }
        }
    }
}

}  // namespace

void tinyasr_fbank(const float * pcm, size_t n_samples, int n_threads, std::vector<float> & out, int & frames) {
    frames = static_cast<int>((static_cast<int64_t>(n_samples) + kHop / 2) / kHop);
    out.assign(static_cast<size_t>(frames) * kBands, 0.0f);
    if (n_samples == 0) {
        return;
    }
    const std::vector<float> window  = povey_window();
    const Filterbank &       bank    = filterbank();
    const int64_t            samples = static_cast<int64_t>(n_samples);
    // Frames are independent, so the host frontend scales with the session's
    // CPU thread count; each worker owns its FFT scratch and output rows.
    const int                workers =
        std::max(1, std::min(n_threads > 0 ? n_threads : transcribe::default_n_threads(/*cap=*/8), frames));
    const int per = (frames + workers - 1) / workers;
    transcribe::run_on_threads(workers, [&](int tid) {
        std::vector<std::complex<double>> fft(kNfft);
        std::vector<float>                power(kBins);
        const int                         begin = tid * per;
        const int                         end   = std::min(frames, begin + per);
        for (int frame = begin; frame < end; ++frame) {
            const int64_t start = static_cast<int64_t>(frame) * kHop + kHop / 2 - kWindow / 2;
            float         mean  = 0.0f;
            for (int i = 0; i < kWindow; ++i) {
                mean += pcm[reflect_index(start + i, samples)];
            }
            mean /= static_cast<float>(kWindow);
            float previous = 0.0f;
            std::fill(fft.begin(), fft.end(), std::complex<double>(0.0, 0.0));
            for (int i = 0; i < kWindow; ++i) {
                const float current    = pcm[reflect_index(start + i, samples)] - mean;
                const float emphasized = i == 0 ? current - kPreemphasis * current : current - kPreemphasis * previous;
                previous               = current;
                fft[static_cast<size_t>(i)] =
                    std::complex<double>(static_cast<double>(emphasized * window[static_cast<size_t>(i)]), 0.0);
            }
            fft_radix2(fft.data(), kNfft);
            for (int bin = 0; bin < kBins; ++bin) {
                const double re                 = fft[static_cast<size_t>(bin)].real();
                const double im                 = fft[static_cast<size_t>(bin)].imag();
                power[static_cast<size_t>(bin)] = static_cast<float>(re * re + im * im);
            }
            float * row = out.data() + static_cast<size_t>(frame) * kBands;
            for (int band = 0; band < kBands; ++band) {
                const float * weights = bank.weights.data() + static_cast<size_t>(band) * kBins;
                float         energy  = 0.0f;
                for (int bin = 0; bin < kBins; ++bin) {
                    energy += power[static_cast<size_t>(bin)] * weights[bin];
                }
                row[band] = std::log(std::max(energy, std::numeric_limits<float>::epsilon()));
            }
        }
    });
}

}  // namespace transcribe::tinyasr
