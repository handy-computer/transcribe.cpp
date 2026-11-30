// arch/kroko/frontend.cpp - Kaldi Povey fbank used by Kroko Zipformer2.
// Portions adapted from audio.cpp (Copyright 2026 ShugoAI LLC).
// Modified for the pinned Kroko offline graph and transcribe.cpp.
// Licensed under Apache-2.0 for these portions. See LICENSE.audio.cpp.txt.

#include "frontend.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace transcribe::kroko {
namespace {

constexpr int64_t kSampleRate  = 16000;
constexpr int64_t kWindow      = 400;
constexpr int64_t kHop         = 160;
constexpr int64_t kNfft        = 512;
constexpr int64_t kBins        = kNfft / 2;
constexpr int64_t kMels        = 80;
constexpr float   kLowFreq     = 20.0F;
constexpr float   kHighFreq    = 7600.0F;
constexpr float   kPreemphasis = 0.97F;

inline double mel(double hz) {
    return 1127.0 * std::log(1.0 + hz / 700.0);
}

int64_t reflect_index(int64_t i, int64_t n) {
    while (i < 0 || i >= n) {
        i = i < 0 ? -i - 1 : 2 * n - 1 - i;
    }
    return i;
}

std::vector<float> povey_window() {
    std::vector<float> w(kWindow);
    for (int64_t i = 0; i < kWindow; ++i) {
        double hann = 0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * double(i) / double(kWindow - 1));
        w[i]        = float(std::pow(hann, 0.85));
    }
    return w;
}

struct SparseBank {
    int64_t start, end;
};

void mel_filterbank(std::vector<float> & dense, std::vector<SparseBank> & sparse) {
    const double low = mel(kLowFreq), high = mel(kHighFreq);
    const double delta = (high - low) / double(kMels + 1);
    dense.assign(size_t(kMels * kBins), 0.0F);
    sparse.resize(size_t(kMels));
    for (int64_t band = 0; band < kMels; ++band) {
        const double left   = low + double(band) * delta;
        const double center = low + double(band + 1) * delta;
        const double right  = low + double(band + 2) * delta;
        int64_t      first = kBins, last = 0;
        for (int64_t k = 0; k < kBins; ++k) {
            const double point = mel(double(k * kSampleRate) / double(kNfft));
            if (point > left && point < right) {
                double v = point <= center ? (point - left) / (center - left) : (right - point) / (right - center);
                dense[size_t(band * kBins + k)] = float(v);
                first                           = std::min(first, k);
                last                            = std::max(last, k + 1);
            }
        }
        sparse[size_t(band)] = { first, last };
    }
}

// Iterative radix-2 FFT (kNfft = 512). Replaces the naive DFT: the
// reference frontend computes the same magnitude spectrum.
void fft(std::vector<double> & re, std::vector<double> & im) {
    const int64_t n = (int64_t) re.size();
    for (int64_t i = 1, j = 0; i < n; ++i) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[size_t(i)], re[size_t(j)]);
            std::swap(im[size_t(i)], im[size_t(j)]);
        }
    }
    for (int64_t len = 2; len <= n; len <<= 1) {
        const double angle = -2.0 * 3.14159265358979323846 / double(len);
        const double wr = std::cos(angle), wi = std::sin(angle);
        for (int64_t i = 0; i < n; i += len) {
            double cr = 1.0, ci = 0.0;
            for (int64_t k = 0; k < len / 2; ++k) {
                const int64_t a = i + k, b = a + len / 2;
                const double  tr = cr * re[size_t(b)] - ci * im[size_t(b)];
                const double  ti = cr * im[size_t(b)] + ci * re[size_t(b)];
                re[size_t(b)]    = re[size_t(a)] - tr;
                im[size_t(b)]    = im[size_t(a)] - ti;
                re[size_t(a)] += tr;
                im[size_t(a)] += ti;
                const double ncr = cr * wr - ci * wi;
                ci               = cr * wi + ci * wr;
                cr               = ncr;
            }
        }
    }
}

void magnitude_spectrum(const std::vector<double> & frame, std::vector<double> & mag) {
    std::vector<double> re(frame.begin(), frame.end()), im(size_t(kNfft), 0.0);
    fft(re, im);
    mag.assign(size_t(kBins + 1), 0.0);
    for (int64_t k = 0; k <= kBins; ++k) {
        mag[size_t(k)] = re[size_t(k)] * re[size_t(k)] + im[size_t(k)] * im[size_t(k)];
    }
}

}  // namespace

std::vector<float> compute_fbank(const float * pcm, int64_t n_samples, int64_t & n_frames) {
    n_frames = (n_samples + kHop / 2) / kHop;
    std::vector<float> out(size_t(n_frames * kMels));
    if (n_frames <= 0) {
        return out;
    }

    const auto              window = povey_window();
    std::vector<float>      dense;
    std::vector<SparseBank> sparse;
    mel_filterbank(dense, sparse);
    std::vector<double> frame(size_t(kNfft), 0.0);
    std::vector<double> mag;

    for (int64_t f = 0; f < n_frames; ++f) {
        const int64_t start = f * kHop + kHop / 2 - kWindow / 2;
        double        mean  = 0.0;
        for (int64_t i = 0; i < kWindow; ++i) {
            mean += double(pcm[reflect_index(start + i, n_samples)]);
        }
        mean /= double(kWindow);
        double prev = 0.0;
        std::fill(frame.begin(), frame.end(), 0.0);
        for (int64_t i = 0; i < kWindow; ++i) {
            const double cur        = double(pcm[reflect_index(start + i, n_samples)]) - mean;
            const double emphasized = i == 0 ? cur - kPreemphasis * cur : cur - kPreemphasis * prev;
            prev                    = cur;
            frame[size_t(i)]        = emphasized * double(window[size_t(i)]);
        }
        magnitude_spectrum(frame, mag);
        for (int64_t band = 0; band < kMels; ++band) {
            double energy = 0.0;
            for (int64_t k = sparse[size_t(band)].start; k < sparse[size_t(band)].end; ++k) {
                energy += mag[size_t(k)] * double(dense[size_t(band * kBins + k)]);
            }
            out[size_t(f * kMels + band)] =
                float(std::log(std::max(energy, double(std::numeric_limits<float>::epsilon()))));
        }
    }
    return out;
}

}  // namespace transcribe::kroko
