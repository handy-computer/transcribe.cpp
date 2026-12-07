// Standalone driver for the cohere_v2 word-timestamp numerics
// (src/arch/cohere_v2/align.cpp), fed by scripts/check_cohere_v2_align.py.
// Not registered in CMake; the script builds it with clang++:
//
//   clang++ -std=c++17 -O2 -I src tests/cohere_v2_align_check.cpp \
//       src/arch/cohere_v2/align.cpp -o build/cohere_v2_align_check/align_check
//   align_check <requests.bin> <responses.bin>
//
// The request file is a sequence of little-endian records, each an int32 kind
// then its payload; one response record per request, in order:
//
//   1 forced_align: i32 T, C, L, blank; i32 targets[L]; f32 log_probs[T*C]
//     -> i32 ok; ok: i32 path[T], f32 scores[T] (log_probs at the path)
//   2 log_softmax:  i32 rows, cols; f32 x[rows*cols] -> f32 y[rows*cols]
//   3 log_sigmoid:  i32 n; f32 x[n] -> f32 y[n]
//   4 place_word_boundaries: i32 n_positions, n_words, window, min_duration;
//     f64 penalty; f64 start[n_positions], end[n_positions];
//     i32 anchors[2*n_words] -> i32 ok; ok: i32 boundaries[2*n_words]
//   5 align_row: i32 n_ctc_total, n_classes, blank, n_mel_valid, subsampling,
//     window, min_duration, label_error; f64 penalty; i32 n_words, per word
//     (i32 len, bytes text, i32 n, i32 labels[n]); then the CTC logits and
//     the boundary logits, each as (i32 len, bytes path of a raw f32 file) or,
//     with len 0, inline f32 [n_ctc_total*n_classes] / [n_mel_valid*2]
//     -> i32 len, bytes error; i32 n, i32 frame_labels[n], f32 frame_scores[n];
//        i32 n, (i32 label, start, end)[n] token spans; i32 n, (i32, i32)[n]
//        anchors; i32 n, per word (i32 len, bytes text, i32 start, end)
//   6 sleef: i32 op (0 expf, 1 logf, 2 log1pf), i32 n; f32 x[n] -> f32 y[n]
//
// Exit status 0 when every record was processed (results are judged by the
// script), 1 on malformed input.

#include "arch/cohere_v2/align.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace cv2 = transcribe::cohere_v2;

namespace {

struct Reader {
    FILE * f  = nullptr;
    bool   ok = true;

    template <typename T> T get() {
        T v{};
        if (ok && std::fread(&v, sizeof(T), 1, f) != 1) {
            ok = false;
        }
        return v;
    }

    template <typename T> std::vector<T> get_n(size_t n) {
        std::vector<T> v(n);
        if (ok && n > 0 && std::fread(v.data(), sizeof(T), n, f) != n) {
            ok = false;
        }
        return v;
    }

    std::string get_str() {
        const int32_t n = get<int32_t>();
        if (!ok || n < 0) {
            ok = false;
            return {};
        }
        std::vector<char> b = get_n<char>(static_cast<size_t>(n));
        return std::string(b.begin(), b.end());
    }

    // (i32 len, path) of a raw f32 file, or inline floats when len == 0.
    std::vector<float> get_floats(size_t n) {
        const int32_t len = get<int32_t>();
        if (!ok || len < 0) {
            ok = false;
            return {};
        }
        if (len == 0) {
            return get_n<float>(n);
        }
        std::vector<char> b = get_n<char>(static_cast<size_t>(len));
        if (!ok) {
            return {};
        }
        const std::string  path(b.begin(), b.end());
        FILE *             g = std::fopen(path.c_str(), "rb");
        std::vector<float> v(n);
        if (g == nullptr || std::fread(v.data(), sizeof(float), n, g) != n) {
            std::fprintf(stderr, "cannot read %zu floats from %s\n", n, path.c_str());
            ok = false;
        }
        if (g != nullptr) {
            std::fclose(g);
        }
        return v;
    }
};

struct Writer {
    FILE * f = nullptr;

    template <typename T> void put(T v) { std::fwrite(&v, sizeof(T), 1, f); }

    template <typename T> void put_n(const T * p, size_t n) {
        if (n > 0) {
            std::fwrite(p, sizeof(T), n, f);
        }
    }

    void put_str(const std::string & s) {
        put<int32_t>(static_cast<int32_t>(s.size()));
        put_n(s.data(), s.size());
    }
};

bool do_forced_align(Reader & in, Writer & out) {
    const int32_t T     = in.get<int32_t>();
    const int32_t C     = in.get<int32_t>();
    const int32_t L     = in.get<int32_t>();
    const int32_t blank = in.get<int32_t>();
    if (!in.ok || T < 0 || C < 0 || L < 0) {
        return false;
    }
    const std::vector<int32_t> targets = in.get_n<int32_t>(static_cast<size_t>(L));
    const std::vector<float>   lp      = in.get_n<float>(static_cast<size_t>(T) * C);
    if (!in.ok) {
        return false;
    }
    std::vector<int32_t> path;
    const bool           ok = cv2::detail::forced_align(lp.data(), T, C, targets.data(), L, blank, path);
    out.put<int32_t>(ok ? 1 : 0);
    if (ok) {
        std::vector<float> scores(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            scores[t] = lp[static_cast<size_t>(t) * C + path[t]];
        }
        out.put_n(path.data(), path.size());
        out.put_n(scores.data(), scores.size());
    }
    return true;
}

bool do_log_softmax(Reader & in, Writer & out) {
    const int32_t rows = in.get<int32_t>();
    const int32_t cols = in.get<int32_t>();
    if (!in.ok || rows < 0 || cols < 0) {
        return false;
    }
    const std::vector<float> x = in.get_n<float>(static_cast<size_t>(rows) * cols);
    if (!in.ok) {
        return false;
    }
    std::vector<float> y(x.size());
    cv2::detail::log_softmax_rows(x.data(), rows, cols, y.data());
    out.put_n(y.data(), y.size());
    return true;
}

bool do_log_sigmoid(Reader & in, Writer & out) {
    const int32_t n = in.get<int32_t>();
    if (!in.ok || n < 0) {
        return false;
    }
    const std::vector<float> x = in.get_n<float>(static_cast<size_t>(n));
    if (!in.ok) {
        return false;
    }
    std::vector<float> y(x.size());
    cv2::detail::log_sigmoid(x.data(), x.size(), y.data());
    out.put_n(y.data(), y.size());
    return true;
}

bool do_sleef(Reader & in, Writer & out) {
    const int32_t op = in.get<int32_t>();
    const int32_t n  = in.get<int32_t>();
    if (!in.ok || n < 0 || op < 0 || op > 2) {
        return false;
    }
    const std::vector<float> x = in.get_n<float>(static_cast<size_t>(n));
    if (!in.ok) {
        return false;
    }
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = op == 0 ? cv2::detail::sleef_expf(x[i]) :
               op == 1 ? cv2::detail::sleef_logf(x[i]) :
                         cv2::detail::sleef_log1pf(x[i]);
    }
    out.put_n(y.data(), y.size());
    return true;
}

bool do_place(Reader & in, Writer & out) {
    const int32_t n_pos   = in.get<int32_t>();
    const int32_t n_words = in.get<int32_t>();
    const int32_t window  = in.get<int32_t>();
    const int32_t min_dur = in.get<int32_t>();
    const double  penalty = in.get<double>();
    if (!in.ok || n_pos < 0 || n_words < 0) {
        return false;
    }
    const std::vector<double>  st = in.get_n<double>(static_cast<size_t>(n_pos));
    const std::vector<double>  en = in.get_n<double>(static_cast<size_t>(n_pos));
    const std::vector<int32_t> an = in.get_n<int32_t>(2 * static_cast<size_t>(n_words));
    if (!in.ok) {
        return false;
    }
    std::vector<std::pair<int, int>> anchors;
    for (int w = 0; w < n_words; ++w) {
        anchors.emplace_back(an[2 * w], an[2 * w + 1]);
    }
    std::vector<std::pair<int, int>> bounds;
    const bool                       ok =
        cv2::detail::place_word_boundaries(st.data(), en.data(), n_pos, anchors, window, penalty, min_dur, bounds);
    out.put<int32_t>(ok ? 1 : 0);
    if (ok) {
        for (const auto & b : bounds) {
            out.put<int32_t>(b.first);
            out.put<int32_t>(b.second);
        }
    }
    return true;
}

bool do_row(Reader & in, Writer & out, double & seconds) {
    const int32_t    n_ctc       = in.get<int32_t>();
    const int32_t    n_classes   = in.get<int32_t>();
    const int32_t    blank       = in.get<int32_t>();
    const int32_t    n_mel_valid = in.get<int32_t>();
    cv2::AlignParams params;
    params.subsampling_factor  = in.get<int32_t>();
    params.window_frames       = in.get<int32_t>();
    params.min_duration_frames = in.get<int32_t>();
    const bool label_error     = in.get<int32_t>() != 0;
    params.penalty             = in.get<double>();
    const int32_t n_words      = in.get<int32_t>();
    if (!in.ok || n_ctc < 0 || n_classes < 0 || n_mel_valid < 0 || n_words < 0) {
        return false;
    }
    std::vector<cv2::CtcWord> words(static_cast<size_t>(n_words));
    for (auto & w : words) {
        w.text          = in.get_str();
        const int32_t n = in.get<int32_t>();
        if (!in.ok || n < 0) {
            return false;
        }
        w.labels = in.get_n<int32_t>(static_cast<size_t>(n));
    }
    const std::vector<float> ctc = in.get_floats(static_cast<size_t>(n_ctc) * n_classes);
    const std::vector<float> wbh = in.get_floats(static_cast<size_t>(n_mel_valid) * 2);
    if (!in.ok) {
        return false;
    }
    const auto             t0 = std::chrono::steady_clock::now();
    const cv2::AlignOutput r  = cv2::align_row(words, label_error, ctc.empty() ? nullptr : ctc.data(), n_ctc, n_classes,
                                               blank, wbh.empty() ? nullptr : wbh.data(), n_mel_valid, params);
    seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    out.put_str(r.error);
    out.put<int32_t>(static_cast<int32_t>(r.frame_labels.size()));
    out.put_n(r.frame_labels.data(), r.frame_labels.size());
    out.put_n(r.frame_scores.data(), r.frame_scores.size());
    out.put<int32_t>(static_cast<int32_t>(r.token_spans.size()));
    for (const auto & s : r.token_spans) {
        out.put<int32_t>(s.label);
        out.put<int32_t>(s.start);
        out.put<int32_t>(s.end);
    }
    out.put<int32_t>(static_cast<int32_t>(r.anchors.size()));
    for (const auto & a : r.anchors) {
        out.put<int32_t>(a.first);
        out.put<int32_t>(a.second);
    }
    out.put<int32_t>(static_cast<int32_t>(r.words.size()));
    for (const auto & w : r.words) {
        out.put_str(w.text);
        out.put<int32_t>(w.start_frame);
        out.put<int32_t>(w.end_frame);
    }
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <requests.bin> <responses.bin>\n", argv[0]);
        return 2;
    }
    Reader in;
    Writer out;
    in.f  = std::fopen(argv[1], "rb");
    out.f = std::fopen(argv[2], "wb");
    if (in.f == nullptr || out.f == nullptr) {
        std::fprintf(stderr, "cannot open %s or %s\n", argv[1], argv[2]);
        return 2;
    }
    int    n_records   = 0;
    double row_seconds = 0.0;
    int    n_rows      = 0;
    bool   good        = true;
    for (;;) {
        int32_t kind = 0;
        if (std::fread(&kind, sizeof(kind), 1, in.f) != 1) {
            break;
        }
        bool ok = false;
        switch (kind) {
            case 1:
                ok = do_forced_align(in, out);
                break;
            case 2:
                ok = do_log_softmax(in, out);
                break;
            case 3:
                ok = do_log_sigmoid(in, out);
                break;
            case 4:
                ok = do_place(in, out);
                break;
            case 5:
                ok = do_row(in, out, row_seconds);
                ++n_rows;
                break;
            case 6:
                ok = do_sleef(in, out);
                break;
            default:
                std::fprintf(stderr, "unknown record kind %d\n", kind);
                break;
        }
        if (!ok) {
            std::fprintf(stderr, "malformed record %d (kind %d)\n", n_records, kind);
            good = false;
            break;
        }
        ++n_records;
    }
    std::fclose(in.f);
    std::fclose(out.f);
    std::fprintf(stderr, "processed %d records (%d align_row, %.1f ms in align_row)\n", n_records, n_rows,
                 row_seconds * 1e3);
    return good ? 0 : 1;
}
