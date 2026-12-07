// cohere_v2_text_check.cpp - request/response driver for the cohere_v2 text
// processing (src/arch/cohere_v2/text.{h,cpp}), checked against the
// reference by scripts/check_cohere_v2_text.py.
//
// Usage: cohere_v2_text_check <model.gguf> [requests.tsv]
//
// Reads one request per line (from the file, else stdin) and writes one
// response line per request to stdout. Fields are TAB-separated; text is the
// lowercase hex of its UTF-8 bytes (so any byte, TAB or newline survives),
// token ids are comma-separated decimals.
//
//   enc    <hex>                 -> ids                      TextProcessor::encode
//   norm   <hex>                 -> hex                      TextProcessor::normalize
//   dec    <ids>                 -> hex                      TextProcessor::decode
//   t2s    <ids>                 -> hex                      TextProcessor::tokens_to_string
//   ctc    <0|1> <lang> <hex>    -> hex                      normalize_ctc_text (keep_spaces, language)
//   map    <lang> <hex>          -> err n {hex:labels}*      TextProcessor::map_to_ctc_labels
//   cjs    <hex>                 -> 0|1                      is_chinese_or_japanese_script
//   strip  <hex>                 -> hex                      py_strip
//   nfkc   <hex>                 -> hex                      detail::nfkc
//   fold   <hex>                 -> hex                      detail::casefold
//   graph  <hex>                 -> byte offsets             detail::grapheme_boundaries
//   special <id>                 -> 0|1                      TextProcessor::is_special
//   bench  <iters> <hex>         -> n_ids us_per_encode      TextProcessor::encode timing
//   benchmap <iters> <lang> <hex> -> n_words us_per_call     TextProcessor::map_to_ctc_labels timing
//
// Built standalone (not a CMake target yet) with -DCOHERE_V2_TEXT_CHECK_STANDALONE,
// which provides the transcribe::log_msg the text code logs through.

#include "arch/cohere_v2/text.h"
#include "gguf.h"
#include "transcribe-log.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef COHERE_V2_TEXT_CHECK_STANDALONE
namespace transcribe {
void log_msg(transcribe_log_level, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
}
}  // namespace transcribe
#endif

namespace {

using transcribe::cohere_v2::TextProcessor;

std::string from_hex(const std::string & h) {
    std::string out;
    out.reserve(h.size() / 2);
    auto nib = [](char c) -> int {
        return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c - 'A' + 10;
    };
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        out.push_back(static_cast<char>(nib(h[i]) * 16 + nib(h[i + 1])));
    }
    return out;
}

std::string to_hex(const std::string & s) {
    static const char * digits = "0123456789abcdef";
    std::string         out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 15]);
    }
    return out;
}

std::vector<int32_t> parse_ids(const std::string & s) {
    std::vector<int32_t> ids;
    std::stringstream    ss(s);
    std::string          item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            ids.push_back(static_cast<int32_t>(std::stol(item)));
        }
    }
    return ids;
}

template <typename T> std::string join(const std::vector<T> & v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) {
            out += ',';
        }
        out += std::to_string(v[i]);
    }
    return out;
}

std::vector<std::string> split_tabs(const std::string & line) {
    std::vector<std::string> f;
    size_t                   start = 0;
    while (true) {
        const size_t t = line.find('\t', start);
        f.push_back(line.substr(start, t == std::string::npos ? std::string::npos : t - start));
        if (t == std::string::npos) {
            break;
        }
        start = t + 1;
    }
    return f;
}

std::string handle(const TextProcessor & tp, const std::vector<std::string> & f) {
    namespace cv2           = transcribe::cohere_v2;
    const std::string & op  = f[0];
    auto                arg = [&](size_t i) -> const std::string & {
        static const std::string empty;
        return i < f.size() ? f[i] : empty;
    };
    if (op == "enc") {
        return join(tp.encode(from_hex(arg(1))));
    }
    if (op == "norm") {
        return to_hex(tp.normalize(from_hex(arg(1))));
    }
    if (op == "dec" || op == "t2s") {
        const std::vector<int32_t> ids = parse_ids(arg(1));
        return to_hex(op == "dec" ? tp.decode(ids.data(), ids.size()) : tp.tokens_to_string(ids.data(), ids.size()));
    }
    if (op == "ctc") {
        return to_hex(cv2::normalize_ctc_text(from_hex(arg(3)), arg(1) == "1", arg(2)));
    }
    if (op == "map") {
        std::vector<cv2::CtcWord> words;
        bool                      err = false;
        tp.map_to_ctc_labels(from_hex(arg(2)), arg(1), words, err);
        std::string out = std::string(err ? "1" : "0") + "\t" + std::to_string(words.size());
        for (const auto & w : words) {
            out += "\t" + to_hex(w.text) + ":" + join(w.labels);
        }
        return out;
    }
    if (op == "cjs") {
        return cv2::is_chinese_or_japanese_script(from_hex(arg(1))) ? "1" : "0";
    }
    if (op == "strip") {
        return to_hex(cv2::py_strip(from_hex(arg(1))));
    }
    if (op == "nfkc") {
        return to_hex(cv2::detail::nfkc(from_hex(arg(1))));
    }
    if (op == "fold") {
        return to_hex(cv2::detail::casefold(from_hex(arg(1))));
    }
    if (op == "graph") {
        return join(cv2::detail::grapheme_boundaries(from_hex(arg(1))));
    }
    if (op == "special") {
        return tp.is_special(static_cast<int32_t>(std::stol(arg(1)))) ? "1" : "0";
    }
    if (op == "bench") {
        const int         iters = std::stoi(arg(1));
        const std::string text  = from_hex(arg(2));
        size_t            n_ids = tp.encode(text).size();  // warm-up
        const auto        t0    = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            n_ids = tp.encode(text).size();
        }
        const auto   t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        return std::to_string(n_ids) + "\t" + std::to_string(us);
    }
    if (op == "benchmap") {
        const int                 iters = std::stoi(arg(1));
        const std::string         text  = from_hex(arg(3));
        std::vector<cv2::CtcWord> words;
        bool                      err = false;
        tp.map_to_ctc_labels(text, arg(2), words, err);  // warm-up
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            tp.map_to_ctc_labels(text, arg(2), words, err);
        }
        const auto   t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        return std::to_string(words.size()) + "\t" + std::to_string(us);
    }
    return "ERROR unknown op " + op;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [requests.tsv]\n", argv[0]);
        return 2;
    }
    gguf_init_params params{};
    params.no_alloc     = true;
    params.ctx          = nullptr;
    gguf_context * gguf = gguf_init_from_file(argv[1], params);
    if (!gguf) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    TextProcessor tp;
    if (tp.load(gguf) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "TextProcessor::load failed\n");
        gguf_free(gguf);
        return 1;
    }
    gguf_free(gguf);

    std::ifstream  file;
    std::istream * in = &std::cin;
    if (argc >= 3) {
        file.open(argv[2], std::ios::binary);
        if (!file) {
            std::fprintf(stderr, "cannot read %s\n", argv[2]);
            return 1;
        }
        in = &file;
    }
    std::string line;
    std::string out;
    while (std::getline(*in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        out += handle(tp, split_tabs(line));
        out += '\n';
    }
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
