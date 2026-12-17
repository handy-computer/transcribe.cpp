// gigaam_ml2_stream_tiny.cpp - GigaAM-Multilingual-v2 streaming against the
// reference on a tiny random-weight model (runs in CI, no model download).
//
// tests/fixtures/gigaam_ml2_tiny/ holds a 4-layer Multilingual-v2-shaped
// Zapformer with random weights (stages 1,2,1 with downsampling 1,2,1 and
// conv kernels 5,3,5, swish, FiLM after layers 1 and 3, late fusion), its
// clip and the expectations of the reference gigaam.streaming.GigaAMStreaming
// (salute-developers/GigaAM 323ca698) at every future context, all from
// pantafive/gigaam-swift-fixtures (MIT); scripts/make_gigaam_ml2_tiny_fixture.py
// rebuilds them and README.md there records the provenance.
//
// For each context (160 / 320 / 640 ms) the clip is fed through the public
// stream API in the reference's packets (2400 samples) with language "auto";
// the test requires the exact e2e token ids, their encoder frames, the text
// published after every packet (flush() is the finalize) and the final text.
//
// The fixtures were recorded with word_timestamps=True, in which mode
// GigaAMStreaming publishes a word only once the next word has started (or
// at flush()): its text after a packet is full_text minus the last,
// possibly unfinished, word. The per-packet check compares that; the
// final text is compared whole. (The real-model test pins the plain
// per-packet deltas, recorded without word timestamps.)

#include "transcribe.h"
#include "wav.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_GIGAAM_ML2_TINY_DIR
#    define TRANSCRIBE_GIGAAM_ML2_TINY_DIR "tests/fixtures/gigaam_ml2_tiny"
#endif

namespace {

struct Case {
    std::string              context_ms;
    int                      packet_samples = 0;
    std::string              language;
    std::string              tokens;  // comma-separated ids
    std::string              frames;  // comma-separated encoder frames
    std::string              text;
    std::vector<std::string> packets;
};

std::string unescape(const std::string & s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[++i];
            out.push_back(c == 't' ? '\t' : c == 'n' ? '\n' : c);
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

std::vector<std::string> split_tabs(const std::string & line) {
    std::vector<std::string> f;
    size_t                   start = 0;
    while (true) {
        const size_t tab = line.find('\t', start);
        f.push_back(unescape(line.substr(start, tab == std::string::npos ? std::string::npos : tab - start)));
        if (tab == std::string::npos) {
            return f;
        }
        start = tab + 1;
    }
}

bool load_cases(const std::string & path, std::vector<Case> & cases) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const auto f = split_tabs(line);
        if (f[0] == "C" && f.size() == 7) {
            Case c;
            c.context_ms     = f[1];
            c.packet_samples = std::atoi(f[2].c_str());
            c.language       = f[3];
            c.tokens         = f[4];
            c.frames         = f[5];
            c.text           = f[6];
            cases.push_back(std::move(c));
        } else if (f[0] == "P" && f.size() == 3 && !cases.empty()) {
            const size_t idx = static_cast<size_t>(std::strtoul(f[1].c_str(), nullptr, 10));
            auto &       p   = cases.back().packets;
            if (p.size() <= idx) {
                p.resize(idx + 1);
            }
            p[idx] = f[2];
        } else {
            std::fprintf(stderr, "bad case line: %s\n", line.c_str());
            return false;
        }
    }
    return !cases.empty();
}

bool set_env(const char * name, const char * value) {
#if defined(_WIN32)
    return _putenv_s(name, value) == 0;
#else
    return ::setenv(name, value, 1) == 0;
#endif
}

int run_case(transcribe_model * model, const Case & c, const std::vector<float> & pcm) {
    const std::string tag = c.context_ms + " ms " + c.language;
    if (!set_env("TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS", c.context_ms.c_str())) {
        return 1;
    }
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads                 = 2;
    transcribe_session * session = nullptr;
    if (transcribe_session_init(model, &sp, &session) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: session init\n", tag.c_str());
        return 1;
    }
    int                      failures = 0;
    transcribe_run_params    rp;
    transcribe_stream_params stream_params;
    transcribe_run_params_init(&rp);
    transcribe_stream_params_init(&stream_params);
    rp.language = c.language.c_str();
    if (const transcribe_status st = transcribe_stream_begin(session, &rp, &stream_params); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: begin: %s\n", tag.c_str(), transcribe_status_string(st));
        transcribe_session_free(session);
        return 1;
    }
    // Text up to (not including) the last word: words start with a space.
    auto finished_words = [](const std::string & t) {
        const size_t cut = t.rfind(' ');
        return cut == std::string::npos ? std::string() : t.substr(0, cut);
    };
    auto check_packet = [&](size_t idx, bool final) {
        if (idx >= c.packets.size()) {
            std::fprintf(stderr, "FAIL %s: no expectation for packet %zu\n", tag.c_str(), idx);
            ++failures;
            return;
        }
        const char *      t   = transcribe_full_text(session);
        const std::string full = t != nullptr ? t : "";
        const std::string got  = final ? full : finished_words(full);
        if (got != c.packets[idx]) {
            std::fprintf(stderr, "FAIL %s packet %zu:\n  got:  %s\n  want: %s\n", tag.c_str(), idx, got.c_str(),
                         c.packets[idx].c_str());
            ++failures;
        }
    };
    const size_t step   = static_cast<size_t>(c.packet_samples);
    size_t       packet = 0;
    for (size_t pos = 0; pos < pcm.size(); pos += step, ++packet) {
        const size_t             take = std::min(step, pcm.size() - pos);
        transcribe_stream_update update;
        transcribe_stream_update_init(&update);
        if (transcribe_stream_feed(session, pcm.data() + pos, static_cast<int>(take), &update) != TRANSCRIBE_OK) {
            std::fprintf(stderr, "FAIL %s: feed\n", tag.c_str());
            transcribe_session_free(session);
            return failures + 1;
        }
        check_packet(packet, false);
    }
    transcribe_stream_update final_update;
    transcribe_stream_update_init(&final_update);
    if (transcribe_stream_finalize(session, &final_update) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: finalize\n", tag.c_str());
        ++failures;
    }
    check_packet(packet, true);
    if (packet + 1 != c.packets.size()) {
        std::fprintf(stderr, "FAIL %s: %zu packets fed, %zu expected\n", tag.c_str(), packet + 1, c.packets.size());
        ++failures;
    }

    std::string tokens, frames;
    const int   n = transcribe_n_tokens(session);
    for (int i = 0; i < n; ++i) {
        transcribe_token tk;
        transcribe_token_init(&tk);
        if (transcribe_get_token(session, i, &tk) != TRANSCRIBE_OK || tk.text == nullptr) {
            ++failures;
            continue;
        }
        tokens += (i ? "," : "") + std::to_string(tk.id);
        frames += (i ? "," : "") + std::to_string(tk.t0_ms / 40);  // 40 ms encoder frames
    }
    if (tokens != c.tokens || frames != c.frames) {
        std::fprintf(stderr, "FAIL %s tokens/frames:\n  got:  [%s] [%s]\n  want: [%s] [%s]\n", tag.c_str(),
                     tokens.c_str(), frames.c_str(), c.tokens.c_str(), c.frames.c_str());
        ++failures;
    }
    const char *      text = transcribe_full_text(session);
    const std::string got  = text != nullptr ? text : "";
    if (got != c.text) {
        std::fprintf(stderr, "FAIL %s final:\n  got:  %s\n  want: %s\n", tag.c_str(), got.c_str(), c.text.c_str());
        ++failures;
    }
    transcribe_session_free(session);
    if (failures == 0) {
        std::fprintf(stdout, "ok   %s: %d tokens, %zu packets\n", tag.c_str(), n, packet + 1);
    }
    return failures;
}

}  // namespace

int main() {
    const std::string dir = TRANSCRIBE_GIGAAM_ML2_TINY_DIR;
    std::vector<Case> cases;
    if (!load_cases(dir + "/stream_expected.tsv", cases)) {
        std::fprintf(stderr, "gigaam_ml2_stream_tiny: cannot read %s/stream_expected.tsv\n", dir.c_str());
        return EXIT_FAILURE;
    }
    std::vector<float> pcm;
    std::string        err;
    if (!transcribe_cli::load_wav_mono_16k(dir + "/ru-short.wav", pcm, err) || pcm.empty()) {
        std::fprintf(stderr, "gigaam_ml2_stream_tiny: %s\n", err.c_str());
        return EXIT_FAILURE;
    }
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                 = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model   = nullptr;
    const std::string  gguf    = dir + "/gigaam-ml2-tiny-e2e-F32.gguf";
    if (const transcribe_status st = transcribe_model_load_file(gguf.c_str(), &mp, &model); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "gigaam_ml2_stream_tiny: load %s: %s\n", gguf.c_str(), transcribe_status_string(st));
        return EXIT_FAILURE;
    }
    int                     failures = 0;
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    if (transcribe_model_get_capabilities(model, &caps) != TRANSCRIBE_OK || !caps.supports_streaming) {
        std::fprintf(stderr, "FAIL: the tiny model does not advertise streaming\n");
        ++failures;
    }
    for (const Case & c : cases) {
        failures += run_case(model, c, pcm);
    }
    transcribe_model_free(model);
    if (failures != 0) {
        std::fprintf(stderr, "gigaam_ml2_stream_tiny: %d failures\n", failures);
        return 1;
    }
    std::fprintf(stdout, "gigaam_ml2_stream_tiny: %zu contexts ok\n", cases.size());
    return 0;
}
