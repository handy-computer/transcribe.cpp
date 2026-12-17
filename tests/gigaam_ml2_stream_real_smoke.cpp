// gigaam_ml2_stream_real_smoke.cpp - real-model golden parity for
// GigaAM-Multilingual-v2 streaming.
//
// Set TRANSCRIBE_GIGAAM_MULTILINGUAL_V2_GGUF to an F32 GigaAM-Multilingual-v2
// GGUF converted from the pinned checkpoint with its streaming config. The
// built-in expectations are the `e2e` ("formatted") head of the reference
// `gigaam.streaming.GigaAMStreaming` (salute-developers/GigaAM 323ca698,
// weights ai-sage/GigaAM-Multilingual-v2 c21483b5, fp32 CPU) on
// samples/jfk.wav, fed in 100 ms packets, at each future context and with the
// language hints nl, en, ru and auto. The test drives the same audio through
// the public stream API with 100 ms feeds and requires a byte-exact final
// text (an empty text is a real reference result: the model emits nothing
// for English audio under some wrong-language hints).
//
// TRANSCRIBE_GIGAAM_ML2_STREAM_CASES optionally names a case file written by
// scripts/gigaam_ml2_stream_cases.py from the reference outputs, for more
// clips. It also pins the text after every packet: lines
//   C <tab> wav path <tab> context ms <tab> language <tab> final text
//   T <tab> token ids <tab> encoder frames      (comma-separated, optional)
//   P <tab> packet index <tab> text published so far
// with \t, \n and \\ escaped.
//
// The expectations hold for the F32 conversion; quantized files may differ.

#include "transcribe.h"
#include "wav.h"

#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_TEST_SAMPLES_DIR
#    define TRANSCRIBE_TEST_SAMPLES_DIR "samples"
#endif

namespace {

int g_failures = 0;
int g_cases    = 0;

bool file_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

bool set_env(const char * name, const char * value) {
#if defined(_WIN32)
    return _putenv_s(name, value) == 0;
#else
    return ::setenv(name, value, 1) == 0;
#endif
}

struct Case {
    std::string              wav;
    std::string              context_ms;
    std::string              language;
    std::string              text;
    std::vector<std::string> packets;  // optional: text after each packet
    bool                     has_tokens = false;
    std::string              tokens;   // optional: e2e token ids, comma-separated
    std::string              frames;   // optional: their encoder frames
};

// GigaAMStreaming e2e text on samples/jfk.wav, 100 ms packets.
const char * const kJfk[][3] = {
    { "160", "nl",   ""                                                                                             },
    { "160", "en",
     "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."  },
    { "160", "ru",
     "Энд соу май феллоу американс, эск нот вот я кантри кен ду фо ю, ask what you can do for your country."        },
    { "160", "auto",
     "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country." },
    { "320", "nl",   ""                                                                                             },
    { "320", "en",
     "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."  },
    { "320", "ru",
     "Энд соу май феллоу американс, эск нот вот я кантри кен ду фор ю, ask what you can do for your country."       },
    { "320", "auto",
     "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."  },
    { "640", "nl",
     "And so my fellow Americans ask not what your country can do for you, ask what you can do for your country."   },
    { "640", "en",
     "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."  },
    { "640", "ru",
     "Энд соу май феллоу американс, эск нот вот кантри кен ду for you. Ask what you can do for your country."       },
    { "640", "auto",
     "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."  },
};

constexpr int kFeedSamples = 1600;  // 100 ms at 16 kHz, as the reference packets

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

bool load_cases(const char * path, std::vector<Case> & cases) {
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
        if (f[0] == "C" && f.size() == 5) {
            cases.push_back({ f[1], f[2], f[3], f[4], {}, false, {}, {} });
        } else if (f[0] == "T" && f.size() == 3 && !cases.empty()) {
            cases.back().has_tokens = true;
            cases.back().tokens     = f[1];
            cases.back().frames     = f[2];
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
    return true;
}

void run_case(transcribe_model * model, const Case & c, const std::vector<float> & pcm) {
    ++g_cases;
    const std::string tag = c.wav + " " + c.context_ms + " ms " + c.language;
    if (!set_env("TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS", c.context_ms.c_str())) {
        ++g_failures;
        return;
    }
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    transcribe_session * session = nullptr;
    if (transcribe_session_init(model, &sp, &session) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: session init\n", tag.c_str());
        ++g_failures;
        return;
    }
    transcribe_run_params    rp;
    transcribe_stream_params stream_params;
    transcribe_run_params_init(&rp);
    transcribe_stream_params_init(&stream_params);
    rp.language = c.language.c_str();
    if (const transcribe_status st = transcribe_stream_begin(session, &rp, &stream_params); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: begin: %s\n", tag.c_str(), transcribe_status_string(st));
        ++g_failures;
        transcribe_session_free(session);
        return;
    }
    size_t packet          = 0;
    int    packet_mismatch = 0;
    auto   check_packet    = [&](size_t idx) {
        if (idx >= c.packets.size()) {
            return;
        }
        const char *      t   = transcribe_full_text(session);
        const std::string got = t != nullptr ? t : "";
        if (got != c.packets[idx] && packet_mismatch++ == 0) {
            std::fprintf(stderr, "FAIL %s packet %zu:\n  got:  %s\n  want: %s\n", tag.c_str(), idx, got.c_str(),
                         c.packets[idx].c_str());
        }
    };
    for (size_t pos = 0; pos < pcm.size(); pos += kFeedSamples, ++packet) {
        const size_t             take = std::min<size_t>(kFeedSamples, pcm.size() - pos);
        transcribe_stream_update update;
        transcribe_stream_update_init(&update);
        if (const transcribe_status st =
                transcribe_stream_feed(session, pcm.data() + pos, static_cast<int>(take), &update);
            st != TRANSCRIBE_OK) {
            std::fprintf(stderr, "FAIL %s: feed: %s\n", tag.c_str(), transcribe_status_string(st));
            ++g_failures;
            break;
        }
        check_packet(packet);
    }
    transcribe_stream_update final_update;
    transcribe_stream_update_init(&final_update);
    if (transcribe_stream_finalize(session, &final_update) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL %s: finalize\n", tag.c_str());
        ++g_failures;
    }
    check_packet(packet);  // the reference's flush() is the last packet
    bool token_mismatch = false;
    if (c.has_tokens) {
        std::string tokens, frames;
        const int   n = transcribe_n_tokens(session);
        for (int i = 0; i < n; ++i) {
            transcribe_token tk;
            transcribe_token_init(&tk);
            transcribe_get_token(session, i, &tk);
            tokens += (i ? "," : "") + std::to_string(tk.id);
            frames += (i ? "," : "") + std::to_string(tk.t0_ms / 40);  // 40 ms encoder frames
        }
        if (tokens != c.tokens || frames != c.frames) {
            std::fprintf(stderr, "FAIL %s tokens/frames:\n  got:  [%s] [%s]\n  want: [%s] [%s]\n", tag.c_str(),
                         tokens.c_str(), frames.c_str(), c.tokens.c_str(), c.frames.c_str());
            token_mismatch = true;
        }
    }
    const char *      text = transcribe_full_text(session);
    const std::string got  = text != nullptr ? text : "";
    transcribe_session_free(session);
    if (token_mismatch) {
        ++g_failures;
    } else if (got != c.text) {
        std::fprintf(stderr, "FAIL %s:\n  got:  %s\n  want: %s\n", tag.c_str(), got.c_str(), c.text.c_str());
        ++g_failures;
    } else if (packet_mismatch > 0) {
        std::fprintf(stderr, "FAIL %s: %d packet texts differ (final text equal)\n", tag.c_str(), packet_mismatch);
        ++g_failures;
    } else {
        std::fprintf(stdout, "ok   %s\n", tag.c_str());
    }
}

}  // namespace

int main() {
    const char * model_env = std::getenv("TRANSCRIBE_GIGAAM_MULTILINGUAL_V2_GGUF");
    if (model_env == nullptr || model_env[0] == '\0' || !file_exists(model_env)) {
        std::fprintf(stderr, "gigaam_ml2_stream_real_smoke: TRANSCRIBE_GIGAAM_MULTILINGUAL_V2_GGUF unset; skipping\n");
        return 77;
    }
    std::vector<Case> cases;
    const std::string jfk = std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav";
    for (const auto & row : kJfk) {
        cases.push_back({ jfk, row[0], row[1], row[2], {}, false, {}, {} });
    }
    if (const char * extra = std::getenv("TRANSCRIBE_GIGAAM_ML2_STREAM_CASES"); extra != nullptr && extra[0] != '\0') {
        std::vector<Case> more;
        if (!load_cases(extra, more)) {
            std::fprintf(stderr, "gigaam_ml2_stream_real_smoke: cannot read %s\n", extra);
            return EXIT_FAILURE;
        }
        cases = std::move(more);  // the case file supersedes the built-in list
    }

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    transcribe_model * model = nullptr;
    if (const transcribe_status st = transcribe_model_load_file(model_env, &mp, &model); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "gigaam_ml2_stream_real_smoke: load failed: %s\n", transcribe_status_string(st));
        return EXIT_FAILURE;
    }
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    if (transcribe_model_get_capabilities(model, &caps) != TRANSCRIBE_OK || !caps.supports_streaming) {
        std::fprintf(stderr, "FAIL: the model does not advertise streaming\n");
        ++g_failures;
    }

    std::map<std::string, std::vector<float>> audio;
    for (const Case & c : cases) {
        auto it = audio.find(c.wav);
        if (it == audio.end()) {
            std::vector<float> pcm;
            std::string        err;
            if (!transcribe_cli::load_wav_mono_16k(c.wav, pcm, err) || pcm.empty()) {
                std::fprintf(stderr, "FAIL %s: %s\n", c.wav.c_str(), err.c_str());
                ++g_failures;
                continue;
            }
            it = audio.emplace(c.wav, std::move(pcm)).first;
        }
        run_case(model, c, it->second);
    }
    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_ml2_stream_real_smoke: %d failures in %d cases\n", g_failures, g_cases);
        return 1;
    }
    std::fprintf(stdout, "gigaam_ml2_stream_real_smoke: %d cases ok\n", g_cases);
    return 0;
}
