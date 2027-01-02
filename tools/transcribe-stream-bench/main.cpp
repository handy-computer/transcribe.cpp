// transcribe-stream-bench - streaming latency / throughput measurement.
//
// Developer-loop tool. Loads a model once, then streams each WAV through the
// public stream API in fixed packets (default 100 ms, the size a live
// microphone callback delivers) and writes one JSON object per WAV (JSON
// Lines) with the final text, tokens and frames, per-chunk compute times,
// RTF, first-partial and final latency, and memory.
//
// Pacing:
//   --pace realtime  packet k (audio [k*P, (k+1)*P)) is fed no earlier than
//                    (k+1)*P after the stream start, as a microphone delivers
//                    it; latencies are wall clock. A slow chunk delays later
//                    packets (they queue), as in a live app.
//   --pace fast      packets are fed back to back. Latencies are simulated:
//                    a virtual clock replays the measured feed durations on
//                    the realtime packet schedule (one worker, FIFO), which
//                    is what --pace realtime measures without the sleeps.
//
// Latency definitions (all in ms, t = 0 is the first audio sample):
//   first_partial_ms     time the first non-empty full_text is published.
//   first_partial_after_onset_ms
//                        that minus the start of the first emitted token
//                        (its encoder frame), i.e. measured from the moment
//                        speech the model recognizes begins.
//   final_ms             time finalize returns minus the end of the audio
//                        (key release), including any queued backlog.
//   finalize_ms          duration of the finalize call alone.
//
// Chunk compute: a feed that advances audio_committed_ms ran one or more
// encoder chunks; its duration divided by the number of chunks is one
// sample of the per-chunk compute time. RTF = (sum of feed + finalize
// durations) / audio duration.
//
// CPU: process user+system time over the stream (cpu_cores_avg = cores busy
// on average over the wall time; with --pace realtime that is the load a live
// dictation puts on the machine).
//
// Memory (Linux): VmRSS / RssAnon / RssFile / VmHWM from /proc/self/status
// after load, after the last stream, and after the model is freed.
//
// The stream context comes from the model (its default preset) unless
// --context-ms sets TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS (GigaAM).

#include "transcribe.h"
#include "wav.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#    include <sys/resource.h>
#endif

namespace {

using clock_type = std::chrono::steady_clock;

double ms_since(clock_type::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}

struct args_t {
    std::string              model;
    std::vector<std::string> wavs;
    std::string              language;
    std::string              json_out;
    int                      context_ms  = 0;
    int                      threads     = 6;
    int                      packet_ms   = 100;
    double                   loop_to_sec = 0.0;
    bool                     realtime    = false;
    bool                     no_mmap     = false;
};

void usage(const char * argv0) {
    std::fprintf(stderr,
                 "usage: %s -m MODEL [-l LANG] [--context-ms N] [-t THREADS] [--packet-ms N]\n"
                 "          [--pace realtime|fast] [--loop-to SEC] [--no-mmap] [--json-out FILE] WAV...\n",
                 argv0);
}

bool parse_args(int argc, char ** argv, args_t & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k    = argv[i];
        auto              next = [&]() -> const char * {
            return i + 1 < argc ? argv[++i] : nullptr;
        };
        const char * v = nullptr;
        if (k == "-m" || k == "--model") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.model = v;
        } else if (k == "-l" || k == "--language") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.language = v;
        } else if (k == "--context-ms") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.context_ms = std::atoi(v);
        } else if (k == "-t" || k == "--threads") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.threads = std::atoi(v);
        } else if (k == "--packet-ms") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.packet_ms = std::atoi(v);
        } else if (k == "--pace") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.realtime = std::strcmp(v, "realtime") == 0;
            if (!a.realtime && std::strcmp(v, "fast") != 0) {
                return false;
            }
        } else if (k == "--loop-to") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.loop_to_sec = std::atof(v);
        } else if (k == "--no-mmap") {
            a.no_mmap = true;
        } else if (k == "--json-out") {
            if ((v = next()) == nullptr) {
                return false;
            }
            a.json_out = v;
        } else if (!k.empty() && k[0] == '-') {
            return false;
        } else {
            a.wavs.push_back(k);
        }
    }
    return !a.model.empty() && !a.wavs.empty() && a.packet_ms > 0 && a.threads > 0;
}

struct mem_t {
    long vm_rss_kb   = -1;
    long rss_anon_kb = -1;
    long rss_file_kb = -1;
    long vm_hwm_kb   = -1;
};

mem_t read_mem() {
    mem_t         m;
    std::ifstream in("/proc/self/status");
    std::string   line;
    while (std::getline(in, line)) {
        auto grab = [&](const char * key, long & out) {
            const size_t n = std::strlen(key);
            if (line.compare(0, n, key) == 0) {
                out = std::atol(line.c_str() + n);
            }
        };
        grab("VmRSS:", m.vm_rss_kb);
        grab("RssAnon:", m.rss_anon_kb);
        grab("RssFile:", m.rss_file_kb);
        grab("VmHWM:", m.vm_hwm_kb);
    }
    return m;
}

std::string json_escape(const std::string & s) {
    std::string o;
    for (const unsigned char c : s) {
        switch (c) {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\n':
                o += "\\n";
                break;
            case '\t':
                o += "\\t";
                break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o;
}

std::string mem_json(const mem_t & m) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "{\"vm_rss_kb\":%ld,\"rss_anon_kb\":%ld,\"rss_file_kb\":%ld,\"vm_hwm_kb\":%ld}",
                  m.vm_rss_kb, m.rss_anon_kb, m.rss_file_kb, m.vm_hwm_kb);
    return buf;
}

// Process CPU time (user + system) in ms, or -1 where unavailable.
double cpu_time_ms() {
#if defined(__linux__) || defined(__APPLE__)
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1e3 + (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) / 1e3;
    }
#endif
    return -1.0;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) {
        return NAN;
    }
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1);
    const size_t lo  = static_cast<size_t>(std::floor(idx));
    const size_t hi  = std::min(v.size() - 1, lo + 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - static_cast<double>(lo));
}

std::string num(double x) {
    if (!std::isfinite(x)) {
        return "null";
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", x);
    return buf;
}

// One stream over `pcm`; returns a JSON object (no trailing newline).
std::string run_stream(transcribe_model *         model,
                       const args_t &             a,
                       const std::string &        wav,
                       const std::vector<float> & pcm) {
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads                 = a.threads;
    transcribe_session * session = nullptr;
    if (transcribe_session_init(model, &sp, &session) != TRANSCRIBE_OK) {
        return "{\"wav\":\"" + json_escape(wav) + "\",\"error\":\"session_init\"}";
    }
    transcribe_run_params    rp;
    transcribe_stream_params stp;
    transcribe_run_params_init(&rp);
    transcribe_stream_params_init(&stp);
    if (!a.language.empty()) {
        rp.language = a.language.c_str();
    }
    const auto begin_t0 = clock_type::now();
    if (const transcribe_status st = transcribe_stream_begin(session, &rp, &stp); st != TRANSCRIBE_OK) {
        transcribe_session_free(session);
        return "{\"wav\":\"" + json_escape(wav) + "\",\"error\":\"begin: " + transcribe_status_string(st) + "\"}";
    }
    const double begin_ms = ms_since(begin_t0);

    const size_t        packet   = static_cast<size_t>(16 * a.packet_ms);  // 16 kHz
    const double        audio_ms = static_cast<double>(pcm.size()) / 16.0;
    std::vector<double> chunk_ms;
    double              busy_ms         = 0.0;
    double              virt_clock      = 0.0;  // simulated wall clock (fast pacing)
    double              first_partial   = NAN;
    int64_t             last_committed  = 0;
    int                 n_feeds         = 0;
    int                 chunk_frames_ms = 0;  // inferred committed step
    const auto          t0              = clock_type::now();
    const double        cpu0            = cpu_time_ms();

    for (size_t pos = 0; pos < pcm.size(); pos += packet) {
        const size_t take      = std::min(packet, pcm.size() - pos);
        const double available = static_cast<double>(pos + take) / 16.0;  // ms after t0
        if (a.realtime) {
            const double now = ms_since(t0);
            if (now < available) {
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(available - now));
            }
        }
        transcribe_stream_update up;
        transcribe_stream_update_init(&up);
        const auto f0 = clock_type::now();
        if (const transcribe_status st = transcribe_stream_feed(session, pcm.data() + pos, static_cast<int>(take), &up);
            st != TRANSCRIBE_OK) {
            transcribe_session_free(session);
            return "{\"wav\":\"" + json_escape(wav) + "\",\"error\":\"feed: " + transcribe_status_string(st) + "\"}";
        }
        const double dur = ms_since(f0);
        ++n_feeds;
        busy_ms += dur;
        virt_clock = std::max(virt_clock, available) + dur;
        if (up.audio_committed_ms > last_committed) {
            const int64_t step = up.audio_committed_ms - last_committed;
            if (chunk_frames_ms == 0 || step < chunk_frames_ms) {
                chunk_frames_ms = static_cast<int>(step);
            }
            const int n_chunks =
                chunk_frames_ms > 0 ? static_cast<int>(std::max<int64_t>(1, step / chunk_frames_ms)) : 1;
            for (int c = 0; c < n_chunks; ++c) {
                chunk_ms.push_back(dur / n_chunks);
            }
            last_committed = up.audio_committed_ms;
        }
        if (std::isnan(first_partial)) {
            const char * t = transcribe_full_text(session);
            if (t != nullptr && t[0] != '\0') {
                first_partial = a.realtime ? ms_since(t0) : virt_clock;
            }
        }
    }
    transcribe_stream_update fin;
    transcribe_stream_update_init(&fin);
    double release = audio_ms;  // the key is released when the audio ends
    if (a.realtime) {
        const double now = ms_since(t0);
        if (now < release) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(release - now));
        }
    }
    const auto   z0          = clock_type::now();
    const auto   fs          = transcribe_stream_finalize(session, &fin);
    const double finalize_ms = ms_since(z0);
    busy_ms += finalize_ms;
    virt_clock            = std::max(virt_clock, release) + finalize_ms;
    const double final_ms = a.realtime ? ms_since(t0) - release : virt_clock - release;
    if (std::isnan(first_partial)) {
        const char * t = transcribe_full_text(session);
        if (t != nullptr && t[0] != '\0') {
            first_partial = a.realtime ? ms_since(t0) : virt_clock;
        }
    }
    const double wall_ms = ms_since(t0);
    const double cpu_ms  = cpu_time_ms() - cpu0;
    const mem_t  after   = read_mem();

    const char *      text_p = transcribe_full_text(session);
    const std::string text   = text_p != nullptr ? text_p : "";
    std::string       tokens, frames;
    const int         n              = transcribe_n_tokens(session);
    double            first_token_ms = NAN;
    for (int i = 0; i < n; ++i) {
        transcribe_token tk;
        transcribe_token_init(&tk);
        if (transcribe_get_token(session, i, &tk) != TRANSCRIBE_OK) {
            continue;
        }
        if (i == 0) {
            first_token_ms = static_cast<double>(tk.t0_ms);
        }
        tokens += (i ? "," : "") + std::to_string(tk.id);
        frames += (i ? "," : "") + std::to_string(tk.t0_ms / 40);
    }
    transcribe_session_free(session);

    double mean = 0.0;
    for (double c : chunk_ms) {
        mean += c;
    }
    mean = chunk_ms.empty() ? NAN : mean / static_cast<double>(chunk_ms.size());

    std::string o = "{";
    o += "\"wav\":\"" + json_escape(wav) + "\"";
    o += ",\"pace\":\"" + std::string(a.realtime ? "realtime" : "fast") + "\"";
    o += ",\"language\":\"" + json_escape(a.language) + "\"";
    o += ",\"context_ms\":" + std::to_string(a.context_ms);
    o += ",\"chunk_ms\":" + std::to_string(chunk_frames_ms);
    o += ",\"threads\":" + std::to_string(a.threads);
    o += ",\"packet_ms\":" + std::to_string(a.packet_ms);
    o += ",\"audio_ms\":" + num(audio_ms);
    o += ",\"finalize_status\":\"" + std::string(transcribe_status_string(fs)) + "\"";
    o += ",\"begin_ms\":" + num(begin_ms);
    o += ",\"n_feeds\":" + std::to_string(n_feeds);
    o += ",\"n_chunks\":" + std::to_string(chunk_ms.size());
    o += ",\"chunk_compute_mean_ms\":" + num(mean);
    o += ",\"chunk_compute_p50_ms\":" + num(percentile(chunk_ms, 0.5));
    o += ",\"chunk_compute_p95_ms\":" + num(percentile(chunk_ms, 0.95));
    o += ",\"chunk_compute_max_ms\":" + num(percentile(chunk_ms, 1.0));
    o += ",\"busy_ms\":" + num(busy_ms);
    o += ",\"rtf\":" + num(busy_ms / audio_ms);
    o += ",\"first_partial_ms\":" + num(first_partial);
    o += ",\"first_token_audio_ms\":" + num(first_token_ms);
    o += ",\"first_partial_after_onset_ms\":" + num(first_partial - first_token_ms);
    o += ",\"finalize_ms\":" + num(finalize_ms);
    o += ",\"final_ms\":" + num(final_ms);
    o += ",\"wall_ms\":" + num(wall_ms);
    o += ",\"cpu_ms\":" + num(cpu_ms);
    o += ",\"cpu_cores_avg\":" + num(cpu_ms / wall_ms);
    o += ",\"mem_after_stream\":" + mem_json(after);
    o += ",\"text\":\"" + json_escape(text) + "\"";
    o += ",\"tokens\":[" + tokens + "],\"frames\":[" + frames + "]";
    o += "}";
    return o;
}

void log_cb(transcribe_log_level level, const char * msg, void * /*userdata*/) {
    if (level == TRANSCRIBE_LOG_LEVEL_WARN || level == TRANSCRIBE_LOG_LEVEL_ERROR) {
        std::fputs(msg, stderr);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    args_t a;
    if (!parse_args(argc, argv, a)) {
        usage(argv[0]);
        return 2;
    }
    if (a.context_ms > 0) {
        const std::string v = std::to_string(a.context_ms);
        ::setenv("TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS", v.c_str(), 1);
    }
    transcribe_log_set(log_cb, nullptr);

    const mem_t                  before = read_mem();
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend               = TRANSCRIBE_BACKEND_CPU;
    mp.no_mmap               = a.no_mmap;
    transcribe_model * model = nullptr;
    const auto         l0    = clock_type::now();
    if (const transcribe_status st = transcribe_model_load_file(a.model.c_str(), &mp, &model); st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "load failed: %s\n", transcribe_status_string(st));
        return 1;
    }
    const double load_ms    = ms_since(l0);
    const mem_t  after_load = read_mem();

    FILE * out = stdout;
    if (!a.json_out.empty()) {
        out = std::fopen(a.json_out.c_str(), "a");
        if (out == nullptr) {
            std::fprintf(stderr, "cannot open %s\n", a.json_out.c_str());
            return 1;
        }
    }
    std::fprintf(out, "{\"model\":\"%s\",\"load_ms\":%s,\"no_mmap\":%s,\"mem_before_load\":%s,\"mem_after_load\":%s}\n",
                 json_escape(a.model).c_str(), num(load_ms).c_str(), a.no_mmap ? "true" : "false",
                 mem_json(before).c_str(), mem_json(after_load).c_str());
    int rc = 0;
    for (const std::string & wav : a.wavs) {
        std::vector<float> pcm;
        std::string        err;
        if (!transcribe_cli::load_wav_mono_16k(wav, pcm, err) || pcm.empty()) {
            std::fprintf(stderr, "%s: %s\n", wav.c_str(), err.c_str());
            rc = 1;
            continue;
        }
        if (a.loop_to_sec > 0.0) {
            const size_t want = static_cast<size_t>(a.loop_to_sec * 16000.0);
            const size_t base = pcm.size();
            while (pcm.size() < want) {
                pcm.insert(pcm.end(), pcm.begin(),
                           pcm.begin() + static_cast<ptrdiff_t>(std::min(base, want - pcm.size())));
            }
        }
        const std::string line = run_stream(model, a, wav, pcm);
        std::fprintf(out, "%s\n", line.c_str());
        std::fflush(out);
    }
    transcribe_model_free(model);
    std::fprintf(out, "{\"mem_after_free\":%s}\n", mem_json(read_mem()).c_str());
    if (out != stdout) {
        std::fclose(out);
    }
    return rc;
}
