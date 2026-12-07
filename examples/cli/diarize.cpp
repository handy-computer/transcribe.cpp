// diarize.cpp - transcribe-cli DIARIZE driver: speaker segments for one file
// through include/transcribe/diarize.h, run or streamed (--stream-chunk-ms).

#include "transcribe/diarize.h"

#include "cli.h"
#include "transcribe/nemotron3_diar.h"
#include "transcribe/sortformer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Row {
    int64_t t0_ms      = 0;
    int64_t t1_ms      = 0;
    int32_t speaker_id = 0;

    bool operator==(const Row & o) const { return t0_ms == o.t0_ms && t1_ms == o.t1_ms && speaker_id == o.speaker_id; }
};

std::vector<Row> read_rows(const transcribe_diarize_session * session) {
    std::vector<Row> rows;
    const int        n = transcribe_diarize_n_segments(session);
    for (int i = 0; i < n; ++i) {
        transcribe_speaker_segment seg;
        transcribe_speaker_segment_init(&seg);
        transcribe_diarize_get_segment(session, i, &seg);
        rows.push_back({ seg.t0_ms, seg.t1_ms, seg.speaker_id });
    }
    return rows;
}

std::string format_row(const Row & r) {
    char line[64];
    std::snprintf(line, sizeof(line), "[%7.2f -> %7.2f] S%d", r.t0_ms / 1000.0, r.t1_ms / 1000.0, r.speaker_id);
    return line;
}

// --diar-preset NAME -> transcribe_sortformer_preset; -1 when unknown.
int sortformer_preset(const std::string & name) {
    static const struct {
        const char *                 name;
        transcribe_sortformer_preset preset;
    } k_presets[] = {
        { "very_high_latency", TRANSCRIBE_SORTFORMER_PRESET_VERY_HIGH_LATENCY },
        { "high_latency",      TRANSCRIBE_SORTFORMER_PRESET_HIGH_LATENCY      },
        { "low_latency",       TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY       },
    };

    for (const auto & p : k_presets) {
        if (name == p.name) {
            return p.preset;
        }
    }
    return -1;
}

// --diar-preset NAME -> transcribe_nemotron3_diar_preset; -1 when unknown.
int nemotron3_diar_preset(const std::string & name) {
    static const struct {
        const char *                     name;
        transcribe_nemotron3_diar_preset preset;
    } k_presets[] = {
        { "very_high_latency", TRANSCRIBE_NEMOTRON3_DIAR_PRESET_VERY_HIGH_LATENCY },
        { "low_latency",       TRANSCRIBE_NEMOTRON3_DIAR_PRESET_LOW_LATENCY       },
        { "very_low_latency",  TRANSCRIBE_NEMOTRON3_DIAR_PRESET_VERY_LOW_LATENCY  },
        { "ultra_low_latency", TRANSCRIBE_NEMOTRON3_DIAR_PRESET_ULTRA_LOW_LATENCY },
    };

    for (const auto & p : k_presets) {
        if (name == p.name) {
            return p.preset;
        }
    }
    return -1;
}

// Prints the rows each feed changed ("open" = still in progress), then flushes.
transcribe_status stream_file(transcribe_diarize_session *      session,
                              const transcribe_diarize_params * dp,
                              const std::vector<float> &        pcm,
                              int                               chunk_ms) {
    transcribe_status st = transcribe_diarize_stream_begin(session, dp);
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    const size_t     piece = std::max<size_t>(1, static_cast<size_t>(chunk_ms) * 16);
    std::vector<Row> prev;
    int64_t          prev_processed = 0;
    int64_t          max_lag_ms     = 0;
    double           max_feed_ms = 0.0, sum_feed_ms = 0.0;
    int              n_feeds = 0;
    for (size_t off = 0; off < pcm.size(); off += piece) {
        const size_t n       = std::min(piece, pcm.size() - off);
        const auto   t0      = std::chrono::steady_clock::now();
        st                   = transcribe_diarize_stream_feed(session, pcm.data() + off, static_cast<int>(n));
        const double feed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (st != TRANSCRIBE_OK) {
            return st;
        }
        ++n_feeds;
        sum_feed_ms += feed_ms;
        max_feed_ms = std::max(max_feed_ms, feed_ms);

        transcribe_diarize_result res;
        transcribe_diarize_result_init(&res);
        transcribe_diarize_get_result(session, &res);
        const int64_t fed_ms = static_cast<int64_t>(off + n) * 1000 / 16000;
        max_lag_ms           = std::max(max_lag_ms, fed_ms - res.processed_ms);

        const std::vector<Row> rows = read_rows(session);
        std::string            changed;
        for (const Row & r : rows) {
            const bool open     = r.t1_ms == res.processed_ms;
            const bool was      = std::find(prev.begin(), prev.end(), r) != prev.end();
            const bool was_open = was && r.t1_ms == prev_processed;
            if (!was || was_open != open) {
                changed += "  " + format_row(r) + (open ? " open\n" : "\n");
            }
        }
        if (!changed.empty()) {
            std::printf("update: fed %.2f s, processed %.2f s\n%s", fed_ms / 1000.0, res.processed_ms / 1000.0,
                        changed.c_str());
        }
        prev           = rows;
        prev_processed = res.processed_ms;
    }
    st = transcribe_diarize_stream_flush(session);
    if (n_feeds > 0) {
        std::printf("stream: %d feeds of %d ms, max lag %.2f s, feed compute mean %.1f ms max %.1f ms\n", n_feeds,
                    chunk_ms, max_lag_ms / 1000.0, sum_feed_ms / n_feeds, max_feed_ms);
    }
    return st;
}

}  // namespace

int transcribe_cli::run_diarize_file(const cli_args &           args,
                                     transcribe_model *         model,
                                     const std::vector<float> & pcm,
                                     double                     duration_s,
                                     std::ofstream *            output) {
    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    transcribe_status st = transcribe_diarize_get_info(model, &info);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "diarize info: %s\n", transcribe_status_string(st));
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }
    if (args.stream_chunk_ms > 0 && !info.supports_streaming) {
        std::fprintf(stderr, "stream: this diarization model does not support streaming; drop --stream-chunk-ms\n");
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    transcribe_diarize_params dp;
    transcribe_diarize_params_init(&dp);
    transcribe_sortformer_diarize_ext sf;
    transcribe_sortformer_diarize_ext_init(&sf);
    transcribe_nemotron3_diar_diarize_ext n3d;
    transcribe_nemotron3_diar_diarize_ext_init(&n3d);
    if (!args.diar_preset.empty()) {
        const bool is_sf  = transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_DIARIZE_RUN,
                                                              TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE);
        const bool is_n3d = transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_DIARIZE_RUN,
                                                              TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE);
        if (!is_sf && !is_n3d) {
            std::fprintf(stderr, "error: --diar-preset is not supported by this model\n");
            transcribe_model_free(model);
            return EXIT_FAILURE;
        }
        const int preset = is_sf ? sortformer_preset(args.diar_preset) : nemotron3_diar_preset(args.diar_preset);
        if (preset < 0) {
            std::fprintf(stderr, "error: unknown --diar-preset '%s'\n", args.diar_preset.c_str());
            transcribe_model_free(model);
            return EXIT_FAILURE;
        }
        if (is_sf) {
            sf.preset = static_cast<transcribe_sortformer_preset>(preset);
            dp.family = &sf.ext;
        } else {
            n3d.preset = static_cast<transcribe_nemotron3_diar_preset>(preset);
            dp.family  = &n3d.ext;
        }
    }

    transcribe_diarize_session_params sp;
    transcribe_diarize_session_params_init(&sp);
    sp.n_threads                         = args.n_threads;
    transcribe_diarize_session * session = nullptr;
    st                                   = transcribe_diarize_session_init(model, &sp, &session);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "diarize session init: %s\n", transcribe_status_string(st));
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    const auto t_start = std::chrono::steady_clock::now();
    if (args.stream_chunk_ms > 0) {
        st = stream_file(session, &dp, pcm, args.stream_chunk_ms);
        std::printf("stream: %s\n", transcribe_status_string(st));
    } else {
        // --repeat N: steady-state perf.
        for (int r = 0; r < args.repeat; ++r) {
            st = transcribe_diarize_run(session, pcm.data(), static_cast<int>(pcm.size()), &dp);
            if (st != TRANSCRIBE_OK) {
                break;
            }
        }
        std::printf("run: %s\n", transcribe_status_string(st));
    }
    const double wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    bool output_ok = true;
    if (st == TRANSCRIBE_OK) {
        const std::vector<Row> rows = read_rows(session);
        std::printf("speaker segments: %zu\n", rows.size());
        std::string lines;
        for (const Row & r : rows) {
            const std::string line = format_row(r) + "\n";
            std::printf("  %s", line.c_str());
            lines += line;
        }
        output_ok = write_output_file(output, args.output_path, lines.c_str());
    }

    if (args.stream_chunk_ms > 0) {
        if (wall_ms > 0.0 && duration_s > 0.0) {
            std::printf("  realtime:   %.0fx (%.1f ms for %.1f s)\n", duration_s * 1000.0 / wall_ms, wall_ms,
                        duration_s);
        }
    } else {
        transcribe_timings tm;
        transcribe_timings_init(&tm);
        transcribe_diarize_get_timings(session, &tm);
        const double total_ms = tm.mel_ms + tm.encode_ms;
        if (total_ms > 0.0 && duration_s > 0.0) {
            std::printf("  realtime:   %.0fx (%.1f ms for %.1f s)\n", duration_s * 1000.0 / total_ms, total_ms,
                        duration_s);
        }
    }

    transcribe_diarize_session_free(session);
    transcribe_model_free(model);
    return st == TRANSCRIBE_OK && output_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
