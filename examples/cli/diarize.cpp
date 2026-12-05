// diarize.cpp - transcribe-cli DIARIZE driver: speaker segments for one file
// through include/transcribe/diarize.h.

#include "transcribe/diarize.h"

#include "cli.h"
#include "transcribe/nemotron3_diar.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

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

}  // namespace

int transcribe_cli::run_diarize_file(const cli_args &           args,
                                     transcribe_model *         model,
                                     const std::vector<float> & pcm,
                                     double                     duration_s,
                                     std::ofstream *            output) {
    // The DIARIZE role has no push-audio entry point yet; refuse rather than
    // silently diarizing the whole file.
    if (args.stream_chunk_ms > 0) {
        std::fprintf(stderr, "stream: the diarize path has no streaming entry point; drop --stream-chunk-ms\n");
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    // Family operating point (--diar-preset), on the DIARIZE_RUN slot.
    transcribe_diarize_params dp;
    transcribe_diarize_params_init(&dp);
    transcribe_nemotron3_diar_diarize_ext n3d;
    transcribe_nemotron3_diar_diarize_ext_init(&n3d);
    if (!args.diar_preset.empty()) {
        const int preset = nemotron3_diar_preset(args.diar_preset);
        if (!transcribe_model_accepts_ext_kind(model, TRANSCRIBE_EXT_SLOT_DIARIZE_RUN,
                                               TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE)) {
            std::fprintf(stderr, "error: --diar-preset is not supported by this model\n");
            transcribe_model_free(model);
            return EXIT_FAILURE;
        }
        if (preset < 0) {
            std::fprintf(stderr, "error: unknown --diar-preset '%s'\n", args.diar_preset.c_str());
            transcribe_model_free(model);
            return EXIT_FAILURE;
        }
        n3d.preset = static_cast<transcribe_nemotron3_diar_preset>(preset);
        dp.family  = &n3d.ext;
    }

    transcribe_diarize_session_params sp;
    transcribe_diarize_session_params_init(&sp);
    sp.n_threads                         = args.n_threads;
    transcribe_diarize_session * session = nullptr;
    transcribe_status            st      = transcribe_diarize_session_init(model, &sp, &session);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "diarize session init: %s\n", transcribe_status_string(st));
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }

    // --repeat N runs transcribe_diarize_run() N times for steady-state perf
    // measurements.
    for (int r = 0; r < args.repeat; ++r) {
        st = transcribe_diarize_run(session, pcm.data(), static_cast<int>(pcm.size()), &dp);
        if (st != TRANSCRIBE_OK) {
            break;
        }
    }
    std::printf("run: %s\n", transcribe_status_string(st));
    bool output_ok = true;
    if (st == TRANSCRIBE_OK) {
        const int n = transcribe_diarize_n_segments(session);
        std::printf("speaker segments: %d\n", n);
        std::string lines;
        for (int i = 0; i < n; ++i) {
            transcribe_speaker_segment row;
            transcribe_speaker_segment_init(&row);
            transcribe_diarize_get_segment(session, i, &row);
            char line[64];
            std::snprintf(line, sizeof(line), "[%7.2f -> %7.2f] S%d\n", row.t0_ms / 1000.0, row.t1_ms / 1000.0,
                          row.speaker_id);
            std::printf("  %s", line);
            lines += line;
        }
        output_ok = write_output_file(output, args.output_path, lines.c_str());
    }

    transcribe_timings tm;
    transcribe_timings_init(&tm);
    transcribe_diarize_get_timings(session, &tm);
    const double total_ms = tm.mel_ms + tm.encode_ms;
    if (total_ms > 0.0 && duration_s > 0.0) {
        std::printf("  realtime:   %.0fx (%.1f ms for %.1f s)\n", duration_s * 1000.0 / total_ms, total_ms, duration_s);
    }

    transcribe_diarize_session_free(session);
    transcribe_model_free(model);
    return st == TRANSCRIBE_OK && output_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
