# Diarization

A diarization model (`transcribe_model_roles()` has `TRANSCRIBE_ROLE_DIARIZE`)
answers "who spoke when": it returns speaker turns, each a time range and a
speaker id. API: `include/transcribe/diarize.h`. The shipped model is
[Sortformer v2.1](models/diar_streaming_sortformer_4spk-v2.1.md) (up to 4
speakers, 80 ms frames). ASR models that attribute speakers inside a
transcript use `transcribe_run_params::diarize` instead ([roles.md](roles.md)).

## Offline

```c
#include "transcribe/diarize.h"
#include "transcribe/sortformer.h"

struct transcribe_model * m = NULL;
transcribe_model_load_file("diar_streaming_sortformer_4spk-v2.1-F16.gguf", NULL, &m);

struct transcribe_diarize_session * d = NULL;
transcribe_diarize_session_init(m, NULL, &d);

transcribe_diarize_run(d, pcm, n_samples, NULL);  /* 16 kHz mono float32 */
for (int i = 0; i < transcribe_diarize_n_segments(d); ++i) {
    struct transcribe_speaker_segment s;
    transcribe_speaker_segment_init(&s);
    transcribe_diarize_get_segment(d, i, &s);      /* s.t0_ms, s.t1_ms, s.speaker_id */
}

transcribe_diarize_session_free(d);
transcribe_model_free(m);
```

Segments are grouped by speaker and time-ordered within a speaker; turns of
different speakers may overlap. Speaker ids start at 1 and are assigned in
order of first appearance.

From the CLI: `transcribe-cli -m sortformer.gguf meeting.wav` (add
`--diar-preset low_latency` to pick an operating point).

## Streaming

A model with `transcribe_diarize_info::supports_streaming` takes live audio:
`transcribe_diarize_stream_begin` starts a stream, `transcribe_diarize_stream_feed`
takes audio in pieces of any size, and `transcribe_diarize_stream_flush` ends
it. On a model without streaming the stream calls return
`TRANSCRIBE_ERR_NOT_IMPLEMENTED`.

```c
struct transcribe_sortformer_diarize_ext ext;
transcribe_sortformer_diarize_ext_init(&ext);
ext.preset = TRANSCRIBE_SORTFORMER_PRESET_LOW_LATENCY;  /* ~1 s behind the audio */

struct transcribe_diarize_params dp;
transcribe_diarize_params_init(&dp);
dp.family = &ext.ext;
transcribe_diarize_stream_begin(d, &dp);

struct transcribe_diarize_result r;
transcribe_diarize_result_init(&r);
for (;;) {
    int n = read_microphone(buf, 1600);          /* 100 ms */
    transcribe_diarize_stream_feed(d, buf, n);
    transcribe_diarize_get_result(d, &r);
    for (int i = 0; i < r.n_segments; ++i) {
        struct transcribe_speaker_segment s;
        transcribe_speaker_segment_init(&s);
        transcribe_diarize_get_segment(d, i, &s);
        bool open = s.t1_ms == r.processed_ms;   /* still speaking */
    }
}
transcribe_diarize_stream_flush(d);              /* closes the open turns */
```

- **Start.** `stream_begin` is required: a feed or flush without a live
  stream returns `TRANSCRIBE_ERR_INVALID_ARG`. Its params are the run's
  params (same extension, same slot). The default preset is the model's
  offline operating point (Sortformer: 30.4 s behind the audio), so pass a
  low-latency preset for live use.
- **Each feed returns a snapshot**: every turn since begin, up to
  `processed_ms`. A turn with `t1_ms == processed_ms` is still in progress
  and may grow on later feeds; every other turn is final and never changes.
  Speaker ids stay the same for the whole stream.
- **Latency.** `processed_ms` trails the audio fed by at most the preset's
  chunk + lookahead (Sortformer `low_latency`: 1.04 s) plus 16 ms (half the
  mel window). The model runs one chunk at a time, so `processed_ms` moves in
  chunk steps (`low_latency`: 480 ms).
- **End.** `stream_flush` processes the remaining audio with the
  end-of-audio rules, closes the open turns and ends the stream. The segments
  then equal `transcribe_diarize_run` on all the fed audio with the same
  params: bit for bit on the CPU, and on Metal in our tests. `processed_ms`
  becomes the clip length.
- **Other ways a stream ends.** `stream_reset` drops the stream and its
  pending audio and keeps the last result; `transcribe_diarize_run` and a new
  `stream_begin` end it too. Abort (the session's abort callback, polled per
  chunk) or a processing error ends it and clears the result. Invalid input
  (NULL pcm with samples, a negative count, NaN or infinity) is rejected and
  leaves the stream and the result as they were.
- **Memory** stays bounded: the stream keeps the model's speaker cache and
  FIFO, the audio of the next chunk window and the turn list.
- **Compute.** A feed runs every chunk whose window is complete, so most
  feeds return at once and some run one chunk. `transcribe_diarize_get_timings`
  reports the last call. See the model page for throughput per preset.

From the CLI, `--stream-chunk-ms N` feeds the file in N ms pieces, prints the
turns each update changes (`open` marks a turn in progress) and then the same
output as a run:

```
transcribe-cli -m sortformer.gguf --diar-preset low_latency --stream-chunk-ms 100 meeting.wav
```

Bindings: `DiarizeSession.stream(...)` returns a `DiarizeStream` with
`feed` / `flush` / `reset`, each returning the turns and `processed_ms`
([bindings.md](bindings.md)).

## Threading

As for every role ([roles.md](roles.md)): a session is used by one thread at
a time, and one compute runs per model. A stream holds no lock between
feeds; each feed computes as one call.
