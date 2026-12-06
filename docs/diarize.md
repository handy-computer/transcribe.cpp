# Diarization

A diarization model (`TRANSCRIBE_ROLE_DIARIZE`) returns speaker turns: who
spoke when. API: `include/transcribe/diarize.h`. Shipped model:
[Sortformer v2.1](models/diar_streaming_sortformer_4spk-v2.1.md) (up to 4
speakers, 80 ms frames). ASR models that attribute speakers in a transcript
use `transcribe_run_params::diarize` instead ([roles.md](roles.md)).

## Offline

```c
#include "transcribe/diarize.h"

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

Segments are grouped by speaker, time-ordered within a speaker, and may
overlap across speakers. Speaker ids start at 1 in order of first appearance.
CLI: `transcribe-cli -m sortformer.gguf meeting.wav [--diar-preset low_latency]`.

## Streaming

When `transcribe_diarize_info::supports_streaming` is set (otherwise the
stream calls return `NOT_IMPLEMENTED`):

```c
#include "transcribe/sortformer.h"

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
    transcribe_diarize_get_result(d, &r);        /* r.processed_ms, r.n_segments */
    /* segments as above; open (still speaking) when s.t1_ms == r.processed_ms */
}
transcribe_diarize_stream_flush(d);              /* closes the open turns */
```

- **Begin is required**; feed or flush without a live stream is `INVALID_ARG`.
  Params are the run's. The default preset is the offline one (Sortformer:
  30.4 s behind), so pass a low-latency preset for live use.
- **Each feed returns every turn since begin.** Only open turns
  (`t1_ms == processed_ms`) can still grow; the rest are final. Speaker ids
  are stable for the whole stream.
- **Latency**: `processed_ms` trails the audio by at most chunk + lookahead
  + 16 ms (Sortformer `low_latency`: 1.06 s), moving in chunk steps (480 ms).
- **Flush equals run** on all the fed audio with the same params (bit for bit
  on CPU and, in our tests, Metal); `processed_ms` becomes the clip length.
  A stream fed less than one hop (160 samples) flushes to zero turns, where
  `run` rejects that input.
- **Ending**: `stream_reset` drops the stream and keeps the last result;
  `run` and `stream_begin` also end it. Abort (polled per chunk) or a
  processing error ends it and clears the result. Invalid input (NaN / Inf,
  NULL pcm, negative count) changes nothing.
- **Memory** is bounded: model cache, the next chunk's audio, the turn list.

CLI: `--stream-chunk-ms N` feeds the file in N ms pieces, prints the turns each
update changes (`open` = in progress), then the run's output:

```
transcribe-cli -m sortformer.gguf --diar-preset low_latency --stream-chunk-ms 100 meeting.wav
```

Bindings: `DiarizeSession.stream(...)` returns a `DiarizeStream` with `feed` /
`flush` / `reset` ([bindings.md](bindings.md)). Threading: as for every role
([roles.md](roles.md)); no lock is held between feeds.
