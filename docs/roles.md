# Roles

A loaded model serves one or more **roles**, the kinds of work it can do.
`transcribe_model_roles(model)` returns them as a bitmask of
`transcribe_role`; an entry point that needs a role the model lacks returns
`TRANSCRIBE_ERR_UNSUPPORTED_ROLE`.

| Role | API | Session | Product |
|---|---|---|---|
| `TRANSCRIBE_ROLE_ASR` | `include/transcribe.h` | `transcribe_session` | text, timestamps, speaker-attributed segments |
| `TRANSCRIBE_ROLE_DIARIZE` | `include/transcribe/diarize.h` | `transcribe_diarize_session` | who spoke when, offline or streaming (`docs/diarize.md`) |
| `TRANSCRIBE_ROLE_LANGID` | `include/transcribe/langid.h` | `transcribe_langid_session` | which language (`docs/langid.md`) |
| `TRANSCRIBE_ROLE_VAD` | `include/transcribe/vad.h` | `transcribe_vad_session` | where there is speech (`docs/vad.md`) |
| `TRANSCRIBE_ROLE_TURN` | `include/transcribe/turn.h` | `transcribe_turn_session` | whether the speaker has finished their turn (`docs/turn.md`) |

Every role follows the same rules:

- **One load per model**, with its own backend (`transcribe_model_load_params`).
- **Sessions.** Each role has its own session type created from a model.
  A session is used by one thread at a time; the model outlives its
  sessions; at most one compute is in flight per model across all sessions
  of all roles. Different models compute in parallel. A batched call
  (`transcribe_turn_stream_feed_batch`) is one compute that uses every
  session it lists.
- **Input.** 16 kHz mono float32 PCM; NaN / Inf is `INVALID_ARG`.
- **Results** are copied out and replaced by the next run; malformed input
  is rejected before the previous result is touched.
- **Streams** (DIARIZE, VAD, TURN) are session state: a stream holds no lock
  between calls, and each feed or flush is one compute. ASR streams are
  described in `include/transcribe.h`.

ASR models that attribute speakers inside a transcript (granite, moss,
multitalker parakeet) keep `transcribe_run_params::diarize` and stay ASR.
The DIARIZE role is for models whose product is speaker turns
(Sortformer).

Family extensions name the entry point they apply to through their slot;
see `docs/extension-kinds.md`.
