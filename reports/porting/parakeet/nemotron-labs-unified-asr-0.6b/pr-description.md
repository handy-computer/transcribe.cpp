# PR #286 description draft (nemotron-labs-unified-asr-0.6b)

Draft body for the final PR, in `.github/pull_request_template.md` order.
Each workstream adds its own section; this file carries the attention
style / streaming and reference sections (`nlu-stream`, `nlu-base`) and the
language and batch sections (`nlu-lang`). Integrated on
`nemotron-unified-full` with current `main`.

## Summary

### Native attention style, full-context offline, buffered streaming

- The converter no longer forces `regular` attention (`offline_only` is
  gone). The GGUF keeps `att_context_style=chunked_limited_with_rc` with the
  `(L, C, R)` menu L={70}, C={1,2,7,13}, R={0,1,2,3,4,7,13}, exactly like
  parakeet-unified-en-0.6b. Offline is full attention, as in NeMo: the
  `[256, 256]` long-form window the PR applied to clips over 20.5 s is gone
  (it changed 23 of the 73 long LibriSpeech clips and was the whole source of
  the PR's 1.7055%).
- `supports_streaming=true`: the existing buffered path
  (`emit_buffered_chunk`) now fills the language-prompt one-hot on every
  chunk. It read uninitialized memory before. NeMo applies the prompt to the
  whole `[left | chunk | right]` window's encoder output per chunk, then
  slices the left frames; the C++ does the same. A language outside the
  prompt dictionary is rejected at `stream_begin`.
- Buffered `(L, C, R)`: any `L >= 0, C >= 1, R >= 0` frame tuple runs (the
  menu supplies the default 70/13/13; an off-menu tuple logs INFO). The
  card's 0.56 s row is 70/2/5 with R=5 untrained; NeMo accepts any tuple.
  Applies to parakeet-unified-en as well.
- `conv_context_style=dcc` is stored by NeMo and never read at inference;
  the conv is plain symmetric [4, 4] on both sides.
- Tooling: `--language` on `validate_buffered_streaming.py`, the dumper's
  buffered branch and the buffered WER runner (mirrors NeMo's
  `target_lang`); the WER runner now restores the prompt model class; both
  scripts run under NeMo 2.8 and 3.1.

### Long audio: full attention up to 2 min, then the [256, 256] window

NeMo's offline full attention is quadratic (43 GB at 14 min, out of memory
past ~21 min) and no more accurate on long audio than its `rel_pos_local_attn
[256, 256]` window (TED 3.46 vs 3.50, Earnings-22 16.19 vs 17.53). For
chunked_limited_with_rc GGUFs (this model and parakeet-unified-en, which had
the same blow-up) the offline encoder now runs full attention up to
`kOfflineFullAttentionMaxSeconds` = 120 s and the existing Regular-local
`kLongformAttContext` window above it (`TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S`
overrides). No new attention mode: the long clip simply runs the hparams the
full-attention parakeets already use. C++ memory stays near-linear either way
(flash attention), so the limit is set by time: CPU full attention costs 1.7x
the window at 2 min and 7.7x at 20 min. LibriSpeech/FLEURS clips stay
bit-for-bit on the NeMo-matching path; TED-LIUM C++ 3.44% vs NeMo window
3.46%, Earnings-22 16.19% = 16.19%. A batch containing a clip past the limit
runs per utterance.

### Reference (NeMo 3.1)

Stock NeMo Speech 3.1 (the checkpoint's producer line, env
`scripts/envs/parakeet-nemo31`) and the in-tree NeMo 2.8 pin agree: offline
tensors within 2.7e-5 and identical hypotheses; LibriSpeech test-clean
1.7017% under `score.py` (1.3774% under the Open ASR Leaderboard scorer,
matching the card's 1.38). The card's buffered script under 3.1
(`att_context_size_as_chunk=true`, `target_lang`) gives the same transcripts
as the in-tree 2.8 buffered loop on jfk / fleurs-fr / fleurs-es at 2.08,
1.12, 0.56 and 0.16 s. See `reference-baseline.md`.


### Batched encoding on CUDA: fully masked flash-attention rows (root cause and fix)

Batched (run_batch) encoding of a variable-length batch on CUDA can empty
whole transcripts. It hits every conformer model that runs the Regular-local
attention band in a batch, which since the [256, 256] long-form default
includes every full-attention parakeet (tdt-0.6b-v2/v3, tdt-1.1b, rnnt/ctc,
tdt_ctc-1.1b, ...). It hit this variant while the PR forced `regular`
attention; with the native style restored it runs full attention and no
longer builds the band, but the fix is generic. The PR's earlier
variant-string serial fallback in `transcribe_run_batch` is removed.

Cause: when a batch mixes clips whose encoder lengths differ by more than the
band (about 20.5 s at [256, 256]), a padded query of a short utterance has no
real key inside its band. Its flash mask row is all -inf: the band fill is
-inf and the -1e30 key-pad sentinel overflows to -inf in the F16 cast. The
CPU and Metal flash kernels return 0 for a zero rowsum; CUDA divides 0/0.
The NaN row reaches the real frames through the conv module (NaN * 0 valid-
frame mask) and the next layer's padded keys (NaN scores), so the utterance
decodes empty.

Fix (`src/conformer/conformer.cpp`): when a key-pad mask is present, clamp
the scaled mask to -3e4 before the F16 cast. Rows with a real key are
unchanged (exp(-3e4 - max) underflows to 0 exactly as -inf does; batched
encoder tensors are identical with and without the clamp on CPU); rows with
no real key stay finite and are dropped by the graph as before.
Graphs without a key-pad mask (single non-kestrel utterances) are untouched.
Kestrel-masked parakeet-ultra builds a key-pad mask even for one utterance
(its in-graph length masking), so the clamp runs there too; it is exact for
it as well, since every row of a single utterance has a real key.

The PR author (patricksamuelevans, 1f5487cd) found the same root cause
independently, including that nemotron-3.5-asr-streaming-0.6b's dense
chunked batches hit it, and fixed it with finite -1e4 sentinels at each mask
source (the shared key-pad util, the band padding and the parakeet chunked
masks). That commit is kept in history; the source changes are folded into
the single clamp above, which covers the same cases without touching the
shared util other families use. Modal L4, 512 LibriSpeech test-clean
utterances, unsorted, Q8_0, WER batch 1 / batch 8:

| Build | nemotron-labs-unified | nemotron-3.5-asr-streaming | parakeet-tdt-0.6b-v3 |
| --- | --- | --- | --- |
| no fix | 1.35 / 1.35 | 2.15 / 45.0 (283 empty) | 1.58 / 9.76 |
| sentinels (1f5487cd) only | 1.35 / 1.35 | 2.15 / 2.13 | 1.58 / 1.56 |
| clamp only (this PR) | 1.35 / 1.35 | 2.15 / 2.13 | 1.58 / 1.56 |

Evidence:
- Modal L4, nemotron-labs-unified-asr-0.6b Q8_0, 512 LibriSpeech test-clean
  utterances, unsorted, batch 8: before 2.94% WER with 14 empty hypotheses;
  after 1.36%, equal to batch 1 (1.36%).
- CPU reproduction without a GPU: drop ggml-cpu's `S == 0` guard in the
  flash-attention finalization (mimicking CUDA). parakeet-tdt-0.6b-v3 Q8_0
  and nemotron-labs-unified on samples/{jfk,fleurs-*,ja-long,
  ru-long-padded}.wav at batch 8 lose 6-7 of 8 transcripts; with the clamp
  they match serial.
- CPU and Metal batch_parity.py (batch 2/4/8) unchanged for
  parakeet-unified-en, nemotron-3.5-asr-streaming, nemotron-labs-unified and
  parakeet-tdt-0.6b-v3, including mixes with 56-84 s clips (windowed path).

### Language hints

- The generic source-language gate accepts the advertised languages plus
  aliases a family declares at load (`transcribe_model::set_language_aliases`
  / `accepts_language`). Prompt-conditioned parakeet (this model,
  nemotron-3.5) accepts every prompt-dictionary key on the slot of an
  advertised language, plus `auto` (same slot as a null hint). SenseVoice
  declares `auto`. The PR's CLI-only `--language auto` normalization is
  reverted; the library handles it.
- Advertised languages are the card's 25 bare codes. Region forms on the
  same slot (`en-US`, `fr-FR`, ...) are unadvertised aliases. Other keys of
  the inherited 118-key dictionary are rejected: their prompt-kernel columns
  are untrained (init-level norm), e.g. `es-ES` is slot 2 while `es` is the
  trained Spanish slot 3; likewise `en-GB`, `pt-BR`, `fr-CA`.
- `lang_detect` stays true (transcribes without a hint via the trained auto
  slot, like parakeet v3); no `<lang-XX>` tokens exist, so
  `transcribe_detected_language` is empty. Header docs say so.

## Scope

src/conformer (flash mask), src/transcribe-asr.cpp (language gate, batch
fallback removed), src/transcribe-model.*, src/arch/parakeet, src/arch/sensevoice,
include/transcribe.h (docs), examples/cli, scripts/convert-parakeet.py,
scripts/wer (FLEURS parquet ingest, run.py --language auto, multi-dataset
Modal sweep), tests, docs.

## Validation

- Offline: `validate.py all` (native style, no dump_args) 20/20 tensors on
  jfk / fleurs-fr / fleurs-es / ru-long-padded (424 frames, full attention),
  exact transcripts. LibriSpeech test-clean full F32: 1.7017%, equal to
  NeMo 3.1.
- Streaming: per-chunk parity (`audio_in` bit-exact, prompted `enc_out`
  within tolerance) and equal transcripts vs NeMo on en/fr/es at 2.08 /
  1.12 / 0.56 (70/2/5) / 0.16 s, apart from a trailing `.` from the
  documented end-of-stream lookahead. WER at 1.12 s: LibriSpeech
  test-clean-512 C++ 1.40% vs NeMo 1.36%; FLEURS fr-256 8.32% vs 8.09%
  (all differences are end-of-stream punctuation / one casing).
  parakeet-unified-en jfk parity unchanged.
- Batch: CPU and Metal batch 2/4/8 byte-equal to serial on the 8-clip list;
  golden re-frozen (ja-long changes under full attention); CPU tensor
  parity bit-exact at batch 4.

- Unit: `transcribe_parakeet_prompt_language_unit` (toy prompt fixture:
  auto / en-US / English accepted on run and run_batch; es-ES, zz, "" rejected).
  Real model: `transcribe_decoder_smoke` (auto == no hint, en-US == en, zz
  rejected, detected language empty), `transcribe_parakeet_real_smoke`.
- Batch: see the evidence above; CPU batch 2/4/8 also byte-equal to the frozen
  golden `tests/golden/batch/nemotron-labs-unified-asr-0.6b.cpu.json`.

## Squash commit trailer

Co-authored-by: patricksamuelevans <patricksamuel2107@gmail.com>
