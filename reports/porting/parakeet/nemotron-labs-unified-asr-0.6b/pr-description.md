# PR #286 description draft (nemotron-labs-unified-asr-0.6b)

Draft body for the final PR, in `.github/pull_request_template.md` order.
Each workstream adds its own section; this file currently carries the
language and batch sections (branch `nlu-lang`).

## Summary

### Batched encoding on CUDA: fully masked flash-attention rows (root cause and fix)

Batched (run_batch) encoding of a variable-length batch on CUDA can empty
whole transcripts. It hits every conformer model that runs the Regular-local
attention band in a batch, which since the [256, 256] long-form default
includes every full-attention parakeet (tdt-0.6b-v2/v3, tdt-1.1b, rnnt/ctc,
tdt_ctc-1.1b, ...), not only this variant. The PR's earlier variant-string
serial fallback in `transcribe_run_batch` is removed.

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
Single-utterance graphs build no key-pad mask and are untouched.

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

- Unit: `transcribe_parakeet_prompt_language_unit` (toy prompt fixture:
  auto / en-US / English accepted on run and run_batch; es-ES, zz, "" rejected).
  Real model: `transcribe_decoder_smoke` (auto == no hint, en-US == en, zz
  rejected, detected language empty), `transcribe_parakeet_real_smoke`.
- Batch: see the evidence above; CPU batch 2/4/8 also byte-equal to the frozen
  golden `tests/golden/batch/nemotron-labs-unified-asr-0.6b.cpu.json`.
