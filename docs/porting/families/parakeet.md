# Parakeet

Status: all 10 parakeet variants are SUPPORTED with manifest-driven numerical
validation against the NeMo canonical reference. The 8 variants introduced
via the 2026-05-09 intake batch (`ctc-0.6b`, `ctc-1.1b`, `rnnt-0.6b`,
`rnnt-1.1b`, `tdt-1.1b`, `tdt_ctc-110m`, `tdt_ctc-1.1b`, `unified-en-0.6b`)
have completed Stages 1–8: intake, oracle dumps, conversion to F32 GGUF,
C++ bring-up at the reference dtype, the full shipping quant matrix
(F32 + F16 + Q8_0 + Q6_K + Q5_K_M + Q4_K_M), publication-grade performance
benchmarks on Apple M4 Max and AMD Ryzen 7 PRO 4750U (numbers live in
the per-variant model cards under `docs/models/<variant>.md`), the full
LibriSpeech test-clean WER sweep, and ship-ready model cards + HF
YAML/READMEs. Stage 7 family overview:
[`reports/wer/parakeet-family.librispeech-test-clean.summary.md`](../../../reports/wer/parakeet-family.librispeech-test-clean.summary.md).
Three variants (`tdt_ctc-110m`, `ctc-1.1b`, `tdt_ctc-1.1b`) miss the
strict `upstream + 0.01pp` gate by 0.01–0.04pp but are ACCEPTED on
CI-overlap grounds; see the family WER summary for rationale.

## Identity

- Family key: `parakeet`
- Upstream architecture string: `parakeet`
- HF source repo: `nvidia/parakeet-tdt-0.6b-v2` (lead variant for shared
  encoder dims and frontend conventions)
- Variants (intake complete):
  - **TDT (encoder-transducer + duration head)**: `tdt-0.6b-v2`,
    `tdt-0.6b-v3`, `tdt-1.1b`, `tdt_ctc-1.1b`, `tdt_ctc-110m`
  - **RNN-T (encoder-transducer, no duration head)**: `rnnt-1.1b`,
    `rnnt-0.6b`, `unified-en-0.6b`
  - **CTC (encoder-ctc)**: `ctc-1.1b`, `ctc-0.6b`
  - **Cache-aware streaming RNN-T (encoder-transducer)**:
    `nemotron-speech-streaming-en-0.6b` (English-only),
    `nemotron-3.5-asr-streaming-0.6b` (multilingual, 40 locales,
    language one-hot conditioning) — intake only, Stages 2-8 TODO,
    `multitalker-parakeet-streaming-0.6b-v1` (English-only, fine-tuned
    from `nemotron-speech-streaming-en-0.6b`; plain GGUFs run the
    `single_speaker_mode` ASR path and bundle GGUFs embed the streaming
    Sortformer diarizer for speaker-attributed ASR)

Per-variant intake JSON: `reports/porting/parakeet/<variant>/intake.json`.

## References

- Canonical reference: **NeMo** (`nvidia/parakeet-tdt-0.6b-v2` and
  `nvidia/parakeet-tdt-0.6b-v3` via `ASRModel.from_pretrained`). NeMo is
  NVIDIA's own implementation and the authoritative source for Parakeet TDT
  weights and inference behavior.
  Script: `scripts/dump_reference_parakeet_nemo.py`.
- Instrumented reference: **NeMo** (same script, using forward hooks to
  capture per-stage intermediates without modifying NeMo internals).

Validation status:

- NeMo reference dumps and C++ CPU dumps pass via
  `uv run scripts/validate.py compare --family parakeet --variant <variant>`
  for both `parakeet-tdt-0.6b-v2` and `parakeet-tdt-0.6b-v3`.
- C++ and NeMo transcripts match exactly on `samples/jfk.wav` for both
  variants.

## Environment

```bash
# NeMo reference environment
uv run --project scripts/envs/parakeet ...
```

Python env: `scripts/envs/parakeet/pyproject.toml`
(nemo_toolkit[asr], torch, soundfile, numpy, sentencepiece).

## Golden Manifest

`tests/golden/parakeet/parakeet-tdt-0.6b-v2.manifest.json`

## Current Commands

Full validation:

```bash
uv run scripts/validate.py all --family parakeet
```

Or step by step:

```bash
uv run scripts/validate.py ref     --family parakeet
uv run scripts/validate.py cpp     --family parakeet
uv run scripts/validate.py compare --family parakeet
```

Conversion:

```bash
uv run --project scripts/envs/parakeet \
  scripts/convert-parakeet.py nvidia/parakeet-tdt-0.6b-v2
```

Real-model smokes:

```bash
cmake -B build -DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON
cmake --build build

TRANSCRIBE_PARAKEET_GGUF=models/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2-F32.gguf \
  ctest --test-dir build --output-on-failure -R 'parakeet|encoder|decoder'
```

## Capability Validation

One row per advertised capability per variant. Stage 1 drafts the rows
with `Status: TODO`; Stage 4 fills the observed `Status` after running
each command. Existing `tdt-0.6b-v2`/`v3` rows resolve to PASS. New
variants are TODO until their respective Stage 4 run.

Allowed statuses: `PASS` | `SKIP — not exposed by runtime` |
`ACCEPTED GAP — <reason>`.

> **Policy note (streaming).** A variant whose intake declares
> `capabilities.streaming: true` may not carry an `ACCEPTED GAP` / `SKIP`
> streaming row — the runtime exposes `--stream-chunk-ms`, so streaming
> resolves to `PASS` or is an explicit user-signed BLOCKER. Both
> streaming variants satisfy this: `unified-en-0.6b` (buffered RNN-T) and
> `nemotron-speech-streaming-en-0.6b` (cache-aware RNN-T) stream through
> the runtime today. The nemotron streaming rows were previously logged
> as `ACCEPTED GAP — streaming deferred`; that was stale — streaming was
> verified working on 2026-06-04 and the rows are now `PASS`.

| Variant | Capability | Mode | Command | Expected | Status |
|---|---|---|---|---|---|
| tdt-0.6b-v2 | Transcribe | explicit en | `build/bin/transcribe-cli -m models/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2-F32.gguf --language en samples/jfk.wav` | English transcript | PASS |
| tdt-0.6b-v3 | Transcribe | auto | `build/bin/transcribe-cli -m models/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3-F32.gguf samples/jfk.wav` | English transcript | PASS |
| tdt-1.1b | Transcribe | explicit en | `build/bin/transcribe-cli -m models/parakeet-tdt-1.1b/parakeet-tdt-1.1b-F32.gguf --language en samples/jfk.wav` | English transcript | PASS |
| tdt_ctc-1.1b | Transcribe (TDT head) | explicit en | `build/bin/transcribe-cli -m models/parakeet-tdt_ctc-1.1b/parakeet-tdt_ctc-1.1b-F32.gguf --language en samples/jfk.wav` | English with PnC | PASS |
| tdt_ctc-1.1b | Punctuation/casing | output | same as above | output contains capital letters and `,.?!` | PASS |
| tdt_ctc-110m | Transcribe (TDT head) | explicit en | `build/bin/transcribe-cli -m models/parakeet-tdt_ctc-110m/parakeet-tdt_ctc-110m-F32.gguf --language en samples/jfk.wav` | English with PnC | PASS |
| rnnt-1.1b | Transcribe | explicit en | `build/bin/transcribe-cli -m models/parakeet-rnnt-1.1b/parakeet-rnnt-1.1b-F32.gguf --language en samples/jfk.wav` | English transcript | PASS |
| rnnt-0.6b | Transcribe | explicit en | `build/bin/transcribe-cli -m models/parakeet-rnnt-0.6b/parakeet-rnnt-0.6b-F32.gguf --language en samples/jfk.wav` | English transcript | PASS |
| unified-en-0.6b | Transcribe (offline) | explicit en | `build/bin/transcribe-cli -m models/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-F32.gguf --language en samples/jfk.wav` | English with PnC | PASS |
| unified-en-0.6b | Streaming (buffered RNN-T, chunked_limited_with_rc) | streaming | `TRANSCRIBE_DUMP_DIR=/tmp/cpp build/bin/transcribe-cli -m models/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-F32.gguf --stream-chunk-ms 500 --backend cpu --threads 1 samples/jfk.wav` | byte-equal transcript vs NeMo `speech_to_text_streaming_infer_rnnt.py`; default `(L=70, C=13, R=13)` from the training menu | PASS |
| nemotron-speech-streaming-en-0.6b | Transcribe (offline / cache-aware att_context_size=[70,13], 1.12s chunk) | explicit en | `build/bin/transcribe-cli -m models/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b-F32.gguf --language en samples/jfk.wav` | English transcript with PnC | PASS |
| nemotron-speech-streaming-en-0.6b | Punctuation/casing | output | same as above | output contains capital letters and `,.?!` | PASS |
| nemotron-speech-streaming-en-0.6b | Streaming (cache reuse across chunks) | streaming | `build/bin/transcribe-cli -m models/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b-F32.gguf --language en --backend cpu --threads 1 --stream-chunk-ms 1120 --stream-att-right 13 samples/jfk.wav` | byte-equal transcript vs one-shot at the default `att_context_size=[70,13]` (1.12s chunk) | PASS |
| nemotron-speech-streaming-en-0.6b | Other latency settings ([70,0]/[70,1]/[70,6]/[70,13]) | runtime-selectable att_context_size | `… --stream-chunk-ms 1120 --stream-att-right {0,1,6,13} …` (R selects the right-context from the training menu) | all four R settings stream a valid transcript; R=6/13 byte-equal to one-shot, R=0/1 differ only in trailing punctuation (lower lookahead) | PASS |
| nemotron-3.5-asr-streaming-0.6b | Transcribe (offline / cache-aware att_context_size=[56,13], 1.12s chunk) | explicit en-US | `build/bin/transcribe-cli -m models/nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b-F32.gguf --language en-US samples/jfk.wav` | English transcript with PnC | PASS |
| nemotron-3.5-asr-streaming-0.6b | Transcribe (offline) — non-English explicit language | explicit es-US | `build/bin/transcribe-cli -m <gguf> --language es-US samples/wer/fleurs-es/<es-clip>.wav` | Spanish transcript with PnC matching reference | PASS |
| nemotron-3.5-asr-streaming-0.6b | Auto language detection (`target_lang=auto`) | auto | `build/bin/transcribe-cli -m <gguf> samples/jfk.wav` (no `--language`; empty hint → prompt.auto_id) | transcript followed by a `<lang-XX>` tag emitted by the model (e.g. `<en-US>` for jfk.wav) | PASS |
| nemotron-3.5-asr-streaming-0.6b | Punctuation/casing | output | same as the explicit-en-US row | output contains capital letters and `,.?!` | PASS |
| nemotron-3.5-asr-streaming-0.6b | Streaming (cache reuse across chunks) | streaming | `build/bin/transcribe-cli -m <gguf> --language en-US --backend cpu --threads 1 --stream-chunk-ms 1120 --stream-att-right 13 samples/jfk.wav` | byte-equal transcript vs one-shot at the default `att_context_size=[56,13]` (1.12s chunk) | PASS |
| nemotron-3.5-asr-streaming-0.6b | Other latency settings ([56,0]/[56,3]/[56,6]/[56,13]) | runtime-selectable att_context_size | `… --stream-chunk-ms 1120 --stream-att-right {0,3,6,13} …` (R selects the right-context from the training menu; 4 settings on this checkpoint — `.nemo` ships `[[56,3],[56,0],[56,6],[56,13]]`, R=1 was a doc guess that does NOT exist on this checkpoint) | all four R settings stream a valid transcript; R=13 byte-equal to one-shot; R=0/3/6 differ from one-shot in word/sentence boundary placement (each lower-R chunk decoder commits earlier and adds an extra `<en-US>` tag mid-utterance) | PASS |
| nemotron-3.5-asr-streaming-0.6b | Word timestamps | only if exposed | `transcribe-cli --timestamps word --language en-US -m <gguf> samples/jfk.wav` | per-word `t0_ms`/`t1_ms` via the family-wide RNN-T emit-frame derivation | PASS |
| nemotron-3.5-asr-streaming-0.6b | Batch (offline) | run_batch fast path | `uv run scripts/batch_parity.py --model <gguf> --list <list.txt> --batch-sizes 2,4,8 --backend cpu --language en-US` + `uv run scripts/batch_tensor_parity.py --model <gguf> --wav samples/jfk.wav --batch 4 --backend cpu` | text byte-equal vs serial at sizes 2/4/8 (golden frozen at `tests/golden/batch/nemotron-3.5-asr-streaming-0.6b.cpu.json`); CPU tensor parity bit-exact (max_abs=0.0) at batch=4 on jfk.wav | PASS |
| ctc-1.1b | Transcribe (CTC head) | explicit en | `build/bin/transcribe-cli -m models/parakeet-ctc-1.1b/parakeet-ctc-1.1b-F32.gguf --language en samples/jfk.wav` | English transcript | PASS |
| ctc-0.6b | Transcribe (CTC head) | explicit en | `build/bin/transcribe-cli -m models/parakeet-ctc-0.6b/parakeet-ctc-0.6b-F32.gguf --language en samples/jfk.wav` | English transcript | PASS |
| multitalker-parakeet-streaming-0.6b-v1 | Transcribe (single_speaker_mode, offline / cache-aware att_context_size=[70,13], 1.12s chunk) | explicit en | `build/bin/transcribe-cli -m models/multitalker-parakeet-streaming-0.6b-v1/multitalker-parakeet-streaming-0.6b-v1-F32.gguf --language en samples/jfk.wav` | English transcript with PnC | PASS |
| multitalker-parakeet-streaming-0.6b-v1 | Transcribe (single_speaker_mode) — no-hint | auto/default | `build/bin/transcribe-cli -m <gguf> samples/jfk.wav` (no `--language`; English-only checkpoint) | English transcript with PnC | PASS |
| multitalker-parakeet-streaming-0.6b-v1 | Punctuation/casing | output | same as the explicit-en row | output contains capital letters and `,.?!` | PASS |
| multitalker-parakeet-streaming-0.6b-v1 | Streaming (single_speaker_mode, cache reuse across chunks) | streaming | `build/bin/transcribe-cli -m <gguf> --language en --backend cpu --threads 1 --stream-chunk-ms 1120 --stream-att-right 13 samples/jfk.wav` | byte-equal transcript vs single-speaker one-shot at the default `att_context_size=[70,13]` (1.12s chunk) | PASS |
| multitalker-parakeet-streaming-0.6b-v1 | Other latency settings ([70,0]/[70,1]/[70,6]/[70,13]) | runtime-selectable att_context_size | `… --stream-chunk-ms 1120 --stream-att-right {0,1,6,13} …` | all four R settings stream a valid single-speaker transcript; R=6/13 byte-equal to one-shot, R=0/1 differ only in trailing punctuation (lower lookahead) | PASS |
| multitalker-parakeet-streaming-0.6b-v1 | Batch (offline, single_speaker_mode) | run_batch fast path | `uv run scripts/batch_parity.py --model <gguf> --list <list.txt> --batch-sizes 2,4,8 --backend cpu --language en` + `uv run scripts/batch_tensor_parity.py --model <gguf> --wav samples/jfk.wav --batch 4 --backend cpu` | text byte-equal vs serial at sizes 2/4/8 (golden frozen at `tests/golden/batch/multitalker-parakeet-streaming-0.6b-v1.cpu.json`); same-length CPU tensor parity bit-exact (max_abs=0.0) at batch=4 on jfk.wav; **diverse-length** flash tensor parity bit-exact (max_abs=0.0) across arbitrary length mixes; full test-clean batch-8 WER == batch-1 (2.19%) after the causal var-len pre-encode masking fix (see forward-map Deviations) | PASS |
| multitalker-parakeet-streaming-0.6b-v1 | Multitalker / speaker-attributed ASR (speaker-kernel injection + embedded Sortformer diarization + multi-instance + speaker-tagged segments) | multitalker | `TRANSCRIBE_MULTITALKER_BUNDLE_GGUF=<bundle-F32.gguf> ctest --test-dir build -R parakeet_multitalker` plus `scripts/diar/run_cpp_multitalker.py` / `score_cpwer.py` on AMI-IHM | structural two-speaker smoke in both supervision modes; cpWER vs NeMo `speech_to_text_multitalker_streaming_infer.py` | PASS — bundle GGUFs embed `diar_streaming_sortformer_4spk-v2.1`; `--diarize` runs bounded-state per-speaker streaming encoder/decoder instances and emits speaker-tagged segments. AMI-IHM F32 cpWER: C++ 19.35% kernel / 23.73% masked; NeMo 21.39% / 24.00%. |
| multitalker-parakeet-streaming-0.6b-v1 | Speaker diarization (produce speaker turns) | diarization | same bundle smoke; inspect `transcribe_n_speaker_segments` | non-empty 1-based speaker turns, independent of transcript rows | PASS on bundle GGUFs — embedded Sortformer predictions populate speaker segments; plain GGUFs intentionally retain the single-speaker capability surface. |
| nemotron-labs-unified-asr-0.6b | Transcribe (offline, full context) | explicit fr | `build/bin/transcribe-cli -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf --language fr samples/wer/fleurs-fr/<fr-clip>.wav` | French transcript with PnC matching NeMo | PASS |
| nemotron-labs-unified-asr-0.6b | Transcribe (offline, full context) | explicit es | `build/bin/transcribe-cli -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf --language es samples/wer/fleurs-es/<es-clip>.wav` | Spanish transcript with PnC matching NeMo | PASS |
| nemotron-labs-unified-asr-0.6b | Transcribe (offline) | auto / no hint | `build/bin/transcribe-cli -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf samples/jfk.wav` | English transcript with PnC; no `<lang-XX>` tag emitted | PASS |
| nemotron-labs-unified-asr-0.6b | Locale aliases / auto (library gate) | explicit auto / fr-FR / en-US; es-ES, zz rejected | `build/bin/transcribe-cli -m <gguf> --language auto samples/jfk.wav`, `--language fr-FR samples/fleurs-fr.wav`; `transcribe_decoder_smoke`, `transcribe_parakeet_prompt_language_unit` | auto == no hint (slot 127); fr-FR == fr (slot 8); es-ES (slot 2, untrained column) and unknown codes return UNSUPPORTED_LANGUAGE | PASS |
| nemotron-labs-unified-asr-0.6b | Punctuation/casing | output | same as explicit fr row | output contains capital letters and `,.?!` | PASS |
| nemotron-labs-unified-asr-0.6b | Word timestamps | `--timestamps word` | NeMo `transcribe(..., timestamps=True)` on `samples/fleurs-fr.wav` with a langID prompt manifest, vs `build/bin/transcribe-cli -m <gguf> --timestamps word --language fr samples/fleurs-fr.wav` | 19/19 word texts equal; every start/end within the 80 ms encoder stride. Re-checked on the native-style GGUF vs NeMo 3.1 `transcribe(..., target_lang=..., timestamps=True)`: fleurs-fr 19/19, fleurs-es 22/22, jfk 22/22 words, identical text and 0 ms start/end difference | PASS |
| nemotron-labs-unified-asr-0.6b | Batch (CUDA) | run_batch fast path | `modal run scripts/wer/remote/modal_sweep.py::sweep --models <gguf repo> --quants Q8_0 --batch-sizes 1,8 --n-utts 512 --no-sort-by-length --language en` | batch 8 hypotheses == batch 1. Root cause of the earlier CUDA divergence: in a variable-length batch whose length spread exceeds the [256,256] band, padded queries of short utterances had every flash-mask entry at -inf (key-pad -1e30 cast to F16); CUDA flash attention has no zero-rowsum guard (CPU/Metal do), so those rows became 0/0 = NaN and spread through the conv and the next layer's padded keys, emptying the whole utterance. Fixed in conformer.cpp (clamp the scaled mask to -3e4 when a key-pad mask is present; exact for rows with a real key). Generic: parakeet-tdt-0.6b-v3 had the same failure; the variant-string serial fallback is removed. L4, Q8_0, 512 unsorted utts: before the fix b8 2.94% (14 empty hyps), after b8 1.36% = b1 1.36% (5/512 hyps differ by a case/punctuation token) | PASS |
| nemotron-labs-unified-asr-0.6b | Streaming (buffered RNN-T, chunked_limited_with_rc, language prompt per chunk) | streaming, explicit en/fr/es | `uv run scripts/validate_buffered_streaming.py --nemo <pinned .nemo> --gguf models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf --audio samples/{jfk,fleurs-fr,fleurs-es}.wav --language {en,fr,es} --out <dir>` (default `(L=70, C=13, R=13)`) | per-chunk `audio_in` bit-exact and prompted `enc_out` within tolerance on every chunk vs NeMo's buffered loop with `target_lang` (`speech_to_text_streaming_infer_rnnt.py`); transcripts equal (fleurs-es: C++ adds the trailing `.` from EOS lookahead, documented) | PASS |
| nemotron-labs-unified-asr-0.6b | Other latency settings (card rows 1.12 / 0.56 / 0.16 s) | runtime-selectable (L, C, R) | same harness with `--chunk-secs/--right-secs` 0.56/0.56, 0.16/0.40 (off-menu R=5), 0.08/0.08 | all chunks within tolerance and transcripts equal on jfk/fleurs-fr/fleurs-es at every setting; at 1.12 s LibriSpeech test-clean-512 WER C++ F32 1.40% vs NeMo 1.36% (3/512 normalized hypotheses differ) and FLEURS fr-256 C++ 8.32% vs NeMo 8.09% (0/256 hypotheses differ after case/punctuation normalization; the delta is end-of-stream punctuation); NeMo 3.1's own `speech_to_text_streaming_infer_rnnt.py` (`target_lang`) gives the same transcripts as the in-tree 2.8 loop on all 12 clip x setting pairs | PASS |
| nemotron-labs-unified-asr-0.6b | Batch (offline) | run_batch fast path | `printf '%s\n' samples/{jfk,fleurs-fr,fleurs-es,fleurs-de,fleurs-en,fleurs-ru,ja-long,ru-long-padded}.wav > /tmp/batch8.txt && uv run scripts/batch_parity.py --model <gguf> --list /tmp/batch8.txt --batch-sizes 2,4,8 --backend cpu --language en --golden-in tests/golden/batch/nemotron-labs-unified-asr-0.6b.cpu.json` | CPU and Metal text byte-equal vs serial and vs the frozen 8-utterance golden at 2/4/8 (golden re-frozen for the native style: ja-long changes under full attention); CPU tensor parity bit-exact at batch 4. Long mix (`samples/{product-names,jfk,cj-swimming-drop,fleurs-ru,whole-earth,ja-long,fleurs-es,ru-long-padded}.wav`, 8-84 s): F32 (the ref dtype, which gates) CPU byte-equal to serial at 2/4/8, F16 CPU and Metal and Q8_0 Metal too; Q8_0 CPU differs on 2/8 (ja-long, out-of-domain Japanese; product-names `QuirkQuidQuill` vs `QuirkQuid Quill`): Q8_0 numeric noise, flash tensor parity max_abs <= 7.2e-3 for Q8_0 vs <= 6.6e-4 for F32 at the same padding, the same order as parakeet-unified-en Q8_0 (8.8e-3) on main; GPU batch 8 == batch 1 WER on LibriSpeech (1.69%) and FLEURS bg/de/el (Q8_0, Modal L4, unsorted) | PASS |
| nemotron-labs-unified-asr-0.6b | Long-form (offline > 2 min, [256, 256] window; full attention below) | explicit en | `uv run scripts/wer/run.py --model <F32 gguf> --manifest samples/wer/{tedlium-longform,earnings22-full-3}.manifest.jsonl --language en` vs NeMo 3.1 `rel_pos_local_attn [256,256]` (`reference-multilingual-longform.md`) | TED-LIUM 11 talks C++ 3.44% vs NeMo 3.46% (10/11 talks word-identical, one 18 min talk differs by 15 words); Earnings-22 x3 16.19% = 16.19% (1 word differs). Clips <= 120 s stay full attention: `validate.py all` 20/20 and LibriSpeech test-clean 1.7017% unchanged; batches with a clip past the limit run per utterance (batch_parity OK with a 5 min clip) | PASS |
| all variants | Word timestamps | only if exposed | `transcribe-cli --timestamps word -m <gguf> <wav>` (any variant) | per-word `t0_ms`/`t1_ms` in JSON output | PASS — derived host-side from emit-frame indices (TDT/RNNT) or per-frame argmax (CTC); same code path as the existing v2/v3 word-timestamp gate, no per-variant differences |

### parakeet-ultra (moondream/parakeet-ultra)

Post-trained v3 (same arch/tokenizer/frontend) plus a `vad_head` on the
subsampler that the publisher's runtime (Photon/kestrel) uses to cut long
audio at pauses into <=30 s segments. Reference is kestrel 0.9.1 for
everything (frontend, ASR, VAD head, segmenter); transformers is not used. Intake:
`reports/porting/parakeet/parakeet-ultra/intake.json`.

Oracle (env `scripts/envs/parakeet-kestrel`, selected by the manifest's
`reference.env`). jfk runs `encoder` + `decode`; `dots` (35 s) and
`dots-full` (306 s) run `longform`, which records every VAD scan block,
cut point and per-segment decode in `segments.json`:

```bash
uv run scripts/validate.py ref --family parakeet --variant parakeet-ultra
uv run --project scripts/envs/parakeet-kestrel scripts/wer/run_reference_parakeet_kestrel.py \
  --manifest samples/wer/librispeech-test-clean.manifest.jsonl \
  --out reports/wer/parakeet-ultra-REF.librispeech-test-clean.jsonl
uv run scripts/wer/ingest.py tedlium-longform   # 11 TED-LIUM 3 talks
uv run --project scripts/envs/parakeet-kestrel scripts/wer/run_reference_parakeet_kestrel.py \
  --manifest samples/wer/tedlium-longform.manifest.jsonl \
  --out reports/wer/parakeet-ultra-REF.tedlium-longform.jsonl
```

| Capability | Mode | Command / test | Expected observable | Target | Status |
|---|---|---|---|---|---|
| Transcribe | explicit en | `build/bin/transcribe-cli -m models/parakeet-ultra/parakeet-ultra-F32.gguf --language en samples/jfk.wav` | English transcript with PnC; LibriSpeech test-clean WER within Stage 7 band of the kestrel oracle | MUST PASS | PASS — jfk byte-equal to kestrel; LibriSpeech test-clean 1.8028% = kestrel REF 1.8028% (2620 utts) |
| Transcribe | auto | `build/bin/transcribe-cli -m models/parakeet-ultra/parakeet-ultra-F32.gguf samples/jfk.wav` | English transcript, no hint | MUST PASS | PASS — no-hint jfk byte-equal to kestrel |
| Transcribe | explicit non-English (de/es FLEURS clip) | `… --language de <fleurs-de clip>` | transcript in source language | MUST PASS | PASS — german.wav and fleurs-es-1001146817223348054 byte-equal to kestrel, with and without --language |
| Offline batch | batch | `uv run scripts/batch_parity.py --model <gguf> --list <list.txt> --golden-in tests/golden/batch/parakeet-ultra.cpu.json --batch-sizes 2,4,8 --backend cpu` | per-item transcripts equal to serial | MUST PASS | PASS — run_batch parallel encoder (kestrel masks + per-utterance extent masks); text byte-equal serial vs 2/4/8 on 13 clips incl. 5 long-form (golden tests/golden/batch/parakeet-ultra.cpu.json); same-length CPU tensor parity bit-exact; batch-8 LibriSpeech hyps identical to batch-1 (1.8028%). Batches containing a >30 s clip run per utterance |
| Timestamps (token/word/segment) | output | `… --timestamps word samples/jfk.wav` | monotonic word times, same TDT duration math as v3 | MUST PASS | PASS — word times identical to kestrel (jfk 22, dots 103, dots-full 809 words, 10 ms print precision), monotonic, shifted by segment start on long-form |
| VAD head (`vad_head.*`) speech probabilities | tensor parity | dump `vad.prob` per 80 ms frame vs kestrel `ParakeetTdt.speech_probabilities` (120 s block scan) on long clips | per-frame parity; identical speech regions after threshold 0.5 / 0.1 s bridge / 0.1 s min run | MUST PASS | PASS — vad.b<k>.{mel,pre_encode,proj,ctx,prob} within finalized tolerances on 4 blocks; vad.prob max_abs 1.9e-6 |
| Long-form pause segmentation (>30 s) | long audio | TED-LIUM 3 eleven-talk set, one `transcribe_run` per talk | segment boundaries (sample indices) identical to kestrel `pause_segments` with the VAD head as pause source; stitched text and shifted timestamps match kestrel; WER within Stage 7 band of the kestrel oracle | MUST PASS | PASS — longform.segments exact (0.0) on dots (2 segs) and dots-full (11 segs, 3 scan blocks); stitched transcripts exact; TED-LIUM long-form 2.2195% = kestrel REF 2.2195% (11/11 hyps identical); segmenter unit test vs kestrel fixtures |
| Streaming | streaming | n/a (offline full-context model, `streaming: false`) | n/a | OUT OF SCOPE — no streaming training; publisher's live mode is window re-decoding, not cache-aware | SKIP — not exposed by runtime (offline-only model) |
| Speaker diarization | n/a | n/a | n/a | OUT OF SCOPE — not a diarizer | SKIP — not exposed by runtime |
| Translation | n/a | n/a | n/a | OUT OF SCOPE — not advertised | SKIP — not exposed by runtime |

### orukeet (oruk/orukeet)

Weights-only fine-tune of `parakeet-tdt-0.6b-v3` (Oruk AI, r3 checkpoint).
Half of the encoder's 9-tap depthwise conv taps are frozen fitted Gabor
values, stored as ordinary F32 conv weights; architecture, tokenizer and
frontend are byte-for-byte v3, so no runtime work. Reference is NeMo on
the `.nemo` archive (the publisher's benchmark pipeline), same env as v3.
License is CC-BY-SA-4.0, not CC-BY-4.0. Intake:
`reports/porting/parakeet/orukeet/intake.json`.

| Capability | Mode | Command / test | Expected observable | Target | Status |
|---|---|---|---|---|---|
| Transcribe | explicit en | `build/bin/transcribe-cli -m models/orukeet/orukeet-F32.gguf --language en samples/jfk.wav` | English transcript with PnC; LibriSpeech test-clean WER within Stage 7 band of the NeMo oracle | MUST PASS | PASS — jfk byte-equal to NeMo (validate.py compare 18/18 within the finalized parakeet tolerances, transcript exact); LibriSpeech test-clean gate in Stage 7 |
| Transcribe | auto | `build/bin/transcribe-cli -m models/orukeet/orukeet-F32.gguf samples/jfk.wav` | English transcript, no hint | MUST PASS | PASS — no-hint jfk byte-equal to NeMo |
| Transcribe | explicit non-English (de/ru/uk clips) | `… --language de samples/german.wav` | transcript in source language with correct script | MUST PASS | PASS — german.wav identical with and without --language de; ru-short / uk-short correct Cyrillic transcripts |
| Language detection | auto, non-English | `build/bin/transcribe-cli -m models/orukeet/orukeet-F32.gguf samples/ru-short.wav` (no `--language`) | Russian transcript without a hint; same dispatcher path as v3 | MUST PASS | PASS — ru-short / uk-short / german transcribed in-language with no hint (same dispatcher path as v3) |
| Offline batch | batch | `uv run scripts/batch_parity.py --model <gguf> --list <list.txt> --batch-sizes 2,4,8 --backend cpu` | per-item transcripts equal to serial | MUST PASS | PASS — text byte-equal serial vs 2/4/8 on 7 clips incl. dots (35 s), CPU (golden tests/golden/batch/orukeet.cpu.json, list tests/golden/batch/orukeet.list). product-names.wav (56 s) flips one near-tie token ('QuidQuil' vs 'Quid Quill') at batch 4/8 in a mixed-length batch; parakeet-tdt-0.6b-v3 Q8_0 shows the identical flip on the same clip, so it is a pre-existing runtime property of the family on long padded clips, not this checkpoint, and the clip is excluded from the golden |
| Timestamps (token/word/segment) | output | `… --timestamps word samples/jfk.wav` | monotonic word times, same TDT duration math as v3 | MUST PASS | PASS — 22 monotonic word spans on jfk, same TDT duration math as v3 |
| Streaming | streaming | n/a (offline full-context model, `streaming: false`) | n/a | OUT OF SCOPE — no streaming training | SKIP — not exposed by runtime (offline-only model) |
| Speaker diarization | n/a | n/a | n/a | OUT OF SCOPE — not a diarizer | SKIP — not exposed by runtime |
| Translation | n/a | n/a | n/a | OUT OF SCOPE — not advertised | SKIP — not exposed by runtime |

## Open decisions before Stage 3 (convert)

These decisions block converter design for the new variants and should
be resolved before the corresponding port enters porting-3-convert:

1. **TDT_CTC head disposition** (`tdt_ctc-1.1b`, `tdt_ctc-110m`):
   ship the TDT head only at runtime, or expose both? Recommended:
   TDT-only for v1 since the pure CTC variants (`ctc-*`) cover that
   path. Drop unused CTC head weights from the GGUF to save ~vocab*d
   floats per model.
2. **CTC variant intake routes through `.nemo`, not HF config/safetensors**
   (`ctc-1.1b`, `ctc-0.6b`): both repos ship a `.nemo` archive alongside the
   HF-Transformers files. The CTC intakes are pinned to the `.nemo` as
   the authoritative source — same path as v2/v3 and the rest of the
   family. The HF `config.torch_dtype=bfloat16` field is misleading
   metadata (training/optimizer dtype, not storage); the `.nemo`
   state_dict and the parallel HF safetensors are both F32. Trust
   storage (F32) for the reference-dtype GGUF; produce BF16 in Stage 5
   quants.

   Preflight Gate A is `.nemo`-aware (see Tooling section): when
   `intake.reference_framework == "nemo"` AND a `.nemo` is in the repo
   siblings, preflight streams `model_config.yaml` out of the archive
   and uses it as the reference for the frontend check, while skipping
   HF `config.json`'s `torch_dtype` for the dtype check. All 10
   parakeet variants now Gate A at WARN-or-PASS (the WARN is "no
   GGUF yet at Stage A", which is expected pre-convert).
3. **Unified-en streaming**: the model carries shared offline+streaming
   weights. v1 transcribe.cpp port targets OFFLINE only. Streaming is
   the same weights, deferred until streaming infra lands.
4. **n_mels for `.nemo`-only variants**: 80 vs 128 confirmed at
   convert time from `model.cfg.preprocessor.features` inside the
   .nemo archive. Wrong default silently degrades WER without
   changing tensor shapes elsewhere.
5. **Layer-0 speaker-kernel injection** (`multitalker-parakeet-streaming-0.6b-v1`):
   RESOLVED at Stage 2. The single-speaker path is NOT numerically identical
   to `nemotron-speech-streaming-en-0.6b`. `EncDecMultiTalkerRNNTBPEModel`
   registers a `forward_pre_hook` on `encoder.layers[0]` (from
   `SpeakerKernelMixin`, `spk_kernel_layers=[0]`) that fires
   **unconditionally** — even with no diarization / speaker targets. In
   single-speaker mode the hook computes, at the INPUT of conformer layer 0:
   `x += spk_kernels.0(x)` (speaker mask defaults to all-ones) then
   `x += bg_spk_kernels.0(0)` (background mask defaults to zeros → a constant
   bias vector). Each kernel is an FF block:
   `Linear(1024,1024) → ReLU → Dropout(id at eval) → Linear(1024,1024)` with
   bias. Stage 3 MUST export `spk_kernels.0.{0,3}.{weight,bias}` and
   `bg_spk_kernels.0.{0,3}.{weight,bias}` (2 FF modules) and emit a GGUF KV
   marking layer-0 injection; Stage 4 MUST apply the injection at the layer-0
   input. Skipping it silently degrades single-speaker WER (a structural-cfg
   distinction, not a shape change).

   **Multitalker integration (DONE).** Bundle GGUFs embed the validated
   streaming Sortformer checkpoint. The runtime feeds its per-frame
   predictions into target/background masks, maintains one cache-aware
   encoder/decoder state per active speaker, and merges the resulting text
   into speaker-tagged segment rows. Plain GGUFs preserve the original
   single-speaker path.

   **Stage 3 resolution (DONE).** `convert-parakeet.py` gates emission on a
   `spk_kernel_layers` profile key. The 8 source tensors are emitted verbatim
   (fp32 passthrough) under the loader's `enc.` prefix, keeping the source
   layer index and the parameter-free `.1`/`.2` Sequential slots implicit:
   - `spk_kernels.<L>.{0,3}.{weight,bias}` → `enc.spk_kernel.<L>.{0,3}.{weight,bias}`
   - `bg_spk_kernels.<L>.{0,3}.{weight,bias}` → `enc.bg_spk_kernel.<L>.{0,3}.{weight,bias}`

   Both Linear slots are `[1024,1024]` + `[1024]` bias. The layer-0 injection
   is marked by three KVs Stage 4 reads:
   `stt.parakeet.encoder.spk_kernel_type` (`"ff"`),
   `stt.parakeet.encoder.spk_kernel_layers` (int array, `[0]`), and
   `stt.parakeet.encoder.add_bg_spk_kernel` (bool, `true`). The loader binds
   these tensors and applies the injection in both offline and streaming
   encoder graphs.

## Tooling: NeMo-aware preflight

`scripts/preflight.py` knows how to read `.nemo` archives when the
intake declares NeMo as the reference framework. Behavior:

- `load_reference_state` checks the HF repo siblings for a `*.nemo`
  file when `intake.reference_framework == "nemo"`.
- If present, it streams the archive via `HfFileSystem` (no full
  download — `tarfile.open(mode="r|")` reads forward only), pulls
  `model_config.yaml` out, and translates the `preprocessor` block
  into the same shape `_frontend_from_preprocessor` already
  understands (mapping `features → feature_size`, `preemph →
  preemphasis`, etc.).
- The reference dict carries a `nemo_authoritative=True` flag.
  `check_dtype` then skips HF `config.json`'s `torch_dtype` —
  for NeMo families that field is training metadata, not storage,
  so comparing it against the intake's declared dtype produces
  false-positive FAILs. Storage dtype is verified at Gate B against
  the converted GGUF.

This means the family-wide intake convention (".nemo is canonical")
is now actually honored end-to-end by the tooling. No per-variant
overrides; non-NeMo families are unaffected.

## Gaps

- Manifests record `hf_revision` but not local artifact hashes.
- Default CTest no longer has Parakeet source-tree numerical golden
  payloads; use `validate.py` for numerical comparison.
- Encoder dimensions for the .nemo-only variants (1.1b, 110m, rnnt,
  unified, ctc) are not locked at intake time; they are read from the
  archive during Stage 3 convert. Each intake's `intake_gaps`
  enumerates this.
- Two F16 roundings found while porting `parakeet-ultra` apply to every
  parakeet variant but are fixed or bypassed for ultra only: the vendored
  `ggml_conv_2d` im2cols the subsampler's pointwise convs to F16 (~3e-4 rel
  at `enc.pre_encode.out`; ultra opts into `ConvPolicy::pre_encode_f32_pointwise`),
  and flash attention casts the rel-pos score bias to F16 (~1e-3 rel at
  `enc.final`; ultra's tensor regime sets `TRANSCRIBE_NO_FLASH=1`). The other
  variants' tolerances were measured with both in place. Before tightening
  them, enable the F32 pointwise path and the no-flash regime and re-validate.
  See the forward map's ultra notes.

## Stage 3 conversion notes

Per-variant decisions surfaced during Stage 3 (`porting-3-convert`).

### `parakeet-ultra`

- **HF-safetensors input path** — moondream ships only `config.json` +
  `model.safetensors` + `tokenizer.json` (no `.nemo`).
  `load_hf_safetensors_model()` renames HF keys to NeMo keys through an
  explicit rule table (an unmapped name is an error), builds a NeMo-shaped
  cfg from `config.json` (asserting silu FF, relu joint, k=3/s=2
  subsampling, no attention/conv bias), and hands the shared NeMo write
  path the same surface `_DirectNemoArchive` does. Key renames:
  `subsampling.layers.N`→`pre_encode.conv.N`, `subsampling.linear`→
  `pre_encode.out`, `{q,k,v,o}_proj`→`linear_{q,k,v,out}`,
  `relative_k_proj`→`linear_pos`, `bias_{u,v}`→`pos_bias_{u,v}`,
  `conv.norm`→`conv.batch_norm`, `encoder_projector`→`joint.enc`,
  `decoder.decoder_projector`→`joint.pred`, `joint.head`→`joint.joint_net.2`.
- **F16 at rest → F32 GGUF** — 356 F16 tensors are upcast (exact). The
  F32 GGUF is the parity artifact; F16 loses nothing at rest.
- **Tokenizer from `tokenizer.json`** — `_HfBpeAsSpm` rebuilds the
  SentencePiece surface: scores are 0 for the 274 user-defined pieces and
  `-(id-274)` after; every non-unk piece NORMAL. The emitted
  tokens/scores/types equal the v3 `.nemo` tokenizer.model exactly
  (8193 entries incl. `<blank>`, checked against the cached v3 archive).
- **VAD head** — emitted as `vad.{proj,ctx,out}.{weight,bias}`, PyTorch
  `[out, in, k]` layout. `policy.cpp` and `reference_dtype_for` route
  `vad.*.weight` to the Conv bucket, so the head stays F32 in every quant
  preset (0.2M params; quantizing it could move cut points).
- **Segmenter constants in the GGUF** — kestrel's VAD threshold (0.5),
  min speech/gap (0.1 s), min pause (0.2 s), segment cap (30 s), min
  segment (1 s) and scan block (120 s) are written as
  `stt.parakeet.vad.*` / `stt.parakeet.segmenter.*` so the C++ segmenter
  reads them rather than hard-coding a second copy.
- **Frontend** — `stt.frontend.dither = 0` (kestrel never dithers; the C++
  frontend reads but does not apply dither). Window `hann` (symmetric, as
  NeMo and kestrel use).
- **Languages** — same 25 as v3, written in the moondream card's order.

### `parakeet-tdt-1.1b`

- **VARIANT_PROFILES dispatch** — keying by `decoder.vocab_size` was
  ambiguous (`tdt-0.6b-v2` and `tdt-1.1b` both ship a 1024-token SPM).
  Re-keyed by output slug; `expected_vocab_size` is asserted at
  convert time. `general.size_label = "1.1B"`, `general.version = "v1"`
  (the upstream repo carries no version suffix).
- **Encoder `use_bias` resolution from state_dict** — NeMo's
  `model.cfg.encoder` for tdt-1.1b *omits* `use_bias`, while the
  `ConformerEncoder` constructor default is `True`. Trusting the
  YAML (with `.get(..., False)`) silently dropped 462 bias tensors.
  The converter now probes `encoder.layers.0.feed_forward1.linear1.bias`
  in the state_dict and treats that as authoritative; v2/v3 still
  resolve to `False` (they have zero linear/conv biases). The new
  `ENCODER_BLOCK_BIAS_TABLE` walks 11 bias tensors per layer when
  `use_bias=True`.
- **Preflight tokenizer alignment** — RNNT/TDT GGUFs pad the
  tokenizer table by one for the blank/start-state token (lives in
  the predictor embed but not in the upstream SPM). Intakes declare
  the SPM-only vocab. `scripts/preflight.py` now backs the blank out
  of the GGUF count when `tokenizer.ggml.blank_token_id == len-1`,
  so the comparison stays apples-to-apples.
- **Stage 4 follow-ups** — the C++ encoder builder rejects
  `(num_mels=80, subsampling_factor=8)` ("only 8/128 implemented");
  it also does not consume the new `enc.blocks.{i}.*.bias` tensors
  even when `stt.parakeet.encoder.use_bias=true` is read. Both are
  Stage 4 (`porting-4-cpp`) work; the GGUF carries the data Stage 4
  will need.

### `parakeet-rnnt-0.6b`, `parakeet-rnnt-1.1b`, `parakeet-unified-en-0.6b`

- **Predictor / joint hparams resolved at convert time, not from cfg
  alone** — NeMo serializes these YAMLs with empty `prednet={}` /
  `jointnet={}` after instantiation (the constructed module carries
  the values; the cfg dump does not). The new
  `resolve_runtime_hparams()` step in the converter prefers the live
  `model.joint` instance attrs (`joint_hidden`, `activation`,
  `num_extra_outputs`) and falls back to state_dict shapes for the
  predictor (`pred_hidden = embed.shape[1]`, `pred_n_layers` = count
  of `dec_rnn.lstm.weight_ih_l<i>`).
- **TDT durations made optional** — pure RNNT variants have no
  `decoding.durations`. The converter writes `stt.parakeet.tdt.*`
  only when durations are present; an asserted invariant
  (`num_extra_outputs == len(durations)`) fails fast on a malformed
  TDT checkpoint. v2/v3/tdt-1.1b paths unchanged (durations are
  present and match).
- **`general.basename`** — now per-profile (`profile.get("basename",
  "parakeet-tdt")`). RNNT-class variants emit `"parakeet-rnnt"`;
  TDT variants keep `"parakeet-tdt"` via the default. Pure
  descriptive metadata; the loader does not gate on it.
- **unified-en archive load** — NeMo 2.7.x's `ConformerEncoder` does
  not accept the streaming kwarg `att_chunk_context_size` that
  unified-en's YAML carries, so `ASRModel.from_pretrained()` fails.
  The converter now falls back to a direct .nemo archive read
  (model_config.yaml + model_weights.ckpt + SPM tokenizer.model)
  via `_DirectNemoArchive`, which exposes only the surface
  `convert()` consumes. Streaming KVs are not emitted; per the
  family-level decision, v1 transcribe.cpp targets offline only.
- **Stage 4 follow-ups (RNNT)** — the C++ loader's
  `read_parakeet_hparams` requires `stt.parakeet.tdt.durations`,
  so the loader-open smoke fails at "gguf load error" for all 3
  RNNT GGUFs. Stage 4 will need to either (a) make the durations
  KV optional and branch on a head-kind discriminator, or (b)
  introduce `stt.parakeet.head_kind = "rnnt"|"tdt"` and let the
  family handler dispatch. The 1.1b geometry caveat from the TDT
  round (`num_mels=80, subsampling_factor=8`) applies equally to
  rnnt-1.1b.

### `parakeet-ctc-0.6b`, `parakeet-ctc-1.1b`

- **Head-kind discriminator KV introduced** —
  `stt.parakeet.head_kind` is now written by every variant
  (`"tdt"` / `"rnnt"` / `"ctc"`). Stage 4's loader should treat the
  key as optional with default `"tdt"` for backwards compat with
  v2/v3 GGUFs already in circulation.
- **CTC head tensors** — the entire CTC head is a single 1×1 conv:
  `decoder.decoder_layers.0.weight` (`(vocab+1, d_model, 1)`) and
  `decoder.decoder_layers.0.bias` (`(vocab+1,)`). Flattened in the
  GGUF to `head.ctc.weight` / `head.ctc.bias`. No predictor, no
  joint, no LSTM — `convert()` branches on `head_kind == "ctc"` and
  walks `CTC_HEAD_TABLE` instead of the predictor + joint walks.
- **`stt.parakeet.predictor.*` and `stt.parakeet.joint.*` skipped
  for CTC** — there is no predictor or joint to describe. CTC
  GGUFs carry only the encoder hparams + frontend + head_kind.
- **`cfg.decoder.num_classes` vs `vocab_size`** —
  ConvASRDecoder names the SPM vocab `num_classes`; RNNTDecoder
  uses `vocab_size`. `read_hparams` now falls back from the
  former to the latter so a single read works across head kinds.
- **Stage 4 follow-ups (CTC)** — the C++ loader currently always
  reads `stt.parakeet.predictor.hidden` etc., so loader-open fails
  on CTC GGUFs at "predictor.hidden missing". Stage 4 must gate
  predictor/joint/tdt reads on `stt.parakeet.head_kind`. Geometry
  caveat (80 mels, sub=8) applies to both CTC variants.

### `parakeet-tdt_ctc-110m`, `parakeet-tdt_ctc-1.1b`

- **Hybrid → TDT-only at runtime** — per Open-decisions #1, the
  hybrid checkpoints ship as TDT-only and the auxiliary CTC head is
  silently dropped. The pure `ctc-*` variants cover the CTC path,
  so duplicating the head wastes ~vocab×d floats per file.
  Implementation: profile carries `head_kind="tdt"` so the converter
  walks the standard TDT path (predictor + joint + durations); a
  separate `drop_aux_ctc` flag (derived from `"tdt_ctc" in slug`)
  adds `ctc_decoder.*` to the expected-unused prefix list so the
  unconsumed-key check stays meaningful.
- **Direct .nemo load for tdt_ctc-1.1b** — NeMo's `restore_from()`
  extracts the full ~4.4 GB tar to a temp dir before reading, which
  doubles transient disk usage. The 1.1b convert blew the disk budget
  on a system that already had the family in `models/`. New profile
  flag `prefer_direct_load=True` short-circuits NeMo's class
  instantiation when a cached `.nemo` is present and routes through
  `_DirectNemoArchive`. The 110m hybrid keeps the standard NeMo path
  (small enough to extract).
- **Stage 4 follow-ups (tdt_ctc)** — the GGUFs load cleanly through
  the existing TDT KV path; runtime fails at the same `(num_mels=80,
  subsampling_factor=8)` geometry as tdt-1.1b.
- **Local attention on tdt_ctc-1.1b only** — uniquely among the 10
  variants, tdt_ctc-1.1b uses NeMo's `LocalAttRelPositionalEncoding`
  with `att_context_size=[128,128]`. The pos_emb buffer is sized
  `[2W+1, d]` (257 instead of 2T-1) and attention is band-restricted
  to ±128 frames per query. C++ honors this via two new GGUF KVs
  (`stt.parakeet.encoder.att_context_{left,right}`, default `-1` =
  full attention) and a -INF row pad on `matrix_bd` before `rel_shift`,
  which moves out-of-band keys to -INF in the post-softmax scores.
  Math is exact for any T (including T > 2W+1).

### `nemotron-speech-streaming-en-0.6b`

The first cache-aware streaming variant in the family. Same 24-layer /
d_model=1024 / n_mels=128 / RNNT-head geometry as `parakeet-unified-en-0.6b`,
but trained with chunked attention + causal conv + LayerNorm rather than
full attention + symmetric conv + BatchNorm. transcribe.cpp supports both
offline transcription and cache-aware streaming. The chunked-attention mask,
causal conv, and LayerNorm conv module are all
preserved at inference so the offline transcript reproduces NeMo's
published 2.32% LibriSpeech test-clean WER at `att_context_size=[70,13]`
(1.12s chunk, w/o PnC).

- **`att_context_style="chunked_limited"`** — NeMo cache-aware streaming
  uses a fundamentally different attention mask from `tdt_ctc-1.1b`'s
  `LocalAttRelPositionalEncoding`. The pos_emb buffer stays at the full
  `2T-1` length (the rel-pos bias is unchanged from offline parakeet),
  but an additive `[T_k, T_q]` mask is layered on `matrix_bd` before
  flash-attn: chunks of `right+1 = 14` frames each see the prior
  `left/(right+1) = 5` chunks. The mask is built host-side in
  `model.cpp` from the resolved `(left, right)` hparams and uploaded as
  a graph input that broadcasts across heads. The C++ loader reads
  `stt.parakeet.encoder.att_context_style` as optional (default
  `"regular"`) so every other variant keeps its existing semantics.

- **Causal `CausalConv2D` pre_encode + `conv_context_size="causal"`
  depthwise** — `is_causal=true` on the upstream model swaps every conv
  in `ConvSubsampling` for `CausalConv2D` (asymmetric `F.pad(left=k-1,
  right=stride-1)` on both spatial axes; for k=3 / s=2 that's
  `(left=2, right=1)`), shifting both the freq output (128 → 65 → 33 →
  17, so `pre_encode.out` is `(4352, 1024)` instead of `(4096, 1024)`)
  and the time output. Same flag also retunes the Conformer block's
  depthwise conv from centred `(k-1)/2` padding to `[k-1, 0]` (= 8/0
  for k=9). New optional GGUF KVs:
  `stt.parakeet.encoder.conv_context_{left,right}` (defaults `-1, -1` =
  symmetric centred). C++ loader synthesises asymmetric pre/right zero
  pads via `ggml_concat` before `ggml_conv_2d_dw_direct` (which only
  takes a single symmetric padding value per axis).

- **`conv_norm_type="layer_norm"`** — the Conformer block's post-depthwise
  norm is LayerNorm rather than BatchNorm. NeMo keeps the Python
  attribute named `batch_norm` even when the module is swapped, so the
  GGUF carries the affine scale/bias under `enc.blocks.<i>.conv.bn.weight`
  / `…bn.bias` for both variants — the converter only omits
  `running_mean` / `running_var` when `conv_norm_type="layer_norm"`. The
  loader reads `stt.parakeet.encoder.conv_norm_type` as optional
  (default `"batch_norm"`), skips the load-time BN fusion when LN, and
  the conformer block applies an unfused per-channel mean/std normalise
  + affine instead of the fused mul+add.

- **`fe_normalize="none"`** — NeMo's `preprocessor.normalize` is `"NA"`
  on this model; `normalize_batch` falls through and emits raw log-mel.
  Canonicalised to the schema enum `"none"` by
  `gguf_common.canonicalize_normalize`. The C++ mel frontend gained a
  new `none` branch that emits raw log-mel and applies NeMo's
  seq_len-based masking (frames `>= n_samples / hop_length` zeroed to
  match `FilterbankFeatures.forward`'s post-normalize mask). Loader
  accepts `"per_feature"` and `"none"`.

- **Stage 4 numerical regime / drift profile** — finalised tolerances
  live in `tests/tolerances/nemotron-speech-streaming-en-0.6b.json`
  (per-variant scope, *not* folded into the family file, so the looser
  unnormalised-log-mel magnitudes don't widen sibling budgets). Drift
  is concentrated on the first / last 1-2 frames of pre_encode + early
  block outputs (CausalConv2D edge accumulation + reflect-pad STFT
  summation-order differences); centre frames match below 1e-3 across
  every layer, and the encoder's output norm + final LayerNorm collapse
  the boundary noise back to typical 24-layer fp32 noise (max_abs ~4e-3
  at `enc.final`).

- **WER reproducibility** — F32 C++ scores **2.31%** on the full 2620-
  utterance LibriSpeech test-clean (same whisper-normalizer used
  upstream), under the upstream-reported 2.32%. F16 / Q8_0 / Q6_K stay
  within ±0.02; Q5_K_M / Q4_K_M drift to 2.34% / 2.38% (still within
  the bootstrap CI overlap with F32 but flagged per the Stage 7
  "> ref + 0.01" rule).

### `nemotron-3.5-asr-streaming-0.6b`

The multilingual successor to `nemotron-speech-streaming-en-0.6b`. Same
cache-aware streaming FastConformer geometry (24L / d_model=1024 /
n_mels=128 / subsampling=8 / RNN-T head), so the chunked_limited
attention mask, causal `CausalConv2D` subsampling, `conv_norm_type=
layer_norm`, and `fe_normalize="none"` notes above all carry over
unchanged. The deltas this variant adds:

- **Prompt-conditioned RNN-T (`EncDecRNNTBPEModelWithPrompt`)** — the
  single biggest difference from the predecessor. The NeMo class carries
  a `target_lang` prompt with `num_prompts=128` and a built-in
  `prompt_dictionary` mapping locale strings (and aliases like `en` →
  `en-US`, `enGB` → `en-GB`) to a prompt index. At inference the resolved
  index becomes a 128-d one-hot, broadcast over time and concatenated to
  the 1024-d encoder output (`in_dim = 1024 + 128 = 1152`), then projected
  by a 2-layer MLP back to d_model before the RNN-T joint
  (`prompt.mlp.0` input linear → activation → `prompt.mlp.2` output
  linear). The converter emits the MLP weights plus three GGUF KVs the
  loader requires when prompts are present:
  `stt.parakeet.prompt.num_prompts`, the `stt.parakeet.prompt.dictionary`
  locale→index map, and `stt.parakeet.prompt.auto_id` (the index used for
  `target_lang=auto`). A target language **must** be resolved per call —
  there is no implicit default; a silent zero-prompt fallback would
  transcribe non-English audio as nonsense while still looking plausible
  on English `jfk.wav` (textbook structural-cfg failure mode), so the
  loader hard-errors on an unsupported tag instead.

- **13087-token SPM vocab with 39 explicit `<lang-XX>` tokens** — vs the
  predecessor's 1024. The auto-language tag (`<en-US>`, `<de-DE>`,
  `<zh-CN>`, …) is a real SPM token emitted by the model in
  `target_lang=auto` mode, not runtime-injected text; word-boundary
  aggregation skips these tag tokens. The RNN-T joint output dim tracks
  the full 13087 vocab.

- **Aux CTC head dropped at conversion** — the checkpoint is a hybrid
  RNNT+CTC model (`ctc_loss_weight=0.1`, a regularization weight, not a
  runtime selector). Per family Open-Decision #1 (the `tdt_ctc`
  precedent) the converter ships only the RNN-T head; the aux CTC weights
  are training scaffolding, so CTC-argmax timestamps are not available.

- **`att_context_size` left context is 56 frames (4480 ms)** vs the
  predecessor's 70. The `.nemo` ships four trained settings —
  `[[56,3],[56,0],[56,6],[56,13]]` (320 / 80 / 560 / 1120 ms chunks). The
  runtime selector exposes all four via `--stream-att-right {0,3,6,13}`
  with `--stream-chunk-ms 1120`; R=1 (160 ms) appears on the model card
  but is NOT in the trained set, so it is deliberately not exposed.
  Offline transcribe defaults to `[56,13]` and is byte-equal to streaming
  R=13.

- **License: OpenMDW-1.1** (the predecessor was "NVIDIA Open Model
  License"); the Stage 8 HF card YAML carries the updated string.

- **WER reproducibility** — Stage 7 sweep (offline `[56,13]`,
  `--language en-US`, Modal L4 CUDA) hits the measured-Oracle gate on both
  the intake acceptance set and the supplementary LibriSpeech set. FLEURS
  test en: F32 C++ **7.97%** vs NeMo Oracle 7.99% (gate ≤ 8.00, PASS).
  LibriSpeech test-clean: F32 C++ **3.04%** vs Oracle 3.03% (gate ≤ 3.04,
  PASS, at ceiling). F16/Q8_0/Q6_K/Q5_K_M sit inside the REF 95% CI on
  both sets; Q4_K_M is the outlier (FLEURS 8.49%, LS 3.30%). All quants
  user-accepted. See `reports/wer/nemotron-3.5-asr-streaming-0.6b.*.summary.md`.

## Phonon-2 conversion-first variant

Source `FermionResearch/Phonon-2@7e153e4`; dense Transformers publisher
reference, `scripts/envs/parakeet-phonon`, and
`scripts/dump_reference_parakeet_phonon.py`. See
[the variant documentation](../../models/phonon-2.md) for reproduction,
reference pins, scope and attribution.

The source uses the existing v3 FastConformer/TDT geometry and tokenizer,
with English-only capability metadata. Container reconstruction is independent
of the publisher reader and is checked exactly against it. No custom packed
ggml types, external runtime, or public ABI is added.

Transformers masks every subsampler convolution, including pointwise bias
on invalid frames. KV `encoder.length_masking=transformers` shares the
existing floor-derived valid lengths and F32 pointwise compute, but applies
valid masks after pointwise/ReLU. This is equivalent on valid frames because
pointwise kernels have temporal width 1. The existing `kestrel` and `none`
values preserve their prior behavior. `tdt.symbol_budget=global` reproduces
Transformers' blank progress and generation length budget.

Full LibriSpeech test-clean WER was measured against the publisher reference
for CPU serial and Metal serial/batch-8; the native runs passed the WER gate.
Full CPU batch-8 was skipped at the user's request. Metal still exceeds the
strict CPU-reference tensor tolerances. Packed compute, deployment
quantization and publication readiness are not claimed. Detailed evidence is
recorded in
`reports/porting/parakeet/phonon-2/_porting-log.md`.
