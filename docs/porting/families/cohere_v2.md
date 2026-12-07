# Cohere Transcribe 2

Status: port complete (Stages 1-8; both variants).
Stage 4 is green at the reference dtype on CPU, on both the project-default
and the native build, with owner-accepted tolerances: 69/69 transcripts and
word lists are exact (final gate 2026-11-29, 4a4e08f9 with the port). Stage 5 quant matrix done, including the down_proj bump. Stage 6 perf
rounds 1-2 are adopted; the 4750U publication rows are in the catalog, the M1
numbers are hand tables on the model pages, and there are no M4 Max rows.
Stage 7 is done: LibriSpeech test-clean for all 6 presets and FLEURS Q8_0 for
14 languages, CUDA, b8. Stage 8 docs and the HF card specs are written.
The port was validated on Cohere's pre-release checkpoints; the released
weights are byte-identical (`model.safetensors` sha256 `4b59b6ce...` nano,
`fa297096...` 2B).

## Identity

- Family key: `cohere_v2` (a new family, not a variant of `cohere`)
- Upstream architecture string: `cohere_asr_v2`
  (`CohereAsrV2ForConditionalGeneration`, `CohereAsrV2Processor`)
- Hugging Face repo: `CohereLabs/cohere-transcribe-2.0-nano`
- Hugging Face revision: `f99c59783033a47d6258fc658ed64b6e5be9c2de`
- 2B: `CohereLabs/cohere-transcribe-2.0` @
  `2562dea0dd1c526a942d5e5c2b53a2af53d8b401`
- License: Apache 2.0 (datasheet)
- Variants (shipped name = HF repo name):
  - `cohere-transcribe-2.0-nano` (450M;
    encoder 768 x 24, ffn 2304; decoder 1024 x 4; boundary head on encoder
    layer 18). Ported first.
  - `cohere-transcribe-2.0` (2B; encoder
    1280 x 48, ffn 3840; decoder 1024 x 8; boundary head on layer 24).
    Same `processor_config.json` and `tokenizer.json`. Second.
    Verified at 2B intake: config.json differs from nano only in encoder
    width/depth/ffn, decoder layers, decoder `encoder_hidden_size` and
    `word_boundary_layer`; encoder head_dim is 160 (8 heads; nano 96).
    Tokenizer, processor, generation config and the 28 parity wavs are
    byte-identical; the tensor-name set is identical.

Architecture: FastConformer-variant encoder (8x conv subsampling, 256 ch,
k3 s2, SiLU; RoPE theta 1e4; RMSNorm eps 2.44140625e-10; macaron SwiGLU
FFNs with bias and residual scale 0.5; qk_norm; biased attention output;
BatchNorm conv module, kernel 9) -> 768->1024 bridge -> GQA decoder
(8q/4kv, head_dim 128, RoPE, RMSNorm, SwiGLU, full-MHA cross attention with
q/k norms, tied embeddings, vocab 16384). Two timestamp heads hang off the
encoder: a CTC head on layer 8 (14965 classes, 80 ms frames) and a word
boundary head on layer 18 (nano) that refines word times to 10 ms.

Prompt: `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
<|verbatim|clean|> <|lang|>` = `[13764, 7, 4, 5, 221|222, <lang>]`;
`language=auto` uses `<|unklang|>` (21). Languages: ar de el en es fr it ja
ko nl pl pt vi zh. The model never emits a language token.

## References

- Canonical reference: Cohere's Transformers implementation
  (`src/transformers/models/cohere_asr_v2/`, now on Transformers main). The
  port was validated against its pre-release version (5.24.0.dev0 @
  `213897d6`), which the released checkpoints' `alignment_head_config` layout
  supersedes; the converter reads both layouts. The feature extractor is
  `src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py`
  (shared with v1). Installed in `scripts/envs/cohere_v2`.
- Instrumented reference: the same implementation, through
  `scripts/dump_reference_cohere_v2_transformers.py` (`decode`, `longform`,
  `parity-check`). Forward hooks on the README path's own pass
  (`apply_transcription_request` -> `generate(return_word_timestamp_logits=True)`
  -> `decode` -> `align_word_timestamps`) capture the encoder blocks and
  their RMSNorm/FFN/attention/conv intermediates, both timestamp heads, the
  decoder prefill and teacher-forced logits; alignment.json replays the
  word-timestamp path (CTC labels, forced alignment, anchors, DP boundaries).
  The parity reference is fp32 compute on the BF16 weights, dither 0.0.
- Cross-check references:
  - `parity/samples.json` + 28 FLEURS clips in each HF repo: transformers
    transcripts (verbatim and clean), boundary-head and CTC word times, and
    NeMo transcripts, produced in fp32 / sdpa / greedy / batch 1 with
    dither 1e-5 (so a cross-check, not the bit-exact oracle, which runs
    with dither 0.0). NeMo differs from transformers only by inference
    dither.
    Intake check: the reference env reproduces the `en_us-1671` clip's
    transcripts and boundary-head word times exactly (fp32 CPU).
  - Cohere's precision notes: `~/code/handy-computer/cohere_v2-GGUF-HANDOVER.md`.
  - Datasheet: `~/code/handy-computer/cohere_v2-datasheet-p{1,2}.png`.

Frontend source of truth: the repo has no `preprocessor_config.json`; the
feature extractor settings are nested in `processor_config.json`
(`feature_extractor`). The intake frontend block was filled from that block
and the feature extractor code: 16 kHz, 128 slaney mels, n_fft 512, win 400
symmetric Hann (`periodic=False`), hop 160, center with constant padding,
preemphasis 0.97, log(x + 2^-24), per-feature mean/std over valid frames
(n-1, +1e-5). Dither is OFF: the config ships 1e-5 (transformers adds
seeded torch noise), but per the owner the oracle dumps use dither 0.0, as
in the v1 cohere port, and the C++ does no dither.

## Commands

Reference env (once per machine):

```bash
uv sync --project scripts/envs/cohere_v2
```

Reference run (README path; transcript plus word timestamps):

```bash
uv run --project scripts/envs/cohere_v2 \
  ~/code/handy-computer/transformers-cohere-asr-v2/transformers-cohere-asr-v2/cohere_asr_v2_quickstart.py \
  --nano --audio samples/jfk.wav --language en
```

Reference dumps (71 manifest cases; `--case <id>` for one):

```bash
uv run scripts/validate.py ref --family cohere_v2 --variant cohere-transcribe-2.0-nano
```

Reproduce the checkpoint's `parity/samples.json` with its own settings
(fp32, dither 1e-5), as a check of the reference environment:

```bash
uv run --project scripts/envs/cohere_v2 scripts/dump_reference_cohere_v2_transformers.py \
  parity-check --model CohereLabs/cohere-transcribe-2.0-nano \
  --revision f99c59783033a47d6258fc658ed64b6e5be9c2de \
  --out build/cohere_v2/parity_samples_check.fp32-dither1e-5.json
```

Reference WER:

```bash
uv run --project scripts/envs/cohere_v2 scripts/wer/run_reference_cohere_v2_transformers.py \
  --model CohereLabs/cohere-transcribe-2.0-nano \
  --revision f99c59783033a47d6258fc658ed64b6e5be9c2de \
  --manifest samples/wer/librispeech-test-clean.manifest.jsonl \
  --out reports/wer/cohere-transcribe-2.0-nano-REF.librispeech-test-clean.jsonl
uv run scripts/wer/score.py reports/wer/cohere-transcribe-2.0-nano-REF.librispeech-test-clean.jsonl
```

Conversion (Stage 3 writes the converter; the output must land in
`models/cohere-transcribe-2.0-nano/`, not the HF repo slug):

```bash
HF_HUB_OFFLINE=1 uv run --project scripts/envs/cohere_v2 \
  scripts/convert-cohere_v2.py CohereLabs/cohere-transcribe-2.0-nano \
  --revision f99c59783033a47d6258fc658ed64b6e5be9c2de
# -> models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf
# (the 2B: CohereLabs/cohere-transcribe-2.0 -> models/cohere-transcribe-2.0/)
```

Validation:

```bash
uv run scripts/preflight.py --family cohere_v2 --variant cohere-transcribe-2.0-nano --gate A
# ref (every case, the diagnostic jfk-bf16 too) -> cpp -> compare; cpp/compare skip
# diagnostic cases unless --include-diagnostic. cpp sets TRANSCRIBE_COHERE_V2_DUMP_LEVEL
# from each case's --tensors level and passes --timestamps word; compare gates the word
# list exactly (manifest word_timestamps_compare: exact).
uv run scripts/validate.py all --family cohere_v2 --variant cohere-transcribe-2.0-nano
# Without regenerating the reference:
uv run scripts/validate.py cpp --family cohere_v2 --variant cohere-transcribe-2.0-nano
uv run scripts/validate.py compare --family cohere_v2 --variant cohere-transcribe-2.0-nano [--report]
# Frontend parity: production C++ mel vs the reference enc.mel.in / chunk.<i>.enc.mel.in
# (cases at dump level full/light/long form), tolerances from tests/tolerances/cohere_v2.json
uv run scripts/validate.py mel --family cohere_v2 --variant cohere-transcribe-2.0-nano
```

Benchmarks:

```bash
uv run scripts/wer/run.py --model models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf \
  --dataset librispeech:test-clean
uv run scripts/bench/run.py --model models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf
```

### cohere-transcribe-2.0 (2B)

Same commands with `--variant cohere-transcribe-2.0`, `--model
CohereLabs/cohere-transcribe-2.0 --revision
2562dea0dd1c526a942d5e5c2b53a2af53d8b401`, and output names
`cohere-transcribe-2.0` (reports/wer/cohere-transcribe-2.0-REF*,
models/cohere-transcribe-2.0/). Its manifest dumps the detail tensors of
encoder blocks 0 8 24 47 (the heads read 8 and 24) and points at its own
tolerance file, `tests/tolerances/cohere-transcribe-2.0.json`.

```bash
uv run scripts/preflight.py --family cohere_v2 --variant cohere-transcribe-2.0 --gate A
uv run scripts/validate.py ref --family cohere_v2 --variant cohere-transcribe-2.0
```

## Capability Validation

One row per advertised capability. Each row carries two human/agent
columns that are filled at different stages:

- **`Target`** — the *scope decision*, set at Stage 1 and signed off by
  the user. It declares whether this port is obligated to deliver the
  capability. This is the contract Stage 4 implements against.
- **`Status`** — the *observed outcome*, filled at Stage 4 after running
  the command. Stage 1 leaves it `TODO`.

Allowed `Target` values (Stage 1):

- `MUST PASS` — in scope for this port. Stage 4 must resolve `Status` to
  `PASS`; it may not be downgraded to SKIP/ACCEPTED GAP without the user
  re-signing the scope change.
- `OUT OF SCOPE — <reason>` — explicitly deferred by the user at intake.
  Stage 4 may resolve it to SKIP or ACCEPTED GAP. The reason names what
  would bring it back in scope.

Allowed `Status` values (Stage 4):

- `PASS` — command ran and the observable matched.
- `SKIP — not exposed by runtime` — capability is advertised upstream
  but the public CLI/API does not surface a way to verify it. Only legal
  when `Target` is `OUT OF SCOPE`.
- `ACCEPTED GAP — <reason>` — capability is exposed but intentionally
  not exercised here. Only legal when `Target` is `OUT OF SCOPE` (or the
  batch serial-fallback case).

All targets are signed off by the owner (forced rows per the porting
contract).

`<GGUF>` = `models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf`.
The same rows and targets apply to `cohere-transcribe-2.0` (2B), with
`<GGUF>` = `models/cohere-transcribe-2.0/cohere-transcribe-2.0-BF16.gguf`
(owner decisions apply to both variants).

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Transcribe | explicit language hint (en) | `build/bin/transcribe-cli -m <GGUF> --language en samples/jfk.wav` | non-empty English transcript, text-equal to the reference (prompt `[13764,7,4,5,221,62]`) | MUST PASS | PASS — jfk text-equal; prompt tokens equal (dec.token_emb exact 0); validate.py 70/70 transcripts |
| Transcribe | auto / no language hint | `build/bin/transcribe-cli -m <GGUF> samples/jfk.wav` | non-empty transcript on the `<\|unklang\|>` prompt, text-equal to the reference `language="auto"` run; no detected language is reported. Pure auto: it cannot be limited to a subset of languages (use the LANGID role with `allowed`, then pass the explicit language) | MUST PASS | PASS — jfk-auto text-equal, fr auto text-equal; `transcribe_detected_language` empty |
| Transcribe | explicit language hint, all 14 languages | validate.py over the 28 `parity/` FLEURS clips with `--language <code>` | text-equal to the reference for each clip (zh/ja joined without spaces) | MUST PASS | PASS — 28 parity clips x verbatim + clean (56 cases) text-equal, zh/ja joined without spaces |
| Transcript style | verbatim / clean (`transcript_style`, CLI `--style verbatim\|clean`) | `build/bin/transcribe-cli -m <GGUF> --language en --style clean <transformers-fork>/cohere_asr_v2_samples/disfluent_en.wav` (and `--style verbatim`) | prompt token 221 vs 222; transcripts equal to the reference (fillers kept in verbatim, removed in clean); default = verbatim | MUST PASS (owner) | PASS — disfluent verbatim/clean and 28 clean clips text-equal; prompt 221 vs 222 (dec.token_emb exact); DEFAULT (no --style) == verbatim; FEATURE_TRANSCRIPT_STYLE = true |
| Word timestamps | boundary head (reference default, 10 ms; the only exposed mode) | `build/bin/transcribe-cli -m <GGUF> --language en --timestamps word samples/jfk.wav`; parity clips via validate.py | word list and (start, end) equal to the reference `align_word_timestamps(timestamp_mode="boundary_head")` at 10 ms precision; zh/ja per token with an explicit language; under `language=auto` zh/ja match the reference's known-buggy word-by-word timing | MUST PASS (owner) | PASS — 70/70 cases word list and (start, end) exact at 10 ms (validate.py word gate), incl. zh/ja per token and the zh/ja-under-auto known-bug cases; ctc.align.labels exact |
| Word timestamps | CTC head only (`timestamp_mode="ctc"`, 80 ms) | n/a | n/a | OUT OF SCOPE — owner: boundary-head 10 ms is the only exposed mode, no timestamp-mode API; CTC alignment is still built internally because the boundary head refines it. Back in scope if a caller needs the raw 80 ms CTC times | SKIP — not exposed by runtime (no timestamp-mode API; the CTC alignment runs internally) |
| Long-form | > 35 s, reference energy-split chunker | `build/bin/transcribe-cli -m <GGUF> --language en --timestamps word samples/<long>.wav` (oracle includes at least one > 35 s case) | chunk boundaries (sample indices) equal to `_split_audio_chunks_energy`; joined text equal to the reference `decode(audio_chunk_index=...)`; word times offset per chunk; family reports `TRANSCRIBE_FEATURE_LONG_FORM`. No single-pass off switch (removed, owner decision) | MUST PASS (owner) | PASS — whole-earth (3 chunks, cuts 484800/1024000), dots (2, cut 520000), zh-long (1, zh join) text + word times exact; chunk.<i> tensors match; the former NO_CHUNK case (whole-earth-nochunk) was exact while the switch existed, now reference-only evidence; FEATURE_LONG_FORM = true |
| Batch (offline) | run_batch vs serial | `uv run scripts/batch_parity.py --model <GGUF> --samples-dir samples/wer/librispeech-test-clean --batch-sizes 2,4,8 --backend cpu` | byte-identical hypotheses + CPU tensor parity (boundary head per recording on unpadded frames) | MUST PASS | PASS — real run_batch (encoder per utterance, decoder batched, attention per stream): batch_parity.py 27 files (incl. a 35 s and a 35.3 s long-form file) at 2/4/8 byte-identical to serial and to the golden `tests/golden/batch/cohere-transcribe-2.0-nano.cpu.json`; batch_tensor_parity.py dec.enc_out and wbh.logits bit-exact at batch 4; LibriSpeech 2620 b1 vs b8 identical |
| Language ID output | detected language | n/a | n/a | OUT OF SCOPE — the model never emits a language token under `<\|unklang\|>` (reference README: "doesn't report which language it detected"); back in scope if Cohere ships a model or API that reports it | SKIP — not exposed by runtime (the model reports no language) |
| Segment timestamps | segment granularity | n/a | n/a | OUT OF SCOPE — the model and reference produce word times only; back in scope if a reference segmenter is published | ACCEPTED GAP — the runtime returns one segment per long-form piece (timed by its span) for SEGMENT requests, but there is no reference segmenter to validate against; back with a reference segmenter |
| Token timestamps | token granularity | n/a | n/a | OUT OF SCOPE — the reference times words (zh/ja: one token per word, covered by the word rows); back in scope if the reference exposes token times | SKIP — not exposed by runtime (max timestamp kind WORD) |
| Translate | any | n/a | n/a | OUT OF SCOPE — not a model capability (prompt has a single source-language slot, no target slot); back in scope if Cohere adds translation | SKIP — not exposed by runtime (supports_translate false) |
| PNC / ITN toggles | `--pnc` / `--itn` | n/a | n/a | OUT OF SCOPE — the reference always sends `<\|pnc\|>` and has no ITN slot; `<\|nopnc\|>`, `<\|itn\|>`, `<\|noitn\|>` exist in the vocab but are never used. Back in scope if Cohere documents them | SKIP — not exposed by runtime (FEATURE_PNC/ITN false; non-DEFAULT requests WARN and proceed) |
| Context / initial prompt | `<\|startofcontext\|>` content | n/a | n/a | OUT OF SCOPE — the reference always leaves the context empty; back in scope if Cohere documents context biasing | SKIP — not exposed by runtime (FEATURE_CONTEXT_PROMPT false; a prompt is ignored with a WARN) |
| Streaming | `--stream-chunk-ms` | n/a | n/a | OUT OF SCOPE — the model does not support streaming (datasheet); `capabilities.streaming: false` | SKIP — not exposed by runtime (no stream hooks) |
| Speaker diarization | multi-speaker | n/a | n/a | OUT OF SCOPE — the model does not support diarization (datasheet; diarize tokens unused) | SKIP — not exposed by runtime (FEATURE_DIARIZATION false) |

### Status for `cohere-transcribe-2.0` (2B)

Same rows, commands and targets as above with the 2B `<GGUF>`. Feature probe on the 2B GGUF equals nano's:
LONG_FORM, CANCELLATION, TRANSCRIPT_STYLE true, all others false; 14
languages, lang_detect true, translate false, streaming false, max timestamp
kind WORD, max_audio_ms 0.

| Capability | Mode | Target | Status (2B) |
|------------|------|--------|-------------|
| Transcribe | explicit language hint (en) | MUST PASS | PASS — jfk text-equal; prompt tokens equal (dec.token_emb exact 0); validate.py all 70/70 transcripts exact |
| Transcribe | auto / no language hint | MUST PASS | PASS — jfk-auto, fr auto, zh/ja auto (known-bug cases) text-equal; no detected language reported |
| Transcribe | explicit language hint, all 14 languages | MUST PASS | PASS — 28 parity clips x verbatim + clean (56 cases) text-equal |
| Transcript style | verbatim / clean | MUST PASS (owner) | PASS — disfluent verbatim/clean and 28 clean clips text-equal; prompt 221 vs 222; DEFAULT (no --style) == verbatim (disfluent_en, text + word times); FEATURE_TRANSCRIPT_STYLE true |
| Word timestamps | boundary head (10 ms) | MUST PASS (owner) | PASS — 70/70 cases word list and (start, end) exact at 10 ms, incl. zh/ja per token and the zh/ja-under-auto known-bug cases; ctc.align.labels exact |
| Word timestamps | CTC head only (80 ms) | OUT OF SCOPE | SKIP — not exposed by runtime |
| Long-form | > 35 s, energy-split chunker | MUST PASS (owner) | PASS — whole-earth (3 chunks, cuts 484800/1024000), dots (2, cut 520000), zh-long (1, zh join) text + word times exact; chunk.<i> tensors within tolerance; the former NO_CHUNK case (whole-earth-nochunk, where the reference itself degenerates at the end) was exact while the switch existed; now reference-only evidence (the switch was removed) |
| Batch (offline) | run_batch vs serial | MUST PASS | PASS — batch_parity.py, 27 files (tests/golden/batch/cohere-transcribe-2.0.list, incl. a 35 s file and the 35.3 s long-form dots) at 2/4/8 byte-identical to serial and to the frozen golden `tests/golden/batch/cohere-transcribe-2.0.cpu.json`; batch_tensor_parity.py dec.enc_out and wbh.logits bit-exact at batch 4; parity holds on both CPU builds (native and the shipped default); LibriSpeech 2620 b1 vs b8 identical (CPU) |
| Language ID output | detected language | OUT OF SCOPE | SKIP — not exposed by runtime |
| Segment timestamps | segment granularity | OUT OF SCOPE | ACCEPTED GAP — as nano (one segment per long-form piece, no reference segmenter) |
| Token timestamps | token granularity | OUT OF SCOPE | SKIP — not exposed by runtime |
| Translate | any | OUT OF SCOPE | SKIP — not exposed by runtime |
| PNC / ITN toggles | `--pnc` / `--itn` | OUT OF SCOPE | SKIP — not exposed by runtime |
| Context / initial prompt | `<\|startofcontext\|>` content | OUT OF SCOPE | SKIP — not exposed by runtime |
| Streaming | `--stream-chunk-ms` | OUT OF SCOPE | SKIP — not exposed by runtime |
| Speaker diarization | multi-speaker | OUT OF SCOPE | SKIP — not exposed by runtime |

## Notes

- Raw checkpoints: `$TRANSCRIBE_MODELS_DIR` is unset on this machine, so
  `scripts/lib/hf_source.py` resolves both repos from the default HF cache
  (`~/.cache/huggingface/hub`, already populated). Converted GGUFs follow
  the repo convention `models/<variant>/<variant>-<QUANT>.gguf`, with the
  shipped variant name as the directory.
- Dither is OFF (owner): the Stage 2 oracle sets the feature extractor's
  dither to 0.0 for reference dumps (as in the v1 cohere port); the C++
  frontend applies no dither.
- Auto language is pure auto: the model never emits a language token, so
  no detected language is reported and auto cannot be restricted to a
  subset. Callers who need that run the LANGID role with `allowed` and
  pass the chosen language explicitly.
- Under `language=auto`, zh/ja word timestamps are timed word by word
  instead of per token, as in the reference the port was validated against.
  Pass the language explicitly for per-token CJK timing.
- No chunker off switch. The former `TRANSCRIBE_COHERE_V2_NO_CHUNK=1`
  (whole audio in one pass; upstream: raising
  `feature_extractor.max_audio_clip_s`) was removed by owner decision:
  a single-pass study showed single-pass decoding is reliable only up to ~50-60 s. Audio above the 30 s single-pass limit always takes the 35 s
  energy-split chunker, the reference's default.
- Precision and quantization items from Cohere's handover are recorded in
  the intake's `known_risks` (f32 RMSNorm reduction, `GGML_PREC_F32` FFN,
  f32 timestamp heads, `down_proj` quant bump for `_M` presets at Stage 5).
- `scripts/preflight.py` now also reads the feature extractor nested in
  `processor_config.json`, so Gate A cross-checks this family's frontend.
- Conversion (Stage 3): `general.architecture =
  cohere_v2`; KVs under `stt.cohere_v2.*`. Every tensor is stored with its
  exact BF16 source values (read back and checked): conv kernels with
  k > 1 F32 (F16 would round subnormal-range weights), kernel-1 pointwise
  convs 2-D BF16, timestamp heads `ts.ctc.*` / `ts.boundary.*` F32 (a
  policy.cpp Norm rule keeps them F32 in every quant preset). RMSNorm eps
  is stored as the f32 the reference computes with
  (2.441406243836042e-10; 2.44140625e-10 has no exact f32 form) plus
  `_f64`. The CTC vocabulary and a per-token label map
  (`stt.cohere_v2.ctc.token_to_label`) are stored, so the C++ does not
  rebuild them. The tokenizer has no pre-tokenizer and its BPE merge
  ranks are not in id order: encode with `tokenizer.ggml.merges` and the
  `tokenizer.ggml.precompiled_charsmap` normalizer.
- 2B (`cohere-transcribe-2.0`) Stage 1-2 (M4 Max): intake, Gate A (WARN,
  accepted item), oracle (same 71 cases, blocks 0 8 24 47), reference WER
  1.35% fp32 / 1.35% BF16 on LibriSpeech test-clean. Precision findings
  for Stage 4 (down_proj peak 29k in one channel of encoder layer 45;
  CTC logits up to 77k, beyond f16) shaped the Stage 4 precision regime.

## Stage 4 (C++) notes

Implementation: `src/arch/cohere_v2/` (forward map:
`reports/porting/cohere_v2/forward-map.md`).

- Precision regime: every BF16 weight is promoted to F32 at load (exact;
  ggml's BF16 matmuls round activations to BF16 on CPU and Metal), f32
  activations, manual f32 attention, f32 convs, RMSNorm with the GGUF f32 eps,
  BatchNorm as torch's eval scale/shift, host RoPE tables in torch's f32
  formula, CTC/boundary heads and the CTC log-softmax in f32, F32 KV under
  kv_type AUTO. Memory is ~2x the BF16 file (nano ~1.7 GB of weights, 2B ~8 GB):
  a perf-loop item.
- Metal: ggml's mul_mm stages F32 operands in half tiles, so batched matmuls
  are f16-rounded inside the kernel on Metal (tensor drift ~10^3 x CPU in late
  encoder blocks); transcripts stay identical (LibriSpeech 2620/2620 equal to
  the fp32 reference). CPU is the parity regime.
- Word timestamps: boundary-head mode only (10 ms), exactly as
  `align_word_timestamps`: `text.cpp` (tokenizer encode with the HF
  Precompiled/BPE semantics, NFKC/casefold tables from the reference's
  unicodedata, grapheme clusters per unicode-segmentation 1.13.3 = Unicode 17)
  and `align.cpp` (SLEEF-exact exp/log/log1p, torchaudio forced_align tie
  rules, the boundary DP in f64). Alignment errors are logged; that piece has
  no words (reference behaviour).
- Long form: `split_audio_chunks_energy` (longform.cpp) = the reference
  splitter, always used above the single-pass limit (no off switch).
  Input contract: no hard input limit (`max_audio_ms = 0`); per-piece
  output cap 512 tokens including the prompt
  (TRANSCRIBE_ERR_OUTPUT_TRUNCATED with partial text); n_ctx only lowers it;
  no repetition stop (the reference has none); audio shorter than 2 hops ->
  INVALID_ARG; allocation failures -> OOM.
- Validation: `uv run scripts/validate.py cpp|compare|mel --family cohere_v2
  --variant cohere-transcribe-2.0-nano` (the `diagnostic` jfk-bf16 case is
  skipped; word times gated exactly via `word_timestamps_compare: exact`).
  Tolerances come from a float64 oracle (`scripts/{run_cohere_v2_f64_oracle,analyze_cohere_v2_drift,finalize_cohere_v2_tolerances}.py`).
  Host-side parity tools (need the reference env):
  `scripts/check_cohere_v2_text.py` + `tests/cohere_v2_text_check.cpp`,
  `scripts/check_cohere_v2_align.py` + `tests/cohere_v2_align_check.cpp`.
- Batch golden: `tests/golden/batch/cohere-transcribe-2.0-nano.{list,cpu.json}`,
  `tests/golden/batch/cohere-transcribe-2.0.{list,cpu.json}` (2B).
- 2B (`cohere-transcribe-2.0`): same code; `uv run scripts/validate.py all
  --family cohere_v2 --variant cohere-transcribe-2.0`; tolerances
  `tests/tolerances/cohere-transcribe-2.0.json` (per-variant file; float64
  "exact" evaluation incl. a float64 frontend; the 2B amplifies input
  and rounding perturbations through encoder layer 45's FFN channel 3395).
- CPU build regime (both variants): tolerances hold for the shipped project
  default build (`GGML_NATIVE=OFF`: batched F32 matmuls on tinyBLAS) and for a
  native build (`GGML_NATIVE=ON` on M2+: i8mm compiles tinyBLAS out, F32 matmuls
  on `ggml_vec_dot_f32`); both measured, `validate.py all` exit 0 on both
  (`VALIDATE_CLI=<build>/bin/transcribe-cli` selects the build).
- Boundary-head GroupNorm uses `ggml_group_norm` (double accumulation on CPU);
  `ggml_norm` on Apple builds reduces in f32 via vDSP and was measurably less
  accurate than the reference on long pieces (fixed at the 2B Stage 4).
