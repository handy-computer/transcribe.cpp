# GigaAM

Status: ported. Stage 4 numerical validation green at ref dtype (F32),
Stage 5 quant matrix shipped, Stage 7 FLEURS ru WER measured. All four
ASR variants (`gigaam-v3-e2e-rnnt`, `gigaam-v3-rnnt`, `gigaam-v3-ctc`,
`gigaam-v3-e2e-ctc`) ready for HF upload. `v3_ssl` (encoder-only HuBERT
pretraining checkpoint) intentionally out of scope.

`gigaam-multilingual-large-ctc` (ai-sage/GigaAM-Multilingual, branch
`large_ctc`) converts and validates at F32 on the existing runtime with no
C++ change; WER, benchmarks, and publication are not done. See
[GigaAM Multilingual Large CTC](#gigaam-multilingual-large-ctc).

`gigaam-v4-e2e-rnnt` (ai-sage/GigaAM-v4) adds the Zapformer encoder to the
runtime. It converts and validates at F32, and its quants match the
reference on the checked samples; publication is not done. See
[GigaAM-v4 E2E RNN-T](#gigaam-v4-e2e-rnnt).

## Identity

- Family key: `gigaam`
- Upstream architecture string: `gigaam` (HF `model_type`); paper name "GigaAM" (Sber/ai-sage, InterSpeech 2025, arXiv:2506.01192)
- Hugging Face repo: `ai-sage/GigaAM-v3` (five sibling branches upstream; four ported)
- Also converted, not yet published: `gigaam-multilingual-large-ctc` from `ai-sage/GigaAM-Multilingual`, see [GigaAM Multilingual Large CTC](#gigaam-multilingual-large-ctc)
- Also converted, not yet published: `gigaam-v4-e2e-rnnt` from `ai-sage/GigaAM-v4`, see [GigaAM-v4 E2E RNN-T](#gigaam-v4-e2e-rnnt)
- License: MIT
- v3 variants in scope (one HF branch each):

  | Variant | HF branch | Head | num_classes | Vocab style |
  |---|---|---|---|---|
  | `gigaam-v3-e2e-rnnt` | `main` (`v3_e2e_rnnt`) | RNN-T | 1025 | SentencePiece, 1024 pieces, punctuation + Cyrillic casing in vocab |
  | `gigaam-v3-e2e-ctc` | `e2e_ctc` | CTC | 257 | SentencePiece, 256 pieces, punctuation + Cyrillic casing in vocab |
  | `gigaam-v3-rnnt` | `rnnt` | RNN-T | 34 | charwise (inline in config.json), 33 entries: space + а-я (no ё), lowercased no-punct |
  | `gigaam-v3-ctc` | `ctc` | CTC | 34 | charwise (inline in config.json), same 33-entry list as `gigaam-v3-rnnt` |

  Encoder dims are identical across the four branches (16-layer
  Conformer, d=768, 16 heads, rotary PE, conv1d subsampling factor 4).
  Stage 2 dumps showed encoder weights diverge across variants after
  per-head fine-tuning (different `enc.out` magnitudes per variant), so
  each variant ships its own GGUF rather than a shared encoder.

  Upstream also publishes `v3_ssl`: an encoder-only HuBERT-CTC
  pretraining checkpoint with no head, tokenizer, or decoding path.
  transcribe.cpp is an inference-only ASR runtime with no
  encoder-output emission CLI, so `v3_ssl` has no user-observable
  capability here and is intentionally **out of scope** for this port.

Canonical bench samples for the v3 variants: `ru` (model is Russian-only; English `jfk`/`dots` would decode to garbage).

## References

- Canonical reference: **author_repo_gigaam**. The [`gigaam`](https://github.com/salute-developers/GigaAM) PyPI package (MIT). Loader entrypoint: `gigaam.load_model("v3_e2e_rnnt")` (or `"v3_rnnt"`, `"v3_ctc"`, `"v3_e2e_ctc"`) returns a `GigaAMASR` with `.transcribe(wav_file)` and `.transcribe_longform(wav_file)`.
- Instrumented reference: **author_repo_gigaam** (same package). Use `torch` forward hooks on `ConformerEncoder`, `RNNTHead`, `CTCHead`, and `FeatureExtractor` to capture per-stage intermediates without modifying the upstream classes. The HF mirror at `ai-sage/GigaAM-v3` ships the same class definitions inside `modeling_gigaam.py` and can be loaded via `transformers.AutoModel.from_pretrained(..., trust_remote_code=True)`: same code path, second source of truth.
- Cross-check references: HuggingFace `transformers` AutoModel path (against the modeling_gigaam.py shim). Note: NeMo is NOT a reference for this family; GigaAM uses its own Conformer + RNN-T implementations wired through omegaconf/Hydra.

## Commands

Per-family Python env: `scripts/envs/gigaam/`. Replace `<variant>` with
one of `gigaam-v3-e2e-rnnt`, `gigaam-v3-rnnt`, `gigaam-v3-ctc`,
`gigaam-v3-e2e-ctc`, and `<variant-key>` with the matching
`v3_e2e_rnnt` / `v3_rnnt` / `v3_ctc` / `v3_e2e_ctc`.

Reference run (sanity-check upstream weights on a Russian sample):

```bash
uv run --project scripts/envs/gigaam python -c \
  "import gigaam; m = gigaam.load_model('v3_e2e_rnnt', fp16_encoder=False, device='cpu'); print(m.transcribe('samples/ru.wav'))"
```

Reference dumps (per-stage tensor sidecars + transcript.json, used by
`scripts/validate.py`):

```bash
uv run --project scripts/envs/gigaam scripts/dump_reference_gigaam_author.py decode \
  --variant <variant-key> \
  --audio samples/ru.wav \
  --out build/validate/gigaam/<variant>/ru/ref
```

Conversion (writes the reference-dtype F32 GGUF):

```bash
uv run --project scripts/envs/gigaam scripts/convert-gigaam.py ai-sage/GigaAM-v3 \
  --repo-id <variant> --variant-key <variant-key>
```

Validation (tensor-by-tensor + transcript exact compare):

```bash
uv run scripts/validate.py all --family gigaam --variant <variant>
```

Quantize (Stage 5 derived presets F16/Q8_0/Q6_K/Q5_K_M/Q4_K_M):

```bash
uv run scripts/quantize-all.py models/<variant>/<variant>-F32.gguf
```

WER (FLEURS ru, acceptance dataset for the family; see Notes below):

```bash
# 1) one-time corpus ingest (skip if samples/wer/fleurs-ru.manifest.jsonl exists)
uv run scripts/wer/ingest.py fleurs --lang ru

# 2) measure upstream baseline on FLEURS ru (gigaam author package)
uv run --project scripts/envs/gigaam scripts/wer/run_reference_gigaam_author.py \
  --variant <variant-key> \
  --manifest samples/wer/fleurs-ru.manifest.jsonl \
  --out reports/wer/<variant>-REF.fleurs-ru.jsonl

# 3) measure C++ port on the same manifest, ref dtype and every quant
for PRESET in F32 F16 Q8_0 Q6_K Q5_K_M Q4_K_M; do
  uv run scripts/wer/run.py \
    --model models/<variant>/<variant>-${PRESET}.gguf \
    --manifest samples/wer/fleurs-ru.manifest.jsonl \
    --language ru \
    --out reports/wer/<variant>-${PRESET}.fleurs-ru.jsonl
  uv run scripts/wer/score.py reports/wer/<variant>-${PRESET}.fleurs-ru.jsonl --language ru
done
```

## Capability Validation

One row per advertised capability. Stage 1 drafts the rows with
`Status: TODO`; Stage 4 fills in the observed `Status` after running
each command. Allowed statuses:

- `PASS`: command ran and the observable matched.
- `SKIP (not exposed by runtime)`: capability is advertised upstream
  but the public CLI/API does not surface a way to verify it. The row
  stays here so readers see the gap honestly.
- `ACCEPTED GAP (<reason>)`: capability is exposed but intentionally
  not exercised here; reason names what would unblock the row.

Do not invent observables the runtime cannot actually produce (e.g.
do not write "detected language equals X" if the CLI does not print
the detected language); those rows resolve to SKIP, not invented
checks.

Each row covers all four ported variants (`gigaam-v3-e2e-rnnt`,
`gigaam-v3-rnnt`, `gigaam-v3-ctc`, `gigaam-v3-e2e-ctc`); commands below
use `e2e-rnnt` as the representative case, and Stage 4 verified the
observable on every variant against `samples/ru.wav`.

| Capability | Mode | Command / test | Expected observable | Status |
|------------|------|----------------|---------------------|--------|
| Transcribe (Russian) | explicit language hint | `build/bin/transcribe-cli -m models/<variant>/<variant>-F32.gguf --language ru samples/ru.wav` | non-empty plausible Russian transcript | PASS. All 4 variants emit a fluent Russian transcript ("Важно различать глаголы и дополнения." for e2e variants; "важно различать глаголы и дополнения" for the non-e2e variants). validate.py Transcript: ok (exact) on every variant. |
| Transcribe (Russian) | auto / no language hint | `build/bin/transcribe-cli -m models/<variant>/<variant>-F32.gguf samples/ru.wav` | non-empty plausible Russian transcript (monolingual model: auto path equals explicit-`ru`) | PASS. Auto-path output bit-identical to the explicit `--language ru` path on all 4 variants. |
| Punctuation + casing | inherent in e2e_rnnt / e2e_ctc vocab | same transcribe commands above | output contains capital letters and `.` for e2e variants; lowercased / no-punct for non-e2e | PASS. E2e variants emit "Важно ... дополнения." with capital "В" and trailing period; non-e2e variants emit lowercased no-punct as expected from their 33-entry charwise vocab. |
| Translate | only if exposed | `build/bin/transcribe-cli -m <gguf> --translate --target-language en samples/ru.wav` | runtime should reject (model is monolingual) | SKIP (not exposed by upstream). The CLI surfaces `--translate`, but the gigaam runtime returns `run: unsupported task` because the family's `capabilities.translate=false`. No translate head exists upstream. |
| Language detection | only if exposed | `build/bin/transcribe-cli -m <gguf> samples/ru.wav` and grep CLI output for a "detected language" line | a detected-language string in CLI output | SKIP (not exposed by runtime). The transcribe.cpp CLI does not print a detected-language line for any family, and the gigaam runtime sets `n_languages=0` (monolingual). The auto path is wired to the explicit-ru path, but no observable is surfaced to verify "detection". |
| Word timestamps | only if exposed | inspect `transcribe-cli` output for a non-zero `words:` count | per-word `t0`/`t1` lines in CLI output | ACCEPTED GAP (word-timestamp derivation lives in the upstream `gigaam` package; HF `modeling_gigaam.py` does not implement it). transcribe.cpp emits per-token timestamps (40 ms granularity = encoder frame stride) but does not aggregate them to words. CLI shows `words: 0`. |
| Segment timestamps (>25 s longform) | only if exposed | n/a (upstream uses PyAnnote VAD segmentation) | per-segment `t0`/`t1` from a >25 s sample | ACCEPTED GAP (PyAnnote VAD dependency). transcribe.cpp supports short-form (≤25 s) at every gigaam variant; long-form chunking is not ported. Stage 4 sample (`ru.wav`, 4.5 s) is well within the short-form path. |

## Notes

- **Acceptance dataset (Stage 7): FLEURS ru** (`fleurs:ru` → `ru_ru`
  per `scripts/wer/ingest.py:96`). transcribe.cpp already supports
  FLEURS ru ingest + scoring. **Upstream does NOT publish a FLEURS ru
  WER**, so Stage 7 will measure the upstream baseline ourselves by
  running `gigaam.load_model('v3_e2e_rnnt').transcribe()` over
  the ingested FLEURS ru manifest, then apply the standard
  `C++ ≤ upstream + 0.01pp` gate against that measured baseline.
  Text-norm both sides (e2e_rnnt emits cased+punctuated text; FLEURS
  references are cased; align casing/punctuation handling in the
  WER scorer).
- **Frontend gotchas to lock at Stage 4.** `mel_scale=htk`, `mel_norm=null`,
  `center=false`, log-not-log10 scaling via `SpecScaler`
  (`log(clamp(x, 1e-9, 1e9))`). Any default-aware port will get at least
  one of these wrong silently.
- **Rotary positional embeddings inside Conformer attention** are
  unusual (rel_pos is the parakeet/nemo norm). The `[cos; sin]` stacked
  PE tensor and `rtt_half` rotation in modeling_gigaam.py must be
  reproduced element-for-element.
- **Vocab differs across branches.** The lowercased Russian-only
  (ctc/rnnt) and the punctuation+casing (e2e_ctc/e2e_rnnt) branches
  split their num_classes budget very differently. `tokenizer.model`
  SHA-256 must be per-variant; do not assume reuse across branches.
- **Long-form (>25 s) parity is out of scope.** Upstream
  `transcribe_longform` chains a PyAnnote VAD pipeline + per-segment
  forward. transcribe.cpp will support short-form (≤25 s) at every
  variant. (Superseded: audio past 25 s is now encoded in overlapping
  windows natively; see `docs/models/gigaam.md`.)
- **Charwise vs SentencePiece tokenizer paths.** The `rnnt` and `ctc`
  branches use an inline 33-entry character vocab in `config.json`;
  the e2e branches use a SentencePiece `tokenizer.model` file. The
  converter and the C++ loader both need to handle both paths. The
  charwise vocab for `rnnt` and `ctc` is expected to match SHA-256
  (confirmed at Stage 2).
- **Reference-WER measurement (Stage 7) is family-wide.** Because
  upstream does not publish FLEURS ru WER for any of the five
  branches, Stage 7 measures the upstream baseline for each ASR
  variant ourselves via the `gigaam` package, then applies the
  C++ ≤ upstream + 0.01pp gate per variant. Text-norm for the lowercased
  `rnnt`/`ctc` variants must strip punctuation, lowercase, and fold
  ё→е on the FLEURS reference; the e2e variants can either compare
  cased+punctuated or strip both sides.

### Stage 3 converter decisions

Captured here so Stage 4 (`src/arch/gigaam/`) does not have to rederive
them from the converter source.

- **`conv.batch_norm` is LayerNorm at runtime.** The state_dict key is
  named `conv.batch_norm.{weight,bias}` for legacy NeMo-naming reasons,
  but the module is `torch.nn.LayerNorm` (no `running_mean` /
  `running_var` / `num_batches_tracked`). The converter renames to
  `enc.blocks.{i}.conv.ln.{weight,bias}` so the loader expectation is
  unambiguous.
- **LSTM bias collapse.** PyTorch's nn.LSTM stores `bias_ih_l{i}` and
  `bias_hh_l{i}` as two separate vectors both added to the gate
  pre-activation. The converter sums them into a single
  `pred.lstm.{i}.bias`. Gate order is PyTorch native (i, f, g, o).
- **Joint output sequential.** GigaAM's `head.joint.joint_net` is
  `Sequential(ReLU, Linear)`: index 1 is the output linear. Parakeet's
  TDT uses `Sequential(Linear, ReLU, Linear)` (output at index 2). The
  converter flattens to `joint.out.{weight,bias}` for both shapes; the
  activation is recorded in `stt.gigaam.joint.activation`.
- **No relative-position artifacts in attention.** Rotary PE eliminates
  the `self_attn.linear_pos`, `pos_bias_u`, `pos_bias_v` tensors that
  parakeet carries. The encoder block table has 34 tensors per layer
  (vs parakeet's 41 with biases).
- **Frontend buffers baked into the GGUF.** The converter ships
  `frontend.mel_filterbank` (transposed to `[n_mels=64, n_freq_bins=161]`)
  and `frontend.window` (length 320 Hann periodic) directly from the
  model's `preprocessor.featurizer.0.*` state_dict so the C++
  MelFrontend uses bit-identical buffers. `stt.frontend.mel_norm = "htk"`
  encodes the HTK mel-scale + no slaney area normalization combination
  for completeness, but the baked tensors are authoritative.
- **Encoder weights do NOT appear identical across variants** (observed
  during Stage 2 dumps: `enc.out` magnitudes differ per variant).
  The intake's hypothesis of shared encoder weights was wrong;
  the converter emits a full GGUF per variant, not a shared encoder
  GGUF with per-variant head shards.

## GigaAM Multilingual Large CTC

Variant `gigaam-multilingual-large-ctc` is the `large_ctc` branch of
[`ai-sage/GigaAM-Multilingual`](https://huggingface.co/ai-sage/GigaAM-Multilingual),
pinned at commit `3905cd51c3ed4e88c8edf33f3302969ba480a327` (the repo's
`main` branch is the smaller `ctc` model). It is the v3 encoder at 24
layers, d_model=1024, 16 heads, with a CTC head over 71 classes: a
70-entry charwise vocab (space, apostrophe, a-z, Russian а-я and ё, and
і ғ қ ң ү ұ һ ә ө) plus blank at id 70. Languages: ru, en, kk, ky, uz.
Offline only; there is no language input or language-detection output.

| Item | Path |
|---|---|
| Intake | `reports/porting/gigaam/gigaam-multilingual-large-ctc/intake.json` |
| Golden manifest | `tests/golden/gigaam/gigaam-multilingual-large-ctc.manifest.json` |
| Tolerances | `tests/tolerances/gigaam-multilingual-large-ctc.json` |
| Variant sources and snapshot loader | `scripts/lib/gigaam_hf.py` (tests: `scripts/lib/test_gigaam_hf.py`) |

### Commands

Conversion (writes `models/gigaam-multilingual-large-ctc/gigaam-multilingual-large-ctc-F32.gguf`,
2341378624 bytes, 824 tensors):

```bash
uv run --project scripts/envs/gigaam scripts/convert-gigaam.py ai-sage/GigaAM-Multilingual \
  --repo-id gigaam-multilingual-large-ctc
```

The converter downloads the snapshot (2.3 GB) at the pinned commit into
`$TRANSCRIBE_MODELS_DIR/<slug>@<commit>/` or the Hugging Face cache, both
of which keep each commit in its own directory; with `HF_HUB_OFFLINE=1`
it uses that local copy without network access, and fails when the
pinned commit was never downloaded. Unlike converters that take
`lib.hf_source.resolve_model_dir`, it accepts no other repo id and no local directory, so `general.repo_url`
and the reference dumps' `hf_revision` name the source the weights came
from.

The repo and commit of every GigaAM variant are in `VARIANTS` of
`scripts/lib/gigaam_hf.py`, which the converter, the reference dumper,
and the WER runner read. `scripts/lib/test_gigaam_hf.py` fails when a
golden manifest names another source, and the dumper refuses the
`--revision` that `validate.py` passes from the manifest when it differs
from the pin. Change the pin and the manifest together.

Reference dumps and validation use the same pin:

```bash
uv run scripts/preflight.py --family gigaam --variant gigaam-multilingual-large-ctc --gate A
uv run scripts/preflight.py --family gigaam --variant gigaam-multilingual-large-ctc --gate B
uv run scripts/validate.py all --family gigaam --variant gigaam-multilingual-large-ctc
uv run scripts/quantize-all.py models/gigaam-multilingual-large-ctc/gigaam-multilingual-large-ctc-F32.gguf
TRANSCRIBE_GIGAAM_GGUF=$PWD/models/gigaam-multilingual-large-ctc/gigaam-multilingual-large-ctc-F16.gguf \
  ctest --test-dir build -R gigaam
```

### Reference

The reference is the family's `gigaam` package pin (6e4b027c), as for v3.
That commit has no `load_model("multilingual_large_ctc")`, so
`scripts/lib/gigaam_hf.py` instantiates the package's `FeatureExtractor`,
`ConformerEncoder`, `CTCHead`, and `CTCGreedyDecoding` from the snapshot's
`config.json`, whose `_target_` entries name the same classes in
`modeling_gigaam`, and loads `pytorch_model.bin` with its `model.` key
prefix removed. The upstream commits from 6e4b027c to 7447938 change the
encoder only for padded batch inputs. The repo's own `modeling_gigaam.py`
on the same weights produces bit-identical `frontend.mel.out`, `enc.out`,
and `ctc.log_probs` on `samples/ru.wav`.

The v3 config lists `mel_scale: htk` and `mel_norm: null`; the
Multilingual config omits both. The package's `FeatureExtractor` passes
neither to torchaudio and defaults `center` to true, so the converter
reads the values the module sets (sample rate, FFT, window and hop
lengths, mel count, `center`, mel scale and norm, frequency range) from
it, `htk` with no norm for every variant, and refuses a config value that
disagrees. The rest of `stt.frontend.*` (periodic Hann window, no dither,
pre-emphasis, or normalization) is fixed by `FeatureExtractor`'s code.

### Capability Validation

| Capability | Mode | Command / test | Expected observable | Status |
|------------|------|----------------|---------------------|--------|
| Transcribe (ru, en, kk, ky, uz) | auto / no language hint | `build/bin/transcribe-cli -m <gguf> <wav>` | transcript equal to the reference's | PASS on `samples/ru.wav`, `samples/fleurs-ru.wav`, `samples/fleurs-en.wav`, and two FLEURS validation utterances each for kk, ky, uz (not in the repo): exact match for F32, F16, Q8_0 on CPU and Metal and Q6_K, Q5_K_M on Metal; Q4_K_M on Metal differs in one letter on one kk utterance. |
| Transcribe | explicit language hint | same with `--language kk` (or any of the five) | same transcript as without the hint | PASS. The hint has no effect on CTC decoding; a language outside `general.languages`, such as `--language de`, fails with `run: unsupported language`. |
| Translate, language detection, streaming | n/a | n/a | n/a | SKIP (not exposed upstream or by the runtime), as for v3. |
| Word timestamps | n/a | n/a | n/a | ACCEPTED GAP, as for v3: token timestamps only. |

Numerical validation at F32 on CPU, one thread, against the ru golden
case is within the per-variant tolerances, with an exact transcript; the
observed drift is in the `_comment` of the tolerance file. The other four
languages have no golden case: their numerical parity rests on the shared
graph and on the transcript checks above. The reference WER baseline, the
per-language WER sweep, and benchmarks have not been run;
`scripts/wer/run_reference_gigaam_author.py --variant multilingual_large_ctc`
runs the reference side.

`TRANSCRIBE_GIGAAM_GGUF=<gguf> ctest --test-dir build -R gigaam` passes
with the F32, F16, and Q8_0 GGUFs of this variant.

## GigaAM-v4 E2E RNN-T

Variant `gigaam-v4-e2e-rnnt` is the `e2e` head of
[`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4), pinned at
commit `180301a192bb45bc2b2ca122e0d4aab24ffe7a96` (`main`; the `rnnt`
branch holds the same files). Languages: ru, en. Output is cased and
punctuated. Offline only.

v4 replaces the v3 Conformer with a Zapformer encoder: a 2D conv frontend
with a ConvNeXt block (4x subsampling), then three stages of 4, 11 and 4
layers at 768, 1024 and 768 dims. Stage `s` is `encoder.encoders[s]` of
`modeling_gigaam.py`, a `ZapformerStack`; the C++ hparams, the GGUF keys
(`stt.gigaam.encoder.stage_*`) and the dumps (`enc.stage.<s>.out`) use
"stage". The middle stage runs at half the frame rate on pairs of frames
stacked into a 1536-wide input. Each layer is
feed-forward, RoPE attention with separate query/key and value/gate
inputs, an optional convolution module (none in the middle stage), a
second feed-forward, and an RmsNorm; each stage mixes its layers' outputs
through learned `residual_scales`. The RNN-T head (320-wide LSTM
predictor and joint, 1024 SentencePiece pieces + blank) has the v3 shape,
and the mel frontend has the v3 values. The checkpoint also has a `raw`
head (lowercase, no punctuation) on the same encoder;
`convert-gigaam-v4.py --head raw` writes it, but it has no golden manifest
and has not been validated.

| Item | Path |
|---|---|
| Intake | `reports/porting/gigaam/gigaam-v4-e2e-rnnt/intake.json` |
| Porting log | `reports/porting/gigaam/gigaam-v4-e2e-rnnt/_porting-log.md` |
| Golden manifest | `tests/golden/gigaam/gigaam-v4-e2e-rnnt.manifest.json` |
| Tolerances | `tests/tolerances/gigaam-v4.json` |
| Pin and reference loader | `scripts/lib/gigaam_v4_hf.py` |
| Converter | `scripts/convert-gigaam-v4.py` |
| Reference dumper | `scripts/dump_reference_gigaam_v4_hf.py` |
| Python env | `scripts/envs/gigaam-v4/` |
| C++ | `src/arch/gigaam/encoder.cpp` (`build_zapformer_encoder_graph`), `weights.cpp` (`EncoderKind::Zapformer`) |
| Smoke tests | `tests/gigaam_v4_e2e_smoke.cpp` (real model, `TRANSCRIBE_GIGAAM_V4_GGUF`); `tests/gigaam_smoke.cpp` (fixture loader, default build) |

### Commands

Conversion (writes `models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-F32.gguf`,
956411456 bytes, 348 tensors):

```bash
uv run --project scripts/envs/gigaam-v4 scripts/convert-gigaam-v4.py ai-sage/GigaAM-v4
uv run scripts/quantize-all.py models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-F32.gguf
```

The converter downloads `config.json`, `model.safetensors`,
`modeling_gigaam.py` and both tokenizers at the pinned commit into
`$TRANSCRIBE_MODELS_DIR/GigaAM-v4@<commit>/` or the Hugging Face cache. A
local directory is accepted too, for a snapshot downloaded by hand.

Validation:

```bash
uv run scripts/preflight.py --family gigaam --variant gigaam-v4-e2e-rnnt --gate B
uv run scripts/validate.py all --family gigaam --variant gigaam-v4-e2e-rnnt
cmake -B build -DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON && cmake --build build --target transcribe_gigaam_v4_e2e_smoke
TRANSCRIBE_GIGAAM_V4_GGUF=$PWD/models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-Q8_0.gguf \
  ctest --test-dir build -R gigaam_v4 --no-tests=error --output-on-failure
uv run scripts/test_gigaam_v4.py
```

The smoke test is defined only with `-DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON`;
`--no-tests=error` makes a build without it fail instead of passing with no
test run. It runs on CPU and, when a GPU backend is available, again on it.

### Reference

The family's `gigaam` package pin (6e4b027c) has no Zapformer, so v4 does
not use it. The repo ships the author implementation as
`modeling_gigaam.py` (the transformers remote-code module).
`scripts/lib/gigaam_v4_hf.py` imports that file from the pinned snapshot
and builds `GigaAMDualASR` from `config.json` and `model.safetensors`
with the `model.` key prefix removed, in F32 on CPU, without
`trust_remote_code`. It runs in its own env, `scripts/envs/gigaam-v4`
(torch, torchaudio, `transformers<5`, omegaconf, sentencepiece), so the v3
env does not change. The dumper reads the WAV with soundfile; the
module's `load_audio` calls ffmpeg.

The checkpoint stores the encoder in F16 (including the stage scalars and
the output RmsNorm's learned scale and eps) and the heads in F32. The F32
GGUF holds exact upcasts of those values, except the stage `proj` /
`proj_out` weights: the converter multiplies them by the OrthogonalLinear
`weight_scale` (`in_channels^-0.5 / 0.3`). F16 re-rounds those and the
heads.

The checkpoint also stores the RoPE cos/sin tables, in F16, and the
reference rotates by them. C++ does not read them from the GGUF: it builds
the same tables at run time (`fill_zapformer_rope_tables`: the reference's
F32 angles, rounded through F16), which equal the checkpoint's up to
position 824, past the longest window. With `ggml_rope_ext`'s F32 tables
instead, `enc.out` drifted 5.7e-4 from the reference on `ru`, 54x the
drift with the F16 tables.

C++ dumps `enc.stage.<s>.out` for each stage, before frames are
unstacked, so the shapes are `[T_pad / ds, ds * D]` on both sides.

What the converter and the loader accept is what the graph implements, and
the rest is refused: the converter refuses an encoder config whose
effective value (the config's, or `ZapformerEncoder`'s default) differs —
activation other than SiLU, a non-causal frontend, limited-context
attention, `embed_dim` other than the first stage dim, a downsampling
factor other than 1 or the largest, stages with different query head dims,
language conditioning, a key `ZapformerEncoder` does not take — and a
checkpoint tensor it does not convert (other than the RoPE tables and the
unselected head). The loader refuses the same geometry in a GGUF with
`TRANSCRIBE_ERR_GGUF`; an unknown `stt.gigaam.encoder.type` fails with
`gigaam: unsupported stt.gigaam.encoder.type=<value> (expected conformer
or zapformer)`.

### Capability Validation

| Capability | Mode | Command / test | Expected observable | Status |
|------------|------|----------------|---------------------|--------|
| Transcribe (ru, en) | no language hint | `build/bin/transcribe-cli -m <gguf> <wav>` | transcript equal to the reference's | PASS on `samples/ru.wav`, `fleurs-ru.wav`, `ru-short.wav`, `fleurs-en.wav`, `jfk.wav`: exact for F32, F16, Q8_0, Q6_K and Q5_K_M on CPU and Metal; Q4_K_M differs by one comma on `ru-short` and one on `fleurs-en`. |
| Long-form (> 25 s, windowed) | no language hint | `transcribe_gigaam_v4_e2e_smoke` on `samples/dots.wav` (35.3 s; its second window would start on odd frame 391); by hand on `samples/ru-long.wav` (33.8 s) and on 12 concatenated FLEURS ru/en clips (34-98 s) whose windows start on an odd frame | transcript equal to the reference run with the C++ windows (`dots`, FLEURS clips); equal to the reference's whole-clip decode (`ru-long`) | PASS (`dots` F32, F16, Q8_0 on CPU and Metal, in the smoke test; `ru-long` Q8_0 Metal; FLEURS clips F32 Metal, 12/12). Window starts are rounded down to an even frame so the half-rate stage pairs the same frames as whole-clip inference, and the kept stride gives up that frame so a window still encodes at most 625 frames. Without the rounding `dots` reads "future. You" for "future you". |
| Batch | `transcribe_run_batch` | `transcribe_gigaam_v4_e2e_smoke` | each batch result equal to its single run | PASS. Zapformer takes the per-utterance loop, not the packed batch encode. |
| Raw head, streaming, translate, language detection | n/a | n/a | n/a | SKIP (not converted / not exposed). |
| Word timestamps | n/a | n/a | n/a | ACCEPTED GAP, as for v3: token timestamps only. |

Numerical validation at F32 on CPU, one thread, on `ru` (113 encoder
frames, odd, so the padded tail is masked) and `fleurs-en` (264 frames)
is within the tolerances with exact transcripts; the observed drift is in
the `_comment` of the tolerance file. The largest drift is at `enc.out`,
1.0e-5 on `ru` and 1.1e-5 on `fleurs-en`.

Reference WER baseline: the PyTorch reference (the module the dumper
builds, F32, CPU, whole-clip greedy decode) over the same FLEURS test
manifests, scored by `scripts/wer/score.py` like the C++ reports:

```bash
uv run --project scripts/envs/gigaam-v4 scripts/wer/run_reference_gigaam_v4_hf.py \
  --variant v4_e2e_rnnt \
  --manifest samples/wer/fleurs-ru.manifest.jsonl \
  --out reports/wer/gigaam-v4-e2e-rnnt-REF.fleurs-ru.jsonl
uv run scripts/wer/score.py reports/wer/gigaam-v4-e2e-rnnt-REF.fleurs-ru.jsonl --language ru
```

FLEURS test WER. C++ rows: Metal, `scripts/wer/run.py --batch-size 8`,
timestamps none (not a publication-profile run):

| Run | ru (775 utts) | en (647 utts) |
|---|---:|---:|
| `gigaam-v4-e2e-rnnt` PyTorch reference | 4.34% [3.92, 4.82] | 4.92% [4.49, 5.41] |
| `gigaam-v4-e2e-rnnt` F32 | 4.35% [3.92, 4.83] | 4.92% [4.48, 5.42] |
| `gigaam-v4-e2e-rnnt` Q8_0 | 4.36% [3.93, 4.84] | 4.92% [4.47, 5.42] |
| `gigaam-v3-e2e-rnnt` Q8_0 | 5.38% [4.89, 5.91] | n/a |

The F32 row passes the family's `C++ <= reference + 0.01pp` gate: ru
4.3501% vs 4.3435% (+0.0066pp, one more substitution), en equal (712
errors on both). The F32 hypotheses equal the reference's on 766 of 775
ru and 639 of 647 en utterances; the rest are near ties (a comma, a
plural ending, a transliterated name).

The other quants and benchmarks have not been run.
