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
runtime. It converts and validates at F32, WER and speed are measured for
every published quant, and it ships as `handy-computer/gigaam-v4-e2e-rnnt-gguf`
([model page](../../models/gigaam-v4-e2e-rnnt.md)). See
[GigaAM-v4 E2E RNN-T](#gigaam-v4-e2e-rnnt).

`gigaam-multilingual-v2-e2e-rnnt` (ai-sage/GigaAM-Multilingual-v2) adds
language conditioning (FiLM and late fusion) and the SwishR/SwishL
activations to the Zapformer runtime. It converts and validates at F32, WER
and speed are measured for every published quant, and it ships as
`handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf`
([model page](../../models/gigaam-multilingual-v2-e2e-rnnt.md)). See
[Multilingual-v2 E2E RNN-T](#multilingual-v2-e2e-rnn-t).

## Identity

- Family key: `gigaam`
- Upstream architecture string: `gigaam` (HF `model_type`); paper name "GigaAM" (Sber/ai-sage, InterSpeech 2025, arXiv:2506.01192)
- Hugging Face repo: `ai-sage/GigaAM-v3` (five sibling branches upstream; four ported)
- Also converted, not yet published: `gigaam-multilingual-large-ctc` from `ai-sage/GigaAM-Multilingual`, see [GigaAM Multilingual Large CTC](#gigaam-multilingual-large-ctc)
- Also ported and published: `gigaam-v4-e2e-rnnt` from `ai-sage/GigaAM-v4`, see [GigaAM-v4 E2E RNN-T](#gigaam-v4-e2e-rnnt)
- Also ported and published: `gigaam-multilingual-v2-e2e-rnnt` from `ai-sage/GigaAM-Multilingual-v2`, see [Multilingual-v2 E2E RNN-T](#multilingual-v2-e2e-rnn-t)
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

v4 replaces the v3 Conformer with a Zapformer encoder:

- Frontend: three 2D convs and a ConvNeXt block, 4x subsampling.
- Three stages of 4, 11 and 4 layers at 768, 1024 and 768 dims. Stage `s`
  is `encoder.encoders[s]` (a `ZapformerStack`) in `modeling_gigaam.py`.
  The middle stage runs at half the frame rate on frame pairs.
- Each layer: feed-forward, RoPE attention, a convolution module (not in
  the middle stage), a second feed-forward, and an RmsNorm. Each stage
  mixes its layers' outputs through learned `residual_scales`.
- The RNN-T head and the mel frontend have the v3 shape.

The checkpoint also has a `raw` head (lowercase, no punctuation).
`convert-gigaam-v4.py --head raw` writes it, but it is not validated.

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

The converter downloads the files it reads at the pinned commit into
`$TRANSCRIBE_MODELS_DIR/GigaAM-v4@<commit>/` or the Hugging Face cache. It
also accepts a local directory.

Validation:

```bash
uv run scripts/preflight.py --family gigaam --variant gigaam-v4-e2e-rnnt --gate B
uv run scripts/validate.py all --family gigaam --variant gigaam-v4-e2e-rnnt
cmake -B build -DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON && cmake --build build --target transcribe_gigaam_v4_e2e_smoke
TRANSCRIBE_GIGAAM_V4_GGUF=$PWD/models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-Q8_0.gguf \
  ctest --test-dir build -R gigaam_v4 --no-tests=error --output-on-failure
uv run scripts/test_gigaam_v4.py
```

The smoke test exists only with `-DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON`;
`--no-tests=error` makes a build without it fail. It runs on CPU, then on
a GPU backend when one is available.

### Reference

The family's `gigaam` package pin (6e4b027c) has no Zapformer. The
reference is the `modeling_gigaam.py` that the HF repo ships:
`scripts/lib/gigaam_v4_hf.py` imports it from the pinned snapshot and
builds `GigaAMDualASR` in F32 on CPU, without `trust_remote_code`. It runs
in its own env, `scripts/envs/gigaam-v4`, so the v3 env does not change.

Conversion notes:

- The checkpoint stores the encoder in F16 and the heads in F32. The F32
  GGUF holds exact upcasts, except the stage `proj` / `proj_out` weights,
  which the converter multiplies by the OrthogonalLinear `weight_scale`.
- Stage scalars (`input_scale`, `residual_scales`, the output RmsNorm scale
  and eps) are GGUF KVs, so quantization does not round them.
- The reference rotates by the checkpoint's F16 RoPE tables. C++ builds the
  same tables at run time (F32 angles rounded through F16,
  `fill_zapformer_rope_tables`). With exact F32 tables, `enc.out` drifts
  5.7e-4 from the reference instead of 1.0e-5.
- The quantizer keeps the stage `proj` / `proj_out` weights at Q8_0 in
  Q5_K_M and Q4_K_M. In stages 0 and 2, `proj_out * proj` is close to the
  identity and the stage subtracts its input through it; at Q4_K about 10%
  of the input leaks through. Keeping them at Q8_0 moved FLEURS en Q4_K_M
  from 5.66% to 5.26%.

C++ dumps `enc.stage.<s>.out` for each stage, before frames are
unstacked, so the shapes are `[T_pad / ds, ds * D]` on both sides.

The converter and the loader accept only what the graph implements. The
converter refuses, before reading tensors:

- an activation other than SiLU, or a non-causal frontend;
- limited-context attention or language conditioning;
- `embed_dim` other than the first stage dim, a downsampling factor other
  than 1 or the largest, or stages with different query head dims;
- a config key `ZapformerEncoder` does not take, or a checkpoint tensor it
  does not convert (other than the RoPE tables and the unselected head).

The loader refuses the same geometry with `TRANSCRIBE_ERR_GGUF`. An unknown
`stt.gigaam.encoder.type` fails with `gigaam: unsupported
stt.gigaam.encoder.type=<value> (expected conformer or zapformer)`.

### Capability Validation

| Capability | Mode | Command / test | Expected observable | Status |
|------------|------|----------------|---------------------|--------|
| Transcribe (ru, en) | no language hint | `build/bin/transcribe-cli -m <gguf> <wav>` | transcript equal to the reference's | PASS on `samples/ru.wav`, `fleurs-ru.wav`, `ru-short.wav`, `fleurs-en.wav`, `jfk.wav`: exact for F32 through Q5_K_M on CPU and Metal; Q4_K_M differs by one comma on `ru-short` and on `fleurs-en`. Vulkan (Ryzen 4750U) matches CPU on F32 and Q8_0. |
| Long-form (> 25 s, windowed) | no language hint | `transcribe_gigaam_v4_e2e_smoke` on `samples/dots.wav` (35.3 s) | transcript equal to the reference run with the same windows | PASS on F32, F16 and Q8_0, CPU and Metal. Window starts are rounded down to an even frame so the half-rate stage pairs the same frames as whole-clip inference. Without the rounding `dots` reads "future. You" for "future you". |
| Batch | `transcribe_run_batch` | `transcribe_gigaam_v4_e2e_smoke` | each batch result equal to its single run | ACCEPTED GAP — serial (benchmarked no faster). Zapformer batches run the per-utterance loop. A packed-batch prototype was no faster on Metal (M1, 256 FLEURS clips: 23.8 s serial, 24.4 s length-sorted batch 8); it was faster only on CPU Q8_0 with length-sorted input. |
| Raw head, streaming, translate, language detection | n/a | n/a | n/a | SKIP (not converted / not exposed). |
| Word timestamps | n/a | n/a | n/a | ACCEPTED GAP, as for v3: token timestamps only. |

Numerical validation at F32 on CPU, one thread, on `ru` (113 encoder
frames, odd, so the padded tail is masked) and `fleurs-en` (264 frames) is
within the tolerances with exact transcripts. The largest drift is at
`enc.out`: 1.0e-5 on `ru`, 1.1e-5 on `fleurs-en`.

### WER

The reference row is the PyTorch module the dumper builds (F32, CPU,
whole-clip greedy decode), from `scripts/wer/run_reference_gigaam_v4_hf.py`.
C++ rows are CUDA (L40S, Modal): FLEURS test at batch 1, LibriSpeech
test-clean at batch 8.

| Run | FLEURS ru (775) | FLEURS en (647) | LibriSpeech test-clean (2620) |
|---|---:|---:|---:|
| PyTorch reference | 4.34% | 4.92% | 2.04% |
| F32 | 4.34% | 4.92% | 2.05% |
| F16 | 4.34% | 4.91% | 2.05% |
| Q8_0 | 4.36% | 4.92% | 2.05% |
| Q6_K | 4.40% | 4.94% | 2.04% |
| Q5_K_M | 4.38% | 4.99% | 2.06% |
| Q4_K_M | 4.48% | 5.26% | 2.10% |

F32 is within the `reference + 0.01pp` gate on FLEURS. On LibriSpeech it
is 6 words over the reference (+0.01pp): 24 of the 25 utterances that
differ are longer than 25 s, where C++ decodes in windows and the
reference decodes the whole clip. `gigaam-v3-e2e-rnnt` Q8_0 is 5.35% on
FLEURS ru.

## Multilingual-v2 E2E RNN-T

`gigaam-multilingual-v2-e2e-rnnt` is the `e2e` head of
[`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2)
at `c21483b5`, the head of the `rnnt` branch. `main` holds the same files.
It transcribes 21 languages into cased, punctuated text: ru, en, kk, ky,
uz, be, fr, es, ba, ka, hy, ro, tk, az, tg, de, it, nl, pl, pt and tt.
Offline only. The C++ port started from
[ai-babai's prototype](https://github.com/ai-babai/transcribe.cpp/commit/1219a29f22884c530162125e4183fabdaa37c205)
and [kalpakprod's converter patch](https://github.com/handy-computer/transcribe.cpp/issues/279#issuecomment-7236155807)
(#311).

It is the v4 Zapformer graph with three additions:

- Activations. The checkpoint sets no activation key, so
  `ZapformerEncoder` uses its default: SwishR (`swish` in the GGUF), and
  SwishL in the frontend ConvNeXt. v4 sets SiLU.
- Language conditioning. A 32-row embedding table, 128 wide, holds the
  default slot in row 0 and one row per language from row 1, in
  `stt.gigaam.language.codes` order. FiLM projections scale and shift the
  residual stream after global layers 3, 7, 11, 15, 19 and 23
  (`stt.gigaam.language.film_layers`). A 2048-wide ReLU MLP then fuses the
  final frames with the language embedding. The converter splits that
  MLP's first projection, so the language term is added once per
  utterance instead of being concatenated to every frame.
- Decoding emits at most 3 tokens per encoder frame. The limit is
  `stt.gigaam.rnnt.max_symbols`, from the checkpoint's
  `max_symbols_per_step`. v4 GGUFs without the key keep 10.

The encoder has three stages of 7, 12 and 6 layers at 1024, 1280 and 1024
dims, the middle one at half the frame rate. With the head it has 776M
parameters. The RNN-T vocabulary is 4026 SentencePiece pieces plus blank.
The checkpoint's `raw` head and its streaming modes are not converted.

| Item | Path |
|---|---|
| Intake | `reports/porting/gigaam/gigaam-multilingual-v2-e2e-rnnt/intake.json` |
| Porting log | `reports/porting/gigaam/gigaam-multilingual-v2-e2e-rnnt/_porting-log.md` |
| Golden manifest | `tests/golden/gigaam/gigaam-multilingual-v2-e2e-rnnt.manifest.json` |
| Tolerances | `tests/tolerances/gigaam-multilingual-v2.json` |
| Pin and reference loader | `scripts/lib/gigaam_v4_hf.py` (`MULTILINGUAL_REPO`, `MULTILINGUAL_REVISION`) |
| Converter | `scripts/convert-gigaam-v4.py` |
| Reference dumper | `scripts/dump_reference_gigaam_v4_hf.py --variant multilingual_v2_e2e_rnnt` |
| WER reference runner | `scripts/wer/run_reference_gigaam_v4_hf.py --variant multilingual_v2_e2e_rnnt` |
| Python env | `scripts/envs/gigaam-v4/` |
| C++ | `src/arch/gigaam/encoder.cpp` (`zap_activation`, FiLM and fusion in `build_zapformer_encoder_graph`), `weights.cpp` (`read_language_conditioning`), `model.cpp` (language slot) |
| Smoke tests | `tests/gigaam_multilingual_v2_smoke.cpp` (real model, `TRANSCRIBE_GIGAAM_MULTILINGUAL_V2_GGUF`), `tests/gigaam_smoke.cpp` (fixture loader, default build), `tests/quantize_policy_unit.cpp` (quant policy) |

### Commands

Conversion (writes
`models/gigaam-multilingual-v2-e2e-rnnt/gigaam-multilingual-v2-e2e-rnnt-F32.gguf`,
3104463040 bytes, 625 tensors):

```bash
uv run --project scripts/envs/gigaam-v4 scripts/convert-gigaam-v4.py ai-sage/GigaAM-Multilingual-v2
uv run scripts/quantize-all.py models/gigaam-multilingual-v2-e2e-rnnt/gigaam-multilingual-v2-e2e-rnnt-F32.gguf
```

Validation:

```bash
variant=gigaam-multilingual-v2-e2e-rnnt
uv run scripts/validate.py all --family gigaam --variant "$variant"
cmake -B build -DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON
cmake --build build --target transcribe_gigaam_smoke transcribe_gigaam_multilingual_v2_smoke transcribe_quantize_policy_unit
TRANSCRIBE_GIGAAM_MULTILINGUAL_V2_GGUF="$PWD/models/$variant/$variant-F32.gguf" \
  ctest --test-dir build -R '^transcribe_(gigaam_smoke|gigaam_multilingual_v2_smoke|quantize_policy_unit)$' \
  --no-tests=error --output-on-failure
uv run scripts/test_gigaam_v4.py
```

WER reference. The runner decodes each clip whole, in F32 on CPU.
`--language` picks the slot the same way the C++ hint does.

```bash
uv run --project scripts/envs/gigaam-v4 scripts/wer/run_reference_gigaam_v4_hf.py \
  --variant multilingual_v2_e2e_rnnt --language kk \
  --manifest samples/wer/fleurs-kk.manifest.jsonl \
  --out reports/wer/gigaam-multilingual-v2-e2e-rnnt-REF.fleurs-kk.jsonl
```

### Reference

The reference is `GigaAMDualASR` from the checkpoint's own
`modeling_gigaam.py`, built in F32 on CPU by `scripts/lib/gigaam_v4_hf.py`
from the pinned snapshot, in the v4 env. The dumper and the WER runner call
the module's public forward, `model(wav, length, language=...)`, so FiLM
and late fusion run exactly as upstream. The golden manifest has two cases.
`ru` uses the Russian slot and `fleurs-en` the default slot, and between
them they cover an odd and an even encoder length.

Notes:

- An explicit language uses its row index + 1. No hint and `auto` both
  use row 0. An unknown code fails with
  `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE`, as the reference raises. There is
  no language identification output.
- The language embedding is a `get_rows` lookup that the loader reads as
  F32, so the quantizer keeps `lang.embed.weight` at F32 in every preset
  (16 KB). Before that rule, every quantized GGUF failed to load.
  `tests/quantize_policy_unit.cpp` pins it. The FiLM and fusion
  projections quantize like any other linear. Their 128-wide rows fall
  back to Q8_0 in the K presets.
- The converter refuses a language-conditioning config it does not
  implement: another FiLM placement, another fusion, a default tag, or an
  unknown-language policy other than raise. It also refuses a v4
  checkpoint that carries conditioning. The loader refuses duplicate
  codes, `auto` as a code, FiLM layers out of range, and an embedding
  table without its metadata.

### Capability Validation

| Capability | Mode | Command / test | Expected observable | Status |
|------------|------|----------------|---------------------|--------|
| Transcribe, explicit language | `--language <code>` | `validate.py all` (`ru` case), `transcribe_gigaam_multilingual_v2_smoke`, WER below | transcript equal to the reference's | PASS. Exact on `ru` against the reference. FLEURS ru, en and kk at F32 are within the reference + 0.01pp gate. On ten samples (ru, en, de, es, fr, up to 35 s), F32 and F16 transcripts are identical on CPU and Metal (M1). On four of them F32 is identical on CPU and Vulkan (Ryzen 4750U). Q8_0 on Metal and Vulkan matches F32. Q8_0 on CPU changes the case of one word on `fleurs-en`, and Q6_K and smaller change a word or a comma on a few clips. |
| Transcribe, default slot | no hint, or `auto` | `validate.py all` (`fleurs-en` case), smoke test (`auto` equals no hint) | transcript equal to the reference's | PASS. FLEURS Q8_0 with no hint is within 0.2pp of the hinted run on all 18 languages (table below). |
| Unsupported language | `--language zz` | smoke test, `gigaam_smoke` fixture | `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE` | PASS |
| Long-form (> 25 s, windowed) | any | `samples/dots.wav` (35 s), `ru-long.wav`, LibriSpeech | every window uses the language slot, transcript as reference | PASS. LibriSpeech F32 is 1.95% against the reference's 1.94% on whole clips. |
| Batch | `transcribe_run_batch` | `transcribe_gigaam_multilingual_v2_smoke` | each batch result equal to its single run | ACCEPTED GAP, serial as for v4. Zapformer batches run the per-utterance loop. |
| Raw head, streaming, translate, language detection | n/a | n/a | n/a | SKIP (not converted or not exposed). |
| Word timestamps | n/a | n/a | n/a | ACCEPTED GAP, as for v3 and v4: token timestamps only. |

Numerical validation at F32 on CPU, one thread, is within the tolerances on
both cases, with exact transcripts. The bounds cover Windows x64 and macOS
arm64. arm64 drifts more, up to 2.5e-5 at `enc.out` (v4: 1.1e-5). The six
extra layers and the fusion MLP after the output RmsNorm account for the
difference.

### WER

The reference row is the PyTorch module (F32, CPU, whole-clip greedy
decode) with the same language hint as the C++ rows. LibriSpeech uses
`en`. C++ rows are CUDA (L40S, Modal), batch 8, at `d704775e`.

| Run | FLEURS ru (775) | FLEURS en (647) | FLEURS kk (856) | LibriSpeech test-clean (2620) |
|---|---:|---:|---:|---:|
| PyTorch reference | 4.02% | 4.50% | 4.84% | 1.94% |
| F32 | 4.02% | 4.49% | 4.81% | 1.95% |
| F16 | 4.03% | 4.48% | 4.80% | 1.94% |
| Q8_0 | 4.03% | 4.52% | 4.79% | 1.96% |
| Q6_K | 4.01% | 4.48% | 4.82% | 1.99% |
| Q5_K_M | 4.02% | 4.48% | 4.80% | 1.97% |
| Q4_K_M | 4.01% | 4.51% | 4.79% | 1.97% |

F32 is within the `reference + 0.01pp` gate everywhere. Every quant is
within 0.05pp of F32. Unlike v4, Q4_K_M needs no tensors kept at a higher
tier. For comparison, `gigaam-v4-e2e-rnnt` Q8_0 is 4.36% on FLEURS ru and
4.92% on FLEURS en.

FLEURS Q8_0 with the language hint (the published rows) and without it:

| Lang | Hint | No hint | Lang | Hint | No hint |
|---|---:|---:|---|---:|---:|
| ru | 4.03% | 3.89% | ka | 6.51% | 6.44% |
| en | 4.52% | 4.57% | hy | 4.50% | 4.51% |
| kk | 4.79% | 4.68% | ro | 4.22% | 4.26% |
| ky | 5.90% | 5.72% | az | 6.67% | 6.69% |
| uz | 28.90% | 28.64% | tg | 8.00% | 7.99% |
| be | 4.43% | 4.41% | de | 3.87% | 3.88% |
| fr | 4.36% | 4.36% | it | 2.04% | 2.03% |
| es | 2.93% | 2.96% | nl | 4.58% | 4.57% |
| pl | 4.64% | 4.61% | pt | 4.44% | 4.51% |

The Uzbek number is a scoring artifact. FLEURS Uzbek writes oʻ and gʻ
with U+02BB, and the model writes an ASCII apostrophe. The scorer's
normalizer removes the apostrophe but keeps U+02BB, so nearly every word
with those letters counts as an error. With the two treated as the same,
Q8_0 is 6.5%. ba, tk and tt are not in FLEURS.

### Speed

The host RNN-T decoder scores a 4027-class joint, four times v4's. Without
BLAS, the default off Apple, its dot products were scalar loops, and
decode took as long as encode on the Ryzen 4750U (3.0 s for `dots`, CPU
Q8_0). `decoder.cpp` now keeps eight partial sums per dot product and
scores each joint row against four frames per load. Decode now takes
0.72 s. v4 and the v3 RNN-T variants decode 1.7-3x faster too, with
identical transcripts and token counts. The published speed rows are at
`d704775e`.
