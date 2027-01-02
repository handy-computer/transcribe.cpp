# TinyASR

Status: reference oracle, F32 converter, C++ Zipformer2 runtime, smoke tests,
and full-split FLEURS WER sweep complete (Stages 1-5 & 7); tolerances,
capabilities, and quant dispositions reviewed and accepted. Reference-host
benchmarks (Stage 6) remain open.

## Identity

- Family key: `tinyasr`
- Upstream architecture string: `audiocpp` (GGUF). The author's runtime packs
  are TZF3 with per-pack `architecture` values `zipformer` or `zapformer`.
- Hugging Face repo: `TelegramMessenger/TinyASR`
- Hugging Face revision: `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`
- License: Apache-2.0 for code, FP32 checkpoints, and quantized weights
  (confirmed on the Hugging Face model card, `dkaraush/tinyasr` `LICENSE`, and
  Pavel Durov's Dec 29, 2026 public statement — see `License provenance` under
  Notes)
- Variants:
  - `tinyasr-en-es-it-pt` (this intake): Zipformer2 pack, 4 languages
    (`en`, `es`, `it`, `pt`), 4128-token vocabulary, 32.2 MB INT4 QAT runtime
    artifact, 263.8 MB FP32 checkpoint.
  - The family ships 38 INT4 ASR language packs covering 75 languages and
    script variants (Zipformer2 and Zapformer architectures), plus `tinylid`,
    `tinypar`, and Silero VAD artifacts that are outside this ASR family.

Canonical bench samples: `en` (`samples/jfk.wav`) for the first variant.
Additional language samples (`dots`/FLEURS) will be needed when other packs
are brought into the manifest.

## References

- Canonical reference: `author_repo_tinyasr`. The author Rust/C API library
  at [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) is the reference
  inference implementation; the pinned Hugging Face repo ships the matching
  FP32 checkpoints, per-pack `config.json`/`tokens.json`, SentencePiece
  tokenizers, and `train/` Python model definitions and exporters.
- Instrumented reference: `scripts/dump_reference_tinyasr_author.py` running
  the pinned `dkaraush/tinyasr` commit patched with
  `scripts/envs/tinyasr/author_oracle.patch` against FP32 TZF3 weights.
- Cross-check references: `0xShug0/audio.cpp` (Apache-2.0 TinyASR
  implementation) was the source of the initial C++ port and remains useful
  for tensor-layout checks; it is not the canonical oracle. The Hugging Face
  `train/zipformer_v9a/model.py` and `train/zapformer_v10/model.py` definitions
  are a second inspection path for the tensor dumps.

## Commands

Reference dumps (author Rust runtime, pinned commit; needs a Rust toolchain.
The env patches the pinned author checkout with
`scripts/envs/tinyasr/author_oracle.patch` to expose debug tensor dumps):

```bash
uv run --project scripts/envs/tinyasr \
  scripts/dump_reference_tinyasr_author.py decode \
  --model TelegramMessenger/TinyASR \
  --pack en-es-it-pt \
  --language en \
  --audio samples/jfk.wav \
  --out build/validate/tinyasr/tinyasr-en-es-it-pt/ref \
  --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239

# Zapformer variant (same oracle, encoder dump tensors)
uv run --project scripts/envs/tinyasr \
  scripts/dump_reference_tinyasr_author.py decode \
  --model TelegramMessenger/TinyASR \
  --pack am \
  --language am \
  --audio samples/fleurs-am.wav \
  --out build/validate/tinyasr/tinyasr-am/ref \
  --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
```

Conversion (reference F32 only; block quantization is `transcribe-quantize`):

```bash
uv run --project scripts/envs/tinyasr \
  scripts/convert-tinyasr.py TelegramMessenger/TinyASR \
  --pack en-es-it-pt --variant tinyasr-en-es-it-pt \
  --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239

# Zapformer golden variant
uv run --project scripts/envs/tinyasr \
  scripts/convert-tinyasr.py TelegramMessenger/TinyASR \
  --pack am --variant tinyasr-am \
  --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
```

Reference WER baseline (FLEURS English test split, 647 utterances):

```bash
uv run --project scripts/envs/tinyasr \
  scripts/wer/run_reference_tinyasr_author.py \
  --model TelegramMessenger/TinyASR \
  --pack en-es-it-pt \
  --manifest samples/wer/fleurs-en.manifest.jsonl \
  --out reports/wer/tinyasr-en-es-it-pt-REF.fleurs-en.jsonl
uv run scripts/wer/score.py reports/wer/tinyasr-en-es-it-pt-REF.fleurs-en.jsonl --language en
```

Measured reference WER: 8.96% (95% CI 8.21-9.75%, 647 utterances, 3 empty
beam=4 rows). Published FLEURS en WER is 7.8%, delta +1.16pp.

Validation:

```bash
uv run scripts/validate.py all --family tinyasr --variant tinyasr-en-es-it-pt
uv run scripts/validate.py all --family tinyasr --variant tinyasr-am
```

Current result: exit 0 for both variants. Zipformer2 (`en-es-it-pt`): 10/10
tensors within tolerance draft, transcript exact on `samples/jfk.wav`.
Zapformer (`am`): 8/8 tensors within tolerance draft
(`tests/tolerances/tinyasr-am.json`), transcript exact on `samples/fleurs-am.wav`.

Offline batch parity and golden baseline:

```bash
uv run scripts/batch_parity.py \
  --model models/tinyasr-en-es-it-pt/tinyasr-en-es-it-pt-F32.gguf \
  --list tests/golden/batch/tinyasr-en-es-it-pt.list \
  --batch-sizes 2,4,8 --backend cpu --language en \
  --golden-in tests/golden/batch/tinyasr-en-es-it-pt.cpu.json
```

Real-model smoke tests (built with `-DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON`):

```bash
TRANSCRIBE_TINYASR_GGUF=models/tinyasr-en-es-it-pt/tinyasr-en-es-it-pt-F32.gguf \
  ./build/bin/transcribe_tinyasr_real_smoke
TRANSCRIBE_TINYASR_GGUF=models/tinyasr-en-es-it-pt/tinyasr-en-es-it-pt-F32.gguf \
  ./build/bin/transcribe_tinyasr_e2e_smoke
```

C++ ref-dtype FLEURS gate (full 647 utterances): batch-1 WER 8.63%
(reference 8.96%, allowed 8.97%, PASS), batch-8 WER 8.63% with zero
b1-vs-b8 text differences via the lazy CPU worker pool in `run_batch`.

Quant matrix (Stage 5 + Stage 7 full FLEURS en test, 647 utterances, batch 8,
CPU; quant dispositions reviewed and accepted — see
`reports/wer/tinyasr-en-es-it-pt.fleurs-en.summary.md`):

| Preset | Size | CLI smoke (jfk) | Full FLEURS en WER (647 utt) |
|--------|------|-----------------|------------------------------|
| F32 | 235.4 MiB | exact | 8.63% (ref gate PASS, ≤ 8.97%) |
| F16 | 120 MiB | exact | 8.64% |
| Q8_0 | 66 MiB | exact | 8.57% |
| Q6_K | 58 MiB | exact | 8.61% |
| Q5_K_M | 56 MiB | exact | 8.58% |
| Q4_K_M | 53 MiB | exact | 8.66% |

`tools/transcribe-quantize/policy.cpp` keeps TinyASR bypass/chunkwise/log
scales, relative-position weights, language embedding, the Zapformer
`rel_pos`/weighted-mean/norm/ballast constants and the decoder language table
out of block quantization (`Norm`/`Conv` buckets) and routes the decoder token
embedding and joiner output head through the `Embed` bump (`Q6_K` in `_M`
presets); all five quant GGUFs load and emit exact JFK transcripts. The
Zapformer `am` pack was also checked quantized (Q8_0 and Q4_K_M on CPU and
Metal, same 8 words / 19 tokens as F32).

Benchmarks (`scripts/bench/run.py` auto-discovers `models/tinyasr-en-es-it-pt/`):

```bash
uv run scripts/bench/run.py --models tinyasr-en-es-it-pt --backends cpu --samples jfk
```

## Capability Validation

One row per advertised capability. Stage 1 drafts the rows with `Status:
TODO`; Stage 4 fills in the observed `Status` after running each command.
The non-forced `Target` values below were reviewed and accepted (2026-12-31).

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Transcribe | explicit language hint | `build/bin/transcribe-cli -m models/tinyasr-en-es-it-pt/tinyasr-en-es-it-pt-F32.gguf --language en samples/jfk.wav` | non-empty plausible English transcript | MUST PASS | PASS — exact JFK transcript |
| Transcribe | auto / no language hint | `build/bin/transcribe-cli -m models/tinyasr-en-es-it-pt/tinyasr-en-es-it-pt-F32.gguf samples/jfk.wav` | non-empty plausible English transcript on the pack's default first-language path | MUST PASS | PASS — same transcript; `detected_language` stays empty (no LID head) |
| Punctuation + casing | inherent in TinyASR vocab/post-processing | same transcribe commands | cased text with punctuation | MUST PASS | PASS |
| Word and token timestamps | TDT token durations | `transcribe-cli --language en --timestamps word samples/jfk.wav` | non-zero token/word timestamp lines at 40 ms frame granularity | MUST PASS | PASS — 22 words, 33 tokens |
| Batch (offline) | run_batch vs serial | `uv run scripts/batch_parity.py --model models/tinyasr-en-es-it-pt/tinyasr-en-es-it-pt-F32.gguf --list tests/golden/batch/tinyasr-en-es-it-pt.list --batch-sizes 2,4,8 --backend cpu --golden-in tests/golden/batch/tinyasr-en-es-it-pt.cpu.json` | byte-identical hypotheses + CPU tensor parity | MUST PASS | PASS — lazy per-utterance CPU worker pool (`run_batch`), batch 2/4/8 match serial+golden; full FLEURS batch-8 WER 8.63% identical to batch-1 |
| Language detection | only if exposed | n/a | n/a | OUT OF SCOPE — follow-up: `tinylid` is a separate spoken-LID model (LANGID role), not part of this ASR family; auto uses the pack's first language | SKIP — not exposed by runtime; TinyLID follow-up |
| Streaming | `transcribe_stream_begin/feed/finalize` | `build/bin/transcribe-cli -m models/tinyasr-en-es-it-pt/tinyasr-en-es-it-pt-F32.gguf --language en --stream-chunk-ms 80 samples/jfk.wav` and `TRANSCRIBE_TINYASR_GGUF=... ./build/bin/transcribe_tinyasr_e2e_smoke` | non-empty live updates, monotonic partial text, final transcript equals offline, abort/reset clean, CPU and Metal agree | MUST PASS | PASS — Zipformer2 encodes chunk by chunk with cached left context, matching the author's `Stream`; Zapformer does the same and matches the official `streaming_forward`; final JFK transcript exact, Zapformer partial coherent on `fleurs-am.wav` |
| Segment timestamps | only if exposed | n/a | n/a | OUT OF SCOPE — token/word timestamps are exposed; no segment grouping | SKIP — not exposed by runtime |
| Translate | only if exposed | n/a | n/a | OUT OF SCOPE — no translate head upstream | SKIP — not exposed by runtime |
| End-of-turn detection | optional EOU head in some packs | n/a | n/a | OUT OF SCOPE — optional EOU head is not loaded or surfaced by this handler | SKIP — not exposed by runtime |
| Silero VAD | bundled pipeline component | n/a | n/a | OUT OF SCOPE — separate VAD family in transcribe.cpp; not part of the ASR decode graph | SKIP — not exposed by runtime |

## Notes

- **Repo layout.** `TelegramMessenger/TinyASR` has no root `config.json`,
  `preprocessor_config.json`, or `tokenizer_config.json`. Per-pack facts live
  under `checkpoints/float32/<pack>/` (`config.json`, `tokens.json`,
  `model.safetensors`, and `tokenizer/`), and `checkpoints/manifest.json`
  records each pack's architecture, weight origin, and SHA-256.
- **Two encoder graphs.** Zipformer2 packs (e.g. `en-es-it-pt`) and Zapformer
  packs share the family key and the audio.cpp GGUF architecture string
  `audiocpp`, but they need different encoder and predictor branches. Each
  manifest must pin the pack's architecture and tokenizer table.
- **Frontend gotchas.** The frontend is a custom Kaldi-style 80-bin fbank:
  `snip_edges=false` reflect-padded 400-sample frames at 160 hop, per-window
  mean removal, 0.97 pre-emphasis, a Povey window (`hann^0.85`), 512-point
  FFT, 20..7600 Hz triangular mel filters using `1127*ln(1+hz/700)`, and
  natural log with a `FLT_EPSILON` floor. It is the `lhotse` mode of the
  shared `src/transcribe-kaldi-fbank.cpp`, which now reproduces the author
  Fbank bit-for-bit (f64 tables rounded to f32, f32 256-point complex FFT,
  no FMA contraction); `enc.mel.in` drift vs the oracle is 0.0.
- **Tokenizer gotchas.** `tokens.json` has a shared 32-token prefix followed
  by one 1024-token SentencePiece/BPE block per language (4128 total for this
  variant). Token IDs depend on the language block offset; there are duplicate
  `<dup:...>` entries and no Whisper-style language-task tokens.
- **Offline and streaming scope.** Offline `transcribe_run` stays capped at
  30 s per window because encoder attention grows quadratically; long-form
  callers split at a quiet point. Streaming keeps the API live with bounded
  updates, one `2 * chunk` frame step at a time, with incremental greedy
  decoding. Each layer carries its attention keys and values and convolution
  tails between chunks; Zapformer also carries its running means and norm
  statistics. There is no length limit. The Zapformer reference is
  `streaming_forward` in the model repo's `train/zapformer_v10`, because the
  author runtime's live Zapformer path re-encodes a sliding window and its
  text degrades.
  Finalize runs the full-context beam-4 pass up to 30 s; longer streams flush
  the last chunk with silence and keep the live transcript. Automatic
  language detection and EOU/VAD integration remain follow-up work (TinyLID is
  a separate spoken-LID model with the LANGID role).
- **Beam search (decision closed).** Packs with a duration head use the
  author's `beam_tdt`. Packs without one (`en-es-it-pt`, `en-fa`, `en-km`)
  keep multi-token-per-frame beam search as the default rather than the
  author's one-token-per-frame `beam_rnnt`; the deviation is intentional and
  gated by the WER evidence below. Allowing several tokens per frame gives
  lower WER on `en-es-it-pt` F32 (FLEURS, beam 4):

  | Language | Several per frame | Author's one per frame |
  | --- | --- | --- |
  | en | 8.63% | 8.99% |
  | es | 5.63% | 5.63% |
  | it | 6.42% | 6.50% |
  | pt | 7.89% | 8.05% |

  In English the one-per-frame search also returns 3 empty transcripts
  instead of 1, the same rows that are empty in the reference baseline.
  Ablation artifacts: `reports/wer/2026-12-31-rerun/beam-ablation/`.
- **Reference oracle.** The author runtime is Rust (`dkaraush/tinyasr`,
  pinned at `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`). The dumper builds a
  TZF3 container holding the original F32 checkpoint tensors (no quantization;
  Zapformer projection weights carry the exporter's folded `full_dim**-0.5 /
  0.3` scale) and runs the pinned author runtime on the whole clip, matching the C++
  offline pass rather than the VAD/sentence-split API. `author_oracle.patch`
  exposes the existing encode/search points and adds debug dumps for
  `enc.mel.in`, `enc.subsample.out`, `enc.stage.{0..5}.out`, `enc.out`, and
  `enc.projected`; Zapformer packs expose the same names with four stages
  (`enc.stage.{0..3}.out`). The C++ encoders write the same names under
  `TRANSCRIBE_DUMP_DIR`.
- **Known F32 drift profile.** The frontend now matches the author Fbank
  bit-for-bit (`enc.mel.in` drift 0.0 on both variants; mel tolerances are a
  `1e-5`/`1e-6` cross-platform rounding guard). The remaining drift is ggml
  accumulation order through the encoder stacks: observed max_abs for
  Zipformer is enc.out `6.53e-3`, enc.projected `2.63e-2` (transcript exact),
  and for Zapformer enc.out `2.22e-3`, enc.projected `6.00e-2`. Tolerance
  entries for those tensors stay at the observed-drift recipe.
- **Source audit.** The initial handler was ported from `audio.cpp`; it was
  audited against `dkaraush/tinyasr` and aligned on: decoder grouped-conv
  width (always 4 groups, so the config now only requires `decoder_dim % 4`),
  EOU token 12 (kept in the allowed decoding set and stripped from text;
  duplicate quote pieces in language blocks stay ordinary punctuation), and
  text cleanup (`text::words` + position-aware `balance_quotes`, replacing the
  audio.cpp straight-quote erase, count-based guillemet erase, trailing-mark
  trim, and uppercase table). The multi-token beam deviation above is the one
  remaining intentional behavioral difference.
- **Converter mapping.** Training keys
  `encoder.encoders.<s>[.encoder].layers.<l>` map to `encoder.<s>.layer.<l>`;
  `conv_module*.depthwise_conv.*` maps to `conv_module*.*`; the unused
  per-layer `.bypass_scale` is dropped; 1x1 pointwise Conv2d weights are
  squeezed from `[out, in, 1, 1]` to `[out, in]`. For Zapformer, each
  `encoder.encoders.<s>.proj.weight` is scaled by `full_dim ** -0.5 / 0.3`
  (the normalization folded in by `train/export_tzf_zapformer.py`), and the
  matching transposed `proj_t.weight` is emitted for the residual link. The
  embedded `config.json` is the flattened runtime config expected by
  `read_tinyasr_header`, and `tokens.json` is copied verbatim.
- **Full quant WER (FLEURS en, 647 utterances, batch 8, CPU).** Reference
  oracle 8.96%; F32 8.63% (ref gate PASS, max allowed 8.97%); F16 8.64%,
  Q8_0 8.57%, Q6_K 8.61%, Q5_K_M 8.58%, Q4_K_M 8.66%. Text diffs vs F32:
  F16 2 (0 punctuation-only), Q8_0 77 (23), Q6_K 152 (42), Q5_K_M 160 (46),
  Q4_K_M 215 (44). Quant dispositions were reviewed and accepted: every
  preset is within ±0.03pp of F32 WER, text differences grow monotonically
  with compression and are punctuation-heavy; summary at
  `reports/wer/tinyasr-en-es-it-pt.fleurs-en.summary.md`.
- **Reference WER baseline.** `reports/wer/tinyasr-en-es-it-pt-REF.fleurs-en.{jsonl,score.json}`:
  8.96% WER on FLEURS en test (647 utterances, 3 empty beam=4 rows from the
  whole-clip oracle). The author README's FLEURS en score is 7.8% (delta
  +1.16pp). The 3 empty rows are retained one-for-one; investigate the author
  beam=4 path (the same clip transcribes with beam=1/2/3/5) before tightening
  the WER gate in Stage 4/7.
- **Batch worker pool.** `run_batch` lazily creates independent TinyASR
  model/session workers on CPU (one thread each, up to 8, source GGUF
  memory-mapped) and runs utterances in parallel, preserving input order.
  Non-CPU models, debug dumps, or n<=1 use the dispatcher serial loop.
  Golden baseline: `tests/golden/batch/tinyasr-en-es-it-pt.{list,cpu.json}`;
  full FLEURS batch-8 WER is 8.63% (identical hypotheses to batch 1) and wall
  time dropped from 141.6 s to 106.1 s on the local test host.
- **Zapformer validation.** The Amharic pack (`am`, Zapformer) has its own
  golden manifest (`tests/golden/tinyasr/tinyasr-am.manifest.json`) and
  tolerance file (`tests/tolerances/tinyasr-am.json`) backed by the CC-BY-4.0
  FLEURS fixture `samples/fleurs-am.wav`. Both the author oracle and C++
  Zapformer encoder dump the eight encoder tensors; `validate.py all --family
  tinyasr --variant tinyasr-am` passes 8/8 within tolerance with an exact
  transcript. On the full FLEURS am test split (516 utterances), C++ F32 WER
  is 18.15% (0 errors) vs 18.16% for the F32 author oracle; 509/516
  scored transcripts are identical. The first utterance also matches the
  author's actual TZF7 output exactly. Before the projection scaling fix,
  both C++ and the F32 oracle produced unrelated Amharic text (~99-100% WER).
  Regression coverage for the scaling factor, tensor mapping, and flattened
  Zapformer config is in `scripts/test_convert_tinyasr.py`. Quantizing the
  Amharic F32 pack to Q4_K_M with the TinyASR policy produces a 46 MB GGUF
  that loads and transcribes `samples/fleurs-am.wav` with the same sentence
  (one character of spelling drift).
- **Smoke tests.** `tests/tinyasr_smoke.cpp` loads the synthetic
  `arch_tinyasr.gguf` fixture (toy 1-stack Zipformer2 TDT, 75 tensors,
  embedded config/tokens) and `transcribe_metadata_only_unit` covers its
  metadata-only path. `transcribe_tinyasr_real_smoke` and
  `transcribe_tinyasr_e2e_smoke` are gated by `TRANSCRIBE_TINYASR_GGUF` and
  pass on the F32 GGUF.
- **License provenance.** The author repository `LICENSE`/README and the
  Hugging Face model card declare Apache-2.0 for the code, FP32 checkpoints,
  and quantized models. On Dec 29, 2026 Pavel Durov publicly confirmed that
  TinyASR can be used for free under Apache 2.0; the older issue #345
  GPL-3.0-or-later comment is superseded. Community repos that label their
  conversions GPL-3.0 do not reflect the current author statement.
