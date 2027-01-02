# TinyASR

Status: all 38 ASR packs (Zipformer v9a and Zapformer v10) convert from the
released INT4 runtime weights, and the F32 GGUFs match the pinned PyTorch
reference (137/137 manifest cases with exact transcripts, 1362/1362 tensors
within tolerance). Token, word and segment [timestamps](#timestamps) come from
the greedy emission frames. The CPU is the default; a GPU can run the encoder
on request. Quantized WER/CER is measured on six language splits, where `Q8_0`
stays within 0.13 pp of F32. There is no canonical `handy-computer` GGUF upload;
candidate GGUFs are review artifacts only. Publication WER and benchmarks are
open, and human review and maintainer sign-off are pending.

## Identity

- Family key `tinyasr`; variants `tinyasr-<pack>` for all **38 ASR packs** of
  [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239)
  at revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. Upstream advertises
  75 languages; the pinned configs declare **100 language rows / 94 distinct
  tags / 73 base codes** across the 38 packs (including alias and script
  rows). `tinylid` (LANGID) and `tinypar` (paragraph model) are separate
  deliverables, not ASR variants in v1.
- Encoder-transducer, two architectures:
  - **Zipformer v9a** (6 stacks): 12 packs (`ar`, `en-es-it-pt`, `en-fa`,
    `en-km`, `en-ru-uk`, `fr-de`, `hi-mr-ur`, `id-ms`, `pl-cs-sk`, `tr-az`,
    `uz`, `zh`), vocab blocks are `shared=32` + per-language `lang_size`
    (1024/1536/7168) with padded `<unused>` alias blocks. 9 packs are TDT with
    an LSTM predictor branch; 3 packs (`en-es-it-pt`, `en-fa`, `en-km`) are
    standard RNN-T with **no LSTM, no duration head and no `lang_dec`**.
    Optional `lang_dec.weight` is present in `ar`, `hi-mr-ur`, `id-ms`,
    `pl-cs-sk`, `tr-az`, `zh`. Streaming `chunk` is 16 frames for
    `en-es-it-pt`/`en-fa`/`en-km`/`en-ru-uk`/`uz` and 32 frames for the
    remaining 7 packs.
  - **Zapformer v10 c6** (4 stacks, 23 layers): 26 packs. **8
    shared+per-language-block packs** (`lang_size=1024`, `shared=32`):
    `el`, `fa`, `hu-fi-et`, `ka-hy`, `ku`, `lt-lv`, `ro-sq`,
    `ta-te-kn-ml`. **18 shared-only packs** (`lang_size=0`, single merged
    token table): `am`, `be`, `bg-sr-hr-bs-sl-mk`, `bn`,
    `gu-bn-pa-si-or-as`, `he`, `ja`, `kk-ky`, `ko`, `mn`, `my`,
    `nl-sv-no-da-is-af`, `tg`, `th-lo`, `tk`, `tt-ba`, `vi`, `yue`. All 26
    have a TDT duration head and `lang_dec`, no LSTM, and `chunk=16`.
- License: HF repository (`train/` code + checkpoints/weights) is Apache-2.0.
  The separate [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) runtime
  (Apache-2.0 since 2026-12-29, GPL-3.0 before) is not a reference for the
  model or greedy search. Only the experimental beam search is ported from it
  ([below](#experimental-beam-search)). The porting work adapts the
  Apache-2.0 HF `train/` PyTorch modules and the in-repo PR #350 en-ru-uk
  Zipformer slice with credit (below).
- **Weight origin:** every GGUF is dequantized from the released INT4 runtime
  model `models/<pack>.tzf.gz` (SHA-256 checked against `runtime_sha256` in
  `checkpoints/manifest.json`) using upstream `train/model_io.py` +
  `train/dequantize.py --training-layout` semantics: Zapformer stack projection
  unfolding, scalar shape restoration, exporter-only `<unused>` token-block
  removal. `eou_head.*` tensors (present only in `en-ru-uk` and `en-es-it-pt`)
  are dropped. GGUF metadata records
  `stt.tinyasr.weight_origin=int4_tzf_dequantized`, `weight_source_format`,
  `weight_source_file` and `weight_source_sha256`; the reference adapter reads
  the same released models. The float32 checkpoints are not used as weights:
  for 28 packs they are the training masters (manifest
  `weight_origin=original`), for 10 they are already dequantized.

## References

- Canonical reference: pinned HF snapshot `train/zipformer_v9a/` and
  `train/zapformer_v10/` modules, assembled by
  `scripts/lib/tinyasr_reference.py` and run by
  `scripts/dump_reference_tinyasr_hf.py`. It imports the recipe modules with
  small inference-only `k2`/`icefall.utils` shims (CUDA training deps are not
  needed). It supports full-context and cached streaming (`--streaming`),
  greedy TDT search (durations 0..4; blank advances 1..4, nonblank 0..4 with
  repeat/spill guard), the RNN-T fallback for the three Zipformer packs,
  language-row masks, tokenizer/EOU handling, `own.json` exclusive-character
  masking for Zapformer, tensor dumps and transcript JSON.
- Forward maps:
  [Zipformer v9a](../../../reports/porting/tinyasr/forward-map.md),
  [Zapformer v10](../../../reports/porting/tinyasr/forward-map-zapformer.md).
- Bridge validation: the canonical and instrumented references are the same
  pinned HF PyTorch modules (the adapter only assembles them and adds
  inference-only shims), so no separate bridge implementation is needed. The
  separately packaged runtime uses compressed weights, beam search and
  a different search policy, so its published numbers are not used as the
  accuracy gate. The `en-ru-uk` checkpoint SHA-256 matches PR #350's pinned
  manifest, and the adapter reproduces PR #350's probe naming.
- Exceptions verified from checkpoint headers: `en-es-it-pt`, `en-fa`,
  `en-km` have **no** `duration_linear` head, LSTM branch or `lang_dec` and
  use standard RNN-T greedy; the adapter and runtime switch automatically.
- Frontend: both recipes use Lhotse `Fbank(FbankConfig(num_mel_bins=80))`:
  16 kHz mono, 80 mel bins, 400-sample Povey window, 160 hop, FFT 512
  (`round_to_power_of_two`), preemphasis 0.97, dither 0, `snip_edges=false`
  (reflected padding), 20–7600 Hz, no normalization. All 38 intakes and
  manifests declare `window: "povey"` (win_length 400 in manifests).
- Tokenizer: merged SentencePiece vocab in `tokens.json`; id 0 `<blk>`,
  1 `<sos/eos>`, 2 `<unk>`, 3 `▁`, 12 EOU (suppressed in rendered text),
  shared punctuation/controls in `[0:32)`. For block-structured vocabularies
  the language row allows shared + its token block (plus the English block
  when present). Alias packs map several config tags to one populated block;
  the released models trim the dead `<unused>` rows. Intakes and manifests
  declare `tokenizer.vocab_size` = the active model vocab (matching the GGUF
  token table and embedding/output rows): ar 1056, zh 7200, hi-mr-ur 1568,
  id-ms 1056, pl-cs-sk 1568, tr-az 1056; all other packs equal their
  `tokens.json` length. Padded size, dead vocab and active language blocks are
  recorded in `intake.config.key_fields`. The released `uz.tzf.gz` has 4128
  rows (the float32 checkpoint has 5152), so no row remap is needed; its
  `lang_embed.weight` has 4 rows, padded to the 16-row table by both converter
  and reference. Zapformer rows also apply `tokenizer/own.json`
  exclusive-character masking via `stt.tinyasr.own.<i>` metadata (Zipformer
  emits the keys but does not apply the mask).
- Language hints: exact `text_config["lang.N"]` tag is preferred (case-
  insensitive, `-` and `_` normalized to `-`); if absent, a prefix/base-code
  match selects the first matching row (e.g. `zh` -> `zh-Hans`, `no` ->
  `no-Bokmål`, `ar-EG` exact); unknown hints are rejected with
  `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE`. No hint selects row 0 (matches
  upstream default). The selected row feeds `lang_embed` (encoder input) and
  `lang_dec` when present (decoder output before joiner). No automatic
  language detection.

## Artifacts

- Reference environment: `scripts/envs/tinyasr/pyproject.toml` (+ `uv.lock`),
  CPU torch (2.16.0+cpu), lhotse 2.0.1.
- Reference adapter/dumper: `scripts/lib/tinyasr_reference.py`,
  `scripts/dump_reference_tinyasr_hf.py`.
- Converter: `scripts/convert-tinyasr.py` (all 38 packs, both architectures):
  verifies pinned manifest hashes, validates shapes/dtypes and optional tensor
  sets, emits F32 GGUF, and writes a conversion report per variant under
  `reports/convert/tinyasr/` (generated, gitignored).
- Intakes and porting logs:
  `reports/porting/tinyasr/<variant>/intake.json` and `_porting-log.md`.
  Family-wide notes are in
  [`tinyasr-en-ru-uk/_porting-log.md`](../../../reports/porting/tinyasr/tinyasr-en-ru-uk/_porting-log.md).
- Golden manifests: `tests/golden/tinyasr/<variant>.manifest.json`, 137 cases:
  **99 full-context** (98 explicit language-row cases covering all configured
  rows except `si`/`sq`, whose FLEURS configs do not exist, plus the no-hint
  `en-ru-uk/jfk` default-row-0 case) and **38 streaming** (one per variant).
  Audio is 60 FLEURS validation-split clips fetched into `samples/` by
  `scripts/fetch_tinyasr_samples.py` (not committed) plus committed clips
  (`fleurs-*`, `jfk`, `ko`, `yue`, `ar-short`, `uk-short`, `vi-short`).
- Tolerances: `tests/tolerances/tinyasr.json`, finalized from observed C++ vs
  reference drift over all 137 cases (20 tensor names, 1362 tensor pairs).
  Regime: `max_abs = max(1.5 * worst_observed_max_abs, Stage 2 provisional
  magnitude budget, 1e-6)` and likewise for `mean_abs`; widened entries
  (`enc.mel.in`, `enc.stack.3.out` max) name their mechanisms in the tolerance
  `_comment`; `dec.token_emb` is pinned at exact 0.0.
- Fixtures: `tests/fixtures/make_gguf_fixtures.py` emits
  `arch_tinyasr.gguf` (Zipformer en-ru-uk geometry, 794 tensors),
  `arch_tinyasr_zapformer.gguf` (Zapformer am geometry, 570 tensors) and the
  malformed `arch_tinyasr_bad_*.gguf` files for both architectures.
- C++ runtime/tests: `src/arch/tinyasr/`; `tests/tinyasr_smoke.cpp`
  (fixtures: capability invariants, 35 s boundary, long-path result state,
  cancellation, mixed batch), `tests/tinyasr_real_smoke.cpp` and
  `tests/tinyasr_e2e_smoke.cpp` (`TRANSCRIBE_TINYASR_GGUF`: long offline
  determinism, long-then-short session, monotonic streaming text across
  segment resets, cancellation, mixed batch);
  `tests/quantize_policy_unit.cpp`, `tools/transcribe-quantize/policy.cpp`,
  `scripts/lib/test_quant_policy_sync.py`, `scripts/lib/gguf_common.py`.
- Model files (not committed): released `models/<pack>.tzf.gz` from the pinned
  HF snapshot and converted
  `models/tinyasr-<pack>/tinyasr-<pack>-F32.gguf` (38 files, 9.05 GiB).
- Validation logs, dumps (`build/validate/tinyasr/<variant>/`) and WER reports
  are local artifacts, not committed.

## Commands

Run from the repo root. Weights, snapshot and GGUFs are local and not
committed.

Reference dumps (manifest-driven; set `TRANSCRIBE_TINYASR_TZF_DIR` to a
directory containing the released `<pack>.tzf.gz` models when they are not
inside the local snapshot):

```bash
# FLEURS clips named by the manifests (not committed; SHA-256 checked)
uv run scripts/fetch_tinyasr_samples.py

export TRANSCRIBE_TINYASR_TZF_DIR=<tzf-dir>
uv run scripts/validate.py ref --family tinyasr --variant tinyasr-en-ru-uk \
  --model <pinned-TinyASR-snapshot>

# single-case sanity check of the reference adapter
uv run --project scripts/envs/tinyasr scripts/dump_reference_tinyasr_hf.py \
  decode --variant tinyasr-ja --model <pinned-TinyASR-snapshot> \
  --audio samples/fleurs-ja.wav --language ja --out build/tinyasr-ref
```

Conversion (all 38 packs; use `--variant tinyasr-<pack>` for one pack).
`--tzf-dir` points at the downloaded released models or a full snapshot,
`--tzf` overrides a single file:

```bash
uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py \
  --snapshot <pinned-TinyASR-snapshot> \
  --tzf-dir "$TRANSCRIBE_TINYASR_TZF_DIR" \
  --models-dir models --all
```

Preflight gates (all 38: Gate A 38 WARN / 0 FAIL, because the HF repo has no
root config or preprocessor file; Gate B 38 PASS):

```bash
uv run scripts/preflight.py --family tinyasr --variant <variant> --gate A
uv run scripts/preflight.py --family tinyasr --variant <variant> --gate B \
  --gguf models/<variant>/<variant>-F32.gguf
```

Numerical validation (reference -> C++ -> compare; 38 variants, 137/137 exact,
1362/1362 tensors). Streaming manifest cases declare
`cpp_args: ["--stream-chunk-ms", "80"]`, so `validate.py cpp` drives the C++
streaming path without family-specific logic:

```bash
for manifest in tests/golden/tinyasr/*.manifest.json; do
  v=$(basename "$manifest" .manifest.json)
  uv run scripts/validate.py all --family tinyasr --variant "$v" \
    --model <pinned-TinyASR-snapshot> --gguf models/$v/$v-F32.gguf
done
```

Tests and hygiene:

```bash
# default build: 74/74 (1 skipped)
ctest --test-dir build --output-on-failure

# real-model tests: 112 total, 0 failed (39 skipped without model variables)
cmake -B build -DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure

# TinyASR only: 4/4
TRANSCRIBE_TINYASR_GGUF=models/tinyasr-en-ru-uk/tinyasr-en-ru-uk-F32.gguf \
  ctest --test-dir build -R tinyasr --output-on-failure

scripts/ci/clang-format.sh --check                # 442 files, clean
uv run scripts/lib/test_quant_policy_sync.py      # 6/6 over 149 tensor names
```

Batch parity:

```bash
uv run scripts/batch_parity.py --model models/<variant>/<variant>-F32.gguf \
  --list <wav-list.txt> --batch-sizes 2,4 --backend cpu
```

Quantization and scoring:

```bash
uv run scripts/quantize-all.py models/<variant>/<variant>-F32.gguf
uv run scripts/wer/score.py <report.jsonl> --language <lang>
```

## Accuracy

Full FLEURS test splits, F32, CPU threads=1, greedy. The pinned reference, C++
batch 1 and C++ batch 8 give identical transcripts (4,746/4,746).

| Language | Variant | Metric | N | F32 (C++ = reference) | Upstream benchmark (400 clips) |
|----------|---------|--------|---|-----------------------|--------------------------------|
| `en` | `tinyasr-en-ru-uk` | WER | 647 | 7.88% | 7.77% |
| `uk` | `tinyasr-en-ru-uk` | WER | 750 | 6.87% | 6.55% |
| `ru` | `tinyasr-en-ru-uk` | WER | 775 | 6.75% | 5.11% |
| `ka` | `tinyasr-ka-hy` | WER | 979 | 14.45% | 13.23% |
| `zh` | `tinyasr-zh` | CER | 945 | 9.78% | 9.97% |
| `ja` | `tinyasr-ja` | CER | 650 | 7.94% | 7.71% |

The upstream figures are from <https://dkaraush.github.io/tinyasr/benchmark.html>.
They come from its own runtime and beam-4 search on 400 clips, and are listed
for comparison only.

Quantized GGUFs made with `transcribe-quantize` from the F32 files, same
splits, C++ batch 1 (sizes are `en-ru-uk`; F32 is 252 MB):

| Language | Metric | F32 | `Q8_0` (71 MB) | `Q5_K_M` (57 MB) | `Q4_K_M` (53 MB) |
| --- | --- | --- | --- | --- | --- |
| `en` | WER | 7.88% | 7.89% | 7.86% | 8.08% |
| `uk` | WER | 6.87% | 6.99% | 7.10% | 7.28% |
| `ru` | WER | 6.75% | 6.77% | 6.85% | 6.98% |
| `ka` | WER | 14.45% | 14.47% | 15.35% | 15.60% |
| `zh` | CER | 9.78% | 9.75% | 9.74% | 9.87% |
| `ja` | CER | 7.94% | 8.06% | 8.28% | 8.66% |

`Q8_0` is the recommended small file: it stays within 0.13 pp of F32 on all six
splits. The smaller presets lose up to 0.90 pp (`Q5_K_M`) and 1.16 pp
(`Q4_K_M`).

Open: full-split WER for the other packs and rows (such as `hy`) and other
presets, the Stage 6 publication benchmarks (Apple M4 Max and AMD Ryzen 7 PRO
4750U) and the Stage 8 catalog, model cards and uploads.

## Capability Validation

Table columns follow the porting contract: `Target` is the Stage 1 scope
decision, `Status` is the observed outcome.

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Transcribe | Explicit language hint, all 38 packs / both architectures | `validate.py all` over all 38 manifests | Exact reference text and tensor suites within tolerance | MUST PASS | **PASS**: 137/137 cases with exact transcripts, 1362/1362 tensors within `tests/tolerances/tinyasr.json`. |
| Transcribe | No hint (default row 0) | `tinyasr-en-ru-uk` `jfk` case with `language: null`; CLI with no `--language` | Exact reference text/tensors for default row 0 | MUST PASS | **PASS**: exact transcript and tensors; unknown hints return `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE`. |
| Streaming | Cached first pass, both architectures | Streaming manifest cases (`--streaming` / `--stream-chunk-ms 80`) | Exact streaming reference text and cache probes | MUST PASS | **PASS**: 38/38 cases exact with tensor suites in tolerance, including the `stream.*` probes (Zapformer sliding-window semantics in `forward-map-zapformer.md` §4). |
| Batch (offline) | Multiple workers/items | `scripts/batch_parity.py`, batch sizes 2 and 4 | Byte-identical transcripts and stable CPU encoder outputs | MUST PASS | **PASS**: `tinyasr-en-es-it-pt` (Zipformer) and `tinyasr-nl-sv-no-da-is-af` (Zapformer), F32, 4 FLEURS clips each: identical to serial, and `enc.final` bit-exact between single and batched runs. |
| Language hint mapping | Row selection + lang_embed/lang_dec | Manifest cases with explicit tags | Correct row mask/transcript per hint; default row 0 | MUST PASS | **PASS**: 98 explicit full-context cases cover every configured row except `si`/`sq` (92 distinct tags), including script and regional rows. |
| Timestamps | Segment, word and token times from greedy emission frames (see [Timestamps](#timestamps)) | `ctest -R tinyasr` with `TRANSCRIBE_TINYASR_GGUF`; CLI `--timestamps word` | Ordered times inside the audio; words cover the text; offline, batch, long-form and streaming | Added after core v1 | **PASS**: token start and duration equal the PyTorch reference greedy search (after the audio-end clamp) on every manifest case of all 38 packs, 99 offline and 38 streaming. One streaming case (`my`, 21.6 s) passes the 20 s segment minimum, so it lacks a trailing EOU the unsegmented reference emits; its other 79 tokens match. The times are not forced alignment and have not been compared with an aligner. |
| EOU head | End-of-utterance head (`en-ru-uk`, `en-es-it-pt`) | — | Deferred; `eou_head` weights not loaded in v1 | OUT OF SCOPE | ACCEPTED GAP: the released models contain 11 `eou_head.*` tensors each; converter and reference drop them (`dropped_unsupported`). |
| `tinylid` | Spoken language identification | — | Separate LANGID deliverable | OUT OF SCOPE, see [docs/langid.md](../../langid.md) | SKIP: not exposed by this ASR runtime. |
| `tinypar` | Paragraph segmentation | — | Separate paragraph model deliverable | OUT OF SCOPE | SKIP: not exposed by this ASR runtime. |
| Translation / diarization / language detection | — | — | Not supported by ASR packs | OUT OF SCOPE | SKIP: capability flags are false. |
| Native INT4 `.tzf.gz` runtime | — | — | Released INT4 weights are the GGUF source, expanded to F32 | OUT OF SCOPE: runtime-specific format | **DONE for conversion**: `scripts/lib/tinyasr_tzf.py` reads TZF3–TZF7 for converter and reference; the C++ runtime reads GGUF only. |

Acceptance data: LibriSpeech test-clean does not apply to most packs; the
manifests use FLEURS validation clips and repo recordings, and the full-split
numbers above use the FLEURS test split.

## Timestamps

`max_timestamp_kind` is `TOKEN`, and `AUTO` resolves to it.

- **Source.** Both architectures emit 40 ms encoder frames. A token starts at
  the frame where greedy search emitted it and lasts for its predicted
  duration (0 to 4 frames, so it can have zero length). The three RNN-T packs
  without a duration head (`en-es-it-pt`, `en-fa`, `en-km`) give each token
  one frame, so tokens emitted on the same frame overlap.
- **Accuracy.** These are greedy emission frames, not forced alignment, and a
  token is usually placed later than the sound it spells. On four clips
  (`jfk`, `fleurs-en`, `fleurs-ru`, `uk-short`, `en-ru-uk` F32) the first
  word started 0.1 to 0.5 s after the speech onset. No offset is applied, and
  no comparison with an aligner has been made.
- **Words.** A word starts at the SentencePiece marker. Each Han or kana piece
  is its own word, and Latin text or digits that follow one start a new word.
  Other scripts written without spaces (for example Thai, Lao, Khmer and
  Burmese) get coarse words that can cover a whole phrase.
- **Segments.** A result has one segment spanning its first to last text
  token, long-form audio included. Times count from the start of the audio,
  across long-form pieces and stream segment resets.
- **Coarser requests.** Offline and batch results drop the rows finer than the
  request: `WORD` has no token table; `SEGMENT` and `NONE` have no word or
  token table. A stream keeps its token rows at every granularity, because
  commitment is counted in tokens; their times are zero unless `TOKEN` was
  requested.
- **Streaming.** Words are rebuilt as tokens arrive and are reported committed
  only at finalize. Token times do not change once published.

## Experimental beam search

**Experimental.** Greedy search is the default and what every number elsewhere
in this file measures. Setting `TRANSCRIBE_TINYASR_BEAM` to a width from 1 to 64
makes offline and batch runs use a beam search instead; streaming stays greedy.
The variable is a temporary switch, not a public interface.

```bash
TRANSCRIBE_TINYASR_BEAM=4 build/bin/transcribe-cli \
  -m models/tinyasr-he/tinyasr-he-F32.gguf -l he audio.wav
```

**Source.** The search is ported from `beam_tdt` and `beam_rnnt` in
`src/model.rs` of [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)
(Apache-2.0, commit `caecfc07`), without context biasing: (token, duration)
pairs with at most `width` survivors per frame (one token per frame for the
three packs without a duration head), hypotheses with equal tokens merged by
log-add, and no length normalisation. It keeps this port's language masks, which
differ from that runtime's in places. A merged hypothesis keeps the times of its
likeliest alignment, where that runtime keeps the first to arrive; this affects
times only.

**Accuracy.** Full FLEURS test splits, F32, CPU (DGX Spark, 8 threads), greedy
and beam width 4 from the same build. The greedy figures were measured with the
beam ones and differ from the [Accuracy](#accuracy) table by up to 0.11 points:

| Language | Variant | N | Greedy WER / CER | Beam 4 WER / CER |
| --- | --- | --- | --- | --- |
| `he` | `tinyasr-he` | 792 | 22.32% / 10.62% | 21.21% / 10.37% |
| `ru` | `tinyasr-en-ru-uk` | 775 | 6.76% / 2.01% | 6.48% / 1.88% |
| `en` | `tinyasr-en-ru-uk` | 647 | 7.77% / 3.39% | 7.24% / 3.16% |

Other languages and packs, quantized files and other widths (apart from width 1,
which gave the greedy text on these three splits) are not measured.

**Speed.** Mean time per clip (mel, encoder and decode) over 50 clips of each
split, three alternating rounds, F32, no BLAS, on a shared DGX Spark (load 3.5
to 8.5):

| Language | 8 threads: greedy | 8 threads: beam 4 | 4 threads: greedy | 4 threads: beam 4 |
| --- | --- | --- | --- | --- |
| `he` | 255 ms | 285 ms (1.12x) | 368 ms | 395 ms (1.07x) |
| `ru` | 314 ms | 347 ms (1.11x) | 435 ms | 452 ms (1.04x) |
| `en` | 219 ms | 228 ms (1.04x) | 315 ms | 328 ms (1.04x) |

The decode step alone takes 1.1 to 2.2 times as long as greedy's, and the beam
runs it on several threads, so the extra CPU time is larger than these ratios
suggest (not measured).

**Implementation.** The beam feeds each distinct token sequence to the predictor
once, scores all hypotheses of a round in one pass over each matrix, and splits
the rows of the larger products over the session's threads (at most 8); greedy
search stays on one decode thread. The kernel sums in the same order as
greedy's, so batching and threading do not change the scores on a given build,
except that an x86 build with `-march=native` may differ in the last bits. BLAS
builds (which includes every Apple build, through Accelerate) make one BLAS call
per vector and start no beam threads; their speed is not measured.

## Notes

- **Provenance / credit:** canonical semantics and weights come from
  Apache-2.0 `TelegramMessenger/TinyASR` @ `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`
  (`train/` only; the one part ported from the `dkaraush/tinyasr` runtime is
  the [experimental beam search](#experimental-beam-search)). This port builds on
  [PR #350](https://github.com/handy-computer/transcribe.cpp/pull/350) by
  `vitarg` (`Add TinyASR en-ru-uk support on CPU`, head
  `530b7e65b4c01c7473a102f1443cc8de65075206`), which brought TinyASR
  `en-ru-uk` to transcribe.cpp first. The Zipformer encoder, the frontend and
  fbank changes, the model and streaming code, language masking, greedy
  TDT/RNN-T search, probe naming and the converter, fixture and quant-policy
  slices derive from that work. The en-ru-uk weight SHA-256 matches its
  manifest. The reference revision, adapter and runtime were then generalized
  to both architectures and all 38 packs. Credit also belongs to the authors
  of the canonical HF recipes and to the in-tree GigaAM Zapformer encoder as a
  structural ggml reference (MIT).
- **AI disclosure:** intake, reference adapter, converter, C++ runtime, tests,
  fixtures, docs and validation runs were produced with AI coding-agent
  assistance.
- **Runtime constraints:** `AUTO` selects the CPU; a GPU runs only on request
  (`--backend metal`, `cuda` or `vulkan`). The encoder then runs on that
  device, while the predictor/joiner stay on the CPU with host copies of their
  weights. GPU batches run serially. On an M2 Pro, `en-ru-uk`, `fr-de` and
  `ja` (F32 and Q8_0, offline and streaming) gave the same transcripts on
  Metal and MoltenVK as on the CPU for 8 clip/language pairs.
- **GPU precision:** GPU output is close to CPU output but not identical. ggml
  runs GPU matrix products in TF32 and convolutions in F16, so on CUDA and
  Vulkan (NVIDIA GB10) the F32 encoder differs from the CPU by about 1e-3
  relative offline (up to about 1e-2 on streaming chunks) and does not meet the
  CPU encoder tolerances. With those shortcuts disabled in a diagnostic build,
  CUDA passes the CPU tolerances on all 38 packs (410 tensors, 62 clips), so
  the difference is precision, not the graph. On the full FLEURS test splits
  (`en`, `uk`, `ru`, `ja`, `ka`, `zh`; F32), CUDA and Vulkan WER/CER are within
  0.01 points of the CPU and 0 to 17 transcripts per split differ. The
  Q8_0 files differ more, since quantized matrix products are computed
  differently on each backend: 28 to 104 transcripts per split, with WER/CER
  within 0.1 points, neither consistently better nor worse. Times can differ
  too, mostly by a frame or two; a sentence-final period can move to the other
  end of a pause. `NVIDIA_TF32_OVERRIDE=0` turns off TF32 for large matrix
  products only: ggml's kernel for small ones, which streaming chunks use,
  stays TF32 and truncates its inputs, so streaming differs more than offline.
- **GPU speed:** on the same GB10, shared with other work, offline clips take
  119-185 ms on average on CUDA, 200-308 ms on Vulkan and 600-1180 ms on the
  CPU. Streaming is not faster than the CPU: 10 s of audio in 320-640 ms
  chunks takes 0.9-3.7 s on the CPU, 1.4-3.4 s on CUDA and 2.6-4.0 s on
  Vulkan, varying with load.
- **Input length:** offline clips up to **35 s** (1750 subsampled frames) take
  one full-context pass. Longer offline input is not rejected
  (`max_audio_ms = 0`, `TRANSCRIBE_FEATURE_LONG_FORM = true`): it is cut at
  pauses into pieces of at most 30 s, each piece is decoded with the same
  full-context graph, and the piece token ids are joined and rendered once (no
  samples dropped or duplicated). Cuts are energy-based (no external VAD
  model): a 200 ms window is quiet when its mean energy is at most 0.05 of the
  loudest 200 ms window in the preceding 2 s and at most 5x the quietest
  window in the preceding 10 s; the piece ends 200 ms into a sustained quiet
  run, so both pieces start/end in silence. Each segment's scratch is
  released, so memory stays at one 30 s full-context pass. Streaming also
  segments: once the current segment has received at least 20 s, the next
  pause (same detector; forced cut at 30 s if no pause) finishes the segment,
  resets encoder and decoder caches and continues in the same graph; token
  ids are append-only, so already committed text never changes. Sessions
  shorter than 20 s never reset and are identical to the unsegmented path. The
  upstream PyTorch model is trained on <=30 s audio and degrades when given
  minutes of audio in one pass: with the same INT4 weights it scored 41.21% WER
  full-context and 21.72% streaming on the long `en` items (8.79% per clip) and
  26.46% / 33.14% CER on `ja` (9.15% per clip). The unsegmented C++ streaming
  path gave the same 21.72% and 33.14%, and the upstream README uses VAD, so
  segmentation is required, not a porting artifact. Long-form state is
  discarded between utterances. Cancellation is supported on both paths.
- **Long-form accuracy (measured):** concatenated FLEURS test items (4 items
  per model, 18 long clips per item) against the item reference, held out from
  the pause-detector tuning (tuned on other FLEURS clips). "Per-clip" decodes
  the 18 source clips separately and joins the text. "Unsegmented" is one
  streaming pass without segment resets.

  | model / language | long offline | per-clip offline | long streaming | per-clip streaming | unsegmented streaming |
  | --- | --- | --- | --- | --- | --- |
  | `tinyasr-en-ru-uk` / `en` (Zipformer, WER) | 10.65% | 8.79% | 14.53% | 13.54% | 21.72% |
  | `tinyasr-en-ru-uk` / `ru` (Zipformer, WER) | 8.43% | 8.01% | 10.70% | 11.34% | not measured |
  | `tinyasr-en-ru-uk` / `uk` (Zipformer, WER) | 9.41% | 7.73% | 12.86% | 10.43% | not measured |
  | `tinyasr-ja` / `ja` (Zapformer, CER) | 9.98% | 9.15% | 21.62% | 16.54% | 33.14% |
  | `tinyasr-ka-hy` / `ka` (Zapformer, WER) | 15.95% | 14.44% | 22.64% | 17.65% | not measured |

  Splitting costs 0.4-1.9 pp offline compared with per-clip decoding. Long
  streaming is within 1 pp of per-clip streaming on `en` and `ru` but 2.4 pp
  behind on `uk` and about 5 pp behind on `ja` and `ka`. The pause detector
  was tuned on limited data.
- **Very quiet audio:** long recordings at a very low level can lose text,
  more in streaming than offline. With the long files scaled to a 0.006 peak,
  streaming error rises from 21.6% to 48.5% CER (`ja`) and from 14.5% to 61.6%
  WER (`en`), and `ja` offline from 10.0% to 29.4%. The upstream PyTorch model
  also stays blank when a stream starts on very quiet speech, as happens after a
  pause reset. No gain normalisation is applied.
- **10-minute benchmark (GB10 CPU, 8 threads):** 600 s of audio through
  `tinyasr-en-ru-uk`: offline 15.6 s wall, peak RSS 412,084 KiB; streaming
  37.7 s wall, peak RSS 294,456 KiB (a 35 s offline clip peaks at 431,396 KiB).
- **Streaming windows:** Zapformer uses a non-causal `ZapConv2dSubsampling`
  with a sliding `2*chunk+19` mel-window adapter matching the reference
  (`chunk=16` top-rate frames); Zipformer uses its causal cached stem window of
  `2*chunk+13` mel frames (chunk 16 or 32 per pack). Finalization adds 1 s of
  silence in both.
- **Audio/licensing:** the `samples/fleurs-*.wav` clips are CC-BY-4.0 from
  `google/fleurs` (see `samples/README.md`). `tt`/`ba` use `fleurs-ru.wav` and
  `tk` uses `fleurs-tr.wav`, so those cases are out of domain; `si`/`sq` rows
  have no case.
- **Reference behaviour worth knowing:** `gu-bn-pa-si-or-as` mixes Indic
  scripts from its merged shared vocab; `am` streaming starts with an English
  fragment; Arabic alias rows decode identical transcripts on identical audio;
  Japanese script rows switch scripts. `uz` Latin output uses the new Uzbek
  alphabet (`ş ç ö ğ`) while FLEURS writes `sh ch oʻ gʻ`. On the full FLEURS
  `uz` test split (862 utterances, F32, `uz-Latn`) raw WER is 38.23%; writing
  the output letters as `sh ch oʻ gʻ` and removing apostrophe marks from both
  sides gives 10.77% WER / 3.01% CER (upstream README: 10.1% / 2.4%).
