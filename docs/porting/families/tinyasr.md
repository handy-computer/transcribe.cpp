# TinyASR

Status: Stage 4 complete — F32 validated for all 38 ASR packs across both
architectures (Zipformer v9a and Zapformer v10), built from the **released INT4
runtime weights** (`models/<pack>.tzf.gz`, `runtime_sha256` verified): 137/137
manifest cases within finalized tolerances with exact transcripts against the
pinned HF reference adapter reading the same weights; ctest and clang-format
clean. One F32 GGUF per pack (local, not committed, no second variant); the 10 previously-dequantized packs produce
tensor-identical GGUFs from the released model. CPU is the default runtime; the
encoder can run on a GPU on request. CPU full-split
FLEURS test (`en`, `uk`, `ru`, `zh`, `ja`, `ka`): reference, batch 1 and batch 8
give identical transcripts (4,746/4,746). Nothing has been published.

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
  (Apache-2.0 since 2026-12-29, GPL-3.0 before) is **not** used as a code
  reference and no code is copied from it. The porting work adapts the
  Apache-2.0 HF `train/` PyTorch modules and the in-repo PR #350 en-ru-uk
  Zipformer slice with credit (below).

- **Weight origin:** every GGUF is dequantized from the
  released INT4 runtime model `models/<pack>.tzf.gz` (all 38 packs; SHA-256
  checked against `runtime_sha256` in `checkpoints/manifest.json`) using
  upstream `train/model_io.py` + `train/dequantize.py --training-layout`
  semantics: Zapformer stack projection unfolding, scalar shape restoration,
  exporter-only `<unused>` token-block removal. `eou_head.*` tensors (present
  only in `en-ru-uk` and `en-es-it-pt`) are deliberately dropped. GGUF
  metadata records `stt.tinyasr.weight_origin=int4_tzf_dequantized`,
  `weight_source_format`, `weight_source_file`, `weight_source_sha256`; the
  reference adapter reads the same released models, so both sides compare like
  for like. `uz` is the one structural difference: the training master had an
  extra pre-drop `ru` block; the released `uz.tzf.gz` already has the runtime
  4128 rows, so no remap is applied any more (its `lang_embed.weight` has 4
  rows padded to 16 in both converter and reference). The 10 packs whose
  float32 checkpoint was already `model.dequantized.safetensors` (`ar`,
  `bg-sr-hr-bs-sl-mk`, `fr-de`, `he`, `hi-mr-ur`, `ja`, `my`,
  `nl-sv-no-da-is-af`, `tr-az`, `zh`) yield tensors byte-identical to the old
  GGUFs; the other 28 differ (3–10% relative L2 on dequantized parameters).

## References

- Canonical reference: pinned HF snapshot `train/zipformer_v9a/` and
  `train/zapformer_v10/` modules, assembled by
  `scripts/lib/tinyasr_reference.py` and run by
  `scripts/dump_reference_tinyasr_hf.py`. It imports the recipe modules with
  small inference-only `k2`/`icefall.utils` shims (CUDA training deps are not
  needed). Full-context, cached streaming (`--streaming`), greedy TDT search
  (durations 0..4; blank advances 1..4, nonblank 0..4 with repeat/spill
  guard) and RNN-T fallback (three Zipformer packs), language-row masks,
  tokenizer/EOU handling, `own.json` exclusive-character masking for
  Zapformer, tensor dumps and transcript JSON are supported for both
  architectures. Both adapter and converter read the released `.tzf.gz` models (the `uz` pre-drop dead block was already removed at export).
- Forward maps:
  [Zipformer v9a](../../../reports/porting/tinyasr/forward-map.md),
  [Zapformer v10](../../../reports/porting/tinyasr/forward-map-zapformer.md).
- Bridge validation: the canonical and instrumented references are the same
  pinned HF PyTorch modules (the adapter only assembles them and adds
  inference-only shims), so no separate bridge implementation is needed. The
  separately packaged runtime uses compressed weights, beam search and
  a different search policy, so its published numbers are not used as the
  accuracy gate; the `en-ru-uk` checkpoint SHA-256 matches PR #350's pinned
  manifest and the generalized adapter reproduces PR #350's probe naming
  while extending coverage to both architectures and all 38 packs.
- Exceptions verified from checkpoint headers: `en-es-it-pt`, `en-fa`,
  `en-km` have **no** `duration_linear` head, LSTM branch or `lang_dec` and
  use standard RNN-T greedy; the adapter and runtime switch automatically.
  `en-ru-uk` and `en-es-it-pt` also ship optional
  `eou_head.*` tensors inside the released `en-ru-uk.tzf.gz` / `en-es-it-pt.tzf.gz` (deliberately dropped; deferred).
- Frontend: both recipes use Lhotse `Fbank(FbankConfig(num_mel_bins=80))`:
  16 kHz mono, 80 mel bins, 400-sample Povey window, 160 hop, FFT 512
  (`round_to_power_of_two`), preemphasis 0.97, dither 0, `snip_edges=false`
  (reflected padding), 20–7600 Hz, no normalization. The intake schema's
  `frontend.window` enum includes `povey`; all 38 intakes and manifests
  declare `window: "povey"` (win_length 400 in manifests) with no intake gap.
- Tokenizer: merged SentencePiece vocab in `tokens.json`; id 0 `<blk>`,
  1 `<sos/eos>`, 2 `<unk>`, 3 `▁`, 12 EOU (suppressed in rendered text),
  shared punctuation/controls in `[0:32)`. For block-structured vocabularies
  the language row allows shared + its token block (plus the English block
  when present); alias packs map several config tags to one populated block
  and may pad dead `<unused>` blocks, while the released INT4 runtime models and the training-layout expansion trim those dead rows from weights (and `tokens.json` remains the pinned source). **Active-vocab contract:** intakes and
  manifests declare `tokenizer.vocab_size` = ACTIVE model vocab (matching the
  converted GGUF token table and embedding/output rows): ar 1056, zh 7200,
  hi-mr-ur 1568, id-ms 1056, pl-cs-sk 1568, tr-az 1056; all other packs equal
  their tokens.json length (uz 4128). Padded tokens.json/runtime size, dead
  vocab, active language blocks, raw checkpoint rows, trimmed rows and dropped
  blocks are recorded in `intake.config.key_fields`
  (`runtime_vocab`, `dead_vocab`, `active_lang_blocks`,
  `checkpoint_vocab_rows`, `trimmed_vocab_rows`, `dropped_vocab_blocks`),
  `sources.tokenizer.detail`, and manifest `tokenizer_summary` extras
  (`runtime_vocab_size`, `dead_vocab_size`, `active_lang_blocks`,
  `checkpoint_vocab_rows`, `trimmed_vocab_rows`).
  Zapformer rows additionally apply `tokenizer/own.json` exclusive-character
  masking via `stt.tinyasr.own.<i>` metadata (Zipformer emits the keys but
  does not apply the mask). The released `uz.tzf.gz` already has the runtime
  row layout (4128 rows, 4 blocks; the pre-drop trainer's extra block was
  removed at export), so `checkpoint_vocab_rows=4128` and no weight remap is
  needed; `lang_embed.weight` is 4 rows padded to the 16-row table in both
  converter and reference adapter. en/uz-Latn/uz-Cyrl decoding and C++ CLI
  parity were verified on `fleurs-uz`.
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
  CPU torch (2.16.0+cpu), lhotse 2.0.1, CPU-only.
- Reference adapter/dumper: `scripts/lib/tinyasr_reference.py`,
  `scripts/dump_reference_tinyasr_hf.py`.
- Converter: `scripts/convert-tinyasr.py` — generalized to all 38 packs and
  both architectures; verifies pinned manifest hashes, validates shapes/dtypes
  and optional tensor sets, emits F32 GGUF metadata/tensors per the contract
  documented in the forward maps, and writes per-variant conversion reports
  under `reports/convert/tinyasr/<variant>-F32.json` (generated, gitignored).
- Intakes and porting logs:
  `reports/porting/tinyasr/<variant>/intake.json` and `_porting-log.md` for
  all 38 variants (schema-validated). Stage 4 provenance/follow-up notes are
  recorded in
  [`tinyasr-en-ru-uk/_porting-log.md`](../../../reports/porting/tinyasr/tinyasr-en-ru-uk/_porting-log.md).
- Golden manifests: `tests/golden/tinyasr/<variant>.manifest.json` — all 38
  populated (no skeletons), 137 cases: **99 full-context** cases (98 explicit
  language-row cases covering all configured rows except `si`/`sq`, whose
  FLEURS configs do not exist, plus the no-hint `en-ru-uk/jfk` default-row-0
  case) and **38 streaming** cases (one per variant). Audio: 60 FLEURS
  validation-split clips in `samples/fleurs-*.wav` (downloaded by
  `scripts/fetch_tinyasr_samples.py`, not committed) plus 8 committed
  test-split `fleurs-*` clips reused (68 clips in total); `tt`/`ba` fall back to `fleurs-ru.wav` and
  `tk` to `fleurs-tr.wav` (out-of-domain; flagged in sanity check).
- Tolerances: `tests/tolerances/tinyasr.json` finalized from observed C++ vs
  reference drift over all 137 cases — 20 tensor names, 1362 tensor pairs,
  no missing contract tensors and no `_provisional` markers. Regime:
  `max_abs = max(1.5 * worst_observed_max_abs, Stage 2 provisional magnitude budget, 1e-6)`
  and `mean_abs = max(1.5 * worst_observed_mean_abs, Stage 2 provisional budget, 1e-6)`
  over all full-context and streaming cases; entries below the provisional
  budget keep it, and widened entries (enc.mel.in, enc.stack.3.out max) name
  their mechanisms in the tolerance `_comment`; `dec.token_emb` is pinned at
  exact 0.0 (pure embedding lookup).
- Forward maps: [Zipformer v9a](../../../reports/porting/tinyasr/forward-map.md)
  and [Zapformer v10](../../../reports/porting/tinyasr/forward-map-zapformer.md).
- Fixtures: `tests/fixtures/make_gguf_fixtures.py` emits
  `arch_tinyasr.gguf` (Zipformer en-ru-uk geometry, 794 tensors),
  `arch_tinyasr_zapformer.gguf` (Zapformer am geometry, 570 tensors), and
  malformed fixtures `arch_tinyasr_bad_shape.gguf`,
  `arch_tinyasr_bad_languages.gguf`, `arch_tinyasr_bad_blank.gguf`.
- C++ runtime/tests: `src/arch/tinyasr/` (`model`, `weights`, `encoder`,
  `decoder`, `frontend`, `stream`, `capabilities`, and `zap_*` files);
  `tests/tinyasr_smoke.cpp` (capability invariants `max_audio_ms == 0` /
  `LONG_FORM`; 35.0 s boundary, long-path result state, cancellation, mixed
  batch), `tests/tinyasr_real_smoke.cpp` (`TRANSCRIBE_TINYASR_GGUF`),
  `tests/tinyasr_e2e_smoke.cpp` (long offline determinism, long-then-short
  session, monotonic streaming text across segment resets, cancellation,
  mixed batch);
  `tests/quantize_policy_unit.cpp`,
  `tools/transcribe-quantize/policy.cpp`,
  `scripts/lib/test_quant_policy_sync.py`, `scripts/lib/gguf_common.py`.
- Model weights/GGUFs: released INT4 runtime models (`models/<pack>.tzf.gz`
  from the pinned HF snapshot) and converted F32 GGUFs
  (`models/tinyasr-<pack>/tinyasr-<pack>-F32.gguf`, 38 files, 9.05 GiB,
  **local, not committed**), one per pack. The reference snapshot
  used for validation is the pinned `TelegramMessenger/TinyASR` snapshot;
  weights and GGUFs live under a local model cache outside the repository.
  Quant/bench/WER measurement reports and logs are local validation artifacts
  (not committed).
- Sample audio: `samples/fleurs-<code>.wav` (60 validation clips downloaded by
  `scripts/fetch_tinyasr_samples.py` + 8 committed; CC-BY-4.0, see
  `samples/README.md`).
- Validation evidence (local logs/dumps, not committed): reference and C++
  validation logs, Gate A/B preflight logs, transcript/sanity summaries,
  worst-observed drift JSON, model/provenance tables, and generated tensor
  dumps under `build/validate/tinyasr/<variant>/<case>/{ref,cpp}`.

## Commands

Run from the repo root on the CPU host; weights, snapshot and GGUFs are local
and not committed. Ensure `uv` is on `PATH` on the validation host.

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

Conversion (all 38 packs; use `--variant tinyasr-<pack>` for one pack). Every
pack is expanded from the released `<pack>.tzf.gz` (SHA-256 verified against
`runtime_sha256`); `--tzf-dir` points at the downloaded released models or a
full snapshot, `--tzf` overrides a single file:

```bash
uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py \
  --snapshot <pinned-TinyASR-snapshot> \
  --tzf-dir "$TRANSCRIBE_TINYASR_TZF_DIR" \
  --models-dir models --all
```

Preflight gates (Gate A expected WARN on all 38 because the HF repo has no
root config/preprocessor and no GGUF exists yet; Gate B passed 38/38):

```bash
uv run scripts/preflight.py --family tinyasr --variant <variant> --gate A
uv run scripts/preflight.py --family tinyasr --variant <variant> --gate B \
  --gguf models/<variant>/<variant>-F32.gguf
```

Numerical validation (reference -> C++ -> compare; streaming manifest cases
declare `cpp_args: ["--stream-chunk-ms", "80"]`, so `validate.py cpp` drives
the C++ streaming path without family-specific logic). The integration run
regenerated C++ dumps for all 38 manifests and compared against the existing
reference dumps:

```bash
for manifest in tests/golden/tinyasr/*.manifest.json; do
  v=$(basename "$manifest" .manifest.json)
  uv run scripts/validate.py cpp --family tinyasr --variant "$v" \
    --gguf models/$v/$v-F32.gguf
  uv run scripts/validate.py compare --family tinyasr --variant "$v"
done
# or per variant from scratch: uv run scripts/validate.py all --family tinyasr \
#   --variant <variant> --model <pinned-TinyASR-snapshot> \
#   --gguf models/<variant>/<variant>-F32.gguf
```

Tests and hygiene:

```bash
ctest --test-dir build --output-on-failure        # 111 total, 0 failed, 78 skipped
scripts/ci/clang-format.sh --check                # 416 files, clean
uv run scripts/lib/test_quant_policy_sync.py      # 6/6 over 149 tensor names
```

Batch parity (both architectures were checked on F32 with four varied FLEURS
clips per model; byte-identical transcripts and bit-exact `enc.final` CPU
outputs at batch sizes 2 and 4):

```bash
uv run scripts/batch_parity.py --model models/<variant>/<variant>-F32.gguf \
  --list <wav-list.txt> --batch-sizes 2,4 --backend cpu
```

Local quantization, benchmark and bounded WER evidence (Stages 5–7 partial;
not publication-ready):

```bash
# (quant matrix, benchmark and bounded check below ran on the earlier
# float32-checkpoint GGUFs; full-split Q8_0/Q5_K_M/Q4_K_M numbers for the
# INT4-derived GGUFs are in the table further down)

# quant matrix for every pack (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M alongside F32)
for g in models/tinyasr-*/tinyasr-*-F32.gguf; do
  uv run scripts/quantize-all.py "$g"
done
# results: 190 quantized GGUFs (13.14 GiB); 228/228 CLI smokes pass
# (190 normal + 38 streaming Q8_0); Zapformer enc.<s>.proj.weight stays F32.

# representative CPU benchmark on the local GB10 rig (not M4 Max / Ryzen)
build/bin/transcribe-bench --backend cpu --threads 4 --iters 5 --warmup 1 \
  --model models/tinyasr-en-ru-uk/tinyasr-en-ru-uk-F32.gguf \
  --sample samples/jfk.wav
# bounded WER/CER check: FLEURS test first 128 utterances for ru, zh, ja, ka
# (reference vs C++ F32: 512/512 byte-identical; Q8_0/Q4_K_M spot-check on ru).

# full-split FLEURS test ref-dtype WER/CER gate (6 representative configs,
# 4,746 utterances, batch 1 & batch 8 sorted by length, CPU threads=1; scored
# with `uv run scripts/wer/score.py <report.jsonl> --language <lang>`):
# all 18 runs complete with 0 errors, 0 missing/dup/bad/empty rows, 0 >35 s.
```

Full-split FLEURS test WER/CER results for the INT4-derived GGUFs
(reference and C++ both read the released INT4 weights; batch 1 and batch 8,
CPU threads=1, greedy; scored with `scripts/wer/score.py`; full split per
config):

| Language | Variant | Metric | N | Old F32-master WER/CER (C++ = ref) | New INT4 C++ (Ref, exact) | Published INT4 (beam=4, 400 clips) |
|----------|---------|--------|---|------------------------------------|---------------------------|------------------------------------|
| `en` | `tinyasr-en-ru-uk` | WER | 647 | 8.46% | 7.88% (exact 647/647) | 7.77% |
| `uk` | `tinyasr-en-ru-uk` | WER | 750 | 7.12% | 6.87% (exact 750/750) | 6.55% |
| `ru` | `tinyasr-en-ru-uk` | WER | 775 | 6.85% | 6.75% (exact 775/775) | 5.11% |
| `ka` | `tinyasr-ka-hy` | WER | 979 | 16.12% | 14.45% (exact 979/979) | 13.23% |
| `zh` | `tinyasr-zh` | CER | 945 | 9.78% | 9.78% (exact 945/945) | 9.97% |
| `ja` | `tinyasr-ja` | CER | 650 | 7.94% | 7.94% (exact 650/650) | 7.71% |

The old F32-master WER/CER numbers were measured from the float32 safetensors
`checkpoints/float32/*`; the new numbers are from the released INT4-derived
GGUFs on the same full-split manifests. `zh` and `ja` are unchanged because
their tensors are byte-identical (see the 10-pack identity check). The published
column is the upstream README table (INT4 runtime, beam=4, 400 clips), recorded
for comparison only (that runtime and its beam search are not our gate).

Quantized GGUFs made with `transcribe-quantize` from the INT4-derived F32
files, same splits, C++ batch 1, CPU threads=1 (sizes are `en-ru-uk`; F32 is
252 MB):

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

Full-split WER for the remaining 33 packs (and uncovered rows such as `hy`), other presets,
the Stage 6 publication matrix (Apple M4 Max + AMD Ryzen 7 PRO 4750U) and
Stage 8 ship docs/catalog/HF uploads remain open.

## Capability Validation

Table columns follow the porting contract: `Target` is the Stage 1 scope
decision, `Status` is the observed Stage 4 outcome.

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Transcribe | Explicit language hint, all 38 packs / both architectures | `validate.py cpp` + `validate.py compare` over all 38 manifests (equivalent to `validate.py all --family tinyasr --variant <variant> --gguf models/<variant>/<variant>-F32.gguf`) | Exact reference text and tensor suites within tolerance | MUST PASS | **PASS** — 137/137 manifest cases (99 full-context, 38 streaming) had exact reference transcripts and 137/137 tensor suites passed within finalized `tests/tolerances/tinyasr.json` (0 failed variants across 38 packs; evidence: local integration logs, not committed). All 12 Zipformer CLI smoke 56/56 exact and all 26 Zapformer full+stream CLI smoke passed (local validation logs, not committed). |
| Transcribe | No hint (default row 0) | `validate.py all --family tinyasr --variant tinyasr-en-ru-uk --gguf models/tinyasr-en-ru-uk/tinyasr-en-ru-uk-F32.gguf --model <pinned-TinyASR-snapshot>` (`jfk` case with `language: null`); CLI with no `--language` | Exact reference text/tensors for default row 0 | MUST PASS | **PASS** — `tinyasr-en-ru-uk/jfk` exact transcript/tensors; default row 0 is also exercised by no-hint CLI full/stream smokes; unknown hints return `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE` (implementation and CLI spot checks). |
| Streaming | Cached first pass, both architectures | `validate.py all` streaming cases (38 cases, one per variant, manifest `dump_args: ["--streaming"]` + `cpp_args: ["--stream-chunk-ms", "80"]`); CLI `--stream-chunk-ms 80` | Exact streaming reference text and cache probes | MUST PASS | **PASS** — 38/38 streaming cases exact transcripts and tensor suites; Zipformer `stream.{0,1}.{embed_cache,key,final}` and Zapformer `stream.{0,1}.{key,final}` within finalized tolerances (evidence: local integration logs, not committed; Zapformer sliding-window semantics in `forward-map-zapformer.md` §4). |
| Batch (offline) | Multiple workers/items | `uv run scripts/batch_parity.py --model models/<variant>/<variant>-F32.gguf --list <wav-list.txt> --batch-sizes 2,4 --backend cpu` | Byte-identical transcripts and stable CPU encoder outputs | MUST PASS | **PASS** — `tinyasr-en-es-it-pt` (Zipformer RNN-T) and `tinyasr-nl-sv-no-da-is-af` (Zapformer), F32, 4 varied FLEURS clips each: batch sizes 2 and 4 byte-identical to serial (`PARITY OK`); `enc.final` single-shot vs batch `enc.final.b{0..3}` bit-exact on all 4 clips for both models (local validation artifacts, not committed). `run_batch()` uses independent graphs (≤2 parallel workers) with a serial fallback. |
| Language hint mapping | Row selection + lang_embed/lang_dec | `validate.py all` manifests with explicit tags and CLI spot checks (`--language zh`, `ar-EG`, `uz-Cyrl`, `ja-Kana`, `hy`, etc.) | Correct row mask/transcript per hint; default row 0 | MUST PASS | **PASS** — 98 explicit full-context cases cover every configured language row except `si`/`sq` (no FLEURS configs; 92 distinct explicit tags), including script/regional rows (`ja-Hira`/`ja-Kana`, `zh-Hans`/`zh-Hant`, `hi-Deva`/`mr-Deva`, `sr_latn`, Arabic regional rows, `uz-Latn`/`uz-Cyrl`/`uz-Latin-Russian`); CLI spot checks verify base aliases (e.g. `zh`, `hy`, `no`, `ar-EG`, `uz-Cyrl`) resolve to the first matching row; exact transcripts/tensors in local integration logs; catalogue in local reference transcripts (not committed). |
| Timestamps | Segment, word and token times from greedy emission frames (see [Timestamps](#timestamps)) | `ctest -R tinyasr` with `TRANSCRIBE_TINYASR_GGUF` (`tinyasr_e2e_smoke`); CLI `--timestamps word` | Ordered times inside the audio; words cover the text; offline, batch, long-form and streaming | Added after core v1 | **PASS** — token start and duration equal the PyTorch reference greedy search (after the audio-end clamp) on every manifest case of all 38 packs, 99 offline and 38 streaming. One streaming case (`my`, 21.6 s) passes the 20 s segment minimum, so it lacks a trailing EOU the unsegmented reference emits; its other 79 tokens match. The times are not forced alignment and their accuracy against an aligner has not been measured (local validation artifacts, not committed). |
| EOU head | End-of-utterance head (`en-ru-uk`, `en-es-it-pt`) | — | Deferred; optional `eou_head` weights not loaded in v1 | OUT OF SCOPE — deferred until validated; needs optional head loading/validation | ACCEPTED GAP — the released `en-ru-uk.tzf.gz` and `en-es-it-pt.tzf.gz` contain `eou_head.*` tensors (11 each); the converter and reference adapter deliberately drop them explicitly (`dropped_unsupported`); `eou_head.dequantized.safetensors` files are also present upstream. Not loaded or validated in v1. |
| `tinylid` | Spoken language identification | — | Separate LANGID role/family deliverable | OUT OF SCOPE — separate model, see [docs/langid.md](../../langid.md) | SKIP — not exposed by this ASR runtime; separate LANGID role/model deliverable. |
| `tinypar` | Paragraph segmentation | — | Separate paragraph model deliverable | OUT OF SCOPE — separate model | SKIP — not exposed by this ASR runtime; separate paragraph model deliverable. |
| Translation / diarization / language detection | — | — | Not supported by ASR packs | OUT OF SCOPE — capability absent | SKIP — not exposed by runtime; model capability flags are false and the loader rejects translate/language-detect/diarization capabilities. |
| Native INT4 `.tzf.gz` runtime | - | - | Released INT4 weights are the GGUF source, expanded to F32 GGUF; the dkaraush/tinyasr runtime is not used | OUT OF SCOPE - runtime-specific format; converter reads the container and emits GGUF | **DONE for conversion** — `scripts/lib/tinyasr_tzf.py` reads TZF3–TZF7 and expands to training-layout float32 (converter + reference); the C++ runtime consumes F32 GGUF (standard GGUF quants), not `.tzf.gz` directly. |

Acceptance dataset: LibriSpeech test-clean is not applicable to most packs;
the oracle uses targeted sample cases (FLEURS validation clips and repo
recordings) per variant. Representative transcripts and measured reference
outputs are recorded in local reference results and transcript tables (not
committed). A full-split FLEURS test ref-dtype WER/CER gate across 6 representative
configs (`en`, `uk`, `ru`, `zh`, `ja`, `ka`; 4,746 utterances, 15.04 h, 0
excluded >35 s; 0.0000 pp delta and 4,746/4,746 exact raw and normalized
transcripts for both batch 1 and batch 8 vs the pinned HF reference) plus a
bounded 128-utterance Q8_0/Q4_K_M spot-check on `ru` (run on the earlier
float32-checkpoint GGUFs) are recorded in local WER artifacts (not committed); full-split WER sweeps for the remaining packs and
publication benchmarks/ship docs remain future work.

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

## Notes

- **Provenance / credit:** canonical semantics and weights come from
  Apache-2.0 `TelegramMessenger/TinyASR` @ `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`
  (`train/` only; the `dkaraush/tinyasr` runtime was not read or
  copied). This port builds on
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
- **AI disclosure:** intake, reference adapter, oracle dumps, converter, C++
  runtime/tests, fixtures, docs and validation logs were produced with AI
  coding-agent assistance. Human review and maintainer sign-off are still
  pending. No numbers here are fabricated; only commands actually run and
  outputs observed are recorded.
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
  distributed Q8_0 files differ more, since quantized matrix products are
  computed differently on each backend: 28 to 104 transcripts per split, with
  WER/CER within 0.1 points, neither consistently better nor worse. Times can
  differ too, mostly by a frame or two; a sentence-final period can move to the
  other end of a pause. `NVIDIA_TF32_OVERRIDE=0` turns
  off TF32 for large matrix products only: ggml's kernel for small ones, which
  streaming chunks use, stays TF32 and truncates its inputs, so streaming
  differs more than offline.
- **GPU speed:** on the same GB10, shared with other work, offline clips take
  119-185 ms on average on CUDA, 200-308 ms on Vulkan and 600-1180 ms on the
  CPU. Streaming is not faster than the CPU: 10 s of audio in 320-640 ms
  chunks takes 0.9-3.7 s on the CPU, 1.4-3.4 s on CUDA and 2.6-4.0 s on
  Vulkan, varying with load.
- **Input length:** offline clips up to **35 s** (1750
  subsampled frames) keep the full-context path byte-identically. Longer
  offline input has no length rejection (`max_audio_ms = 0`,
  `TRANSCRIBE_FEATURE_LONG_FORM = true`): it is cut at pauses into pieces of
  at most 30 s, each piece is decoded with the same full-context graph, and
  the piece token ids are joined and rendered once (no samples dropped or
  duplicated; the 35 s path is untouched). Cuts are energy-based (no external
  VAD model): a 200 ms window is quiet when its mean energy is at most 0.05 of
  the loudest 200 ms window in the preceding 2 s and at most 5x the quietest
  window in the preceding 10 s; the piece ends 200 ms into a sustained quiet
  run, so both pieces start/end in silence. Each segment's scratch is
  released, so memory stays at one 30 s full-context pass. Streaming also
  segments: once the current segment has received at least 20 s, the next
  pause (same detector; forced cut at 30 s if no pause) finishes the segment,
  resets encoder and decoder caches and continues in the same graph; token
  ids are append-only, so already committed text never changes. Sessions
  shorter than 20 s never reset and stay byte-identical to the unsegmented
  streaming path. The upstream PyTorch model is trained on <=30 s audio and
  degrades when given minutes of audio in one pass: with the same INT4 weights
  it scored 41.21% WER full-context and 21.72% streaming on the long `en` items
  (8.79% per clip) and 26.46% / 33.14% CER on `ja` (9.15% per clip). The
  unsegmented C++ streaming path gave the same 21.72% and 33.14%, and the
  upstream README uses VAD, so segmentation is required, not a porting
  artifact. Long-form state is discarded between utterances; a
  long run does not alter a following short run. Cancellation is supported on
  both paths.
- **Long-form accuracy (measured):** concatenated FLEURS test items (4 items
  per model, 18 long clips per item) against the item reference, held out from
  the pause-detector tuning (tuned on other FLEURS clips), INT4-derived GGUFs.
  "Per-clip" decodes the 18 source clips separately and joins the text.
  "Unsegmented" is streaming before segmentation existed.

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
  was tuned on limited data. Short audio (all 38 packs, offline and streaming)
  is byte-identical to the build before segmentation.
- **Very quiet audio:** long recordings at a very low level can lose text,
  more in streaming than offline. With the long files scaled to a 0.006 peak,
  streaming error rises from 21.6% to 48.5% CER (`ja`) and from 14.5% to 61.6%
  WER (`en`), and `ja` offline from 10.0% to 29.4%. The upstream PyTorch model
  also stays blank when a stream starts on very quiet speech, as happens after a
  pause reset. No gain normalisation is applied.
- **10-minute benchmark (GB10 CPU, 8 threads):** 600 s of audio through
  `tinyasr-en-ru-uk`: offline 15.6 s wall, peak RSS 412,084 KiB; streaming
  37.7 s wall, peak RSS 294,456 KiB (a 35 s offline clip peaks at 431,396 KiB).
- **Architecture/checkpoint caveats:** 3 Zipformer packs (`en-es-it-pt`,
  `en-fa`, `en-km`) are RNN-T without LSTM/duration/lang_dec; optional
  `lang_dec.weight` exists in 6 Zipformer packs and in all Zapformer packs
  and is applied to predictor output before the joiner; alias packs
  (`ar`, `zh`, `hi-mr-ur`, `id-ms`, `pl-cs-sk`, `tr-az`) trim dead `<unused>`
  blocks to active vocab with `active_lang_blocks=1`; the released `uz` model
  already has the runtime 4128-row layout, so no remap is applied. Zapformer streaming
  uses a non-causal `ZapConv2dSubsampling` with a sliding
  `2*chunk+19`-mel-window adapter matching the reference (`chunk=16` top-rate
  frames); Zipformer streaming uses its causal cached stem window
  `2*chunk+13` mel frames with chunk sizes 16/32 per pack, and finalization
  adds 1 s of silence in both.
- **Deferred capabilities:** EOU head (`en-ru-uk`,
  `en-es-it-pt`), `tinylid`, `tinypar`, translation/diarization/language
  detection, and native `.tzf.gz` are out of scope for v1 (see table). Local
  quant matrix, representative GB10 CPU benchmarks and bounded 128-utterance
  FLEURS WER/CER checks (incl. `ru` quant spot-check), all on the earlier
  float32-checkpoint GGUFs, and the 6-config
  full-split FLEURS test ref-dtype WER/CER gate (4,746/4,746 exact at batch 1
  and batch 8) are recorded in local validation artifacts (not committed);
  full-split WER sweeps for the remaining packs/languages, quant WER for the other packs, publication-rig benchmarks and ship docs/catalog/HF
  publication remain open.
- **Audio/licensing:** all `samples/fleurs-*.wav` clips are CC-BY-4.0 from
  `google/fleurs` (60 validation-split clips: 55 newly fetched + 5 from the
  first pass; 8 existing test-split clips reused, 68 total). The 60 are not
  committed; `scripts/fetch_tinyasr_samples.py` lists and downloads them.
  Fallback rows `tt`/`ba` use `fleurs-ru.wav` and `tk` uses `fleurs-tr.wav`
  and are out-of-domain (flagged in sanity check); `si`/`sq` rows are omitted
  because FLEURS has no config. Oracle oddities worth noting:
  `gu-bn-pa-si-or-as` mixes Indic scripts from its merged shared vocab;
  `am` streaming starts with an English fragment; `ka` streaming omits the
  first phrase; `uz` Latin output uses the new Uzbek
  alphabet (`ş ç ö ğ`) while FLEURS writes `sh ch oʻ gʻ`, so the full `uz` test
  split (862 utterances) scores 38.39% WER raw and 11.00% WER / 3.21% CER after
  folding the two spellings (upstream publishes 10.1% / 2.4%, beam=4, 400
  clips); Cyrillic output is close and English is exact; Arabic alias rows
  decode identical transcripts on identical audio; Japanese script rows
  switch scripts correctly.
- **Preflight/log notes:** Gate A logs report 38 WARN / 0 FAIL (expected
  warnings for missing HF root config/preprocessor and no GGUF at intake
  time; `tokenizer_alignment` PASS 38/38). Every intake records this repository
  layout in `intake_gaps` (`sources.frontend`), so the WARNs are tied to
  documented, accepted gaps. Gate B was re-run after active-vocab
  reconciliation: 38 PASS / 0 WARN / 0 FAIL. Raw logs are local validation
  artifacts (not committed).
