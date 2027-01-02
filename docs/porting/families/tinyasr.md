# TinyASR

Status: oracle. The Stage 1 intakes are signed off (2027-01-02). The Stage 2
oracle packet (reference dumps, golden manifests, provisional tolerances,
reference WER) exists for both reference variants.

## Identity

- Family key: `tinyasr`
- Upstream architecture strings: `zipformer` (TZF3/4/6 packs, training
  recipe `zipformer_v9a`) and `zapformer` (TZF7 packs, `zapformer_v10` c6).
  Both are in scope.
- Hugging Face repo: `TelegramMessenger/TinyASR`
- Hugging Face revision: `688bb321efd4609a4ff1378647faba0a6ce4e48e`
- Reference runtime: `github.com/dkaraush/tinyasr` @ `82df8aa5`
- License: Apache 2.0 (model card tag, `LICENSE`; the upstream README
  covers the code and the models). Training data: YODAS v3 (CC BY 3.0).
- Reference variants (one per encoder):
  - `tinyasr-en-ru-uk`: Zipformer, LSTM + TDT decoder, end-of-turn head.
    Languages en (the pack default), ru, uk. It is the only pack
    `models.json` serves for English.
  - `tinyasr-hu-fi-et`: Zapformer, conv2 + TDT decoder with `lang_dec`, and
    per-language vocabulary blocks with `first_block_all=0`. Languages hu
    (default), fi, et. The F32 master is original (not dequantized), and
    all three languages are in FLEURS.
- All 38 ASR packs (tinylid and tinypar are separate models, out of scope):

| Encoder | Decoder | Packs |
|---|---|---|
| Zipformer | stateless RNN-T (no LSTM, no TDT) | en-es-it-pt, en-fa, en-km |
| Zipformer | LSTM + TDT | en-ru-uk, fr-de\*, uz |
| Zipformer | LSTM + TDT + lang_dec | ar\*, hi-mr-ur\*, id-ms, pl-cs-sk, tr-az\*, zh\* |
| Zapformer | conv2 + TDT + lang_dec | am, be, bg-sr-hr-bs-sl-mk\*, bn, el, fa, gu-bn-pa-si-or-as, he\*, hu-fi-et, ja\*, ka-hy, kk-ky, ko, ku, lt-lv, mn, my\*, nl-sv-no-da-is-af\*, ro-sq, ta-te-kn-ml, tg, th-lo, tk, tt-ba, vi, yue |

  \* The F32 checkpoint is dequantized from the INT4 pack, so no
  pre-quantization master exists for these packs.
  Other per-pack differences:
  - Vocabulary layout: per-language 1024-token blocks (zh: 7168), or one
    joint vocabulary (`lang_size` 0, e.g. am).
  - `first_block_all`: whether every language may use the first block.
  - Streaming chunk: 16 frames (most packs), or 32 frames (ar, fr-de,
    hi-mr-ur, id-ms, pl-cs-sk, tr-az, zh).
  - End-of-turn head: only en-ru-uk and en-es-it-pt.

Architecture (en-ru-uk; hu-fi-et in its intake):

- Front end: 80-bin Kaldi fbank at 100 Hz -> Conv2dSubsampling (three
  conv2d layers with 8, 32 and 128 channels, plus a 7x7 ConvNeXt block) ->
  192 dims at 50 Hz.
- Language: a `lang_embed` row ([16, 192]; rows 0..2 = en, ru, uk) is added
  to the front-end output.
- Six Zipformer2 stacks:
  - layers 2,2,3,3,3,2; downsampling 1,2,4,8,4,2;
  - dims 192,256,384,512,384,256; heads 4,4,4,8,4,4;
  - head dims: query 32, value 12, position 4; pos_dim 48;
  - conv kernels 31,31,15,15,15,31.
  - The output is downsampled by 2 to 512 dims at 25 Hz (40 ms frames).
- Predictor: stateless (3104x512 embedding plus a grouped conv over the
  last 2 tokens) plus a gated LSTM branch.
- Joiner: `tanh(encoder_proj + decoder_proj)` -> `output_linear` (3104
  outputs, masked per language) and `duration_linear` (TDT durations 0..4).
- End-of-turn head: reads the last 50 encoder frames and the decoder output
  after the last text token, and gives P(turn ended).

## References

- Canonical reference (owner decision): the shipped INT4 pack
  `models/<pack>.tzf.gz`, run by the pinned Rust runtime. It is what users
  run and what the publisher benchmarks.
  - Oracle runs set `TINYASR_KERNEL=f32`. That is the runtime's exact
    path: integer weights widened to f32, f32 activations, the same result
    on every CPU.
  - The default integer kernels (int8 activations, chosen per CPU) are a
    WER cross-check only.
- Decoding: beam 4 with the runtime's greedy fallback (`lost_text`), the
  default of both upstream entry points. Greedy (beam 1) is the
  tensor-parity path.
- Instrumented reference (Stage 2): the pinned crate built with cargo in
  `scripts/envs/tinyasr`, with a small driver and a tensor dump hook. The
  driver calls:
  - `Model::encode_audio` + `search` (offline, beam 4 and greedy);
  - `Stream::accept` / `finish` (streaming);
  - `Model::full_head` (end of turn).
- Cross-check references:
  - The F32 master checkpoints (`checkpoints/float32/<pack>/model.safetensors`)
    through the HF `train/` graph (needs k2/icefall, has no decoder). They
    are also the source of the F32 / Q8_0 master presets.
  - Open PRs #350, #351 and #352 (third-party TinyASR ports) and #353
    (tinylid), for context only. This port is a clean implementation.

## Presets

| Preset | Source | Notes |
|---|---|---|
| `Q4_0` (default) | shipped INT4 pack, lossless import | INT4 g64 f16-scale -> two Q4_0 blocks per group (codes -7..7 fit). Zapformer: INT8 f16-scale -> Q8_0, exact, so the whole pack imports exactly. Zipformer: INT4 rows not a multiple of 32 (101 tensors) and INT8 per-row f32-scale parts stay F32, dequantized, exact. Bit-identical weights to what users run. |
| `F32` | F32 master checkpoint | pre-quantization weights, a different model from the default; only for packs with an original master |
| `Q8_0` | F32 master checkpoint | as above |
| `F32` (expanded from the pack) | shipped INT4 pack, dequantized | validation artifact only, not shipped: exactly the weights the reference computes with (`TINYASR_KERNEL=f32`), so it is the reference-dtype GGUF for Stage 4 tensor and exact-text parity. Same compute path as every preset (ggml takes the stored weight type); no API or env switch. |

## Commands

The reference toolchain is `cargo` (the pinned Rust runtime) plus `uv`.
`scripts/lib/tinyasr_oracle.py` does three things on first use, all under
`build/tinyasr-oracle/`:

- sparse-checks-out `dkaraush/tinyasr` @ `82df8aa5` and applies
  `scripts/envs/tinyasr/oracle.patch`;
- builds the driver `scripts/envs/tinyasr/oracle`;
- downloads and gunzips the packs, checking each against
  `checkpoints/manifest.json` `runtime_sha256`.

Every driver run sets `TINYASR_KERNEL=f32`.

The patch adds an `oracle` cargo feature to the runtime. Under that feature it
adds:

- a Model-level API: whole clip, no VAD, no pause compression, no piece
  cutting;
- `Model::allowed_ids`;
- `ContextGraph::phrase_seqs`, split out of `from_phrases` unchanged;
- dump hooks that write only while a dump session is open.

Without the feature, nothing changes.

Reference dumps, all golden cases, through validate.py:

```bash
uv run scripts/validate.py ref --family tinyasr --variant tinyasr-en-ru-uk
uv run scripts/validate.py ref --family tinyasr --variant tinyasr-hu-fi-et
```

One case by hand (subcommands: `decode`, `stream`, `turn`):

```bash
uv run --project scripts/envs/tinyasr scripts/dump_reference_tinyasr_author.py decode \
  --variant tinyasr-en-ru-uk --language en --audio samples/jfk.wav \
  --out build/validate/tinyasr/tinyasr-en-ru-uk/jfk/ref
```

Reference WER (beam 4 unless `--beam 1`):

```bash
uv run --project scripts/envs/tinyasr scripts/wer/run_reference_tinyasr_author.py \
  --variant tinyasr-en-ru-uk --language en \
  --manifest samples/wer/librispeech-test-clean.manifest.jsonl \
  --out reports/wer/tinyasr-en-ru-uk-REF.librispeech-test-clean.jsonl --jobs 8
uv run scripts/wer/score.py reports/wer/tinyasr-en-ru-uk-REF.librispeech-test-clean.jsonl
```

FLEURS manifests: `uv run --python 3.12 scripts/wer/ingest.py fleurs --lang <l>`.
datasets 3.6 fails under Python 3.14.

Conversion (Stage 3 to finalize):

```bash
uv run scripts/convert-tinyasr.py --repo TelegramMessenger/TinyASR --pack en-ru-uk \
  --source tzf --out models/tinyasr-en-ru-uk/tinyasr-en-ru-uk-Q4_0.gguf
uv run scripts/convert-tinyasr.py --repo TelegramMessenger/TinyASR --pack en-ru-uk \
  --source master --out models/tinyasr-en-ru-uk/tinyasr-en-ru-uk-F32.gguf
```

Validation:

```bash
uv run scripts/validate.py all --family tinyasr --variant tinyasr-en-ru-uk
```

## Oracle (Stage 2)

Golden manifests: `tests/golden/tinyasr/<variant>.manifest.json`.
Tolerances: `tests/tolerances/<variant>.json`, provisional.

Cases:

- `tinyasr-en-ru-uk` (11 cases):
  - `jfk` (primary tensor case), `jfk-greedy`, `jfk-auto`, `ru-short`,
    `uk-short`;
  - `uk-short-vocab` (context biasing);
  - `jfk-stream`;
  - four end-of-turn cases: `turn-complete-en`, `turn-incomplete-en`,
    `turn-uncertain-en`, `jfk-turn`.
- `tinyasr-hu-fi-et` (6 cases): `hu-short` (primary), `hu-short-greedy`,
  `hu-short-auto`, `fi-short`, `et-short`, `hu-short-stream`.

Tensors per decode case (greedy run):

- `frontend.fbank` [T, 80]
- `enc.embed.out` and `enc.lang.out` [T/2, d0]
- `enc.stack.{s}.out`: Zipformer [T/2, dim_s] at 50 Hz; Zapformer
  [t_pad, width]
- `enc.out` [T_enc, 512]
- `joiner.enc_proj` [T_enc, 512]
- `dec.greedy.*`: the first 16 joint steps (frame, token, decoder output,
  tanh hidden, masked logits, duration logits)

Stream cases add `stream.enc.out`. Turn cases write `turn.json`
(`p`, `ended` at p > 0.5, crop to the last 30 s).

Reference WER (beam 4, whole clips, `TINYASR_KERNEL=f32`). Publisher
numbers are context only: INT4 with integer kernels, VAD pieces and their
own normalization.

| Variant | Dataset | N | Reference WER | Publisher |
|---|---|---:|---:|---:|
| en-ru-uk | LibriSpeech test-clean | 2620 | 3.83% (greedy 4.15%) | n/a |
| en-ru-uk | FLEURS en | 647 | 7.21% | 7.8% |
| en-ru-uk | FLEURS ru | 775 | 6.46% | 5.1% |
| en-ru-uk | FLEURS uk | 750 | 6.58% | 6.5% |
| hu-fi-et | FLEURS hu | 905 | 13.66% | 13.6% |
| hu-fi-et | FLEURS fi | 918 | 8.84% | 9.1% |
| hu-fi-et | FLEURS et | 893 | 10.36% | 9.7% |

Part of the Russian gap is `ё`: 224 hypotheses contain it against 134
references, and `score.py` does not fold `ё` to `е`.

Findings for Stage 4:

- Word times come from `text::spans` with no VAD flags. A mid-sentence word
  is usually one frame long, (t - 0.32 s, tw + 0.04 - 0.32 s), because the
  start is the first emission moved back, not the previous word's end.
  Only gaps of at most 3 frames are closed.
- Zapformer streaming (`Stream::chunk`, zap branch) keeps no attention or
  convolution caches. It re-encodes a sliding window of at most
  2 x (left + chunk) + 13 fbank frames every chunk, chunk-masked, and keeps
  the newest `chunk / 2` output frames. The C++ streaming path must do the
  same to be byte-equal.
- Zipformer streaming carries caches (keys, nonlinear-attention input,
  values, conv tails). It pads the end with max(window x 160, 16000) zero
  samples.
- Parity methodology: tensor and exact-text parity run on the expanded F32 GGUF
  (the reference dtype: INT4 values computed in f32). Q4_0 holds the same weights
  bit-exactly, but ggml quantizes its activations to Q8_0 (the runtime's own integer
  kernels quantize activations to int8 too). It is gated Stage 5 style: text agreement
  and WER against the same baseline, with the runtime's integer-kernel output as a
  cross-check.
- Zapformer code: a shared `src/zapformer/` core extracted from `src/arch/gigaam`
  (owner, 2027-01-02). First, move gigaam's Zapformer with no numeric change (gigaam
  goldens bit-identical). Then add the tinyasr variation points as options:
  - relative-position bias vs RoPE;
  - causal running means vs global means;
  - causal depthwise padding with input x3;
  - ballast running-RMS norm + clamp vs RMSNorm;
  - Swash vs SwishR/SiLU;
  - lang_embed vs FiLM / fusion;
  - chunk masks.
  Open PR #313 (gigaam streaming) touches the same code.
- Beam 4 changes the text against greedy on several golden clips (commas,
  "400" vs "neljäsataa", "põhja pool" vs "põhjapool"), so beam parity is a
  real gate, not a formality.

## Acceptance

Only our own measurements. Publisher numbers are context.

- English: LibriSpeech test-clean.
- Every language of every pack: FLEURS. Where FLEURS has no data (Tatar,
  Bashkir, Turkmen, Albanian, Norwegian Nynorsk, Kurmanji), use Common
  Voice.
- Script or spelling variants (zh-Hans/Hant, ja-Hira/Kana, uz
  Latn/Cyrl/mixed, sr-Latn): check the output script, not just WER.

## Capability Validation

The owner signed off targets on 2027-01-02. `Status` is filled at Stage 4.
Rows apply to both reference variants unless noted; `<gguf>` is the default
Q4_0.

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Transcribe | explicit language hint | `build/bin/transcribe-cli -m <gguf> --language en samples/jfk.wav` (hu-fi-et: `--language hu` on a FLEURS hu clip) | text-equal to the reference (beam 4, `TINYASR_KERNEL=f32`) | MUST PASS | TODO |
| Transcribe | every language code of the pack | validate.py over FLEURS clips per language (en/ru/uk; hu/fi/et) | text-equal to the reference; lang_embed row, lang_dec and output mask follow the hint | MUST PASS | TODO |
| Transcribe | auto / no language hint | `build/bin/transcribe-cli -m <gguf> samples/jfk.wav` | equal to the explicit run with the pack's first language (en / hu); no detected language reported | MUST PASS | TODO |
| Decoding | beam 4 + greedy fallback (default) and greedy | golden set, both modes | beam: text-equal to the reference; greedy: text-equal plus tensor parity | MUST PASS | TODO |
| Punctuation / casing | inherent in vocab | same as the explicit rows | capitals and `,.?!`; quotes rendered per language as in `text.rs` | MUST PASS | TODO |
| Word timestamps | TDT token frames -> words (40 ms) | `build/bin/transcribe-cli -m <gguf> --language en --timestamps word samples/jfk.wav` | word list and (start, end) equal to the reference | MUST PASS | TODO |
| Streaming | model streaming: 16-frame chunks at 50 Hz (320 ms), 128 frames of left context, greedy | `build/bin/transcribe-cli -m <gguf> --language en --stream-chunk-ms 320 --backend cpu --threads 1 samples/jfk.wav` | byte-equal transcript vs the reference `Stream` runner (accept/finish) | MUST PASS | TODO |
| End of turn | `TRANSCRIBE_ROLE_TURN`, clip-scored (`transcribe_turn_run`), en-ru-uk only | turn-run golden clips (mid-sentence pauses and finished turns) | `p` within tolerance of `Model::full_head`, `ended` equal at threshold 0.5; `transcribe_model_roles` = ASR, TURN; hu-fi-et returns `UNSUPPORTED_ROLE` | MUST PASS | TODO |
| Batch (offline) | run_batch vs serial | `uv run scripts/batch_parity.py --model <gguf> --samples-dir samples/wer/librispeech-test-clean --batch-sizes 2,4,8 --backend cpu` | byte-identical hypotheses + CPU tensor parity, or `ACCEPTED GAP — serial fallback` | MUST PASS | TODO |
| Master presets | F32 / Q8_0 from `model.safetensors` | validate.py + WER on the master GGUFs | plausible transcripts; WER reported next to the default (no parity target: there is no runtime for master weights) | MUST PASS | TODO |
| Input length | soft window (docs/input-limits.md bucket 3) | `transcribe_model_get_capabilities` + `build/bin/transcribe-cli -m <gguf> --language en samples/wer/librispeech-test-clean/<35 s clip>.wav` | `max_audio_ms` = 30000; a clip over 30 s decodes whole with a WARN (no INPUT_TOO_LONG), text-equal to the reference's whole-clip decode; streaming has no limit | MUST PASS (owner, 2027-01-02) | TODO |
| Long-form | a chunker past the window | n/a | n/a | OUT OF SCOPE — owner: no chunker (FEATURE_LONG_FORM false); the upstream segmentation (VAD + end-of-turn + pause compression, 20 s pieces) is the caller's job | TODO |
| Live session | partial / commit / replace events, periodic full-context re-decode | n/a | n/a | OUT OF SCOPE — the upstream Session re-decodes on a wall-clock schedule (not reproducible) and depends on the long-form segmentation; callers can build it from streaming + offline beam + the TURN role | TODO |
| Context biasing | `run_params.vocabulary` (`TRANSCRIBE_FEATURE_VOCABULARY`) = upstream `set_context_phrases`, inside beam 4 | `build/bin/transcribe-cli -m <gguf> --language en --vocabulary "<terms>" <clip>` on golden clips with rare / cross-script terms | token-id phrase sequences equal to `ContextGraph::from_phrases` (as-is / lowercase / title-case variants, 2..12 tokens, at most 64 phrases, runtime BPE over the language's allowed ids), and transcript text-equal to the reference beam with the same phrases; default score 1.3; no terms = bit-exact unbiased decode | MUST PASS (owner, 2027-01-02) | TODO |
| Context biasing | from raw text sources (`set_context`: rare-word extraction from titles, bios, captions) | n/a | n/a | OUT OF SCOPE — the public API takes a term list, not free text to mine; back in scope with a context-text extension | TODO |
| Segment timestamps | segment granularity | n/a | n/a | OUT OF SCOPE — the model emits words; segments come from upstream's sentence cuts (long-form) | TODO |
| Language detection | detected language | n/a | n/a | OUT OF SCOPE — no LID in the model; upstream uses tinylid (PR #353) | TODO |
| Translate | any | n/a | n/a | OUT OF SCOPE — not a model capability | TODO |
| Paragraphs | tinypar | n/a | n/a | OUT OF SCOPE — a separate model | TODO |
| Speaker diarization | multi-speaker | n/a | n/a | OUT OF SCOPE — not a model capability | TODO |

## Notes

- "Auto" upstream means the pack's first language: `tinyasr` takes exactly
  one language code.
- `tokens.json` lists id 12 as `"`. The runtime treats it as `<eou>` and
  drops it from the text.
- Upstream adds a closing mark to the last word when the end-of-turn head
  says the turn is over. That is pipeline behaviour and is not applied to
  our transcripts.
