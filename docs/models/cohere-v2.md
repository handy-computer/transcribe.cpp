# Cohere Transcribe 2

Cohere's Transcribe 2 family, ported to transcribe.cpp. This is a new
architecture, not a retrained [Cohere Transcribe](cohere.md) (03-2026): a
FastConformer-style encoder (8x convolutional subsampling, RoPE, RMSNorm,
SwiGLU macaron feed-forwards, qk-norm attention) feeds a small GQA
Transformer decoder (cross-attention, tied token embedding) that decodes the
transcript autoregressively from a short prompt that sets the language and the
transcript style. Two extra heads on intermediate encoder layers (a CTC head
and a word boundary head) produce word timestamps at 10 ms resolution. Both
variants take 16 kHz mono audio, cover the same 14 languages, and share one
tokenizer, frontend and runtime contract. They differ only in size.

For the architecture, validation contract and porting notes, see the family
doc at
[`docs/porting/families/cohere_v2.md`](../porting/families/cohere_v2.md).

## Choosing a variant

- **`cohere-transcribe-2.0-nano`**: a 24-layer, 768-wide encoder with a
  4-layer decoder. Use it on CPUs, small GPUs and memory-constrained
  machines. It trails the 2B by about 0.2 pp WER on LibriSpeech test-clean
  and by about 1.4 pp on the FLEURS 14-language average (see the
  per-variant pages).
- **`cohere-transcribe-2.0`**: a 48-layer, 1280-wide encoder with an
  8-layer decoder. Use it for the best accuracy, especially on multilingual
  and harder audio. It has about 4.7x the nano's parameters and, at Q8_0,
  takes 3-4x as long (2.7-2.8x on M1 Metal, 3.2-3.3x on Vulkan, 3.5-3.9x on
  CPU).
- Both variants support the same languages and features. Choose on the
  accuracy/cost trade-off.

## All variants

WER is for the **Q8_0** preset, measured by transcribe.cpp's WER pipeline on
LibriSpeech test-clean. Each per-variant page has the full quant matrix and
methodology.

<!-- catalog:family variants=cohere-transcribe-2.0-nano,cohere-transcribe-2.0 -->
| Variant                      | Params | Languages                  | Q8_0 size | Benchmark                    |  Q8_0 | Capabilities    | Doc |
| --- | ---: | --- | ---: | --- | ---: | --- | --- |
| `cohere-transcribe-2.0-nano` |   456M | 14 languages + auto-detect |    528 MB | LibriSpeech test-clean (WER) | 1.59% | word timestamps | [cohere-transcribe-2.0-nano.md](cohere-transcribe-2.0-nano.md) |
| `cohere-transcribe-2.0`      |   2.1B | 14 languages + auto-detect |   2.35 GB | LibriSpeech test-clean (WER) | 1.37% | word timestamps | [cohere-transcribe-2.0.md](cohere-transcribe-2.0.md) |
<!-- /catalog -->

Pre-built GGUFs for every variant and quant are hosted under
[`handy-computer` on Hugging Face](https://huggingface.co/handy-computer).
Each per-variant page has direct download links.

## Languages

14 languages, the same for both variants:

| Code | Language   | Code | Language   |
| ---- | ---------- | ---- | ---------- |
| `en` | English    | `nl` | Dutch      |
| `fr` | French     | `pl` | Polish     |
| `de` | German     | `zh` | Chinese    |
| `it` | Italian    | `ja` | Japanese   |
| `es` | Spanish    | `ko` | Korean     |
| `pt` | Portuguese | `vi` | Vietnamese |
| `el` | Greek      | `ar` | Arabic     |

Pass the language with `-l <code>` (API: `language`). Without a hint the
model runs in **auto** mode (the `<|unklang|>` prompt). Auto mode has two
limits:

- **The detected language is not reported.** The model never emits a
  language token, so `transcribe_detected_language()` stays empty.
- **Auto cannot be restricted to a subset of languages.** If you need that,
  run a language-ID model first (the LANGID role with an `allowed` list,
  e.g. [`lang-id-voxlingua107-ecapa`](lang-id-voxlingua107-ecapa.md)) and
  pass the chosen language explicitly.

Any other language code is rejected with `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE`.
Chinese and Japanese transcripts are joined without spaces.

## Input limits

There is **no hard input-length limit** (`max_audio_ms = 0`, the
chunked/unbounded bucket of the [input-length contract](../input-limits.md)).
Long audio is split internally (see [Long-form audio](#long-form-audio)).

- Each piece's decode is capped at 512 tokens, including the 6-token prompt
  (the upstream `generation_config.max_length`). A piece that hits the cap
  returns `TRANSCRIBE_ERR_OUTPUT_TRUNCATED` with the partial transcript
  readable. `n_ctx` can only lower this cap. With the internal chunker, no
  natural speech piece (at most 35 s) comes close to it.
- There is no repetition stop. The upstream greedy decode has none, so the
  port does not add one. A piece that starts looping runs to the 512-token cap
  and returns `OUTPUT_TRUNCATED`.
- Audio shorter than two frame hops (320 samples, 20 ms) is rejected with
  `TRANSCRIBE_ERR_INVALID_ARG`. A trailing long-form sliver that short is
  skipped with a `WARN`.

## Quick start

```bash
cmake -B build
cmake --build build

# English, verbatim (the default style), word timestamps
build/bin/transcribe-cli \
  -m models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-Q8_0.gguf \
  -l en --timestamps word \
  samples/jfk.wav

# Clean style: fillers, repetitions and false starts removed
build/bin/transcribe-cli \
  -m models/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf \
  -l en --style clean \
  input.wav
```

Python (`transcribe_cpp`):

```python
import transcribe_cpp

with transcribe_cpp.Model("cohere-transcribe-2.0-nano-Q8_0.gguf") as model:
    with model.session() as session:
        result = session.run(pcm,                    # 16 kHz mono float32
                             language="de",
                             transcript_style="clean",
                             timestamps="word")
        print(result.text)
        for w in result.words:
            print(w.t0_ms, w.t1_ms, w.text)
```

If your audio is not already 16 kHz mono WAV, convert it first:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

The repo does not ship the GGUFs. Download them from the per-variant
`handy-computer/<variant>-gguf` repo on Hugging Face, or convert them from
the upstream checkpoint as the per-variant page's Reproduction section
describes.

## Capabilities

Both variants support:

- **Transcription** of 16 kHz mono audio in 14 languages, with an explicit
  language or in auto mode. Punctuation and capitalization are always on.
- **Transcript style**, verbatim or clean (see below).
- **Word timestamps** at 10 ms resolution from the word boundary head (see
  below).
- **Long-form audio** of any length through the reference energy-split
  chunker (`TRANSCRIBE_FEATURE_LONG_FORM`).
- **Batching**. `run_batch` runs the encoder and heads per utterance and
  batches the decoder over utterances. On CPU its output is byte-identical
  to serial runs.
- **Cancellation**.

Not supported: streaming, translation, speaker diarization, reporting the
detected language, PNC/ITN toggles, and context or initial prompts. The
vocabulary has `<|nopnc|>`, `<|itn|>`, diarization and timestamp tokens, but
the upstream reference never uses them, so the port does not expose them. A
non-default PNC/ITN request logs a `WARN` and proceeds, and a context prompt
is ignored with a `WARN`. There are no token timestamps. Segment timestamps
are coarse: a `segment` request returns one segment per long-form piece,
timed by that piece's span, because upstream has no segmenter to validate
against.

### Transcript style: verbatim and clean

The style is a decoding condition: one prompt token, `<|verbatim|>` or
`<|clean|>`.

| Style | Prompt token | Output |
| --- | --- | --- |
| `verbatim` (default) | 221 | Every word as spoken, including fillers ("um", "uh"), repetitions and false starts. |
| `clean` | 222 | Fillers, repetitions and false starts are removed. |

- **CLI:** `--style verbatim|clean`. If you omit it, the family default
  (verbatim) applies.
- **C API:** `transcribe_run_params.transcript_style` =
  `TRANSCRIBE_TRANSCRIPT_STYLE_{DEFAULT,VERBATIM,CLEAN}`. `DEFAULT` (zero
  init) resolves to verbatim for this family. Probe support with
  `transcribe_model_supports(model, TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE)`.
  An out-of-range value returns `TRANSCRIBE_ERR_INVALID_ARG`. On models
  without the feature, a non-default value logs a `WARN` and proceeds.
- **Bindings:** Python `transcript_style="verbatim"|"clean"`, Rust
  `RunOptions::transcript_style` (`TranscriptStyle::{Verbatim,Clean}`),
  Swift `RunOptions.transcriptStyle`, TypeScript `transcriptStyle`.

The field is generic. It was introduced with this family and appended to
`transcribe_run_params`, which changed the ABI hash.

### Word timestamps

`--timestamps word` (API `TRANSCRIBE_TIMESTAMPS_WORD`; `auto` behaves the
same for this family) returns one entry per word with start and end times at
**10 ms** resolution. The pipeline is the upstream reference's
`align_word_timestamps(timestamp_mode="boundary_head")`, ported exactly:

1. A CTC head on encoder layer 8 (80 ms frames) force-aligns the
   transcript's words.
2. A word boundary head refines each boundary to 10 ms. It is a small
   dilated-convolution network on an intermediate encoder layer (layer 18
   on the nano, 24 on the 2B) plus the mel features.

The CTC alignment is internal only. The coarse 80 ms CTC-only mode is not
exposed, and there is no timestamp-mode API. Chinese and Japanese are timed
per token (one "word" per token) when the language is given explicitly.
Long-form word times are offset by each piece's start. If alignment fails on a
piece, the failure is logged and that piece has no words, which is what the
reference does. The timestamp heads stay F32 in every quant preset.

`--timestamps none` skips both heads and the alignment, which makes runs
that only need text slightly faster.

### Long-form audio

Long audio goes through the reference processor's energy-split chunker
(`_split_audio_chunks_energy`), ported exactly:

- Audio up to 30 s runs as one piece. Audio up to 35 s also stays one piece.
- Longer audio is cut into pieces of at most 35 s. Each cut is placed at the
  lowest-energy 100 ms window in the last 5 s before the 35 s mark. Pieces
  do not overlap.
- Each piece is transcribed on its own with the same prompt. Texts are
  joined with a space (no space for `zh`/`ja`, or under auto when most of
  the text is CJK), and word times are offset to the original timeline.
- In `run_batch`, recordings longer than 30 s go through this path one by
  one.

Chunk boundaries, joined text and word times match the reference on every
long-form validation case: 84 s in 3 pieces, 35.3 s in 2 pieces, and 31 s of
Chinese in 1 piece. On 25 longer recordings (20 LibriSpeech chapters of
2-8.3 min and 5 FLEURS concatenations of 3-5 min), the chunked reference shows
no trend with length: per-recording LibriSpeech WER is 0-5.4% (nano) and
0-5.6% (2B). Decoding each piece on its own at batch 1, which is how the
C++ runs, gives the same text and word times as the reference's padded batch
on all 25. The C++ side of this large-scale comparison was not part of the
release gates.

**No single-pass mode.** Audio longer than 30 s is always split by the
reference's energy chunker; there is no switch to transcribe it in one pass.
A single-pass study on the released checkpoints (the reference with
`feature_extractor.max_audio_clip_s` raised) found single-pass decoding
reliable only up to about 50 s. Beyond that it degenerates: from 64-75 s the
WER is 15-31%, and on 2-8 min recordings it is 56-103% (chunked: 0.3-5.8%),
because the model stops early or loops. The experimental
`TRANSCRIBE_COHERE_V2_NO_CHUNK` switch of the preview port was removed.

## Quantization

Every variant ships BF16 (the checkpoint dtype and the reference dtype), F16,
Q8_0, Q6_K, Q5_K_M and Q4_K_M. Each per-variant page has file sizes and the
per-quant WER. Type layout per preset:

| Preset | Linear weights (attention, FFN, pointwise convs) | FFN `down_proj` | Attention output | Token embedding | Timestamp heads, norms, biases, k>1 convs |
| --- | --- | --- | --- | --- | --- |
| BF16   | BF16 | BF16 | BF16 | BF16 | F32 |
| F16    | F16  | F16  | F16  | F16  | F32 |
| Q8_0   | Q8_0 | Q8_0 | Q8_0 | Q8_0 | F32 |
| Q6_K   | Q6_K | Q6_K | Q6_K | Q6_K | F32 |
| Q5_K_M | Q5_K | **Q6_K** | Q8_0 | Q6_K | F32 |
| Q4_K_M | Q4_K | **Q5_K** | Q8_0 | Q6_K | F32 |

**The `down_proj` bump.** The SwiGLU down projections of every encoder and
decoder layer go one quant step above the rest of the linears in the `_M`
presets. The rule is scoped to `general.architecture = cohere_v2` (see
[quantization](../tools/quantization.md#per-family-policy-overrides)). Cohere
identified `down_proj` as the most quantization-sensitive weight. On the 2B,
measured on FLEURS (6 languages x 200 utterances: de, es, fr, ar WER; ja, zh
CER), Q4_K_M without the bump loses 0.18 pp against BF16 (macro average,
95% CI +0.04 to +0.37). With the bump the loss is gone (-0.005 pp, CI -0.09
to +0.08). On English read speech the bump is neutral for both variants. It
costs about 4-5% in file size (Q4_K_M +4.6%, Q5_K_M +4.1% on the 2B).

**F16** matches BF16 exactly except for weights in the f16 subnormal range
(|w| < 6.1e-5, about 1% of values), which lose bits. In practice F16
produced the same transcripts and word times as BF16 on every check.

**Timestamp heads stay F32 in every preset.** The 2B's CTC logits reach about
77,000, beyond the f16 range, and a lower-precision boundary head moves word
boundaries. Word times are more sensitive to quantization than text, because
the encoder layers that feed the heads are quantized. Most words move by at
most a few hundredths of a second. On a few clips, though, single words land
more than 1 s away: on one Vietnamese clip the nano at Q8_0, Q5_K_M and
Q4_K_M places one word 1.2-1.9 s late, because the alignment takes the next
low-energy valley. BF16 on CPU reproduces the reference's word times exactly.
Text accuracy is not affected: every preset is within 0.03 pp of BF16 on
LibriSpeech. Use Q8_0 or better when word timing matters, and BF16 on CPU when
it must match the reference.

## Memory

Peak memory measured with `scripts/bench/memory.py` (default mmap, peak RSS)
on the bench rigs, the Apple M1 and the AMD Ryzen 7 PRO 4750U. Each range runs
from an 11 s clip (jfk) to a 306 s clip (dots-full, 9 long-form pieces).
Quantized rows are the final code (2026-11-28); the BF16 rows come from
earlier measurements of the same code path.

| File | Backend | nano | 2B |
| --- | --- | --- | --- |
| Q8_0   | CPU | 0.65-0.97 GB | 2.35-2.65 GB |
| Q4_K_M | CPU | 0.47-0.78 GB | 1.47-1.78 GB |
| Q8_0 / Q4_K_M | Metal, Vulkan | 90-290 MB RSS | 90-290 MB RSS |
| BF16 / F16 | CPU (promoted to F32) | about 2.8 GB | about 13 GB (9.7 GB under an 11 GB memory limit) |
| BF16 | Metal (`--no-mmap`, footprint) | 1.0-1.2 GB | 4.5 GB |
| BF16 | Vulkan (4750U) | VRAM 0.98 GB | VRAM 1.21 + GTT 3.04 GB |

- **CPU, BF16/F16 files:** the weights are promoted to F32 at load, which is
  the validated parity regime. That costs about 2x the file. On CPU, prefer
  a quantized preset unless you need the reference regime.
- **GPU (Metal, Vulkan):** BF16/F16 weights run natively (no promotion). On
  GPU the weights live in device memory or are read from the mapped file, so
  process RSS stays small. On the 4750U, Vulkan device memory is 587 MB for
  nano Q8_0 on jfk and 2.5 GB (VRAM + GTT) for 2B Q8_0 on dots.
- The scheduler scratch is about 75 MB for an 11 s piece and about 235 MB on
  the 306 s clip, on every backend.
- For context, Cohere's datasheet lists a CPU peak RAM of 1.34 GB (nano) and
  4.74 GB (2B). Its measurement setup is not published.


## Provenance and license

Licensed **Apache-2.0** (Cohere's datasheet).

The GGUFs were converted from Cohere's release checkpoints: the nano from
[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) at revision `f99c597`, and the 2B from
[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) at revision `2562dea`.
The validation reference is Cohere's Transformers implementation
(`cohere_asr_v2`) on the same weights, run in fp32 with dither off.
