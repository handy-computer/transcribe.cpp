# GigaAM

ai-sage's [`ai-sage/GigaAM-v3`](https://huggingface.co/ai-sage/GigaAM-v3)
family ported to transcribe.cpp. Russian-only ASR built around a shared
16-layer Conformer encoder (768-d, 16 heads, rotary positional
embeddings), paired with one of two decoder heads (RNN-T or CTC) and
trained either end-to-end on cased+punctuated text or on
lowercased no-punctuation text with a 33-entry character vocabulary.
The four shipped variants are the four cells of that 2×2.

A fifth variant, `gigaam-multilingual-large-ctc`, comes from
[`ai-sage/GigaAM-Multilingual`](https://huggingface.co/ai-sage/GigaAM-Multilingual),
transcribes five languages, and is not published yet; see
[GigaAM Multilingual Large CTC](#gigaam-multilingual-large-ctc).

A sixth, `gigaam-v4-e2e-rnnt`, comes from
[`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4): Russian and
English, cased and punctuated, with a new encoder (Zapformer). See
[GigaAM-v4 E2E RNN-T](#gigaam-v4-e2e-rnnt).

A seventh, `gigaam-multilingual-v2-e2e-rnnt`, comes from
[`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2):
21 languages, cased and punctuated, on a larger Zapformer encoder with an
optional language hint. See
[GigaAM Multilingual-v2 E2E RNN-T](#gigaam-multilingual-v2-e2e-rnn-t).

For the architecture deep-dive, validation contract, and porting notes,
see the family doc at
[`docs/porting/families/gigaam.md`](../porting/families/gigaam.md).

## Choosing a variant

- **Cased + punctuated Russian, best accuracy.** `gigaam-v3-e2e-rnnt`
  — RNN-T head trained end-to-end with a 1024-piece SentencePiece
  vocab.
- **Cased + punctuated Russian, fastest decode.** `gigaam-v3-e2e-ctc`
  — same Conformer encoder and training data as `e2e-rnnt`, but a more
  compact 256-piece SentencePiece vocab, with single-pass CTC alignment
  instead of the transducer loop.
- **Lowercased no-punct (charwise output).** `gigaam-v3-rnnt` and
  `gigaam-v3-ctc` — 33-entry character vocabulary (space + а–я),
  output is normalized for downstream ASR scoring pipelines that expect
  this convention. Higher raw WER than the e2e variants because errors
  on case/punctuation are no longer absorbed by tokenization.
- **Cased + punctuated Russian and English.** `gigaam-v4-e2e-rnnt` —
  GigaAM-v4's Zapformer encoder with the v3 RNN-T head shape; lower WER on
  FLEURS Russian than `gigaam-v3-e2e-rnnt` (see the
  [model page](gigaam-v4-e2e-rnnt.md#download)).
- **Cased + punctuated text in 21 languages.**
  `gigaam-multilingual-v2-e2e-rnnt` — the best GigaAM model on FLEURS
  Russian and English, at about three times the size and compute of
  `gigaam-v4-e2e-rnnt` (see the
  [model page](gigaam-multilingual-v2-e2e-rnnt.md#download)).
- **Russian, English, Kazakh, Kyrgyz, or Uzbek.**
  `gigaam-multilingual-large-ctc` — lowercase charwise output with no
  punctuation. No pre-built GGUF; convert it yourself, see
  [GigaAM Multilingual Large CTC](#gigaam-multilingual-large-ctc).
- The encoder is structurally identical across the four v3 variants but
  the weights are per-variant fine-tuned — you cannot swap heads at
  runtime.

## All variants

WER is on FLEURS Russian (`fleurs-ru`) for the **Q8_0** preset,
measured by transcribe.cpp's WER pipeline. `gigaam-v4-e2e-rnnt` and
`gigaam-multilingual-v2-e2e-rnnt` also transcribe English, so their rows
are LibriSpeech test-clean, which is measured at every quant. Their FLEURS
WER is on their pages. See each per-variant doc for the full quant matrix.

<!-- catalog:family variants=gigaam-v3-e2e-rnnt,gigaam-v3-e2e-ctc,gigaam-v3-rnnt,gigaam-v3-ctc,gigaam-v4-e2e-rnnt,gigaam-multilingual-v2-e2e-rnnt -->
| Variant                           | Params | Languages    | Q8_0 size | Benchmark                    |  Q8_0 | Capabilities     | Doc |
| --- | ---: | --- | ---: | --- | ---: | --- | --- |
| `gigaam-v3-e2e-rnnt`              |   223M | ru           |    274 MB | FLEURS ru (WER)              | 5.35% | token timestamps | [gigaam-v3-e2e-rnnt.md](gigaam-v3-e2e-rnnt.md) |
| `gigaam-v3-e2e-ctc`               |   221M | ru           |    272 MB | FLEURS ru (WER)              | 5.53% | token timestamps | [gigaam-v3-e2e-ctc.md](gigaam-v3-e2e-ctc.md) |
| `gigaam-v3-rnnt`                  |   222M | ru           |    273 MB | FLEURS ru (WER)              | 8.07% | token timestamps | [gigaam-v3-rnnt.md](gigaam-v3-rnnt.md) |
| `gigaam-v3-ctc`                   |   221M | ru           |    272 MB | FLEURS ru (WER)              | 8.42% | token timestamps | [gigaam-v3-ctc.md](gigaam-v3-ctc.md) |
| `gigaam-v4-e2e-rnnt`              |   239M | ru, en       |    255 MB | LibriSpeech test-clean (WER) | 2.05% | token timestamps | [gigaam-v4-e2e-rnnt.md](gigaam-v4-e2e-rnnt.md) |
| `gigaam-multilingual-v2-e2e-rnnt` |   776M | 21 languages |    828 MB | LibriSpeech test-clean (WER) | 1.96% | token timestamps | [gigaam-multilingual-v2-e2e-rnnt.md](gigaam-multilingual-v2-e2e-rnnt.md) |
<!-- /catalog -->

Pre-built GGUFs for every v3 variant, `gigaam-v4-e2e-rnnt`,
`gigaam-multilingual-v2-e2e-rnnt`, and every quant are hosted under
[`handy-computer` on Hugging Face](https://huggingface.co/handy-computer);
each per-variant doc has direct download links.

## GigaAM Multilingual Large CTC

`gigaam-multilingual-large-ctc` is the `large_ctc` branch of
[`ai-sage/GigaAM-Multilingual`](https://huggingface.co/ai-sage/GigaAM-Multilingual).
It transcribes Russian, English, Kazakh, Kyrgyz, and Uzbek into lowercase
text with no punctuation. The encoder has 24 layers at d_model=1024, larger
than the v3 encoder, and the CTC head decodes a 70-character vocabulary.

The variant is not in the table above: no GGUF is published, and its WER
and benchmarks have not been measured. Conversion and numerical validation
at F32 pass; the [family doc](../porting/families/gigaam.md#gigaam-multilingual-large-ctc)
has the validation results.

Convert, quantize, and run:

```bash
uv run --project scripts/envs/gigaam \
  scripts/convert-gigaam.py ai-sage/GigaAM-Multilingual \
  --repo-id gigaam-multilingual-large-ctc

build/bin/transcribe-quantize \
  models/gigaam-multilingual-large-ctc/gigaam-multilingual-large-ctc-F32.gguf \
  models/gigaam-multilingual-large-ctc/gigaam-multilingual-large-ctc-Q8_0.gguf \
  --quant Q8_0

build/bin/transcribe-cli \
  -m models/gigaam-multilingual-large-ctc/gigaam-multilingual-large-ctc-Q8_0.gguf \
  samples/fleurs-en.wav
```

The converter downloads a 2.3 GB snapshot at the commit pinned in
`scripts/lib/gigaam_hf.py` and writes a 2.3 GB (2341378624 bytes) F32 GGUF.
It accepts only the repo id `ai-sage/GigaAM-Multilingual`, not a local
directory.

The model takes no language input. `--language` accepts `ru`, `en`, `kk`,
`ky`, and `uz` and leaves the transcript unchanged; any other code fails
with `run: unsupported language`. On the clips checked with Metal, Q5_K_M
and larger quantizations match the reference transcript; Q4_K_M changes one
letter on one Kazakh clip.

## GigaAM-v4 E2E RNN-T

`gigaam-v4-e2e-rnnt` is the `e2e` head of
[`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4). It
transcribes Russian and English into cased, punctuated text. GigaAM-v4
replaces the v3 Conformer with a Zapformer encoder (three stages of 4, 11
and 4 layers, the middle one at half the frame rate); the RNN-T head and
the mel frontend have the v3 shape. The checkpoint's second head, `raw`
(lowercase, no punctuation), converts with `--head raw` but has not been
validated.

Downloads, WER, speed and the reproduction commands are on the
[model page](gigaam-v4-e2e-rnnt.md). The
[family doc](../porting/families/gigaam.md#gigaam-v4-e2e-rnnt) has the
validation results.

### Streaming

A v4 GGUF that carries the checkpoint's `cfg.streaming` block supports
native streaming through `transcribe_stream_begin`,
`transcribe_stream_feed` and `transcribe_stream_finalize` (16 kHz mono
float32 PCM). The converter writes that block; GGUFs converted before it
existed, and every v3 variant, stay offline.

The encoder follows the reference's stateful stream: audio is processed in
chunks of the checkpoint's future context (160, 320 or 640 ms; the runtime
uses the smallest preset by default), each frame attends to the last 32 frames of the
left context, and the attention, convolution and RNN-T decoder states are
carried across chunks. Text grows as chunks are decoded. With the default policy
(`TRANSCRIBE_STREAM_COMMIT_AUTO`), `committed_text` grows only with the
stable prefix, the part that has stopped changing between feeds. Set
`TRANSCRIBE_STREAM_COMMIT_ON_FINALIZE` to hold the whole transcript back
until finalize.

The model caches hold the left context plus one chunk, so they stay the
same size for any stream length. The transcript is the only state that
grows. Audio shorter than one chunk is emitted by `finalize`.

The streamed transcript matches the reference `GigaAMStreaming` at all
three presets on the sample audio used for the port's validation.

Which text to show: greedy RNN-T streaming never revises a token, so
`full_text` (`transcribe_full_text`, Rust `StreamText::full`) only grows and
is the reference's concatenated per-packet output. `committed_text` is
derived from it by the commit policy; GigaAM has no native commit rule, so
`TRANSCRIBE_STREAM_COMMIT_AUTO` uses generic text agreement and
`committed_text` trails `full_text` by a few feeds. A live caption should
show `full_text`.

#### Multilingual-v2

A `gigaam-multilingual-v2-e2e-rnnt` GGUF streams through the same API when
the converter marked it streamable. The chunked encoder then uses the
model's SwishR/SwishL activations, applies the language FiLM after every
fourth layer and the late language fusion after the final norm, exactly as
the offline graph does, and decodes with the checkpoint's
`max_symbols_per_step` (3). The language comes from `run_params.language`
at `transcribe_stream_begin` and holds for the whole stream: a code
(`nl`), `auto` (or no hint) for the model's language-agnostic slot, or a
`-`-joined mix such as `ru-en` (equal weights; `kz` is an alias of `kk`),
as the reference's `LanguageEmbedding` parses it. The same hints work for
offline runs.

The default preset of a Multilingual-v2 GGUF is 640 ms
(`stt.gigaam.streaming.default_context_ms`; `TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS`
selects another). It is the most accurate preset, and on a laptop CPU
(Ryzen AI 9 365, 6 threads, Q4_K_M) a 640 ms chunk computes in about 60 ms
(RTF about 0.1 with 100 ms packets in real time), the first text appears
about 0.5 s after the first recognized word starts and the final text
about 0.1 s after the last packet.

Tests and tools:

- `transcribe_gigaam_ml2_stream_tiny` (always built) streams a tiny
  random-weight Multilingual-v2 model (`tests/fixtures/gigaam_ml2_tiny`)
  and pins tokens, frames and per-packet text at 160, 320 and 640 ms against
  the reference.
- `transcribe_gigaam_ml2_stream_real_smoke` (real-model tests, needs
  `TRANSCRIBE_GIGAAM_MULTILINGUAL_V2_GGUF` = an F32 GGUF) checks the final
  text on `samples/jfk.wav`; with `TRANSCRIBE_GIGAAM_ML2_STREAM_CASES` it
  takes a case file from `scripts/gigaam_ml2_stream_cases.py`, written from
  the output of the PyTorch oracle `scripts/gigaam_ml2_stream_reference.py`,
  and also pins tokens, frames and the text after every packet.
- `tools/transcribe-stream-bench` measures per-chunk compute, RTF, first
  partial and final latency, memory and CPU time of a stream, paced in real
  time or back to back; `scripts/gigaam_ml2_stream_wer.py` scores its output
  against ground truth and against the F32 reference.

## GigaAM Multilingual-v2 E2E RNN-T

`gigaam-multilingual-v2-e2e-rnnt` is the `e2e` head of
[`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2).
It transcribes 21 languages into cased, punctuated text, from Russian and
English to Kazakh, Georgian and Tatar. The encoder is a larger version of
v4's Zapformer, conditioned on a language embedding. Pass `--language kk`
to select a language, or leave it out to let the model choose. On FLEURS
both give the same accuracy. The checkpoint's `raw` head is not
converted. Streaming (160, 320 and 640 ms) is described under
[Streaming](#multilingual-v2).

Downloads, WER, speed and the reproduction commands are on the
[model page](gigaam-multilingual-v2-e2e-rnnt.md). The
[family doc](../porting/families/gigaam.md#multilingual-v2-e2e-rnn-t) has
the validation results.

## Input limits

GigaAM is trained for utterances up to about **25 seconds**. Longer audio is
encoded in overlapping windows of at most 25 s, and the encoder frames are
stitched into one sequence for a single greedy decode. There is no practical
length limit, and the encoder workspace does not grow with input length. Audio
up to 25 s is encoded in one pass. See the [input-length contract](../input-limits.md).

`gigaam-v4-e2e-rnnt` and `gigaam-multilingual-v2-e2e-rnnt` use the same
windows, each starting on an even encoder frame so its half-rate stage groups the same frame pairs as one
pass over the whole clip would.

The runtime applies the same 25 s window to `gigaam-multilingual-large-ctc`.
The port records no training length for this variant, and no clip longer
than 25 s has been compared with the reference.

## Quick start

Pick a variant and run:

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/gigaam-v3-e2e-rnnt/gigaam-v3-e2e-rnnt-Q8_0.gguf \
  samples/jfk.wav
```

The repo doesn't ship the GGUFs — pull them from the corresponding
`handy-computer/<variant>-gguf` repo on Hugging Face, or convert from
the upstream `ai-sage/GigaAM-v3` checkpoint via the per-variant doc's
reproduction section.

## Capabilities

All GigaAM-v3 variants support:

- **Transcription** of 16 kHz mono WAV input, Russian only.
- **Token-level timestamps** at the encoder frame rate (40 ms
  granularity).

What v3 does not support: translation, VAD, speaker diarization, languages
other than Russian, and streaming. v4 adds English and streaming;
translation, VAD and diarization are still out of scope. Long-form input is
windowed internally rather than through upstream's `transcribe_longform`
PyAnnote-VAD chunking. See the family doc for the full runtime contract.

A `gigaam-v4-e2e-rnnt` GGUF converted with the checkpoint's streaming
config runs the reference's stateful encoder and decodes each chunk as it
arrives. See [Streaming](#streaming) below.

`gigaam-multilingual-large-ctc` has the same capabilities and gaps, except
that it transcribes the five languages listed in
[its section](#gigaam-multilingual-large-ctc). `gigaam-v4-e2e-rnnt` has
them too, and transcribes Russian and English.
`gigaam-multilingual-v2-e2e-rnnt` has them too, and transcribes the 21
languages listed in [its section](#gigaam-multilingual-v2-e2e-rnn-t).
