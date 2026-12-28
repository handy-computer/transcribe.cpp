# Granite Speech 4 / 4.1 / 5.0

IBM's [Granite Speech](https://huggingface.co/collections/ibm-granite/granite-speech)
family ported to transcribe.cpp. A Conformer audio encoder with block-local
Shaw attention, a windowed projector, and the Granite-4.0-1b LLM as the
text head. Variants differ in (a) the LLM decoding mode — autoregressive
(AR) versus single-pass non-autoregressive (NAR) editor — and (b) which
extras the head exposes: translation, word-level timestamps, etc.

For the architecture deep-dive, validation contract, and porting notes see
the per-decoder family docs:
[`docs/porting/families/granite.md`](../porting/families/granite.md)
covers the AR variants and
[`docs/porting/families/granite_nar.md`](../porting/families/granite_nar.md)
covers the NAR variant. The split exists because the two share an encoder
but their decoder pipelines are structurally different; from a user
perspective they are one family of GGUFs.

## Choosing a variant

- **Longest context.** `granite-speech-5.0-2b` — the 5.0 generation on the
  same stack, with a YaRN-extended 16,384-token decoder context instead of
  4,096. Same 6 languages, translation, and keyword biasing (up to IBM's
  2,000-term list). IBM still recommends segments of up to ~2 minutes. The
  canonical GGUF is not published yet — see
  [granite-speech-5.0-2b.md](granite-speech-5.0-2b.md).
- **Best WER, slowest decode.** `granite-speech-4.1-2b` — 4.1 generation
  LLM head, autoregressive; 1.31% BF16 / 1.32% Q8_0 WER on LibriSpeech
  test-clean. Improved punctuation and casing over 4.0-1b.
- **Most features.** `granite-speech-4.1-2b-plus` — same 4.1 base plus
  word-level timestamps (parsed from the model's `[T:N]` centisecond markers). Encoder
  concatenates a mid-layer and the final layer (`cat_hidden_layers=[3]`),
  doubling projector K/V width.
- **Fastest, ASR-only.** `granite-speech-4.1-2b-nar` — non-autoregressive
  editor: one forward pass through encoder + projector + bidirectional
  LLM + CTC decode replaces the AR token loop. ~1.5× faster than the AR
  siblings on Metal at Q8_0. No translation, no timestamps. 1.29% WER
  matches the upstream model card exactly.
- **Smallest 4.0-generation model.** `granite-4.0-1b-speech` — the 4.0
  baseline. Same architecture as 4.1-2b. 1.42% BF16 / 1.44% Q8_0 WER on
  LibriSpeech test-clean; covers Japanese in addition to en/fr/de/es/pt —
  as does the base `granite-speech-4.1-2b`. The `granite-speech-4.1-2b-plus`
  and `granite-speech-4.1-2b-nar` variants drop Japanese (en/fr/de/es/pt only).

## All variants

WER is on LibriSpeech test-clean for the **Q8_0** preset, measured by
transcribe.cpp's WER pipeline. See each per-variant doc for the full
quant matrix.

<!-- catalog:family variants=granite-4.0-1b-speech,granite-speech-4.1-2b,granite-speech-4.1-2b-plus,granite-speech-4.1-2b-nar -->
| Variant                      | Params | Languages   | Q8_0 size | Benchmark                    |  Q8_0 | Capabilities             | Doc |
| --- | ---: | --- | ---: | --- | ---: | --- | --- |
| `granite-4.0-1b-speech`      |   2.3B | 6 languages |   2.56 GB | LibriSpeech test-clean (WER) | 1.44% | translate                | [granite-4.0-1b-speech.md](granite-4.0-1b-speech.md) |
| `granite-speech-4.1-2b`      |   2.3B | 6 languages |   2.56 GB | LibriSpeech test-clean (WER) | 1.32% | translate                | [granite-speech-4.1-2b.md](granite-speech-4.1-2b.md) |
| `granite-speech-4.1-2b-plus` |   2.1B | 5 languages |   2.35 GB | LibriSpeech test-clean (WER) | 1.50% | diarize, word timestamps | [granite-speech-4.1-2b-plus.md](granite-speech-4.1-2b-plus.md) |
| `granite-speech-4.1-2b-nar`  |   2.3B | 5 languages |   2.50 GB | LibriSpeech test-clean (WER) | 1.29% | -                        | [granite-speech-4.1-2b-nar.md](granite-speech-4.1-2b-nar.md) |
<!-- /catalog -->

† Parameter counts include the Conformer audio encoder, the projector,
and the Granite-4.0-1b text LM. The "1b" / "2b" in IBM's variant names
refers to the speech-front-end LoRA delta size, not the fused-stack
total.

Pre-built GGUFs for every variant and quant are hosted under
[`handy-computer` on Hugging Face](https://huggingface.co/handy-computer);
each per-variant doc has direct download links.

## Input limits

Every 4.x variant accepts up to about **6 minutes** of 16 kHz mono audio per
call — the Granite-4.0-1b LLM's 4,096-token context is the binding limit.
`granite-speech-5.0-2b` has a 16,384-token context and an input cap of about 26
minutes, but its transcripts degrade
[long before that](granite-speech-5.0-2b.md#input-limits). Longer audio
is rejected up front with `TRANSCRIBE_ERR_INPUT_TOO_LONG` rather than silently
truncated; split it into shorter segments. (The autoregressive variants also
return `TRANSCRIBE_ERR_OUTPUT_TRUNCATED` if a transcript itself runs into the
budget; the NAR editor produces its output in one pass and cannot.) See the
[input-length contract](../input-limits.md).

## Quick start

Pick a variant and run:

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/granite-speech-4.1-2b-nar/granite-speech-4.1-2b-nar-Q8_0.gguf \
  samples/jfk.wav
```

The repo doesn't ship the GGUFs — pull them from the corresponding
`handy-computer/<variant>-gguf` repo on Hugging Face, or convert from
the upstream IBM checkpoint via the per-variant doc's reproduction
section.

## Capabilities

All variants:
- **Transcription** of 16 kHz mono WAV input across the variant's
  supported languages.

Translation (`granite-4.0-1b-speech`, `granite-speech-4.1-2b`,
`granite-speech-5.0-2b`):
- **Translation** between English and each ASR language in either direction
  (en ↔ fr, en ↔ de, en ↔ es, en ↔ pt, en ↔ ja), plus English-to-Italian
  and English-to-Mandarin (`--target-language it` / `zh`). There is no direct
  fr↔de etc. — translation always involves English on one side. Use
  `--translate --target-language <bcp47>`; the source language is inferred
  from the audio. The `-plus` variant is ASR-only and does not translate.

Plus only (`granite-speech-4.1-2b-plus`):
- **Word-level timestamps** via `--timestamps word` — structured per-word
  start/end times, parsed from the model's `[T:N]` centisecond markers.
- **Speaker attribution** via `--diarize` — structured speaker turns parsed
  from `[Speaker N]:` markers. This is a separate prompt task and cannot be
  combined with explicit timestamps.

NAR only (`granite-speech-4.1-2b-nar`):
- **Single-pass non-autoregressive decode** — fastest of the family.

What's not exposed by the v1 transcribe.cpp runtime: real-time streaming, VAD.
Keyword biasing is available on the AR variants via `--vocabulary`. See the
per-variant docs for status.
