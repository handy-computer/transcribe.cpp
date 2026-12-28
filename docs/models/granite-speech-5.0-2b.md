# Granite Speech 5.0-2b

Upstream: [`ibm-granite/granite-speech-5.0-2b`](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) at [`cf467f6`](https://huggingface.co/ibm-granite/granite-speech-5.0-2b/commit/cf467f6).

Offline multilingual speech-to-text. IBM Granite Speech 5.0-2b is the same
audio-LLM stack as 4.1-2b — Conformer encoder with block-local Shaw attention,
BLIP-2 Q-Former projector, Granite-4.0-1b-base autoregressive decoder — with a
YaRN-extended decoder context (16,384 positions instead of 4,096) and the
`tokenizer.json` pretokenizer flavor (`llama-bpe`) instead of the 4.x
`GPT2Tokenizer` split. It transcribes English, French, German, Spanish,
Portuguese, and Japanese and translates between English and each of those five
other languages in either direction, plus English-to-Italian and
English-to-Mandarin.

## What it's for

Offline multilingual speech-to-text covering English plus French, German,
Spanish, Portuguese, and Japanese. Takes a 16 kHz mono WAV and produces a
transcript with IBM's punctuation and casing conventions.

Translation pairs: English ↔ French, English ↔ German, English ↔ Spanish,
English ↔ Portuguese, English ↔ Japanese, plus English-to-Italian and
English-to-Mandarin. Always via English — there is no direct fr↔de, fr↔es,
etc. Pass the target language as a BCP-47 code via `--translate
--target-language <code>`; the source language is inferred from the audio.

**Prompting:** keyword biasing (`--vocabulary`) as IBM's `Keywords:` list, on
transcription and translation. The 5.0 card increases the supported list to
2,000 entries; the runtime fits whatever the context budget allows and drops
the rest. As for 4.1, the list is appended to the punctuated-ASR instruction;
IBM's card uses a shorter one (`transcribe the speech to text. Keywords: ...`).
In our runs, output with a keyword list came back without punctuation.

See IBM's [model card](https://huggingface.co/ibm-granite/granite-speech-5.0-2b)
for training data, intended use, and upstream evaluation methodology.

Licensed Apache-2.0. Ported from upstream commit
[`cf467f6`](https://huggingface.co/ibm-granite/granite-speech-5.0-2b/commit/cf467f6).

## Download

Pre-built GGUFs are not published yet. Convert the upstream checkpoint with
the reproduction recipe below; the canonical `handy-computer` upload follows
the usual publication gates (quant matrix, benchmarks, HF card).

## Quick Start

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/granite-speech-5.0-2b/granite-speech-5.0-2b-Q8_0.gguf \
  samples/jfk.wav
```

If your audio is not already 16 kHz mono WAV, convert it first:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

Translation:

```bash
build/bin/transcribe-cli \
  -m models/granite-speech-5.0-2b/granite-speech-5.0-2b-Q8_0.gguf \
  --translate --target-language de \
  samples/jfk.wav
```

Keyword biasing:

```bash
build/bin/transcribe-cli \
  -m models/granite-speech-5.0-2b/granite-speech-5.0-2b-Q8_0.gguf \
  --vocabulary "MacArdle, Keogh" \
  input.wav
```

## Input limits

The decoder context is 16,384 tokens (YaRN, factor 4 over the 4,096-token
pretrained window). Audio tokens run at ~10 Hz, which caps the input of one call
at about 26.8 minutes (`transcribe_capabilities::max_audio_ms` = 1,606,200);
audio that does not fit is rejected with `TRANSCRIBE_ERR_INPUT_TOO_LONG`.

**This is an input cap, not a usable transcript length.** The transcript shares
the same context, so near the cap there is no room left for it and the run ends
with `TRANSCRIBE_ERR_OUTPUT_TRUNCATED`. Quality degrades much earlier: on clips
of 306 s and 550 s the model omits, invents and repeats text, in the
transformers reference as well as here. IBM recommends segments of up to about
2 minutes. Split longer recordings, for example with VAD.

Memory at the limit, in addition to the weights:

- F16 KV cache: 1,280 MiB (4 KV heads x 128 x 40 layers x 16,384 positions x
  2 bytes, for K and V).
- [T, T] F16 attention mask of the prefill: ~520 MB at T = 16,128.
- Activations.

## Capabilities

| Capability                  | Status |
|-----------------------------|--------|
| Transcribe (English)        | Yes    |
| Transcribe (fr/de/es/pt/ja) | Yes    |
| Translate (en↔ASR, en→it/zh) | Yes (`--translate --target-language <bcp47>`) |
| Keyword biasing             | Yes (`--vocabulary`, up to IBM's 2,000-term list; terms that do not fit the context are dropped) |
| Word-level timestamps       | No (use the `granite-speech-4.1-2b-plus` variant) |
| Speaker diarization         | No (use the `granite-speech-4.1-2b-plus` variant) |
| Language-ID prompting       | No (upstream 5.0 supports it via prompt; not exposed in v1 of transcribe.cpp) |

## Numerical Validation

Against transformers 5.8.1 on `samples/jfk.wav` (CPU, BF16 weights): 15/15
tensors within tolerance, token embeddings exact, transcript exact. Four
`max_abs` budgets are wider than in the shared `granite.json` because of BF16
rounding in the reference; the measurements are in
[`tests/tolerances/granite-speech-5.0-2b.json`](https://github.com/handy-computer/transcribe.cpp/blob/main/tests/tolerances/granite-speech-5.0-2b.json).

WER on the full LibriSpeech test-clean split (2,620 utterances, CUDA, Whisper
`EnglishTextNormalizer`):

| Run | WER | 95% CI | Transcripts differing from the reference |
| --- | ---: | --- | ---: |
| transformers 5.8.1, BF16, batch size 1 | 1.30% | 1.17-1.43% | - |
| transcribe.cpp BF16, batch size 1 | 1.31% | 1.18-1.44% | 168 of 2,620 (16 after normalization) |
| transcribe.cpp BF16, batch size 8 | 1.31% | 1.17-1.44% | 169 of 2,620 (17 after normalization) |

Q8_0 has only been run on the first 128 utterances (batch size 1, CUDA):

| Run | WER | 95% CI | Transcripts differing from the reference |
| --- | ---: | --- | ---: |
| transformers 5.8.1, BF16 | 1.68% | 0.96-2.52% | - |
| transcribe.cpp BF16 | 1.64% | 0.95-2.48% | 9 of 128 (1 after normalization) |
| transcribe.cpp Q8_0 | 1.68% | 0.96-2.52% | 13 of 128 (0 after normalization) |

The 128-utterance subset is a parity check, not a published accuracy figure.

## Reproduction

### Convert

```bash
uv run --project scripts/envs/granite \
  scripts/convert-granite.py ibm-granite/granite-speech-5.0-2b \
  --repo-id ibm-granite/granite-speech-5.0-2b
```

### Quantize

```bash
build/bin/transcribe-quantize \
  models/granite-speech-5.0-2b/granite-speech-5.0-2b-BF16.gguf \
  models/granite-speech-5.0-2b/granite-speech-5.0-2b-Q8_0.gguf \
  --quant Q8_0
```

### Validate

```bash
uv run scripts/validate.py all --family granite --variant granite-speech-5.0-2b
```

### Reproduce WER

```bash
uv run scripts/wer/run.py \
  --model models/granite-speech-5.0-2b/granite-speech-5.0-2b-BF16.gguf \
  --manifest samples/wer/test-clean.manifest.jsonl \
  --out reports/wer/granite-speech-5.0-2b-BF16.test-clean.jsonl
uv run scripts/wer/score.py reports/wer/granite-speech-5.0-2b-BF16.test-clean.jsonl
```
