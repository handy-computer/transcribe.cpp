# Nemotron Labs Unified ASR 0.6B

<!-- catalog:intro -->
Upstream: [`nvidia/nemotron-labs-unified-asr-0.6b`](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b) at [`023ce90`](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b/commit/023ce90).

Transcribes speech in 25 European languages, with capital letters and punctuation. One model does both: whole recordings offline, and live audio with latency from 2 seconds down to 160 ms. You tell it the language (`--language de`), or let it work it out (`auto`). Recordings of any length work. It does not translate.
<!-- /catalog -->

Other Parakeet models are on the [Parakeet page](parakeet.md).

<!-- catalog:pin -->
Licensed OpenMDW-1.1. Ported from upstream commit [`023ce90`](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b/commit/023ce90), pinned 2026-11-29. Validated against the NeMo 3.1 (stock card recipe) reference at transcribe.cpp commit [`c19938cd`](https://github.com/handy-computer/transcribe.cpp/tree/c19938cd) on 2026-12-03.
<!-- /catalog -->

## What it's for

One model for two jobs in 25 European languages: transcribing whole
recordings offline, and transcribing live audio as it arrives. Output has
capital letters and punctuation, with token- and word-level timestamps.
It is NVIDIA's multilingual follow-up to
[parakeet-unified-en-0.6b](parakeet.md), with the language passed to the
encoder as a prompt.

See NVIDIA's [model card](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b)
for training data, intended use and their own benchmark tables.

## Languages

`bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk`,
as bare codes: `--language de`.

- **`auto`.** Omitting `--language` or passing `--language auto` selects the
  model's language-agnostic prompt. The model picks the language itself; it
  does not report which one it picked (`transcribe_detected_language` stays
  empty).
- **Aliases.** Region forms that NeMo maps to the same prompt as a listed
  code are accepted: `en-US`, `English`, `fr-FR`, `de-DE`, `pt-PT`, `it-IT`,
  and so on.
- **Rejected codes.** The model inherits a 118-entry prompt table from
  nemotron-3.5, but only the prompts for the 25 languages and `auto` were
  trained. Codes that land on an untrained prompt return
  `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE` instead of silently degrading:
  `es-ES`, `en-GB`, `pt-BR` and `fr-CA` among them. Use `es`, `en`, `pt`,
  `fr`.

**Pass the language for Greek, Russian, Bulgarian and Ukrainian.** In `auto`
mode the model sometimes returns nothing for a clip in these languages, or
writes Greek in Latin letters. NeMo does the same; with the language given,
both problems go away.

**Greek scores look worse than the transcripts are.** The tokenizer has no
final sigma (ς), so the model writes "συμβουλέ" for "συμβουλές". Every such
word counts as an error: on FLEURS Greek, ignoring the final sigma would cut
the error rate by about half.

## Download

Use **Q8_0**. It matches the full-size file in every language at under a
third of the size. F16 matches F32. Q6_K and Q5_K_M add a little
error in a few languages. Q4_K_M costs about half a percentage point of
word error rate on average across the 25 FLEURS languages (worst in
Lithuanian, Hungarian, Latvian and Slovenian); on English it costs nothing.
<!-- PENDING owner sign-off: Q4_K_M quant review (FLEURS mean +0.45 pp vs NeMo;
     reports/porting/parakeet/nemotron-labs-unified-asr-0.6b/fleurs-quants.md). -->

<!-- catalog:downloads -->
| Quantization | Download |    Size | WER (LibriSpeech test-clean) |
| --- | --- | ---: | ---: |
| F32          | [nemotron-labs-unified-asr-0.6b-F32.gguf](https://huggingface.co/handy-computer/nemotron-labs-unified-asr-0.6b-gguf/resolve/main/nemotron-labs-unified-asr-0.6b-F32.gguf) | 2.51 GB | 1.70% |
| F16          | [nemotron-labs-unified-asr-0.6b-F16.gguf](https://huggingface.co/handy-computer/nemotron-labs-unified-asr-0.6b-gguf/resolve/main/nemotron-labs-unified-asr-0.6b-F16.gguf) | 1.26 GB | 1.70% |
| Q8_0         | [nemotron-labs-unified-asr-0.6b-Q8_0.gguf](https://huggingface.co/handy-computer/nemotron-labs-unified-asr-0.6b-gguf/resolve/main/nemotron-labs-unified-asr-0.6b-Q8_0.gguf) |  740 MB | 1.69% |
| Q6_K         | [nemotron-labs-unified-asr-0.6b-Q6_K.gguf](https://huggingface.co/handy-computer/nemotron-labs-unified-asr-0.6b-gguf/resolve/main/nemotron-labs-unified-asr-0.6b-Q6_K.gguf) |  611 MB | 1.70% |
| Q5_K_M       | [nemotron-labs-unified-asr-0.6b-Q5_K_M.gguf](https://huggingface.co/handy-computer/nemotron-labs-unified-asr-0.6b-gguf/resolve/main/nemotron-labs-unified-asr-0.6b-Q5_K_M.gguf) |  549 MB | 1.71% |
| Q4_K_M       | [nemotron-labs-unified-asr-0.6b-Q4_K_M.gguf](https://huggingface.co/handy-computer/nemotron-labs-unified-asr-0.6b-gguf/resolve/main/nemotron-labs-unified-asr-0.6b-Q4_K_M.gguf) |  485 MB | 1.69% |
<!-- /catalog -->

<!-- catalog:recipe -->
WER on the full LibriSpeech test-clean split (2,620 utterances), batch size 8, timestamps none, language hint `en`, decoded on cuda. Measured at transcribe.cpp `88401d9c`.
<!-- /catalog -->

<!-- catalog:prose field=wer.notes -->
WER is the share of words the model gets wrong. Lower is better. NVIDIA's own
NeMo code scores 1.70% on the same LibriSpeech audio with this scorer; this port
matches it. NVIDIA's card reports 1.38% because it counts joined and split
compounds ("breakwater" vs "break water") as correct. On FLEURS the full-size
file matches NeMo in all 25 languages. Greek looks worse than it is: the model
cannot write the final sigma (ς), so every Greek word ending in it counts as wrong.
<!-- /catalog -->

Accuracy on FLEURS, a test set of read speech, with the language given:

<!-- catalog:accuracy -->
**FLEURS test**

| Language | Metric |   Q8_0 |
| --- | --- | ---: |
| bg       | WER    | 11.60% |
| cs       | WER    | 11.63% |
| da       | WER    | 17.89% |
| de       | WER    |  5.32% |
| el       | WER    | 29.03% |
| en       | WER    |  4.74% |
| es       | WER    |  3.39% |
| et       | WER    | 16.59% |
| fi       | WER    | 12.47% |
| fr       | WER    |  6.21% |
| hr       | WER    | 10.44% |
| hu       | WER    | 16.94% |
| it       | WER    |  3.28% |
| lt       | WER    | 19.96% |
| lv       | WER    | 21.09% |
| mt       | WER    | 18.28% |
| nl       | WER    |  7.75% |
| pl       | WER    |  7.24% |
| pt       | WER    |  4.84% |
| ro       | WER    | 10.68% |
| ru       | WER    |  7.15% |
| sk       | WER    |  9.79% |
| sl       | WER    | 22.63% |
| sv       | WER    | 15.02% |
| uk       | WER    |  9.31% |
<!-- /catalog -->

## Quick start

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf \
  --language fr --timestamps word \
  samples/fleurs-fr.wav
```

If your audio is not already 16 kHz mono WAV, convert it first:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

## Live audio (streaming)

The streaming mode feeds the encoder a window of past audio (left context),
the new chunk, and a little future audio (right context), and commits the
chunk's text once the right context has arrived. Latency is chunk + right
context. NVIDIA's card lists these settings:

| Left | Chunk | Right | Latency |
| ---: | ---: | ---: | ---: |
| 5.6 s | 1.04 s | 1.04 s | 2.08 s (default) |
| 5.6 s | 0.56 s | 0.56 s | 1.12 s |
| 5.6 s | 0.16 s | 0.40 s | 0.56 s |
| 5.6 s | 0.08 s | 0.24 s | 0.32 s |
| 5.6 s | 0.08 s | 0.16 s | 0.24 s |
| 5.6 s | 0.08 s | 0.08 s | 0.16 s |

Pick a row with `--stream-buf-left-ms`, `--stream-buf-chunk-ms` and
`--stream-buf-right-ms` (`--stream-chunk-ms` sets how much audio the CLI
feeds per call):

```bash
build/bin/transcribe-cli \
  -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf \
  --language fr --stream-chunk-ms 500 \
  --stream-buf-left-ms 5600 --stream-buf-chunk-ms 560 --stream-buf-right-ms 560 \
  samples/fleurs-fr.wav
```

Any value that is a multiple of 80 ms works (chunk at least 80 ms). The
model was trained on a menu of left 5.6 s, chunk 0.08 / 0.16 / 0.56 /
1.04 s and right 0 / 0.08 / 0.16 / 0.24 / 0.32 / 0.56 / 1.04 s; values off
that menu (such as the card's own 0.40 s right context) run and log an INFO
line. The library API takes the same three values through
`transcribe_parakeet_buffered_stream_ext`.

Pass the language when streaming at low latency. In the first chunks there
is too little speech for `auto` to tell the language, and early words can
come out in the wrong one.

## Long recordings

Offline, clips up to 2 minutes use full attention over the whole clip, as
NeMo does. Longer clips switch to a sliding `[256, 256]` window (about ±20 s
of context), which NeMo also uses for long audio and which is as accurate
there, while keeping time and memory linear in length. Set
`TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S=<seconds>` to move the switch
point (`0` windows every clip longer than 20.5 s). Streaming is unaffected.

## Speed

### Apple M4 Max

<!-- catalog:perf machine=m4-max -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |             Q8_0 |           Q4_K_M |
| ------- | ------------ | ---------------: | ---------------: |
| Metal   | jfk (11.0s)  |  56 ms (195.67×) |  57 ms (192.09×) |
| Metal   | dots (35.3s) | 164 ms (215.20×) | 167 ms (211.11×) |
| CPU     | jfk (11.0s)  |  216 ms (50.82×) |  269 ms (40.83×) |
| CPU     | dots (35.3s) |  729 ms (48.50×) |  913 ms (38.69×) |

Apple M4 Max: transcribe.cpp `049e0c13` on 2026-12-03.
<!-- /catalog -->

### AMD Ryzen 7 PRO 4750U

<!-- catalog:perf machine=ryzen-4750u -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Vulkan  | jfk (11.0s)  | 456 ms (24.10×) | 483 ms (22.76×) |
| Vulkan  | dots (35.3s) | 1.49 s (23.64×) | 1.55 s (22.79×) |
| CPU     | jfk (11.0s)  | 787 ms (13.98×) | 704 ms (15.62×) |
| CPU     | dots (35.3s) | 2.94 s (12.04×) | 2.45 s (14.40×) |

AMD Ryzen 7 PRO 4750U (Radeon RADV RENOIR): transcribe.cpp `205af375` on 2026-12-03.
<!-- /catalog -->

### Apple M1

No base Apple M4 was available, so these Apple M1 numbers stand in for it.

<!-- catalog:perf machine=m1 -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Metal   | jfk (11.0s)  | 304 ms (36.15×) | 328 ms (33.49×) |
| Metal   | dots (35.3s) | 1.05 s (33.64×) | 1.06 s (33.45×) |
| CPU     | jfk (11.0s)  | 958 ms (11.48×) | 881 ms (12.48×) |
| CPU     | dots (35.3s) | 2.62 s (13.49×) | 2.79 s (12.67×) |

Apple M1 (stand-in for the base Apple M4): transcribe.cpp `c19938cd` on 2026-12-03.
<!-- /catalog -->

To run the benchmark yourself:

```bash
uv run scripts/bench/run.py --profile --models nemotron-labs-unified-asr-0.6b
```

## For developers

This port is checked against NVIDIA's NeMo, layer by layer, with
`scripts/validate.py`, and transcript by transcript on LibriSpeech and on
FLEURS in all 25 languages, with and without the language
([comparison](../../reports/porting/parakeet/nemotron-labs-unified-asr-0.6b/fleurs-nemo-vs-cpp.md)).
Streaming is checked chunk by chunk against NeMo's buffered streaming
script. The [family doc](../porting/families/parakeet.md) has the details.

| Field | Value |
| --- | --- |
| Reference | NeMo (`nvidia/nemotron-labs-unified-asr-0.6b` @ `023ce90`): tensor dumps from the in-tree NeMo 2.8 env (`scripts/envs/parakeet`), transcripts from stock NeMo 3.1 running the card's `transcribe(..., target_lang=...)` recipe (`scripts/envs/parakeet-nemo31`) |
| Dump script | `scripts/dump_reference_parakeet_nemo.py` |
| Manifest | `tests/golden/parakeet/nemotron-labs-unified-asr-0.6b.manifest.json` |
| Tolerances | `tests/tolerances/nemotron-labs-unified-asr-0.6b.json` |

Convert the original model, quantize it, and validate:

```bash
hf download nvidia/nemotron-labs-unified-asr-0.6b nemotron-labs-unified-asr-0.6b.nemo \
  --revision 023ce907267a09a308a5cb69239447cb3d0c1597 \
  --local-dir ./upstream-nemotron-labs-unified-asr-0.6b

uv run --project scripts/envs/parakeet scripts/convert-parakeet.py \
  nvidia/nemotron-labs-unified-asr-0.6b \
  --revision 023ce907267a09a308a5cb69239447cb3d0c1597

build/bin/transcribe-quantize \
  models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf \
  models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf \
  --quant Q8_0

uv run scripts/validate.py all --family parakeet --variant nemotron-labs-unified-asr-0.6b \
  --model ./upstream-nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b.nemo \
  --gguf models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf
```

Pass the downloaded `.nemo` with `--model`: a bare repo id resolves the
default branch and is not pinned to the validated revision.
