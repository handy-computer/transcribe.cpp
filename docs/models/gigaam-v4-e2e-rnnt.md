# GigaAM-v4 e2e-RNN-T

<!-- catalog:intro -->
Upstream: [`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) at [`180301a`](https://huggingface.co/ai-sage/GigaAM-v4/commit/180301a).

Turns Russian and English speech into text, with capital letters and punctuation. It runs on your own computer, with no internet connection. On the FLEURS Russian test it makes the fewest errors of the models in transcribe.cpp. Long recordings work: audio longer than 25 seconds is split into overlapping pieces. It does not transcribe live audio as it is spoken, and it does not translate.
<!-- /catalog -->

## What it does

- Transcribes Russian and English. You don't need to say which language
  is spoken.
- Adds capital letters and punctuation.
- Handles long recordings.
- Runs offline on CPU, or on a GPU (Metal, Vulkan, CUDA).

It does not transcribe live audio as it comes in, translate, or give a
time for each word.

Other GigaAM models are listed on the [GigaAM page](gigaam.md). ai-sage's
[model card](https://huggingface.co/ai-sage/GigaAM-v4) describes the
training data.

<!-- catalog:pin -->
Licensed MIT. Ported from upstream commit [`180301a`](https://huggingface.co/ai-sage/GigaAM-v4/commit/180301a), pinned 2026-11-29. Validated against the upstream `modeling_gigaam.py` reference at transcribe.cpp commit [`67a5bc43`](https://github.com/handy-computer/transcribe.cpp/tree/67a5bc43) on 2026-12-03.
<!-- /catalog -->

## Download

Most people should use **Q8_0**. It is as accurate as the full-size file
at a quarter of the size. Q4_K_M is the smallest, but makes more mistakes,
mostly in English. F32 and F16 are full precision, for development.

<!-- catalog:downloads -->
| Quantization | Download |   Size | WER (LibriSpeech test-clean) |
| --- | --- | ---: | ---: |
| F32          | [gigaam-v4-e2e-rnnt-F32.gguf](https://huggingface.co/handy-computer/gigaam-v4-e2e-rnnt-gguf/resolve/main/gigaam-v4-e2e-rnnt-F32.gguf) | 956 MB | 2.05% |
| F16          | [gigaam-v4-e2e-rnnt-F16.gguf](https://huggingface.co/handy-computer/gigaam-v4-e2e-rnnt-gguf/resolve/main/gigaam-v4-e2e-rnnt-F16.gguf) | 479 MB | 2.05% |
| Q8_0         | [gigaam-v4-e2e-rnnt-Q8_0.gguf](https://huggingface.co/handy-computer/gigaam-v4-e2e-rnnt-gguf/resolve/main/gigaam-v4-e2e-rnnt-Q8_0.gguf) | 255 MB | 2.05% |
| Q6_K         | [gigaam-v4-e2e-rnnt-Q6_K.gguf](https://huggingface.co/handy-computer/gigaam-v4-e2e-rnnt-gguf/resolve/main/gigaam-v4-e2e-rnnt-Q6_K.gguf) | 198 MB | 2.04% |
| Q5_K_M       | [gigaam-v4-e2e-rnnt-Q5_K_M.gguf](https://huggingface.co/handy-computer/gigaam-v4-e2e-rnnt-gguf/resolve/main/gigaam-v4-e2e-rnnt-Q5_K_M.gguf) | 172 MB | 2.06% |
| Q4_K_M       | [gigaam-v4-e2e-rnnt-Q4_K_M.gguf](https://huggingface.co/handy-computer/gigaam-v4-e2e-rnnt-gguf/resolve/main/gigaam-v4-e2e-rnnt-Q4_K_M.gguf) | 144 MB | 2.10% |
<!-- /catalog -->

<!-- catalog:recipe -->
WER on the full LibriSpeech test-clean split (2,620 utterances), batch size 8, timestamps none, language hint `en`, decoded on cuda. Measured at transcribe.cpp `65364422`; transcribe.cpp `67a5bc43`.
<!-- /catalog -->

<!-- catalog:prose field=wer.notes -->
WER is the share of words the model gets wrong; lower is better. The original
PyTorch model scores 2.04% on the same audio. This port gets 6 more words wrong
out of about 53,000. Almost all of the differences are on recordings longer than
25 seconds, which transcribe.cpp splits into pieces.
<!-- /catalog -->

Accuracy on FLEURS, a test set of read speech in many languages:

<!-- catalog:accuracy -->
**FLEURS test**

| Language | Metric |  Q8_0 |
| --- | --- | ---: |
| en       | WER    | 4.92% |
| ru       | WER    | 4.36% |
<!-- /catalog -->

## Quick start

Build transcribe.cpp, then transcribe a file:

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-Q8_0.gguf \
  samples/ru.wav
```

The input must be a 16 kHz mono WAV file. To convert other audio:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

## Speed

Time to transcribe two sample clips. The number in parentheses is how
many times faster than real time: 100× means one minute of audio takes
under a second.

### Apple M4 Max

<!-- catalog:perf machine=m4-max -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Metal   | jfk (11.0s)  | 23 ms (485.31×) | 24 ms (463.37×) |
| Metal   | dots (35.3s) | 72 ms (493.71×) | 73 ms (484.68×) |
| CPU     | jfk (11.0s)  | 99 ms (110.79×) | 138 ms (79.45×) |
| CPU     | dots (35.3s) | 375 ms (94.12×) | 517 ms (68.35×) |

Apple M4 Max: transcribe.cpp `1690f288` on 2026-12-02.
<!-- /catalog -->

### AMD Ryzen 7 PRO 4750U

<!-- catalog:perf machine=ryzen-4750u -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Vulkan  | jfk (11.0s)  | 318 ms (34.64×) | 299 ms (36.83×) |
| Vulkan  | dots (35.3s) | 1.06 s (33.48×) | 1.05 s (33.57×) |
| CPU     | jfk (11.0s)  | 375 ms (29.33×) | 346 ms (31.84×) |
| CPU     | dots (35.3s) | 1.45 s (24.36×) | 1.27 s (27.80×) |

AMD Ryzen 7 PRO 4750U (Radeon RADV RENOIR): transcribe.cpp `1690f288` on 2026-12-03.
<!-- /catalog -->

### Apple M1

No base Apple M4 was available, so these Apple M1 numbers stand in for it.

<!-- catalog:perf machine=m1 -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |             Q8_0 |           Q4_K_M |
| ------- | ------------ | ---------------: | ---------------: |
| Metal   | jfk (11.0s)  |  84 ms (131.07×) |  90 ms (121.75×) |
| Metal   | dots (35.3s) | 302 ms (117.12×) | 323 ms (109.49×) |
| CPU     | jfk (11.0s)  |  365 ms (30.14×) |  362 ms (30.39×) |
| CPU     | dots (35.3s) |  1.22 s (29.02×) |  1.34 s (26.40×) |

Apple M1 (stand-in for the base Apple M4): transcribe.cpp `67a5bc43` on 2026-12-03.
<!-- /catalog -->

To run the benchmark yourself:

```bash
uv run scripts/bench/run.py --profile --models gigaam-v4-e2e-rnnt
```

## For developers

This port is checked against the original PyTorch model, layer by layer,
with `scripts/validate.py`. The
[family doc](../porting/families/gigaam.md#gigaam-v4-e2e-rnnt) has the
details.

| Field | Value |
| --- | --- |
| Reference | `modeling_gigaam.py` from `ai-sage/GigaAM-v4` @ `180301a`, built in F32 on CPU by `scripts/lib/gigaam_v4_hf.py` |
| Dump script | `scripts/dump_reference_gigaam_v4_hf.py` |
| Manifest | `tests/golden/gigaam/gigaam-v4-e2e-rnnt.manifest.json` |
| Tolerances | `tests/tolerances/gigaam-v4.json` |

Convert the original model, quantize it, and validate:

```bash
uv run --project scripts/envs/gigaam-v4 \
  scripts/convert-gigaam-v4.py ai-sage/GigaAM-v4

build/bin/transcribe-quantize \
  models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-F32.gguf \
  models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-Q8_0.gguf \
  --quant Q8_0

uv run scripts/validate.py all --family gigaam --variant gigaam-v4-e2e-rnnt
```
