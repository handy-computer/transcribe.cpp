# GigaAM-v4 e2e-RNN-T

<!-- catalog:intro -->
Upstream: [`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) at [`180301a`](https://huggingface.co/ai-sage/GigaAM-v4/commit/180301a).

Offline Russian and English speech-to-text with greedy RNN-T decoding. Zapformer encoder (three stages of 4, 11 and 4 layers, the middle one at half the frame rate) paired with the GigaAM-v3 RNN-T head. Output is cased text with punctuation, decoded from a 1024-piece SentencePiece tokenizer. Not a streaming model and does not translate. Audio past the 25 s training window is encoded in overlapping windows.
<!-- /catalog -->

## What it's for

Offline Russian and English speech-to-text with greedy RNN-T decoding.
Output is cased text with punctuation from a 1024-piece SentencePiece
tokenizer. The model takes no language input; it transcribes either
language as spoken.

GigaAM-v4 replaces the v3 Conformer with a Zapformer encoder: a
convolutional frontend, then three stages of 4, 11 and 4 layers, the
middle one at half the frame rate. The RNN-T head and the mel frontend
have the v3 shape. The upstream checkpoint also has a `raw` head
(lowercase, no punctuation); it is not published here.

Decoder is greedy; no language model, no beam search. Audio longer than
the 25 s training window is encoded in overlapping windows (see
[Input limits](gigaam.md#input-limits)); upstream's VAD-based long-form
path is not ported. Token-level timestamps are emitted at the encoder
frame rate (40 ms granularity); word- and segment-level timestamps are
out of scope. Batches run one utterance at a time: a packed batch was
no faster.

Use Q8_0. On FLEURS at batch 1, Q8_0 matches F32 within 0.02 pp in both
languages; Q4_K_M loses about 0.3 pp on English and 0.1 pp on Russian
(per-quant table in the
[family doc](../porting/families/gigaam.md#gigaam-v4-e2e-rnnt)).

Other GigaAM variants are listed in the [family page](gigaam.md). See
ai-sage's [model card](https://huggingface.co/ai-sage/GigaAM-v4) for
training data, intended use, and upstream evaluation methodology.

<!-- catalog:pin -->
Licensed MIT. Ported from upstream commit [`180301a`](https://huggingface.co/ai-sage/GigaAM-v4/commit/180301a), pinned 2026-11-29. Validated against the upstream `modeling_gigaam.py` reference at transcribe.cpp commit [`67a5bc43`](https://github.com/handy-computer/transcribe.cpp/tree/67a5bc43) on 2026-12-03.
<!-- /catalog -->

## Download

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
Greedy decoding, no external LM. Batches decode one utterance at a time, so the
batch size does not change the transcript. The PyTorch reference (the upstream
`modeling_gigaam.py`, F32 on CPU, whole-clip decode) scores 2.04% on the same
manifest. F32 is 6 words worse: 24 of the 25 utterances that differ are longer than
25 s, where transcribe.cpp decodes in windows. ai-sage does not publish a
LibriSpeech test-clean WER; its English figure is an average over seven Open ASR
sets and is not comparable.
<!-- /catalog -->

<!-- catalog:accuracy -->
**FLEURS test**

| Language | Metric |  Q8_0 |
| --- | --- | ---: |
| en       | WER    | 4.92% |
| ru       | WER    | 4.36% |
<!-- /catalog -->

## Quick Start

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-Q8_0.gguf \
  samples/ru.wav
```

If your audio is not already 16 kHz mono WAV, convert it first:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

## Performance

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

The base Apple M4 was not available when this variant was published.
These Apple M1 numbers stand in for it.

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

Benchmark reproduction:

```bash
uv run scripts/bench/run.py --profile --models gigaam-v4-e2e-rnnt
```

## Numerical Validation

transcribe.cpp is validated tensor-by-tensor against the upstream
`modeling_gigaam.py` on `samples/ru.wav` and `samples/fleurs-en.wav` via
`scripts/validate.py`, with its own tolerance file. The
[family doc](../porting/families/gigaam.md#gigaam-v4-e2e-rnnt) has the
conversion notes and the per-stage results.

| Field | Value |
| --- | --- |
| Reference | `modeling_gigaam.py` from `ai-sage/GigaAM-v4` @ `180301a`, built in F32 on CPU by `scripts/lib/gigaam_v4_hf.py` |
| Dump script | `scripts/dump_reference_gigaam_v4_hf.py` |
| Manifest | `tests/golden/gigaam/gigaam-v4-e2e-rnnt.manifest.json` |
| Tolerances | `tests/tolerances/gigaam-v4.json` |
| Command | `uv run scripts/validate.py all --family gigaam --variant gigaam-v4-e2e-rnnt` |

## Reproduction

### Convert

```bash
uv run --project scripts/envs/gigaam-v4 \
  scripts/convert-gigaam-v4.py ai-sage/GigaAM-v4
```

### Quantize

```bash
build/bin/transcribe-quantize \
  models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-F32.gguf \
  models/gigaam-v4-e2e-rnnt/gigaam-v4-e2e-rnnt-Q8_0.gguf \
  --quant Q8_0
```

### Validate

```bash
uv run scripts/validate.py all --family gigaam --variant gigaam-v4-e2e-rnnt
```
