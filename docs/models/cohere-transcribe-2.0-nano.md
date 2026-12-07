# Cohere Transcribe 2 Nano

<!-- catalog:intro -->
Upstream: [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) at [`f99c597`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/commit/f99c597).

Offline multilingual speech-to-text in 14 languages (English, French,
German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Chinese,
Japanese, Korean, Vietnamese, Arabic), with word timestamps at 10 ms and a
verbatim or clean transcript style. The small member of Cohere Transcribe
2: a FastConformer-style encoder (24 layers, 768 wide) with a 4-layer GQA
Transformer decoder; a CTC head and a word boundary head on intermediate
encoder layers time the words. Takes a 16 kHz mono WAV; long audio is
chunked internally. Decoding is autoregressive.
<!-- /catalog -->

## What it's for

Offline multilingual speech-to-text in 14 languages (English, French, German,
Italian, Spanish, Portuguese, Greek, Dutch, Polish, Chinese, Japanese, Korean,
Vietnamese, Arabic), with word timestamps at 10 ms resolution and a choice of
verbatim or clean transcripts. This is the small member of the
[Cohere Transcribe 2 family](cohere-v2.md): a 24-layer, 768-wide
FastConformer-style encoder with a 4-layer GQA Transformer decoder. Use it
where memory or latency matters, such as CPU-only machines, laptops and small
GPUs. For the best accuracy, use
[`cohere-transcribe-2.0`](cohere-transcribe-2.0.md).

The family page has the full feature contract:
[languages and auto mode](cohere-v2.md#languages),
[transcript style](cohere-v2.md#transcript-style-verbatim-and-clean),
[word timestamps](cohere-v2.md#word-timestamps),
[long-form audio](cohere-v2.md#long-form-audio),
[quantization](cohere-v2.md#quantization),
and [memory](cohere-v2.md#memory).

<!-- catalog:pin -->
Licensed Apache-2.0. Ported from upstream commit [`f99c597`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/commit/f99c597), pinned 2026-12-07. Validated against the Transformers reference at transcribe.cpp commit [`4a4e08f9`](https://github.com/handy-computer/transcribe.cpp/tree/4a4e08f9) on 2026-12-07.
<!-- /catalog -->

## Input limits

No hard input-length limit: audio longer than 35 s is split internally by the
reference energy chunker into pieces of at most 35 s. Each piece's decode is
capped at 512 tokens (`TRANSCRIBE_ERR_OUTPUT_TRUNCATED` with the partial text
past it). Audio shorter than 20 ms is rejected. See the family page's
[input limits](cohere-v2.md#input-limits) and the
[input-length contract](../input-limits.md).

## Download

<!-- catalog:downloads -->
| Quantization | Download |   Size | WER (LibriSpeech test-clean) |
| --- | --- | ---: | ---: |
| BF16         | [cohere-transcribe-2.0-nano-BF16.gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-BF16.gguf) | 942 MB | 1.60% |
| F16          | [cohere-transcribe-2.0-nano-F16.gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-F16.gguf) | 942 MB | 1.60% |
| Q8_0         | [cohere-transcribe-2.0-nano-Q8_0.gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q8_0.gguf) | 528 MB | 1.59% |
| Q6_K         | [cohere-transcribe-2.0-nano-Q6_K.gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q6_K.gguf) | 421 MB | 1.59% |
| Q5_K_M       | [cohere-transcribe-2.0-nano-Q5_K_M.gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q5_K_M.gguf) | 386 MB | 1.59% |
| Q4_K_M       | [cohere-transcribe-2.0-nano-Q4_K_M.gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q4_K_M.gguf) | 335 MB | 1.59% |
<!-- /catalog -->

<!-- catalog:recipe -->
WER on the full LibriSpeech test-clean split (2,620 utterances), batch size 8, timestamps none, language hint `en`, decoded on cuda. Measured at transcribe.cpp `4a4e08f9`.
<!-- /catalog -->

<!-- catalog:prose field=wer.notes -->
Greedy decoding, no external LM, verbatim style, explicit language prompt;
LibriSpeech scored with the Whisper EnglishTextNormalizer. These rows ran on
CUDA, where BF16 weights run natively. The reference-dtype gate compares the
BF16 row with the Transformers reference on the same 2,620 utterances (1.60%
in BF16 and in fp32 compute). On the CPU parity path (BF16 promoted to F32,
batch 1) the port's hypotheses equal the fp32 reference's on all 2,620; CUDA
BF16 differs from them on 7. Every quant is within 0.03 pp of BF16. FLEURS
Q8_0 is within 0.13 pp of our fp32 reference run in every language (full
test split, 9,911 utterances). Its 14-language mean, 5.67%, sits above the
4.53% FLEURS average on Cohere's datasheet (pre external validation,
unpublished normalization; Arabic diacritics alone account for about 0.4 pp
of our mean). Cohere publishes no LibriSpeech test-clean figure.
<!-- /catalog -->

<!-- catalog:accuracy -->
**FLEURS test**

| Language | Metric |   Q8_0 |
| --- | --- | ---: |
| ar       | WER    | 10.42% |
| de       | WER    |  4.40% |
| el       | WER    |  8.07% |
| en       | WER    |  4.05% |
| es       | WER    |  3.31% |
| fr       | WER    |  4.86% |
| it       | WER    |  2.25% |
| ja       | CER    |  4.57% |
| ko       | CER    |  4.77% |
| nl       | WER    |  5.38% |
| pl       | WER    |  6.34% |
| pt       | WER    |  4.16% |
| vi       | WER    |  6.71% |
| zh       | CER    | 10.04% |
<!-- /catalog -->

FLEURS runs on the full test split (CUDA, batch 8, explicit language
prompt). It is scored with Whisper's BasicTextNormalizer, with CER for zh, ja
and ko.

The `_M` presets carry the family's `down_proj` bump (FFN down projections one
quant step up). See [quantization](cohere-v2.md#quantization). Prefer Q8_0 or
better when word timing matters: word times are more sensitive to quantization
than text.

## Quick Start

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-Q8_0.gguf \
  -l en --timestamps word \
  samples/jfk.wav
```

- `-l <code>` sets the language (one of the 14). Without it the model runs in
  auto mode, which does not report the detected language.
- `--style clean` removes fillers, repetitions and false starts. The default
  is `verbatim`.
- `--timestamps none` skips the timestamp heads when you only need text.

If your audio is not already 16 kHz mono WAV, convert it first:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```


## Performance

Bench rigs for this port: an **Apple M1** (8 GB, Metal +
CPU, 4 threads) in place of the usual Apple M4 Max, and the **AMD Ryzen 7
PRO 4750U** (Vulkan + CPU). No timings were taken on the M4 Max.

### Apple M1

Hand-written: the catalog's benchmark profile has no M1 target, so these
cells are not catalog rows. Wall time per run excluding model
load, speedup over realtime in parentheses. Mean over 3 iterations after 1
warmup, 4 threads, project-default build, quiet-gated. Measured 2026-11-28 on
transcribe.cpp 4a4e08f9 with the cohere_v2 port (perf rounds 1-2 and the
shared Metal abort-callback fix). Later code changes leave these quantized
cells unaffected: the single-pass switch was removed, and the direct
depthwise conv was limited to quantized presets.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Metal   | jfk (11.0s)  | 222 ms (49.48×) | 220 ms (50.11×) |
| Metal   | dots (35.3s) | 831 ms (42.52×) | 818 ms (43.20×) |
| CPU     | jfk (11.0s)  | 388 ms (28.31×) | 572 ms (19.23×) |
| CPU     | dots (35.3s) | 1.53 s (23.09×) | 2.15 s (16.42×) |

### AMD Ryzen 7 PRO 4750U

<!-- catalog:perf machine=ryzen-4750u -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Vulkan  | jfk (11.0s)  | 338 ms (32.50×) | 337 ms (32.62×) |
| Vulkan  | dots (35.3s) | 1.17 s (30.18×) | 1.17 s (30.19×) |
| CPU     | jfk (11.0s)  | 528 ms (20.84×) | 472 ms (23.33×) |
| CPU     | dots (35.3s) | 2.08 s (17.01×) | 1.91 s (18.46×) |

AMD Ryzen 7 PRO 4750U (Radeon RADV RENOIR): transcribe.cpp `4a4e08f9` on 2026-11-29.
<!-- /catalog -->

Benchmark reproduction:

```bash
uv run scripts/bench/run.py --profile --models cohere-transcribe-2.0-nano
```

## Numerical Validation

transcribe.cpp is validated tensor by tensor against Cohere's Transformers
implementation (`cohere_asr_v2`). The reference computes in fp32 on the
pinned BF16 weights, with dither off, greedy decoding and batch 1. The gate
set has 69 cases:

- jfk and Cohere's disfluent English sample in both styles,
- the checkpoint's 28 FLEURS parity clips (2 per language) in both styles,
- auto-language cases, including the zh/ja known-bug cases,
- long-form cases: 84 s in 3 pieces, 35.3 s in 2 pieces, 31 s of Chinese in
  1 piece (a fourth, single-pass reference case is kept as evidence only:
  the C++ has no single-pass mode).

On CPU, every gated tensor is within the finalized family tolerance. All 69
transcripts are exact, and all 69 word lists are exact (text and start/end at
10 ms). This holds for both the project-default build and a native build
(Apple Silicon), and for the x86 CPU (4750U). The x86 gate ran at an earlier
stage of the port, before perf round 2. The later changes are bit-identical at
BF16 on the Apple CPU builds.

| Field | Value |
| --- | --- |
| Reference | Transformers (`cohere_asr_v2`), fp32 compute on the BF16 checkpoint |
| Dump script | `scripts/dump_reference_cohere_v2_transformers.py` |
| Manifest | `tests/golden/cohere_v2/cohere-transcribe-2.0-nano.manifest.json` |
| Tolerances | `tests/tolerances/cohere_v2.json` |
| Command | `uv run scripts/validate.py all --family cohere_v2 --variant cohere-transcribe-2.0-nano` |

The tolerances were set from a float64 evaluation of the reference, not
fitted to the port. In aggregate, the C++ output is closer to the exact
(float64) computation than the fp32 reference is, on every gated tensor. The
remaining C++-vs-reference difference is the reference's own fp32 rounding.
It concentrates in a few outlier residual channels of the late encoder
layers and in the frontend, where the C++ runs the STFT in fp64 and torch
runs it in f32. The full LibriSpeech test-clean run gives the same
hypotheses as the fp32 reference on 2,620 of 2,620 utterances, on CPU at
batch 1 and 8. `run_batch` is byte-identical to serial runs on CPU.

Final gate: `validate.py all` on both builds on 2026-11-29 (origin/main
4a4e08f9 with the cohere_v2 port; tolerances unchanged since Stage 4), plus the
batch-parity goldens at batch 2, 4 and 8.

## Reproduction


### Convert

```bash
uv sync --project scripts/envs/cohere_v2
HF_HUB_OFFLINE=1 uv run --project scripts/envs/cohere_v2 \
  scripts/convert-cohere_v2.py CohereLabs/cohere-transcribe-2.0-nano \
  --revision f99c59783033a47d6258fc658ed64b6e5be9c2de
# -> models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf
```

Every tensor keeps its exact BF16 source value. Convolution kernels with
k > 1 and the timestamp heads are stored as F32.

### Quantize

```bash
uv run scripts/quantize-all.py models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf
```

Or run one preset at a time (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M):

```bash
build/bin/transcribe-quantize \
  models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf \
  models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-Q4_K_M.gguf \
  --quant Q4_K_M
```

### Validate

```bash
uv run scripts/preflight.py --family cohere_v2 --variant cohere-transcribe-2.0-nano --gate A
uv run scripts/validate.py all --family cohere_v2 --variant cohere-transcribe-2.0-nano
uv run scripts/validate.py mel --family cohere_v2 --variant cohere-transcribe-2.0-nano
uv run scripts/batch_parity.py \
  --model models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf \
  --list tests/golden/batch/cohere-transcribe-2.0-nano.list \
  --batch-sizes 2,4,8 --language en \
  --golden-in tests/golden/batch/cohere-transcribe-2.0-nano.cpu.json
```

The reference environment depends on Cohere's Transformers implementation.

### WER

```bash
uv run scripts/wer/run.py \
  --model models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-Q8_0.gguf \
  --dataset librispeech:test-clean --language en
uv run scripts/wer/score.py reports/wer/<run>.jsonl
```
