# Nemotron Labs Unified ASR 0.6B

<!-- catalog:intro -->
Upstream: [`nvidia/nemotron-labs-unified-asr-0.6b`](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b) at [`023ce90`](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b/commit/023ce90).

Multilingual speech-to-text covering 25 European languages, with punctuation and capitalization. A FastConformer encoder with a language-prompt-conditioned RNN-T decoder, trained as a unified streaming/offline model. The source language is selected per call (--language de, fr, ...) or left to the model (auto). This port runs both offline and buffered streaming modes. Does not translate.
<!-- /catalog -->

## What it's for

Multilingual speech-to-text covering 25 European languages with greedy
RNN-T decoding. Outputs cased, punctuated transcripts. Token- and
word-level timestamps are available.

The model is NVIDIA's multilingual counterpart to
[parakeet-unified-en-0.6b](parakeet-unified-en-0.6b.md). The encoder
output is concatenated with a one-hot language prompt and projected
before the joint, so the source language is selected per call
(`--language de`). Without a hint, or with `--language auto`, the model
uses its language-agnostic prompt.

This port runs the model in both **offline** and **buffered streaming**
modes from the same GGUF weights:

- Offline (`transcribe_run`): full attention over the whole clip up to
  120 s, as NeMo does; longer clips run the `[256, 256]` local-attention
  window. See [Input limits](#input-limits).
- Streaming (`transcribe_stream_{begin,feed,finalize}` /
  `transcribe-cli --stream-chunk-ms N --stream-buf-{left,chunk,right}-ms N`):
  the same buffered `[left | chunk | right]` driver as
  parakeet-unified-en-0.6b, with the language prompt applied to every
  chunk. Lookahead latency ranges from 160 ms to 2.08 s. See
  [Streaming](#streaming).

See NVIDIA's [model card](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b)
for training data, intended use, and upstream evaluation results.

<!-- catalog:pin -->
Licensed OpenMDW-1.1. Ported from upstream commit [`023ce90`](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b/commit/023ce90), pinned 2026-11-29. Validated against the NeMo reference at transcribe.cpp commit [`c19938cd`](https://github.com/handy-computer/transcribe.cpp/tree/c19938cd) on 2026-12-03.
<!-- /catalog -->

## Input limits

No practical per-call length limit (`transcribe_capabilities.max_audio_ms == 0`).
Offline clips up to 120 s run full attention and match NeMo's offline
output; longer clips switch to the `[256, 256]` local-attention window
(about ±20 s of context), and an INFO log line records the switch.
Encoder time under full attention grows quadratically with length; the
window keeps it linear. On long-form sets the window matches NeMo's own
`[256, 256]` run (TED-LIUM 3.44% vs 3.46%, Earnings-22 16.19% vs 16.19%)
and is as accurate as full attention. `TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S`
moves the limit. Streaming is unaffected. See the
[input-length contract](../input-limits.md).

## Download

Q8_0 matches F32 on every FLEURS language. Mean FLEURS WER over the 25
languages, against a 12.13% NeMo reference: F16 12.13%, Q8_0 12.12%,
Q6_K 12.18%, Q5_K_M 12.22%, Q4_K_M 12.58%. Q4_K_M loses most in
Lithuanian, Hungarian, Latvian and Slovenian (about +0.9 pp) and is
unchanged on English.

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
Greedy RNN-T decoding, no external LM. NeMo reference baseline on the same
manifest: 1.70%. NVIDIA's self-reported number on the same split is 1.38%; it is
scored with the Open ASR Leaderboard normalizer, which counts joined and split
compounds as matches, and the same NeMo output scores 1.38% under it.
<!-- /catalog -->

FLEURS test, language given:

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

## Quick Start

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf \
  --language fr \
  samples/fleurs-fr.wav
```

If your audio is not already 16 kHz mono WAV, convert it first:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
```

## Performance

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

### AMD Ryzen 7 4750U Pro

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

No base Apple M4 was available; the Apple M1 stands in for it.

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

Benchmark reproduction:

```bash
uv run scripts/bench/run.py --profile --models nemotron-labs-unified-asr-0.6b
```

## Numerical Validation

transcribe.cpp is validated tensor-by-tensor against NeMo on
`samples/jfk.wav`, `fleurs-fr.wav`, `fleurs-es.wav` and
`ru-long-padded.wav` (33.9 s, padded so both sides produce 424 encoder
frames) via `scripts/validate.py`. All compared tensors fall within
tolerance and every transcript matches the reference verbatim.

| Field | Value |
| --- | --- |
| Reference | NeMo, `nvidia/nemotron-labs-unified-asr-0.6b` |
| Dump script | `scripts/dump_reference_parakeet_nemo.py` |
| Manifest | `tests/golden/parakeet/nemotron-labs-unified-asr-0.6b.manifest.json` |
| Command | `uv run scripts/validate.py all --family parakeet --variant nemotron-labs-unified-asr-0.6b` |

Tensor dumps come from the in-tree NeMo 2.8 environment
(`scripts/envs/parakeet`). WER baselines come from stock NeMo 3.1
(`scripts/envs/parakeet-nemo31`), the release that produced the
checkpoint, running the model card's `transcribe(..., target_lang=...)`
recipe. The two agree to 2.7e-5 on the encoder output and produce
identical LibriSpeech transcripts.

On FLEURS the F32 GGUF is within ±0.04 pp of NeMo 3.1 in all 25
languages, with the language given and in `auto` mode; the per-language
table is in
[`fleurs-nemo-vs-cpp.md`](../../reports/porting/parakeet/nemotron-labs-unified-asr-0.6b/fleurs-nemo-vs-cpp.md).

## Streaming

Buffered streaming reuses the parakeet-unified-en-0.6b driver; see
[its Streaming section](parakeet-unified-en-0.6b.md#streaming) for the
chunk geometry and end-of-stream handling. The language prompt is
applied to the whole `[left | chunk | right]` window on every chunk, as
in NeMo's `speech_to_text_streaming_infer_rnnt.py`.

The runtime `(L, C, R)` is set with `--stream-buf-left-ms`,
`--stream-buf-chunk-ms` and `--stream-buf-right-ms` (library:
`transcribe_parakeet_buffered_stream_ext`), in multiples of the 80 ms
encoder frame. The training menu is `L ∈ {70}`, `C ∈ {1, 2, 7, 13}`,
`R ∈ {0, 1, 2, 3, 4, 7, 13}` frames, and the default is `(70, 13, 13)`.
Any tuple with `C >= 1` and `L, R >= 0` frames runs; an off-menu tuple
is logged at INFO level. A window longer than 120 s is rejected.

NVIDIA's recommended settings:

| `(L, C, R)` frames | `(left, chunk, right)` | Lookahead latency |
| ------------------ | ---------------------- | ----------------: |
| `(70, 13, 13)`     | `5.60 / 1.04 / 1.04 s` | 2.08 s (default) |
| `(70, 7, 7)`       | `5.60 / 0.56 / 0.56 s` |            1.12 s |
| `(70, 2, 5)`       | `5.60 / 0.16 / 0.40 s` |            560ms |
| `(70, 1, 3)`       | `5.60 / 0.08 / 0.24 s` |            320ms |
| `(70, 1, 2)`       | `5.60 / 0.08 / 0.16 s` |            240ms |
| `(70, 1, 1)`       | `5.60 / 0.08 / 0.08 s` |            160ms |

`(70, 2, 5)` is outside the training menu; NeMo's buffered loop accepts
it, and so does this port.

```bash
build/bin/transcribe-cli \
  -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf \
  --language fr --stream-chunk-ms 560 \
  --stream-buf-left-ms 5600 --stream-buf-chunk-ms 560 --stream-buf-right-ms 560 \
  samples/fleurs-fr.wav
```

Per-chunk parity against NeMo holds on `jfk`, `fleurs-fr` and
`fleurs-es` at `(70, 13, 13)`, `(70, 7, 7)`, `(70, 2, 5)` and
`(70, 1, 1)`: bit-exact `audio_in` windows, encoder output within
tolerance, and equal transcripts apart from a trailing period from the
end-of-stream handling. WER at `(70, 7, 7)`, F32:

| Set | NeMo | transcribe.cpp |
| --- | ---: | ---: |
| LibriSpeech test-clean, 512 utterances | 1.36% | 1.40% |
| FLEURS fr, 256 utterances | 8.09% | 8.32% |

The differences are end-of-stream punctuation and one casing change.

Pass the language when streaming at low latency: the first chunks carry
too little speech for `auto` to identify it.

## Capabilities

- **Languages:** `bg`, `cs`, `da`, `de`, `el`, `en`, `es`, `et`, `fi`,
  `fr`, `hr`, `hu`, `it`, `lt`, `lv`, `mt`, `nl`, `pl`, `pt`, `ro`, `ru`,
  `sk`, `sl`, `sv`, `uk`, selected via `--language <code>`. Region forms
  that map to the same prompt as an advertised code (`en-US`, `fr-FR`,
  `de-DE`, ...) are accepted but not advertised. The checkpoint carries
  NeMo's 118-entry prompt dictionary, but only the 25 languages and
  `auto` have trained prompts; other entries (`es-ES`, `en-GB`, `pt-BR`,
  `fr-CA`, ...) return `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE`.
- **Language detection:** `auto` (or no hint) selects the
  language-agnostic prompt. The model emits no language tag, so
  `transcribe_detected_language` stays empty.
- **Punctuation & capitalization:** native (PnC).
- **Timestamps:** token- and word-level. Word times match NeMo's
  `transcribe(..., timestamps=True)` on `jfk`, `fleurs-fr` and
  `fleurs-es` (63/63 words, 0 ms difference).
- **Streaming:** buffered, see [Streaming](#streaming).
- **Batching:** `transcribe_run_batch` text equals the serial path on
  CPU and Metal (F32, F16) and gives the same WER on CUDA.
- **Translation / diarization / VAD:** not supported.

## Known limitations

- `auto` mode is weaker on Greek and Cyrillic. On FLEURS it returns empty
  transcripts for some clips (el 20, ru 10, bg 6, uk 4) and writes part
  of the Greek output in Latin script; NeMo behaves the same. Mean FLEURS
  WER rises from 12.13% to 13.24%, and Greek from 29.1% to 45.5%. Pass
  the language for these.
- The tokenizer has no final sigma (ς), so every Greek word ending in it
  is scored as an error. Ignoring the final sigma would roughly halve the
  Greek WER.
- Published latency numbers cover the offline path. On the Ryzen 7 PRO
  4750U, Q8_0 streams at 2.5× realtime on CPU and 4.3× on Vulkan at
  `(70, 13, 13)`, and 1.5× / 2.4× at `(70, 7, 7)`; every chunk re-encodes
  the 5.6 s left context.

## Reproduction

### Convert

The converter downloads the `.nemo` at the profile's pinned revision.

```bash
uv run --project scripts/envs/parakeet \
  scripts/convert-parakeet.py nvidia/nemotron-labs-unified-asr-0.6b
```

### Quantize

```bash
build/bin/transcribe-quantize \
  models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf \
  models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf \
  --quant Q8_0
```

### Validate

Pass the pinned `.nemo` with `--model`; a bare repo id resolves the
default branch.

```bash
hf download nvidia/nemotron-labs-unified-asr-0.6b nemotron-labs-unified-asr-0.6b.nemo \
  --revision 023ce907267a09a308a5cb69239447cb3d0c1597 \
  --local-dir ./upstream-nemotron-labs-unified-asr-0.6b

uv run scripts/validate.py all --family parakeet --variant nemotron-labs-unified-asr-0.6b \
  --model ./upstream-nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b.nemo
```
