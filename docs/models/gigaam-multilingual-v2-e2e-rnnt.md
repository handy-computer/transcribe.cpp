# GigaAM Multilingual-v2 e2e-RNN-T

<!-- catalog:intro -->
Upstream: [`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) at [`c21483b`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/commit/c21483b).

Transcribes speech in 21 languages, with capital letters and punctuation: Russian, English, Kazakh, Kyrgyz, Uzbek, Belarusian, French, Spanish, Bashkir, Georgian, Armenian, Romanian, Turkmen, Azerbaijani, Tajik, German, Italian, Dutch, Polish, Portuguese and Tatar. A language hint is optional. Without one, the model is as accurate on FLEURS as with it. Recordings of any length work. It does not transcribe live audio, translate, or report which language it heard.
<!-- /catalog -->

Other GigaAM models are on the [GigaAM page](gigaam.md).

<!-- catalog:pin -->
Licensed MIT. Ported from upstream commit [`c21483b`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/commit/c21483b), pinned 2026-11-27. Validated against the upstream `modeling_gigaam.py` reference at transcribe.cpp commit [`d704775e`](https://github.com/handy-computer/transcribe.cpp/tree/d704775e) on 2026-12-04.
<!-- /catalog -->

## Download

Use **Q8_0**. It is as accurate as the full-size file at about a quarter of
the size. Q4_K_M is the smallest and about as accurate on the test sets
here, but a little slower than Q8_0 on CPU.

<!-- catalog:downloads -->
| Quantization | Download |    Size | WER (LibriSpeech test-clean) |
| --- | --- | ---: | ---: |
| F32          | [gigaam-multilingual-v2-e2e-rnnt-F32.gguf](https://huggingface.co/handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-F32.gguf) | 3.10 GB | 1.95% |
| F16          | [gigaam-multilingual-v2-e2e-rnnt-F16.gguf](https://huggingface.co/handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-F16.gguf) | 1.55 GB | 1.94% |
| Q8_0         | [gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf](https://huggingface.co/handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf) |  828 MB | 1.96% |
| Q6_K         | [gigaam-multilingual-v2-e2e-rnnt-Q6_K.gguf](https://huggingface.co/handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-Q6_K.gguf) |  642 MB | 1.99% |
| Q5_K_M       | [gigaam-multilingual-v2-e2e-rnnt-Q5_K_M.gguf](https://huggingface.co/handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-Q5_K_M.gguf) |  556 MB | 1.97% |
| Q4_K_M       | [gigaam-multilingual-v2-e2e-rnnt-Q4_K_M.gguf](https://huggingface.co/handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-Q4_K_M.gguf) |  465 MB | 1.97% |
<!-- /catalog -->

<!-- catalog:recipe -->
WER on the full LibriSpeech test-clean split (2,620 utterances), batch size 8, timestamps none, language hint `en`, decoded on cuda. Measured at transcribe.cpp `d704775e`.
<!-- /catalog -->

<!-- catalog:prose field=wer.notes -->
WER is the share of words the model gets wrong. Lower is better. The original
PyTorch model scores 1.94% on the same audio. On FLEURS Russian, English and
Kazakh it scores 4.02%, 4.50% and 4.84%, and the full-size file scores 4.02%,
4.49% and 4.81%.

The Uzbek number is too high. FLEURS writes oʻ and gʻ with a special
character, and the model writes a plain apostrophe. The scorer removes the
apostrophe but keeps the special character, so most words with those letters
count as errors. Counting the two as the same, Uzbek Q8_0 is 6.5%.
<!-- /catalog -->

Accuracy on FLEURS, a test set of read speech, with the language hint set:

<!-- catalog:accuracy -->
**FLEURS test**

| Language | Metric |   Q8_0 |
| --- | --- | ---: |
| az       | WER    |  6.67% |
| be       | WER    |  4.43% |
| de       | WER    |  3.87% |
| en       | WER    |  4.52% |
| es       | WER    |  2.93% |
| fr       | WER    |  4.36% |
| hy       | WER    |  4.50% |
| it       | WER    |  2.04% |
| ka       | WER    |  6.51% |
| kk       | WER    |  4.79% |
| ky       | WER    |  5.90% |
| nl       | WER    |  4.58% |
| pl       | WER    |  4.64% |
| pt       | WER    |  4.44% |
| ro       | WER    |  4.22% |
| ru       | WER    |  4.03% |
| tg       | WER    |  8.00% |
| uz       | WER    | 28.90% |
<!-- /catalog -->

## Language hint

The model conditions its encoder on a language. `--language <code>` selects
one of its 21 codes: `ru`, `en`, `kk`, `ky`, `uz`, `be`, `fr`, `es`, `ba`,
`ka`, `hy`, `ro`, `tk`, `az`, `tg`, `de`, `it`, `nl`, `pl`, `pt`, `tt`.
Leaving it out, or passing `auto`, selects the model's default setting,
which is what the upstream model card reports its results with. On FLEURS
the default setting is as accurate as naming the language. The
[family doc](../porting/families/gigaam.md#multilingual-v2-e2e-rnn-t) has
both. The model does not report which language it heard. Any other code
fails with `run: unsupported language`.

```bash
build/bin/transcribe-cli \
  -m models/gigaam-multilingual-v2-e2e-rnnt/gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf \
  --language kk speech.wav
```

## Quick start

```bash
cmake -B build
cmake --build build

build/bin/transcribe-cli \
  -m models/gigaam-multilingual-v2-e2e-rnnt/gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf \
  samples/ru.wav
```

## Speed

### Apple M4 Max

<!-- catalog:perf machine=m4-max -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |             Q8_0 |           Q4_K_M |
| ------- | ------------ | ---------------: | ---------------: |
| Metal   | jfk (11.0s)  |  64 ms (171.82×) |  65 ms (168.52×) |
| Metal   | dots (35.3s) | 220 ms (160.52×) | 226 ms (156.55×) |
| CPU     | jfk (11.0s)  |  330 ms (33.31×) |  446 ms (24.64×) |
| CPU     | dots (35.3s) |  1.26 s (27.93×) |  1.60 s (22.10×) |

Apple M4 Max: transcribe.cpp `d704775e` on 2026-12-04.
<!-- /catalog -->

### AMD Ryzen 7 PRO 4750U

<!-- catalog:perf machine=ryzen-4750u -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Vulkan  | jfk (11.0s)  | 1.06 s (10.38×) | 1.09 s (10.09×) |
| Vulkan  | dots (35.3s) |  3.93 s (9.00×) |  3.94 s (8.96×) |
| CPU     | jfk (11.0s)  |  1.23 s (8.95×) | 1.09 s (10.05×) |
| CPU     | dots (35.3s) |  5.34 s (6.62×) |  4.45 s (7.94×) |

AMD Ryzen 7 PRO 4750U (Radeon RADV RENOIR): transcribe.cpp `d704775e` on 2026-12-04.
<!-- /catalog -->

### Apple M1

No base Apple M4 was available, so these Apple M1 numbers stand in for it.

<!-- catalog:perf machine=m1 -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |            Q8_0 |          Q4_K_M |
| ------- | ------------ | --------------: | --------------: |
| Metal   | jfk (11.0s)  | 287 ms (38.37×) | 312 ms (35.30×) |
| Metal   | dots (35.3s) | 1.05 s (33.50×) | 1.12 s (31.49×) |
| CPU     | jfk (11.0s)  | 1.05 s (10.47×) |  1.21 s (9.09×) |
| CPU     | dots (35.3s) |  3.59 s (9.84×) |  4.45 s (7.93×) |

Apple M1 (stand-in for the base Apple M4): transcribe.cpp `d704775e` on 2026-12-04.
<!-- /catalog -->

To run the benchmark yourself:

```bash
uv run scripts/bench/run.py --profile --models gigaam-multilingual-v2-e2e-rnnt
```

## For developers

This port is checked against the original PyTorch model, layer by layer,
with `scripts/validate.py`. The
[family doc](../porting/families/gigaam.md#multilingual-v2-e2e-rnn-t) has the
details.

| Field | Value |
| --- | --- |
| Reference | `modeling_gigaam.py` from `ai-sage/GigaAM-Multilingual-v2` @ `c21483b`, built in F32 on CPU by `scripts/lib/gigaam_v4_hf.py` |
| Dump script | `scripts/dump_reference_gigaam_v4_hf.py` |
| Manifest | `tests/golden/gigaam/gigaam-multilingual-v2-e2e-rnnt.manifest.json` |
| Tolerances | `tests/tolerances/gigaam-multilingual-v2.json` |

Convert the original model, quantize it, and validate:

```bash
uv run --project scripts/envs/gigaam-v4 \
  scripts/convert-gigaam-v4.py ai-sage/GigaAM-Multilingual-v2

build/bin/transcribe-quantize \
  models/gigaam-multilingual-v2-e2e-rnnt/gigaam-multilingual-v2-e2e-rnnt-F32.gguf \
  models/gigaam-multilingual-v2-e2e-rnnt/gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf \
  --quant Q8_0

uv run scripts/validate.py all --family gigaam --variant gigaam-multilingual-v2-e2e-rnnt
```
