# Koyal 120M

[Adalat AI](https://www.adalat.ai/)'s Koyal 120M: four small offline
speech-to-text models, one per language, built for document-ready dictation.
The output has punctuation and numerals (`20ನೇ`, not `ಇಪ್ಪತ್ತನೇ`), so it can go
straight into a document.

| Variant | Language | Upstream |
| --- | --- | --- |
| `koyal-hi-120m-1.0` | Hindi (`hi`) | [`adalat-ai/koyal-hi-120m-1.0`](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0) at [`7f2cb57`](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0/commit/7f2cb57) |
| `koyal-kn-120m-1.0` | Kannada (`kn`) | [`adalat-ai/koyal-kn-120m-1.0`](https://huggingface.co/adalat-ai/koyal-kn-120m-1.0) at [`a169f0b`](https://huggingface.co/adalat-ai/koyal-kn-120m-1.0/commit/a169f0b) |
| `koyal-ml-120m-1.0` | Malayalam (`ml`) | [`adalat-ai/koyal-ml-120m-1.0`](https://huggingface.co/adalat-ai/koyal-ml-120m-1.0) at [`8135bc8`](https://huggingface.co/adalat-ai/koyal-ml-120m-1.0/commit/8135bc8) |
| `koyal-te-120m-1.0` | Telugu (`te`) | [`adalat-ai/koyal-te-120m-1.0`](https://huggingface.co/adalat-ai/koyal-te-120m-1.0) at [`1f301af`](https://huggingface.co/adalat-ai/koyal-te-120m-1.0/commit/1f301af) |

Weights are CC-BY-4.0.

## What it is

A classic NeMo Conformer hybrid TDT+CTC model (17 layers, d_model 512, about
120M parameters). The encoder is warm-started from AI4Bharat's MahaDhwani and
fine-tuned per language. transcribe.cpp ships the TDT head, like
`parakeet-tdt_ctc-110m`.

It is not a FastConformer, unlike the rest of the
[Parakeet family](parakeet.md). It runs on the parakeet path because only the
subsampling block differs: NeMo `striding` (two full convs, 4x) in place of
`dw_striding` (8x). The Conformer blocks, the TDT decoder and the tokenizer
are the same code. Frames are 40 ms, not 80 ms. Long audio uses a 512-frame
local attention window, which covers the same 20.5 s as the 256-frame window
at 8x.

One language per model. The model does not need a language hint. If one is
given it is only checked: the model's own code (`-l ml` for the Malayalam
model) is accepted, and anything else is an error. No streaming, translation
or language detection.

| Quantization | Size |
| --- | ---: |
| F32 | 479 MB |
| Q8_0 | 149 MB |
| Q5_K_M | 113 MB |
| Q4_K_M | 101 MB |

## Accuracy

WER on the full FLEURS test split (hi 418, kn 838, ml 958, te 472
utterances), transcribe.cpp on an NVIDIA A100 (CUDA), batch size 1,
timestamps none, scored with `scripts/wer/score.py` like the other Indic
language rows in this repo.

| Quantization | hi | kn | ml | te |
| --- | ---: | ---: | ---: | ---: |
| F32 | 5.38% | 5.85% | 5.57% | 7.34% |
| Q8_0 | 5.35% | 5.86% | 5.58% | 7.35% |
| Q5_K_M | 5.21% | 5.92% | 5.55% | 7.17% |
| Q4_K_M | 5.27% | 5.94% | 5.59% | 7.18% |

## Quick start

```bash
cmake -B build
cmake --build build

uv run --project scripts/envs/parakeet \
  scripts/convert-parakeet.py adalat-ai/koyal-ml-120m-1.0

build/bin/transcribe-quantize \
  models/koyal-ml-120m-1.0/koyal-ml-120m-1.0-F32.gguf \
  models/koyal-ml-120m-1.0/koyal-ml-120m-1.0-Q8_0.gguf \
  --quant Q8_0

build/bin/transcribe-cli \
  -m models/koyal-ml-120m-1.0/koyal-ml-120m-1.0-Q8_0.gguf \
  -l ml samples/ml-short.wav
```

The converter writes `models/<variant>/<variant>-F32.gguf`; the folder name
sets the variant. Repeat the quantize step with `Q5_K_M` or `Q4_K_M` for the
smaller files.

## Numerical validation

Each variant is validated tensor by tensor against NeMo on its
`samples/<lang>-short.wav`, with the shared parakeet tolerances:

```bash
uv run scripts/validate.py all --family parakeet --variant koyal-ml-120m-1.0
```

## Attribution

Weights: Adalat AI, CC-BY-4.0. The encoder is warm-started from AI4Bharat's
MahaDhwani. Conversion drops the auxiliary CTC head and renames tensors; it
does not retrain the model.
