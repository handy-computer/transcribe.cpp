# Tiny GigaAM-Multilingual-v2 streaming fixture

Used by `tests/gigaam_ml2_stream_tiny.cpp` (CI, no model download). Rebuild with
`scripts/make_gigaam_ml2_tiny_fixture.py` (needs `gguf`, `numpy`, `safetensors`,
`sentencepiece`, e.g. the converter's environment).

| File | Source |
|---|---|
| `gigaam-ml2-tiny-e2e-F32.gguf` | `GigaAMTests/tiny/tiny-multilingual-rnnt/model/{gigaam.json,model.safetensors}`, e2e head, converted by `scripts/convert-gigaam-v4.py` (the tokenizer comes from the vocabulary list in `gigaam.json`) |
| `ru-short.wav` | `GigaAMTests/audio/ru-short.wav`, unchanged |
| `stream_expected.tsv` | `GigaAMTests/tiny/tiny-multilingual-rnnt/expected.json`, `streaming.{160,320,640}.heads.formatted` (tokens, frames, per-packet text) |

All three come from [pantafive/gigaam-swift-fixtures](https://github.com/pantafive/gigaam-swift-fixtures)
at `2e789279daf0428c1478d9f77376da6775fb840d`:

- The tiny model is a 4-layer Multilingual-v2-shaped Zapformer (stages 1,2,1;
  downsampling 1,2,1; conv kernels 5,3,5; swish; FiLM after layers 1 and 3;
  MLP late fusion; languages ru, en, kk) with **random weights** (seed 52),
  written by gigaam-swift's `gigaam-fixtures tiny` from
  salute-developers/GigaAM `323ca698` (MIT). It transcribes nothing
  meaningful; it pins the computation.
- The expectations are the reference `gigaam.streaming.GigaAMStreaming` on
  `ru-short.wav` in 2400-sample packets with the default language (`auto`),
  fp32 CPU. The last packet is `flush()`.
- `ru-short.wav`: 6 s excerpt of a LibriVox recording ("Russian Fairy Tales,
  volume 2", ch. 1), Public Domain Mark 1.0.

License: the fixtures repository is MIT (Copyright (c) 2026 pantafive); the
model follows GigaAM's MIT license; the audio is public domain.

sha256:

```
79de8aac04c2127b59c73e00f7cb20e9c796fc00c98f3c345da09a77711d7eb3  gigaam-ml2-tiny-e2e-F32.gguf
66fca33df9c6c4f563b849fda1d20941d5dfe2dbbe7cefadb830b1eb71a9ebba  ru-short.wav
d46dda0dc4db0fbe153d2c0e902434cf9326ab5e31bd06953c5b4b812ce21ec0  stream_expected.tsv
```
