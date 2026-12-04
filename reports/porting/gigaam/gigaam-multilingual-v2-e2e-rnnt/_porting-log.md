# GigaAM Multilingual-v2 E2E RNN-T

The C++ implementation adapts [ai-babai's prototype](https://github.com/ai-babai/transcribe.cpp/commit/1219a29f22884c530162125e4183fabdaa37c205) to the Zapformer implementation merged in [#285](https://github.com/handy-computer/transcribe.cpp/pull/285). The converter follows [kalpakprod's GGUF extension](https://github.com/handy-computer/transcribe.cpp/issues/279#issuecomment-7236155807), including the split late-fusion projection.

The accuracy check uses F32 on CPU. The checkpoint is `ai-sage/GigaAM-Multilingual-v2@c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8`. The two golden cases exercise the default and explicit language slots and both even and odd encoder lengths. The per-tensor bounds come from comparing those cases to the author's PyTorch model.

Three additional Kazakh clips from the FLEURS test split (`google/fleurs@70bb2e84b976b7e960aa89f1c648e09c59f894dd`) were run on Windows CPU. The C++ and PyTorch transcripts matched exactly with and without the Kazakh hint on recordings `10021401141536914918.wav`, `1003383318376154990.wav` and `10037546300559313240.wav`. These six comparisons cover short-clip behavior.

The fixture test loads a small conditioned checkpoint and rejects duplicate language codes. The real-model test alternates between unsupported, explicit, omitted and `auto` language hints on the same session and compares serial and batched decoding.

Surprises from bringing it to the v4 bar:

- **Every quantized GGUF failed to load.** `lang.embed.weight` is a `get_rows` table that the loader reads as F32. The quantizer's policy had no rule for it, so it landed in the Linear bucket (F16, Q8_0). The F32 file hid the problem. The quantizer now keeps it F32, and `tests/quantize_policy_unit.cpp` pins every F32-only lookup table for every preset.
- **The emission limit was inferred from the language list.** The runtime used 3 tokens per frame when the GGUF had language codes and 10 otherwise. The converter now writes the checkpoint's `max_symbols_per_step` as `stt.gigaam.rnnt.max_symbols` (3 here, 10 for v4). GGUFs without it keep 10.
- **`auto` was rejected.** Handy and other callers pass `auto` for "no hint". It is now an alias for the default slot, as in sensevoice.
- **Tolerances from one platform were too tight on another.** Windows x64 set them at 1.5x its own drift. macOS arm64 drifts up to 2.1x more at `enc.out` (2.5e-5). They now cover both.
- **The no-BLAS host decoder was as slow as the encoder.** The 4027-class joint is four times v4's, and the scalar dot products did not vectorize. Decode took 3.0 s for 35 s of audio on the Ryzen 4750U. Eight partial sums and four frames per joint row bring it to 0.72 s with identical transcripts. v3 and v4 decode faster too.
- **The hint barely matters on FLEURS.** Q8_0 without a hint is within 0.2pp of the hinted run on all 18 FLEURS languages, and better on ru, kk and ky. The upstream card reports its own numbers in `auto` mode.
- **Uzbek scores 28.9% for a scoring reason.** FLEURS writes oʻ and gʻ with U+02BB, and the model writes an apostrophe. The normalizer removes the apostrophe and keeps U+02BB. With the two treated as the same, Q8_0 is 6.5%.
- **`main` and `rnnt` are different commits with the same files**, as for v4. The pin is the head of the `rnnt` branch (c21483b5).
