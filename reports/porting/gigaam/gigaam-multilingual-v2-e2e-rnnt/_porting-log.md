# GigaAM Multilingual-v2 E2E RNN-T

The C++ implementation adapts [ai-babai's prototype](https://github.com/ai-babai/transcribe.cpp/commit/1219a29f22884c530162125e4183fabdaa37c205) to the Zapformer implementation merged in [#285](https://github.com/handy-computer/transcribe.cpp/pull/285). The converter follows [kalpakprod's GGUF extension](https://github.com/handy-computer/transcribe.cpp/issues/279#issuecomment-7236155807), including the split late-fusion projection.

The accuracy check uses F32 on CPU. The checkpoint is `ai-sage/GigaAM-Multilingual-v2@c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8`. The two golden cases exercise the default and explicit language slots and both even and odd encoder lengths. The per-tensor bounds come from comparing those cases to the author's PyTorch model.

Three additional Kazakh clips from the FLEURS test split (`google/fleurs@70bb2e84b976b7e960aa89f1c648e09c59f894dd`) were run on Windows CPU. The C++ and PyTorch transcripts matched exactly with and without the Kazakh hint on recordings `10021401141536914918.wav`, `1003383318376154990.wav` and `10037546300559313240.wav`. These six comparisons cover short-clip behavior.

The fixture test loads a small conditioned checkpoint and rejects duplicate language codes. The real-model test alternates between unsupported, explicit and omitted language hints on the same session and compares serial and batched decoding. The E2E F32 GGUF SHA-256 is `830c0e8c77ea45bb59059d419f4cdc779ec7d6c41775394eb992af83eeb5bf0f`.
