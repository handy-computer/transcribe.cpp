# TinyASR / tinyasr-en-ru-uk porting log

- Source: `TelegramMessenger/TinyASR` @ `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, pack `en-ru-uk` (zipformer).
- GGUF weight source: released `models/en-ru-uk.tzf.gz` (TZF3), 794 F32 tensors. The float32 checkpoint (manifest `weight_origin`: original) is not the source.
- Canonical reference: pinned `train/zipformer_v9a` PyTorch modules with Lhotse Fbank. k2/icefall are replaced by inference-only shims (`scripts/lib/tinyasr_reference.py`).
- Adapter supports full-context and cached streaming greedy decoding, tensor dumps and transcript JSON with `scripts/dump_reference_tinyasr_hf.py`.
- AI-assisted port (coding agents); human review and maintainer sign-off are pending.
- The Zipformer assembly, greedy search, probe names and the converter, fixture and quant-policy slices extend [transcribe.cpp PR #350](https://github.com/handy-computer/transcribe.cpp/pull/350) by `vitarg` (head `530b7e65b4c01c7473a102f1443cc8de65075206`); the en-ru-uk float32 checkpoint SHA-256 matches the PR manifest. No code from `dkaraush/tinyasr` was used.

## Family status (all 38 packs)

Measured at `29b84249` on Linux aarch64:

- Preflight Gate A 38 WARN / 0 FAIL; Gate B 38 PASS.
- `validate.py` over all 38 variants: 137/137 exact transcripts, 1362/1362 tensors within `tests/tolerances/tinyasr.json`.
- Default ctest 73/73 (1 skipped). With `TRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON`: 111 tests, 0 failed, 39 skipped for unset model variables; `ctest -R tinyasr` 3/3.
- clang-format check clean over 439 files.

Runtime behavior, WER/CER (F32 and quantized) and open items are in [the family note](../../../../docs/porting/families/tinyasr.md).

## Surprises worth carrying to later ports

- The released runtime models are INT4; the published float32 checkpoints are the pre-quantization masters for 28 packs, so they are not the weights users run. Converter and reference both expand `<pack>.tzf.gz` (`scripts/lib/tinyasr_tzf.py`).
- `en-ru-uk.tzf.gz` and `en-es-it-pt.tzf.gz` carry 11 `eou_head.*` tensors that are dropped (`dropped_unsupported`).
- The `uz` float32 checkpoint has 5152 vocabulary rows; the released model already has the 4128-row layout.
- On NVIDIA CUDA and Vulkan, ggml's TF32 matrix products keep the GPU encoder outside the CPU tolerances.
- One full-context pass degrades on minutes of audio, so long input is segmented at pauses.
