# Kroko ASR XL English Offline

Candidate runtime support for issue #268.

- Family: `kroko`
- Upstream: `Banafo/Kroko-ASR-XL-EN-Offline` at `ed4e1293ec57ee878b493420f63d92fca5d4d998`
- License: Kroko Community Model License 2.1
- Runtime: offline English only, non-causal Zipformer2 encoder, greedy RNN-T decoding; strict CPU reference plus GGML encoder graph for CPU_ACCEL, Vulkan, and CUDA (Metal hardware-pending)
- Model materials: local/gated only. No public or private HF upload, no Modal upload, and no model download links are provided by this port.

Speech recognition by Kroko.ai: https://kroko.ai

## Usage

Reviewers must download the pinned source through Banafo's official gated
repository under their own recorded license acceptance, then convert locally:

```bash
hf download Banafo/Kroko-ASR-XL-EN-Offline \
  --revision ed4e1293ec57ee878b493420f63d92fca5d4d998 \
  --local-dir models/kroko-asr-xl-en-offline

uv run --project scripts/envs/kroko scripts/convert-kroko.py \
  models/kroko-asr-xl-en-offline \
  models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf \
  --revision ed4e1293ec57ee878b493420f63d92fca5d4d998

cmake --build build --target transcribe-quantize
uv run scripts/quantize-all.py \
  models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf

build/bin/transcribe-cli \
  -m models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-Q8_0.gguf \
  --backend cpu --language en samples/jfk.wav
```

`AUTO` and `--backend cpu` use the strict CPU reference. `CPU_ACCEL`,
`vulkan`, `cuda`, and `rocm` requests use the GGML encoder graph; the predictor
and joiner remain host-side. Metal shares the graph path but still requires a
macOS validation host.

## Validation

- F32: 5/5 comparator tensors within tolerance, exact JFK transcript, and a full LibriSpeech test-clean WER of 1.68% versus the 1.67% Sherpa reference.
- Standard local quant matrix: F16 1.81%, Q8_0 1.82%, Q6_K 1.83%, Q5_K_M 1.84%, Q4_K_M 1.84% WER over all 2,620 utterances, with zero decoding errors.
- Synthetic full-load smoke plus F32 and Q4_K_M real/e2e smokes pass, including AddressSanitizer. The default CTest suite passes 99/99 tests.
- CPU_ACCEL, Windows Vulkan, DGX Vulkan, and DGX CUDA JFK smokes produce the exact CPU transcript. The DGX Vulkan build also passes the full 99/99 CTest suite.

Canonical publication remains pending. The Apple M4 Max and Ryzen 4750U
publication benchmark rigs were not available for this port.

## Reproduce validation

```bash
uv run scripts/preflight.py --family kroko --variant kroko-asr-xl-en-offline --gate A
uv run scripts/preflight.py --family kroko --variant kroko-asr-xl-en-offline --gate B
uv run scripts/validate.py all --family kroko --variant kroko-asr-xl-en-offline --report
TRANSCRIBE_KROKO_GGUF="$PWD/models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf" \
  ctest --test-dir build -R '^transcribe_kroko_(real|e2e)_smoke$' --output-on-failure
```

See [`docs/porting/families/kroko.md`](../porting/families/kroko.md) for the
full capability, conversion, quantization, batch-parity and license notes.
