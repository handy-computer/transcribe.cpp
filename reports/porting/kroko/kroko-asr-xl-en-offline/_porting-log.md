# Kroko-ASR-XL-EN-Offline porting log

The original source is Banafo/Kroko-ASR-XL-EN-Offline at
ed4e1293ec57ee878b493420f63d92fca5d4d998. Sherpa-ONNX 2.0.3 on the
original package supplies the transcript and WER reference. The derived
GGUF stays local on mr-adilas-dgx.

## Intake and conversion

Gate A reports the expected warnings for source-only dtype, frontend and
capability checks. Gate B passes all five checks against the converted
model. Re-running the converter produced the same 858-tensor F32 GGUF
with SHA-256
f8af0bc60b7bd5b6f535d8782c83e600c3c1b48249e9663476b018db6884ee42.

The graph contains 19 Zipformer2 layers across stacks with channel
counts [192, 256, 512, 768, 512, 256]. Subsampling includes a temporal
stride of two in the embedding and a second factor of two after stack
channel assembly. The grouped decoder starts with negative padding and
blank and emits at most one token per encoder frame.

## CPU parity

The first divergent checkpoint on identical input was the first
embedding convolution. Correcting its ONNX kernel layout, the temporal
stride and flatten order, projection weights, final channel assembly and
pooling restored the correct 273 JFK frames. The grouped predictor,
joiner projection and Sherpa greedy loop then produced the exact
reference transcript through the normal CLI.

The F32 bridge dequantizes 344 encoder projections and promotes the
FP16 decoder and joiner. With identical JFK features, the original
encoder differs from the bridge by max 0.171892 and mean 0.017748.
The original joiner differs by max 0.190811 even when fed the bridge's
encoder and predictor inputs. Original and F32 bridge greedy transcripts
match exactly on JFK.

The production CPU frontend and F32 graph comparisons passed all five
tensor gates. Encoder output max error was 7.153e-6 and valid length was
exact. The frontend's 0.002352 maximum occurs near the log floor and is
covered by the measured tolerance. The exact Sherpa JFK transcript
passed with automatic language and explicit English, with mmap and
copied weights. Eight clips matched serial versus batches 2, 4 and 8.
The mixed-length encoder tensors matched bit for bit at batch sizes
2, 4 and 8 with the parallel batch path active. Workers retain their
individual encoder outputs only when dumping is enabled. The caller
writes the files after the workers have joined.

## LibriSpeech test-clean

All 2,620 utterances decoded successfully in each run.

| Path | WER |
| --- | ---: |
| Original Sherpa | 1.6752% |
| C++ F32, batch 1 | 1.6771% |
| C++ F32, batch 8 | 1.6771% |

The C++ delta versus Sherpa is +0.0019 percentage points, within the
0.01-point gate. Batch 1 and batch 8 produced identical text for all
2,620 utterances. Scoring used the repository English normalization and
the full acceptance manifest.

## Review

Independent audits flagged the early tensor layout errors, malformed
GGUF reads, a host attention race, batch result publication, cancellation,
and unbounded attention memory. The fixes use the shared GGUF loader,
per-call CPU compute, a bounded worker budget and a 60-second limit.
The synthetic loader test, separate real-model structural and public ABI
smokes, and default CTest suite finished without failures. The real-model
smokes also passed in the CPU AddressSanitizer build with tensor dumping
enabled. Real tests for other models with no
configured GGUF were skipped.

This is a CPU contribution with an F32 reference and a local quant matrix.
Human review of intake, tolerances and source/model license obligations
remains before submission.

## Stages 5–7 — local quant matrix and WER (2026-11-30)

The F32 gate was re-run before quantization: Preflight B passed, all five
tensor comparisons passed, encoder max error was 7.153e-06, and the JFK
transcript matched exactly. The runtime passes stored F16/Q* encoder
weights directly to GGML matrix multiplication. Host-side convolution,
normalization, bypass, downsampler and predictor/joiner tensors remain
F32, with matching quantizer policy. `CPU_ACCEL` and GPU requests are
rejected explicitly; `AUTO` resolves to strict CPU for this family.

The initial matrix produced F16 (287 MiB), Q8_0 (157 MiB), Q6_K (128 MiB),
Q5_K_M (112 MiB) and Q4_K_M (97 MiB). Every file loaded and emitted a
non-empty JFK transcript. No GGUF was uploaded.

Full LibriSpeech test-clean (2,620 utterances) was re-run on the final code
for every decode mode and every preset:

| Preset | greedy | modified_beam | prefix_beam | 95% CI (greedy) |
| --- | ---: | ---: | ---: | --- |
| Sherpa original | 1.67% | - | - | [1.52%, 1.82%] |
| F32 | 1.68% | 1.68% | 1.70% | [1.53%, 1.82%] |
| F16 | 1.68% | 1.68% | 1.70% | [1.53%, 1.82%] |
| Q8_0 | 1.68% | 1.68% | 1.69% | [1.54%, 1.82%] |
| Q6_K | 1.68% | 1.69% | 1.68% | [1.53%, 1.82%] |
| Q5_K_M | 1.68% | 1.68% | 1.69% | [1.54%, 1.82%] |
| Q4_K_M | 1.68% | 1.68% | 1.67% | [1.54%, 1.83%] |

The earlier greedy rows (1.81-1.84%) came from an older engine build
(`af4ea6d4`). The final code (`2b29c4fc` plus the decode-mode commits)
re-measured every preset at 1.68% with greedy: F16 hypotheses are identical
to F32, while Q8_0/Q6_K/Q5_K_M differ on 20/55/74 utterances but normalize
to the same WER. F32 passes the +0.01 pp ref-dtype gate; greedy is the
validated default and the beam cells are family-local experimental evidence
(the WER runner stamps `greedy+default-fallback` in its recipe regardless of
runtime mode). Every run decoded all 2,620 utterances without errors. The
matrix uses the repository's standard quant types: F16, Q8_0, Q6_K, Q5_K_M
and Q4_K_M. Q6_K and Q5_K_M were slower than Q8_0/Q4_K_M on the validated
CPU path, but remain available for consistency with other model families.
All shipped-tier rows still require human disposition before publication.

The DGX CPU benchmark used three measured iterations after one warmup
on JFK and dots. Q4_K_M and Q8_0 were fastest on JFK at about 555 ms
compute for 11 s audio; Q4_K_M was the smallest shipped tier. The
required Apple M4 Max and Ryzen 4750U publication rigs remain pending.

Final checks passed after the review fixes: pinned clang-format,
Preflight A/B, F32 tensor/transcript validation, F32 and Q4_K_M real/e2e
smokes, all shipped-tier CLI smokes, 99/99 default CTest tests, and F32
plus Q4_K_M AddressSanitizer smokes. A synthetic Kroko full-load smoke is
part of the default suite. An independent read-only review
confirmed the quant dtype, host-F32 policy, backend rejection and lifetime
checks are resolved with no remaining concrete blocker. Quant WER rows
still require human disposition before publication. Canonical model publication remains outside
this contribution.

Generated local GGUF SHA-256 values:

- F32: `b7508f9d2d951b09c8212b0ef84b4423d297b8e6f918df0b1f2dcb0c7de2e665`
- F16: `ee7b79a216199b9b055a76572e924f0226dddd86af8cfd03f91dd875fceaccbc`
- Q8_0: `d50ecc4681705242c6f0f26e290aff101d1435326783e8cef2f79f8e8d404c39`
- Q6_K: `b78e9242e49f11b46e5206286dbe05121b8b0a39a52a566d7c1c761a7805ec34`
- Q5_K_M: `84e9cae49746a4f1457cb97a4f9f53b43ccc197a3e441ec90ce791708700f9a6`
- Q4_K_M: `17eb364b2e1a3c8e1bc9944ee9084dd032414575a728255384ad5bf0988ebd83`

## Final PR audit

- Added the candidate model page at `docs/models/kroko-asr-xl-en-offline.md`.
- Added `transcribe_kroko_smoke` with a generated toy GGUF that loads through
  the public C API and checks metadata, capabilities, tokenizer, hparams,
  representative tensor shapes and the synthetic inference guard.
- Completed the tolerance rationale with observed encoder, predictor, joiner
  and frame-count drift.
- Pinned `general.license.link` to the source revision and expanded the
  conversion notice to name the material changes. Verified both survive every
  quant preset.
- Confirmed no model binaries, credentials or generated report bundles are in
  the push set. Remaining human gates are intake/license signoff, quant WER
  disposition, and PR submission.

## Backend graph support (2026-11-30)

The strict CPU path remains the reference. `CPU_ACCEL`, Vulkan and CUDA now
load backend-resident encoder weights and execute the encoder as a GGML graph;
the predictor and joiner stay on host F32 buffers. Host copies cover the
convolution, normalization, bypass, downsampler, positional and predictor
weights. The embed `out_norm.log_scale` name is explicitly included in the
host-F32 rule, and existing F16 copies are dequantized at load. The quantizer
policy now keeps that scalar F32 in future artifacts.

Differential layer dumps localized and fixed the remaining graph issues:
embed flatten order, depthwise 1D weight layout, self/nonlinear attention
joins, and stack upsampling order. After cleanup, every encoder layer matched
the CPU Q4_K_M path with correlation at least 0.9998; final layer MAE ranged
from 0.014 to 0.034. The JFK transcript matched exactly.

Backend evidence:

- Windows Radeon RX 5500M, Vulkan: exact JFK transcript, about 35x realtime.
- DGX NVIDIA GB10, Vulkan 1.4.312 / driver 580.159.03: exact JFK transcript,
  about 33x realtime after pipeline warmup.
- DGX NVIDIA GB10, CUDA 13.0 / compute capability 12.1: exact JFK transcript,
  about 8x realtime.
- CPU and CPU_ACCEL on both hosts: exact JFK transcript.
- Kroko synthetic, real and e2e tests: 3/3 passed in both DGX build-vulkan
  and build-cuda.
- Full DGX build-vulkan CTest: 99/99 passed; unconfigured real-model tests
  skipped.
- DGX ASAN/UBSAN Kroko smokes, including the CPU_ACCEL graph e2e: 3/3 passed.

Metal shares the graph path but was not hardware-validated; the Linux DGX
cannot provide a Metal runtime. No model binary was uploaded. The temporary
Windows Q4_K_M copy used for local Vulkan debugging was removed after testing.
