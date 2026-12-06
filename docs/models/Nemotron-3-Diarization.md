# Nemotron 3 Diarization

<!-- catalog:intro -->
Upstream: [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) at [`f667ed7`](https://huggingface.co/nvidia/Nemotron-3-Diarization/commit/f667ed7).

Streaming speaker diarization: who spoke when, for up to 8 speakers.
A 31-layer Transformer encoder emits speaker-activity probabilities every
10 ms and runs online with an Arrival-Order Speaker Cache + FIFO, so
speaker ids stay stable across an entire meeting. Works on whole files
and on live audio, at latencies from 30.4 s down to 0.32 s. NOT a
transcription model: a run produces speaker segments (start, end,
speaker id in order of first appearance), no text. Takes 16 kHz mono
audio.
<!-- /catalog -->

## What it's for

Speaker diarization: who spoke when, for up to 8 speakers. **Not a
transcription model**: a run emits speaker segments (`t0_ms`, `t1_ms`,
`speaker_id`, numbered in order of first appearance), no text. Offline files
and live push-audio streams, at four latency presets.

See NVIDIA's [model card](https://huggingface.co/nvidia/Nemotron-3-Diarization)
for training data and upstream evaluation.

<!-- catalog:pin -->
Licensed [OpenMDW License 1.1](https://openmdw.ai/license/1-1/). Ported from upstream commit [`f667ed7`](https://huggingface.co/nvidia/Nemotron-3-Diarization/commit/f667ed7), pinned 2026-09-24. Validated against the NeMo reference at transcribe.cpp commit [`fd75f6e`](https://github.com/handy-computer/transcribe.cpp/tree/fd75f6e) on 2026-12-06.
<!-- /catalog -->

## Download

<!-- catalog:downloads -->
| Quantization | Download |   Size | DER (AMI IHM test) |
| --- | --- | ---: | ---: |
| BF16         | [Nemotron-3-Diarization-BF16.gguf](https://huggingface.co/handy-computer/Nemotron-3-Diarization-gguf/resolve/main/Nemotron-3-Diarization-BF16.gguf) | 199 MB | 9.21% |
| F16          | [Nemotron-3-Diarization-F16.gguf](https://huggingface.co/handy-computer/Nemotron-3-Diarization-gguf/resolve/main/Nemotron-3-Diarization-F16.gguf) | 201 MB | 9.21% |
| Q8_0         | [Nemotron-3-Diarization-Q8_0.gguf](https://huggingface.co/handy-computer/Nemotron-3-Diarization-gguf/resolve/main/Nemotron-3-Diarization-Q8_0.gguf) | 109 MB | 9.22% |
<!-- /catalog -->

<!-- catalog:recipe -->
DER on the full AMI IHM test split (16 meetings), batch size 1, decoded on cpu. Measured at transcribe.cpp `fd75f6e` on 2026-12-06.
<!-- /catalog -->

<!-- catalog:prose field=wer.notes -->
AMI test MHM (16 meetings), forced-alignment RTTMs, collar 0, overlap scored,
onset/offset 0.5 without filtering, very_high_latency preset, CPU. Measured NeMo
reference under the same protocol: 9.21% DER / 12.89% JER. Only near-reference
tiers ship: K-quants were withdrawn because they move more meetings than Q8_0 and
run slower on CPU (see the transcribe.cpp family doc, "Quant policy").
<!-- /catalog -->

<!-- catalog:accuracy -->
**NOTSOFAR eval MHM**

| Language | Metric |  BF16 |   F16 |  Q8_0 |
| --- | --- | ---: | ---: | ---: |
| en       | DER    | 9.85% | 9.85% | 9.78% |
<!-- /catalog -->

DER / JER per preset and quant (incl. the withdrawn K tiers) and per-meeting
stability: `docs/porting/families/nemotron3_diar.md`, "Quant policy".

## Quick Start

```bash
cmake -B build && cmake --build build

build/bin/transcribe-cli -m models/Nemotron-3-Diarization/Nemotron-3-Diarization-Q8_0.gguf audio.wav
# live input, at most 1.06 s behind:
build/bin/transcribe-cli -m ...-Q8_0.gguf --diar-preset low_latency --stream-chunk-ms 100 audio.wav
```

Convert other formats first: `ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav`.

C API: the DIARIZE role (`include/transcribe/diarize.h`, `docs/diarize.md`):
`transcribe_diarize_run`, or `transcribe_diarize_stream_begin` / `_feed` /
`_flush` for live audio. Pick the preset with
`transcribe_nemotron3_diar_diarize_ext` (`include/transcribe/nemotron3_diar.h`):

| Preset | Lag behind live audio | AMI DER (CUDA, BF16) |
| --- | ---: | ---: |
| `VERY_HIGH_LATENCY` (default, offline) | 30.4 s | 9.21% |
| `LOW_LATENCY` | 1.06 s | 9.49% |
| `VERY_LOW_LATENCY` | 0.66 s | 9.62% |
| `ULTRA_LOW_LATENCY` | 0.34 s | 9.98% |

## Performance

<!-- catalog:perf machine=m4-max -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |             Q8_0 |
| ------- | ------------ | ---------------: |
| Metal   | jfk (11.0s)  | 10 ms (1069.03×) |
| Metal   | dots (35.3s) | 35 ms (1019.51×) |
| CPU     | jfk (11.0s)  |  35 ms (316.33×) |
| CPU     | dots (35.3s) | 229 ms (154.55×) |

Apple M4 Max: transcribe.cpp `9f3cad94` on 2026-12-06.
<!-- /catalog -->

<!-- catalog:perf machine=ryzen-4750u -->
Compute latency (mel + encode + decode), speedup over realtime in parentheses; profile `asr-publication-v2`: mean over 3 iterations after 1 warmup.

| Backend | Sample       |             Q8_0 |
| ------- | ------------ | ---------------: |
| Vulkan  | jfk (11.0s)  |  83 ms (133.11×) |
| Vulkan  | dots (35.3s) | 346 ms (102.26×) |
| CPU     | jfk (11.0s)  |  127 ms (86.47×) |
| CPU     | dots (35.3s) |  848 ms (41.66×) |

AMD Ryzen 7 PRO 4750U (Radeon RADV RENOIR): transcribe.cpp `9f3cad94` on 2026-12-06.
<!-- /catalog -->

Latency presets, 92 s 8-speaker clip (`samples/nemotron3-diar-8spk-mix.wav`),
compute time / audio time (lower is faster). Stream: 100 ms feeds, slowest
feed in brackets. Peak memory: process RSS on the same clip. CPU and Metal use flash
attention; the 4750U CPU row is measured with it (1 iteration), the M4 Max rows before it
(flash cuts CPU and Metal time by ~10-30%).

| Q8_0 | very_high_latency run | low_latency stream | very_low_latency stream | ultra_low_latency stream | Peak RSS (offline / low) |
| --- | ---: | ---: | ---: | ---: | ---: |
| M4 Max CPU | 0.0080 | 0.22 [271 ms] | 0.34 [342 ms] | 0.65 [269 ms] | 270 / 266 MB |
| M4 Max Metal | 0.0010 | 0.034 [39 ms] | 0.047 [43 ms] | 0.093 [39 ms] | 256 / 249 MB |
| Ryzen 7 4750U CPU | 0.023 | 0.48 | 0.71 | 1.44 | 216 / 215 MB |
| Ryzen 7 4750U Vulkan | 0.012 | 0.35 [548 ms] | 0.51 [537 ms] | 0.89 [657 ms] | 93 / 90 MB* |
| L40S CUDA | 0.0009 | 0.012 [9 ms] | 0.016 [9 ms] | 0.028 [9 ms] | not measured |

Above 1.0 the stream falls behind live audio (Ryzen CPU at ultra_low_latency).
Metal small-chunk cells vary ~+-30% between runs; BF16 is steadier and faster
there (0.023 / 0.033 / 0.067). On the 4750U's GPU (no bf16) BF16 runs at half
the F16 / Q8_0 speed. *Vulkan RSS excludes driver allocations.

On CPU, BF16 / F16 weights are widened to F32 at load (exact, but ~730 MB
RSS); Q8_0 runs natively in a third of that at the same DER, faster on Apple
CPUs and ~10% slower on the 4750U.

Reproduce:

```bash
uv run scripts/diar/bench.py --variant Nemotron-3-Diarization --library build-shared/src/libtranscribe.dylib
```

## Numerical Validation

Validated tensor by tensor against NeMo on two oracle clips (10 ms
`diar.probs` within 1.8e-5 at every preset) and by DER / JER on AMI and
NOTSOFAR, where the BF16 port reproduces the NeMo reference exactly on CPU.

| Field | Value |
| --- | --- |
| Reference | NeMo Speech, `nvidia/Nemotron-3-Diarization` (BF16 .nemo) |
| Dump script | `scripts/dump_reference_nemotron3_diar_nemo.py` |
| Command | `uv run scripts/validate.py all --family nemotron3_diar --variant Nemotron-3-Diarization` |

## Known Limitations

- **Maximum 8 speakers**; labels are arrival order, not identities.
- **Near-tie sensitivity.** The streaming speaker cache makes discrete
  choices; any numeric change (backend, quant) can flip one and move a single
  meeting's DER by several points either way. Aggregates hold for the shipped
  tiers; K-quant tiers are not shipped for this reason.
- **Small chunks cost more**: every chunk re-encodes ~540 cached frames, so
  `ULTRA_LOW_LATENCY` needs ~3x the compute of `LOW_LATENCY` per audio second.
- No transcript and no multi-file batch call.

## Reproduction

Commands for conversion, quantization, validation, the DER sweep and the
benchmarks: `docs/porting/families/nemotron3_diar.md`, "Commands".
