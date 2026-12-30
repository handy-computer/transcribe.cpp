# Environment Variables

A single reference for the environment variables transcribe.cpp recognizes,
split by audience. The library follows one parse convention for boolean
toggles: a flag is **on** when it is set, non-empty, and its first character is
not `0` (so `FOO=1`, `FOO=on`, `FOO=yes` are on; `FOO=0`, `FOO=` and unset are
off). Path-valued vars are off when unset or empty.

## Tier 1 — runtime configuration

Compiled into every build, including release. These are operational knobs, not
build-gated. Note that `TRANSCRIBE_DUMP_DIR` — while it ships — is still a
tensor-dumping debug/validation hook: enabling it does per-tensor device→host
copies and writes raw activations to disk, so it carries I/O cost and a
data-leak surface. Leave it unset in production unless you are deliberately
collecting dumps.

The two `TRANSCRIBE_TEST_*_THROW` fault-injection hooks also ship in release
binaries on purpose: wheel clean-install CI proves exception containment
against the exact artifact users install (see `AGENTS.md`, "C ABI Exception
Discipline"). Unlike the boolean convention above, **any** non-empty value
arms them (including `0`); unset or empty is inert. Leave them unset outside
of tests.

| Variable | Effect |
| --- | --- |
| `TRANSCRIBE_BACKENDS=<list>` | Restrict which backends may register: a comma-separated list of `cpu`, `metal`, `vulkan`, `cuda`, `rocm`, `other`, `all` (case-insensitive). An excluded backend never runs any code (no module load, no driver init). It can only narrow the mask a host passes to `transcribe_init_backends_ex()`, applies even if the host never calls it, and CPU is always kept. Unknown names are dropped and logged as an error naming what is still allowed, so a typo narrows rather than widens (`vulcan` means CPU-only). Unset or empty means `all`. Read once per process. |
| `TRANSCRIBE_NO_MMAP` | Copy model weights into memory instead of memory-mapping the model file, for every model load in the process (same as `transcribe_model_load_params::no_mmap`, CLI `--no-mmap`). Read at each load. |
| `TRANSCRIBE_NO_GATE_UP_ALIAS` | Disable the load-time gate+up fusion shortcut that points one packed FFN weight tensor at the existing adjacent gate and up weights instead of copying them into a new buffer (granite, canary-qwen, qwen3-asr, voxtral, voxtral-realtime, moss, funasr-nano). Forces the copying path, i.e. the pre-mmapping memory cost. Read at each load; for A/B measurement only. |
| `TRANSCRIBE_NO_FLASH` | Disable flash attention on encoder and decoder (forces the manual F32 path). |
| `TRANSCRIBE_FORCE_FLASH` | Force flash attention on. Wins over `TRANSCRIBE_NO_FLASH` if both are set. |
| `TRANSCRIBE_CONV_DIRECT_DW` / `TRANSCRIBE_CONV_NO_DIRECT_DW` | Force the depthwise-conv dispatch to the direct `conv_2d_dw` path / the im2col path, overriding the per-family backend default. |
| `TRANSCRIBE_CONV_DIRECT_PW` / `TRANSCRIBE_CONV_NO_DIRECT_PW` | Force the pointwise-conv dispatch to direct `mul_mat` / im2col, overriding the backend default. Pointwise kernels stored 2-D always use direct `mul_mat`. |
| `TRANSCRIBE_GIGAAM_NO_KEEP_WARM` | gigaam: do not spin a host thread during a GPU encode. The thread keeps the calling core clocked up, so the host decode that follows does not start on a slow core. |
| `TRANSCRIBE_NO_REPETITION_GUARD` | Turn off the stop for greedy decodes that start repeating themselves, and the trim of a repeating tail at a budget stop (see [`input-limits.md`](input-limits.md)). For byte-exact reference parity; a looping decode then runs to its budget and keeps its repeats. Read once per process. |
| `TRANSCRIBE_DUMP_DIR=<dir>` | Enable the per-stage tensor dumper; writes `<name>.f32` + `<name>.json` per dumped tensor into `<dir>`. The basis for the numerical-comparison harness (`scripts/compare_tensors.py`). |
| `TRANSCRIBE_PERF_DEBUG` | Print a per-stage timing breakdown to stderr (DEBUG log) on the families that profile (`cohere`, `granite`, `canary`, `canary_qwen`, `moonshine`, `moonshine_streaming`, `moss`, `qwen3_asr`, `whisper`). For whisper, a value containing `cpu` or `all` additionally prints the CPU sub-section breakdown. |
| `TRANSCRIBE_NEMOTRON3_DIAR_PRESET=<name>` | nemotron3_diar: force the streaming operating point (`very_high_latency`, `low_latency`, `very_low_latency`, `ultra_low_latency`, or the validation-only `small`) over the `transcribe_nemotron3_diar_diarize_ext` preset. Used by `scripts/validate.py` and `scripts/diar/run_cpp_nemotron3_diar.py`. |
| `TRANSCRIBE_NEMOTRON3_DIAR_NATIVE_BF16` | nemotron3_diar on CPU: keep the BF16 matmul weights instead of the default load-time F32 upcast. ggml-cpu then rounds activations to BF16, which flips speaker-cache selections vs the fp32 reference (see `tests/tolerances/nemotron3_diar.json`). Diagnostic. |
| `TRANSCRIBE_NEMOTRON3_DIAR_F32_WEIGHTS` | nemotron3_diar: force the F32 weight upcast on non-CPU backends too. |
| `TRANSCRIBE_NEMOTRON3_DIAR_COMPRESS_FROM_REF=<dir>` | nemotron3_diar, only with `TRANSCRIBE_DUMP_DIR`: take each speaker-cache compression's selected frames from the reference dumper's `compress.NNN.{topk_indices,is_disabled}.npy` in `<dir>` (validation isolation of the discontinuous top-k; set by `scripts/validate.py`). |
| `TRANSCRIBE_NEMOTRON3_DIAR_ENCODER_DUMP` / `TRANSCRIBE_NEMOTRON3_DIAR_COMPRESS_DUMP` | nemotron3_diar, only with `TRANSCRIBE_DUMP_DIR`: dump the first streaming step's encoder-stage tensors / every speaker-cache compression (`compress.NNN.*`) for parity with the reference dumper. |
| `TRANSCRIBE_VOXTRAL_REALTIME_STREAM_TIMING` | Print a per-component streaming wall-time breakdown at stream finalize (voxtral_realtime). |
| `TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S=<seconds>` | Offline full-attention limit for the unified parakeet checkpoints (`parakeet-unified-en-0.6b`, `nemotron-labs-unified-asr-0.6b`), default 120. Longer clips run the `[256, 256]` local window. `0` windows every clip longer than 20.5 s. Read at each run; streaming is unaffected. |
| `TRANSCRIBE_MOONSHINE_STREAMING_ENC_WINDOW=<frames>` | Encoder frames emitted per window by the moonshine_streaming one-shot / batch encoder (default 1024, ~20 s). Windowing bounds encoder memory; it is mathematically exact (each window carries the full sliding-window context) and float-level differences stay at the backend's reduction-order noise. Set small to exercise the windowed path on short clips. Read at each run. |
| `TRANSCRIBE_TEST_DEV_INIT_THROW=<match>` | Fault injection: backend device init (`ggml_backend_dev_init`) throws for devices whose name contains `<match>` (`*` matches every device). Exercises throw → skip → CPU-fallback in backend probing; an explicit backend request fails with `TRANSCRIBE_ERR_BACKEND`. Used by `backend_init_throw_unit` and `scripts/ci/vulkan_degradation_check.py`. |
| `TRANSCRIBE_TEST_TEARDOWN_THROW` | Fault injection: any non-empty value injects a throw after each real free inside the `transcribe::safe_*` teardown wrappers, proving containment without leaking the handle. Used by `teardown_safety_unit`. |

## Tier 2 — validation hooks

Numerical-parity hooks for porting and validation. **Compiled in only when the
library is built with `-DTRANSCRIBE_ENABLE_VALIDATION_HOOKS=ON`** (see the CMake
option of the same name, or the `validation` preset). Release/wheel builds leave
them out entirely — the env-var reads, ref-mel loaders, and dump scaffolding are
all behind the compile guard, so these names do not even appear in a release
binary. In a build *without* the flag, setting any of these has no effect;
`scripts/validate.py` hard-fails `--mel-from-ref` against such a build rather
than silently falling back.

| Variable | Effect |
| --- | --- |
| `TRANSCRIBE_MEL_FROM_REF=<dir>` | Inject a reference log-mel from `<dir>` instead of computing it, so encoder drift can be isolated from frontend drift. Each family reads its own dump filename/layout from the directory (`enc.mel.in.f32` for whisper / voxtral_realtime, `frontend.mel.out.f32` for gigaam, `mel.in.f32` for medasr). Driven by `scripts/validate.py --mel-from-ref`. |
| `TRANSCRIBE_DUMP_ALL_BLOCKS` | Dump every encoder block output (not just mid/last) for a layer-by-layer divergence bisect (parakeet, gigaam). Requires `TRANSCRIBE_DUMP_DIR`. |
| `TRANSCRIBE_DUMP_SUB_BLOCKS=<csv>` | Dump intermediate sub-layer activations (ff1/attn/conv/ff2) for the listed block indices, e.g. `0,12,23` (parakeet). Requires `TRANSCRIBE_DUMP_DIR`. |

Build a validation-capable `build/` with:

```bash
cmake --preset validation        # configures build/ with the hooks ON
cmake --build build --target transcribe-cli
```

When **toggling** `TRANSCRIBE_ENABLE_VALIDATION_HOOKS` on an existing `build/`,
do a clean build of the target — an incremental build can leave a stale object
that did not pick up the changed compile definition:

```bash
cmake --build build --clean-first --target transcribe-cli
```

(`scripts/validate.py` guards against the OFF case: it hard-fails
`--mel-from-ref` when `build/CMakeCache.txt` has the flag off. Longer term, a
dedicated validation build directory would avoid the toggle entirely.)

## Test & tooling

Not part of the library runtime.

**Real-model test model paths.** Built only with
`-DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON`; each test skips (exit code 77) when
its var is unset. Convention: `TRANSCRIBE_<FAMILY>_GGUF`.

| Variable | Test(s) |
| --- | --- |
| `TRANSCRIBE_PARAKEET_GGUF` | `parakeet_real_smoke`, `decoder_smoke` |
| `TRANSCRIBE_PARAKEET_UNIFIED_GGUF` | `parakeet_buffered_stream_eos_smoke`, `stream_offline_interleave_smoke`, `parakeet_unified_real_smoke` |
| `TRANSCRIBE_SENSEVOICE_GGUF` | `sensevoice_language_gate_smoke` |
| `TRANSCRIBE_GIGAAM_GGUF` | `gigaam_workspace_release_smoke` |
| `TRANSCRIBE_GIGAAM_V4_GGUF` | `gigaam_v4_e2e_smoke` |
| `TRANSCRIBE_TINYASR_GGUF` | `tinyasr_real_smoke`, `tinyasr_e2e_smoke` (en-ru-uk F32) |
| `TRANSCRIBE_TINYASR_QUANT_DIR` | `tinyasr_quant_smoke` (absolute directory containing all five derived en-ru-uk presets, requires the CLI and uv) |
| `TRANSCRIBE_MULTITALKER_BUNDLE_GGUF` | `parakeet_multitalker_e2e_smoke` |
| `TRANSCRIBE_SORTFORMER_GGUF` | `sortformer_diarize_unit`, `cli_diarize_smoke` |
| `TRANSCRIBE_ECAPA_TDNN_GGUF` | `ecapa_tdnn_real_smoke`, `cli_langid_smoke` (its real-model check) |
| `TRANSCRIBE_NEMOTRON3_DIAR_GGUF` | `nemotron3_diar_diarize_unit` |
| `TRANSCRIBE_COHERE_GGUF` | `cohere_real_smoke`, `cohere_e2e_smoke` |
| `TRANSCRIBE_GRANITE5_CTC_GGUF` | `granite5_ctc_real_smoke`, `granite5_ctc_e2e_smoke` |
| `TRANSCRIBE_WHISPER_GGUF` | `whisper_e2e_smoke`, `whisper_tokenize_parity` |
| `TRANSCRIBE_QWEN3_ASR_GGUF` (+ `_0_6B_GGUF` / `_1_7B_GGUF`) | qwen3_asr smokes / parity |
| `TRANSCRIBE_MOONSHINE_STREAMING_TINY_GGUF` | moonshine_streaming smokes, `stream_offline_interleave_smoke` |
| `TRANSCRIBE_VOXTRAL_REALTIME_GGUF` | `voxtral_realtime_real_smoke`, `stream_offline_interleave_smoke` |
| `TRANSCRIBE_WHISPER_BIN_*` | whisper.cpp `.bin` parser/e2e fixtures |

Other test/tooling vars:

- `TRANSCRIBE_TEST_AUDIO` — override the `jfk.wav` path for ad-hoc e2e runs.
- `TRANSCRIBE_TEST_SAMPLES_DIR` / `TRANSCRIBE_TEST_FIXTURES_DIR` — sample and
  fixture directories, passed at configure time as compile definitions (not
  runtime env vars).
- Python tooling: `TRANSCRIBE_MODELS_DIR`, `TRANSCRIBE_DUMP_DIR` (shared with
  the library), `HF_TOKEN`, and the binding-level `TRANSCRIBE_BACKEND` /
  `TRANSCRIBE_LIBRARY`. See [`tools/conversion.md`](tools/conversion.md) and
  [`tools/validate.md`](tools/validate.md).
