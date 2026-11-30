# Kroko (Kroko-ASR-XL-EN-Offline)

Status: CPU F32 parity passed; standard local quant matrix passed smoke and full WER; CPU_ACCEL, Vulkan and CUDA backend smokes passed

## Identity

- Family key: `kroko`
- Upstream architecture string: `zipformer2` / `non-streaming zipformer2` (RNN-T transducer)
- Hugging Face repo: `Banafo/Kroko-ASR-XL-EN-Offline`
- Hugging Face revision: `ed4e1293ec57ee878b493420f63d92fca5d4d998`
- License: Kroko Community Model License 2.1 (gated; conversion permitted, redistribution requires recorded acceptance)
- Variants: `kroko-asr-xl-en-offline`

## References

- Canonical reference: sherpa-onnx `OfflineRecognizer.from_transducer` on the original pinned ONNX graphs (encoder/decoder/joiner/tokens). This is the transcript and WER source of truth.
- Instrumented reference: ONNX Runtime intermediate dumps from the same original graphs for frontend, encoder stages, valid lengths, predictor output, and joiner logits.
- Cross-check references: audio.cpp `kroko_asr` implementation and offline converter — prior art only, not a reference. Its GGUF format and attribution string are not reused.

### Bridge validation

The encoder uses 344 dynamically quantized MatMulInteger projections. The
tensor oracle reconstructs their F32 weights from the original scales
and zero points and promotes the FP16 decoder and joiner to F32. It writes
the measured drift and both transcripts to the validation directory in
bridge.json. Sherpa on the original graphs supplies the validation
transcript and full-split WER reference.

The strict CPU implementation remains the numerical reference and memory-maps
F32 and quantized weights. Encoder projections use GGML matrix multiplication
with the tensor's stored dtype; host-side convolution, normalization, bypass,
downsampler and predictor/joiner tensors stay F32 across every preset.
`CPU_ACCEL` and GPU requests use a separate GGML graph for the encoder while
the predictor and joiner remain on the host. `AUTO` resolves to strict CPU.
CPU_ACCEL, Vulkan, CUDA, and explicit ROCm requests follow the graph path;
Vulkan and CUDA smokes pass with the exact JFK transcript. Metal and ROCm
remain hardware-pending where no such device is available. It accepts inputs from 85 ms through 60 seconds
at 16 kHz. At 60 seconds, the highest-rate stack's four attention score
matrices occupy about 137 MiB per utterance. Shorter clips return
TRANSCRIBE_ERR_INPUT_TOO_SHORT. Longer clips return
TRANSCRIBE_ERR_INPUT_TOO_LONG. The fixed two-token predictor ignores
the session n_ctx setting.

## Commands

The reference/conversion environment is currently pinned to Linux. Runtime
support and the C++ smoke tests remain cross-platform.

Reference run:

```bash
uv run --project scripts/envs/kroko scripts/dump_reference_kroko_sherpa.py decode \
  --model-dir models/kroko-asr-xl-en-offline --audio samples/jfk.wav \
  --out build/validate/kroko/kroko-asr-xl-en-offline/jfk/ref
```

Reference dumps:

```bash
uv run --project scripts/envs/kroko scripts/dump_reference_kroko_onnx.py \
  --model-dir models/kroko-asr-xl-en-offline --audio samples/jfk.wav \
  --out build/validate/kroko/kroko-asr-xl-en-offline/jfk/ref
```

Conversion:

```bash
uv run --project scripts/envs/kroko scripts/convert-kroko.py \
  models/kroko-asr-xl-en-offline \
  models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf \
  --revision ed4e1293ec57ee878b493420f63d92fca5d4d998
```

Local quant matrix (run only after the F32 validation gate below passes):

```bash
cmake --build build --target transcribe-quantize
uv run scripts/quantize-all.py \
  models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf
for q in F16 Q8_0 Q6_K Q5_K_M Q4_K_M; do
  build/bin/transcribe-cli \
    -m "models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-${q}.gguf" \
    samples/jfk.wav
done
```

Validation:

```bash
uv run scripts/preflight.py --family kroko --variant kroko-asr-xl-en-offline --gate A
uv run scripts/preflight.py --family kroko --variant kroko-asr-xl-en-offline --gate B
uv run scripts/validate.py all --family kroko --variant kroko-asr-xl-en-offline
TRANSCRIBE_KROKO_GGUF="$PWD/models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf" \
  ctest --test-dir build -R 'kroko.*smoke' --output-on-failure
TRANSCRIBE_KROKO_GGUF="$PWD/models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-Q4_K_M.gguf" \
  ctest --test-dir build -R '^transcribe_kroko_(real|e2e)_smoke$' --output-on-failure
TRANSCRIBE_KROKO_GGUF="$PWD/models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-Q4_K_M.gguf" \
  TRANSCRIBE_KROKO_GPU_BACKEND=vulkan \
  ctest --test-dir build-vulkan -R '^transcribe_kroko_e2e_smoke$' --output-on-failure
```

`TRANSCRIBE_KROKO_GPU_BACKEND` also accepts `cuda`, `rocm`, and `metal` when
that backend is available in the selected build.

Backend smoke (build the matching backend first):

```bash
for backend in cpu cpu_accel vulkan cuda; do
  build/bin/transcribe-cli \
    -m models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-Q4_K_M.gguf \
    --backend "$backend" --threads 8 samples/jfk.wav
done
```

The DGX GB10 warm-run smokes produced the exact CPU transcript on Vulkan
(about 33x realtime on JFK) and CUDA (about 8x). The Windows Radeon RX 5500M
Vulkan smoke also produced the exact transcript (about 35x). Metal is not
runnable on the Linux DGX and still requires a macOS validation host.

Decode modes (experimental, family-local):

```bash
TRANSCRIBE_KROKO_DECODE=modified_beam TRANSCRIBE_KROKO_BEAM=4 \
  build/bin/transcribe-cli -m models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-Q4_K_M.gguf \
  samples/jfk.wav
```

`TRANSCRIBE_KROKO_DECODE` accepts `greedy` (default), `modified_beam`, and
`prefix_beam`. Both beam modes accumulate additive log probabilities, merge
paths that reduce to the same token sequence with log-sum-exp, and rank by
score divided by the hypothesis length (including the two context slots),
matching upstream modified beam search. `modified_beam` prunes to the beam
width before merging; `prefix_beam` merges before pruning.
`TRANSCRIBE_KROKO_NBEST` selects how many alternatives are retained;
`decode.nbest.txt` is written under `TRANSCRIBE_DUMP_DIR` when tensor dumping
is enabled. Phrase boosting accepts
`TRANSCRIBE_KROKO_PHRASES` as `|`-separated text phrases plus
`TRANSCRIBE_KROKO_BOOST_SCORE`.

The full LibriSpeech test-clean sweep is run for every decode mode and every
preset; greedy remains the validated default and the reference-dtype gate is
measured on greedy. Beam and phrase modes are family-local env-var features:
the WER runner stamps its batch recipe as `greedy+default-fallback`
unconditionally, so their sweep results are experimental evidence rather than
publishable catalog cells.

Benchmarks:

```bash
uv run scripts/bench/run.py --models kroko-asr-xl-en-offline \
  --quants F16,Q8_0,Q6_K,Q5_K_M,Q4_K_M --samples jfk,dots --backends cpu \
  --iters 3 --warmup 1 --name kroko-dgx-exploratory
```

On the DGX CPU, Q4_K_M and Q8_0 were the fastest tiers on JFK
(about 555 ms compute for 11 s audio) and Q4_K_M was the smallest.
The required Apple M4 Max and Ryzen 4750U publication rigs remain
pending, so this is exploratory performance evidence only.

## Capability Validation

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Transcribe | explicit language hint | `build/bin/transcribe-cli -m models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf --language en samples/jfk.wav` | non-empty plausible English transcript, exact match vs reference | MUST PASS | PASS |
| Transcribe | auto / no language hint | `build/bin/transcribe-cli -m models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf samples/jfk.wav` | same transcript as explicit `en` (monolingual package) | MUST PASS | PASS |
| Translate | non-English audio | n/a | English model has no translation path | OUT OF SCOPE — English-only transducer, no translation mode upstream | SKIP |
| Segment timestamps | exposure check | `build/bin/transcribe-cli -m ... --output-json` | check whether runtime emits segment granularity | OUT OF SCOPE — reference emits RNN-T emission-frame word spans, not segmentation | SKIP |
| Word timestamps | word-level output | n/a (deferred) | no explicit word-end tokens; spans derive from RNN-T emission frames | OUT OF SCOPE — emission frames are validated as decode/tensor parity; word-span derivation needs a word-end rule and an alignment oracle (gigaam/granite5_ctc pattern) | SKIP |
| Streaming | chunked inference | n/a | offline-only package, full-attention non-causal encoder | OUT OF SCOPE — package is explicitly offline-only; revisit only if a streaming package is ported | SKIP |
| Batch (offline) | run_batch vs serial | Batch parity commands below | byte-identical hypotheses and CPU tensor parity | MUST PASS | PASS |
| VAD | voice activity detection | n/a | not advertised by the model package | OUT OF SCOPE — model package contains no VAD component | SKIP |
| Diarization | speaker attribution | n/a | not advertised by the model package | OUT OF SCOPE — model package contains no diarization head | SKIP |

## Batch parity

Use the tracked sample paths in the golden JSON to reproduce the text and
encoder checks. Set `model` to the F32 GGUF path.

```bash
golden=tests/golden/batch/kroko-asr-xl-en-offline.cpu.json
uv run python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["texts"], sep="\n")' \
  "$golden" > build/kroko-batch.list
uv run scripts/batch_parity.py --model "$model" --list build/kroko-batch.list \
  --batch-sizes 2,4,8 --backend cpu --golden-in "$golden"
for batch in 2 4 8; do
  head -n "$batch" build/kroko-batch.list > "build/kroko-tensors-b${batch}.list"
  uv run scripts/batch_tensor_parity.py --model "$model" \
    --list "build/kroko-tensors-b${batch}.list" --batch "$batch" --backend cpu --dump-name enc.out
done
```

## Accuracy

On the eight tracked batch fixtures, CPU encoder outputs matched bit for
bit at batch sizes 2, 4 and 8 with the parallel path active.

On all 2,620 LibriSpeech test-clean utterances, the original Sherpa
package measured 1.67% WER and C++ F32 measured 1.68%, passing the
+0.01-point ref-dtype gate. A full sweep was run for every decode mode and
every preset:

| Preset | greedy | modified_beam | prefix_beam |
| --- | ---: | ---: | ---: |
| F32 | 1.68% | 1.68% | 1.70% |
| F16 | 1.68% | 1.68% | 1.70% |
| Q8_0 | 1.68% | 1.68% | 1.69% |
| Q6_K | 1.68% | 1.69% | 1.68% |
| Q5_K_M | 1.68% | 1.68% | 1.69% |
| Q4_K_M | 1.68% | 1.68% | 1.67% |

Every run decoded all 2,620 utterances without errors. Greedy is the
validated default and the reference-dtype gate is measured on greedy; the
beam cells are family-local experimental evidence, since the WER runner
stamps `greedy+default-fallback` in its batch recipe regardless of the
runtime mode. The matrix matches the repository's standard quant types.
Q6_K and Q5_K_M were slower than Q8_0/Q4_K_M on the validated CPU path, but
remain available for consistency with other model families. See the
[porting log](../../../reports/porting/kroko/kroko-asr-xl-en-offline/_porting-log.md)
for measurements. The generated WER summary is stored locally at
`reports/wer/kroko-asr-xl-en-offline.librispeech-test-clean.summary.md`.

## Notes

- GGUFs for this family are **local/gated only**. No public or private HF upload, no Modal upload, and no GGUF download links in the PR. Reviewers download the pinned source through Banafo's official gate under their own recorded acceptance and convert locally.
- Every distributed copy must carry unmodified `LICENSE-2.1.txt`, copyright notices, covered release, official repository and acceptance links, plus the §5.2 conversion notice. User-facing docs must carry the exact §8.4 credit: `Speech recognition by Kroko.ai` with a link to https://kroko.ai.
- §4 eligibility (Group Revenue below US$1M or a separate agreement) is unresolved for downstream commercial use; non-production evaluation on DGX is covered by §4.6.
- Decode mode is frozen to greedy across oracle, C++ validation, and the reference-dtype WER gate. The three runtime modes are family-local env-var features with full sweep evidence above.
- The default synthetic smoke uses an explicit `stt.kroko.synthetic_fixture` toy GGUF. It is load-only; inference returns `TRANSCRIBE_ERR_NOT_IMPLEMENTED`. Real GGUFs never set this flag.
