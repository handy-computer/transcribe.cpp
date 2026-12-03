# Porting log — nemotron-labs-unified-asr-0.6b

Issue: https://github.com/handy-computer/transcribe.cpp/issues/250
Family: `parakeet`, sibling prompt-conditioned RNN-T `nemotron-3.5-asr-streaming-0.6b`.
Checkpoint: `nvidia/nemotron-labs-unified-asr-0.6b`, revision `023ce907267a09a308a5cb69239447cb3d0c1597`.
Execution: local WSL Ubuntu, CPU only (NeMo reference at git pin 6967f48fda2a / 2.8.0rc0; checkpoint producer NeMo 3.1.0+7be3e2bf6).

## Decisions

- Offline-only: converter profile sets `offline_only: True`, forcing regular attention so the runtime does not advertise streaming. Upstream buffered streaming is deferred.
- Oracle uses `--offline-only --att-context 256,256` to match the C++ long-form window.
- Language contract: 25 bare codes plus `en-US`/`fr-FR`/`es-ES`; `auto` and no hint use prompt id 127 via a null hint. Literal `--language auto` is normalized at the CLI.
- F32 reference dtype measured from state_dict: 969 float32 + 24 int64 tensors.
- Long-form case: `samples/ru-long-padded.wav` (3385 -> 3392 mel frames) gives 424 encoder frames on both sides, so all activations are value-compared.

## Surprises / tool fixes

1. `.nemo` is an uncompressed tar; read `model_config.yaml` with `tar -xOf`.
2. Both the dumper and WER runner checked `model.cfg.encoder.att_context_style` (stale `chunked_limited_with_rc`) instead of the patched runtime style. They now check `model.encoder.att_context_style` and reject non-regular styles when `--att-context` is requested.
3. `validate.py --model` is the pinned `.nemo` reference and `--gguf` is the C++ artifact; they must be separate. No absolute local path is stored in the manifest.
4. NeMo `transcribe([wav], target_lang=...)` needs a manifest with `lang`/`source_lang` and `custom.prompt_mode=langID`; the canonical dumper instead applies the prompt manually.
5. Magnitude-aware provisional tolerances were too tight for conv-heavy FastConformer intermediates; final budgets follow `parakeet.json`, with tight output-adjacent gates.
6. Word timestamps: `hyp.timestamp['word']` from NeMo `transcribe(..., timestamps=True)` matched all 19 CLI words on `fleurs-fr.wav` within the 80 ms stride.
7. Structural and decoder smokes were extended for this plain RNN-T variant (vocab 4095, no TDT duration head, 28 language strings, streaming off).

## Evidence

- Preflight A: PASS with expected warnings (dtype/capabilities checked later); Preflight B: PASS.
- `validate.py all`: 20/20 tensors within tolerance on jfk / fleurs-fr / fleurs-es / ru-long-padded; exact transcripts. Only `enc.pos_emb` shape differs on short clips; overlapping values agree.
- `ctest --test-dir build`: 65 passed, 31 skipped, 0 failed; structural + decoder real-model smokes reported separately and both PASS.
- Batch golden: 8 repo-relative WAVs, gated at sizes 2/4/8; tensor parity bit-exact at batch 4.
- WER on 512 LibriSpeech test-clean: NeMo reference, C++ F32 batch 1 and batch 8 all 1.3557%.
- Quant matrix F16/Q8_0/Q6_K/Q5_K_M/Q4_K_M generated and CLI-smoked.
- `clang-format.sh --check`: clean; `git diff --check`: clean.

## Replay commands

- `uv run scripts/validate.py all --family parakeet --variant nemotron-labs-unified-asr-0.6b --model <pinned .nemo> --gguf models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf`
- `printf '%s\n' samples/{jfk,fleurs-fr,fleurs-es,fleurs-de,fleurs-en,fleurs-ru,ja-long,ru-long-padded}.wav > /tmp/batch8.txt`
- `uv run scripts/batch_parity.py --model <gguf> --list /tmp/batch8.txt --batch-sizes 2,4,8 --backend cpu --language en --golden-in tests/golden/batch/nemotron-labs-unified-asr-0.6b.cpu.json`
- `uv run scripts/wer/score.py <report>.jsonl` (the scorer writes `<report>.score.json`; do not redirect stdout).

## Out of scope (publication)

HF card/catalog, canonical GGUF upload, FLEURS scores, and benchmark cells on M4 Max / base M4 / Ryzen 4750U. The full 2620-utterance baseline and per-quant WER are complete and are recorded above.

## Numerical comparison counts

The `20/20` comparator summary includes four C++-only debug dumps per case.
Actual value comparisons: 15 tensors on each short clip (jfk, fleurs-fr,
fleurs-es) and 16 on `ru-long-padded`; `enc.pos_emb` is shape-exempt on the
short clips. All four transcripts matched exactly.

## Exact conversion and quantization replay

```bash
uv run --project scripts/envs/parakeet scripts/convert-parakeet.py \
  nvidia/nemotron-labs-unified-asr-0.6b \
  --revision 023ce907267a09a308a5cb69239447cb3d0c1597
for Q in F16 Q8_0 Q6_K Q5_K_M Q4_K_M; do
  build/bin/transcribe-quantize \
    models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf \
    models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-${Q}.gguf \
    --quant ${Q}
done
```

The pinned `.nemo` is resolved by revision before NeMo loads it. F32 SHA256:
`fe82396af84788cceabe41c425cabbfe245f4b29bdb893a169d70120d4b3ebab`.

## DGX standard run

- Full 2620-utterance WER report/score pairs for reference and all six quantizations.
- `TRANSCRIBE_CUDA=ON` build; CUDA0 device available. Pre-fix CUDA batch 8 degraded WER for the unified RNN-T (see the CUDA batch fix section below); the fix now makes batch 8 match batch 1.
- Default CTest: 65 passed, 31 skipped, 0 failed. Both real-model smokes passed.
- `validate.py all --report`: 20/20 tensors on four cases with exact transcripts after AArch64 tolerance widening.
- CUDA benchmark: six runs over F16/Q8_0/Q4_K_M on jfk/dots, saved under reports/perf/unknown-aarch64/.

## CUDA batch fix and full gate

**Superseded (nlu-lang).** The serial fallback below is removed. The real cause
was generic, not this variant: in a variable-length batch whose length spread
exceeds the [256,256] Regular-local band, the padded queries of the short
utterances had an all -inf flash mask (key-pad -1e30 overflows the F16 cast).
CUDA flash attention has no zero-rowsum guard (CPU and Metal return 0), so the
rows became NaN and spread into the real frames: 14 of 512 hyps came out empty
(2.94%). `src/conformer/conformer.cpp` now clamps the scaled mask to -3e4 when a
key-pad mask is present (exact for rows with a real key). Modal L4, Q8_0, 512
unsorted test-clean utts: b8 1.36% = b1 1.36%. Reproducible on CPU by removing
ggml-cpu's `S == 0` guard in the flash kernel (parakeet-tdt-0.6b-v3 fails the
same way).


The unified RNN-T prompt graph produced different hypotheses at CUDA batch 8
(2.94% on the 512 subset) while the serial path produced 1.36%. The cause was a
variant-string pointer comparison in the batch dispatch, so the intended serial
fallback never engaged. `src/transcribe-asr.cpp` now uses `std::strcmp` and
falls back to the serial loop for this variant on CUDA. After the fix, CUDA
batch 8 on the subset returned 1.36%.

Full 2620-utterance F32 gate on DGX: batch 1 1.7055%, batch 8 1.7055%,
both with zero inference errors and equal to the NeMo reference. C++ used batch 1
for the published per-quant WER table; NeMo used batch 16.
