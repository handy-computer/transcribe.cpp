# gigaam / gigaam-v4-e2e-rnnt porting log

Surprises worth feeding back into the docs and tooling.

- **The family reference package cannot build v4.** `gigaam` at 6e4b027c
  has no `ZapformerEncoder`, and the v4 config is a different schema
  (`cfg.encoder` / `cfg.heads` / `cfg.decodings` at the top level, two
  heads) from the v3 one (`cfg.model.cfg`). The reference is the
  `modeling_gigaam.py` the repo ships, imported from the pinned snapshot
  by `scripts/lib/gigaam_v4_hf.py`, in its own env
  (`scripts/envs/gigaam-v4`), so the v3 env, pin and reference do not move.
- **A separate converter, not a `VARIANT_PROFILES` entry.** The weights
  are `model.safetensors` (v3 and Multilingual: `pytorch_model.bin` or the
  package download), the tensor names have nothing in common with the
  Conformer's, and the scalar stage parameters (`input_scale`,
  `residual_scales`, the output RmsNorm scale and eps) go to GGUF KVs
  instead of tensors, so they stay exact under quantization.
  `scripts/test_convert_gigaam.py` compared every gigaam golden manifest
  with `convert-gigaam.py`'s profiles; it now skips manifests whose
  reference is not `dump_reference_gigaam_author.py`, and a new case
  checks the v4 manifest against the pin.
- **The converter output is byte-identical to the GGUFs published by the
  author of the Zapformer port** (https://huggingface.co/70sh1/gigaam-v4-e2e-rnnt-gguf):
  F32 sha256 `6cd32ae7…cd745`, Q8_0 `debd6179…e3e29`.
- **`main` and `rnnt` are different commits with the same files.** The
  model card says `main` is the rnnt revision; `rnnt` (9fe3ebf5) re-applies
  the same commit message on top of `main` (180301a1), and every file's
  blob / LFS id is equal. The pin is `main`.
- **The encoder is F16 in the checkpoint**, 349 of 373 tensors, including
  the stage scalars and the output RmsNorm's learned scale (0.9951) and eps
  (7.7e-6); the module's constructor defaults, 0.2 and 0.1, are not what
  the checkpoint holds. The 24 F32 tensors are the two heads and the mel
  buffers. The converter bakes the OrthogonalLinear weight_scale into the
  stage proj / proj_out weights, so those are not exact upcasts in the F32
  GGUF, and the F16 GGUF re-rounds them along with the heads.
- **The Conformer's per-block dumps do not map onto Zapformer.** C++ now
  dumps `enc.stage.<s>.out` for each stack, taken before the frame
  unstacking so the shape matches the PyTorch `ZapformerStack` output
  without a reshape on either side.
- **Odd frame counts take a padded path.** The middle stack stacks frame
  pairs, so an odd `T_enc` is padded by one frame, masked in the
  full-rate stacks' attention and convolution, and dropped before the
  final norm. `samples/ru.wav` has `T_enc = 113`, so the `ru` golden case
  covers it; `fleurs-en` (264) covers the even path.
- **No fixture smoke.** The gigaam family has no synthetic-GGUF smoke test
  for v3 either; v4 adds the real-model public-ABI smoke
  (`transcribe_gigaam_v4_e2e_smoke`), which also runs both clips through
  `transcribe_run_batch`.
- **`uv run scripts/wer/ingest.py fleurs` failed under Python 3.14**
  (`Pickler._batch_setitems() takes 2 positional arguments but 3 were
  given` from `datasets`); uv picked a 3.14 interpreter from the PATH.
  `uv run --python 3.12` works.
- **Batching.** `run_batch` keeps the per-utterance loop for Zapformer
  instead of the packed batch encode; batch results equal single runs.
- **Reference WER baseline.** `scripts/wer/run_reference_gigaam_v4_hf.py`
  runs the dumper's forward and greedy decode over a WER manifest. FLEURS
  test: reference 4.34% ru / 4.92% en, C++ F32 (Metal, batch 8) 4.35% /
  4.92%. ru is +0.0066pp, inside the family's +0.01pp gate; the F32
  hypotheses differ from the reference's on 9 of 775 ru and 8 of 647 en
  utterances, all near ties.
- **Long-form windows start on an even frame.** Audio past 25 s is
  encoded in overlapping windows whose start (`a - 50`) can be odd, and the
  half-rate stack pairs frames from the window's first frame, so the pairs
  inside the window were shifted against whole-clip inference. Window
  starts are now rounded down to the largest downsampling factor. Checked
  on 12 concatenated FLEURS clips (34-98 s, each with an odd window start):
  C++ F32 equals PyTorch run with the same windows on all 12 (before the
  change, 22 word edits against it). WER against the FLEURS text did not
  move measurably (ru equal; en within 6 words on 6 clips).
- **Loader checks for stage geometry.** A GGUF with an odd `qdim`, an even
  conv kernel, a zero downsampling factor or one that does not divide the
  largest, now fails to load with `TRANSCRIBE_ERR_GGUF` instead of asserting
  inside ggml.
