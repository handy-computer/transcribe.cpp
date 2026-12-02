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

## Review fixes (2026-12-02)

From the review of #285 (vlsi), on top of the maintainer's graph-speed
commits.

- **RoPE rotates by the reference's F16 tables.** The checkpoint stores the
  RoPE cos/sin tables as F16 parameters, and the reference rotates by them;
  `ggml_rope_ext` computed them in F32, which accounted for nearly all of
  the encoder drift (`enc.out` 5.7e-4 max on `ru`). The graph now rotates
  adjacent pairs by tables built at run time, rounded through F16
  (`fill_zapformer_rope_tables`); they equal the checkpoint's bit for bit
  up to position 824 (two later entries differ by one F16 ulp), past the
  longest window. Each layer applies them as one batched `mul_mat` over q
  and k (a block-diagonal 2x2 rotation per lane pair and frame), which
  encodes 8-9% faster on Metal than rotating with element-wise ops.
  `enc.out` drift is now 1.0e-5 on `ru` and 1.1e-5 on `fleurs-en`, and `tests/tolerances/gigaam-v4.json` is
  re-derived with the same 1.5x recipe (enc.out 1.5e-3 -> 2.0e-5).
- **Windows stay within 625 frames.** Rounding a window start down could
  add a frame past `k_window_frames`; `plan_windows` now takes the
  alignment and gives up `align - 1` frames of kept stride.
- **Long-form regression test.** `transcribe_gigaam_v4_e2e_smoke` adds
  `samples/dots.wav` (35.3 s, two windows, the second would start on odd
  frame 391) with the PyTorch transcript of the same windows. Without the
  rounding it fails ("future. You" for "future you"). Exact on F32, F16
  and Q8_0; the K-quants drop a comma, so the check is skipped for them.
  The smoke now also runs on a GPU backend when one is available, which
  takes the flash-attention branch.
- **Converter and loader refuse what the graph does not implement.** The
  converter checks every `ZapformerEncoder` argument's effective value
  (config or reference default) and refuses non-SiLU activation, a
  non-causal frontend, limited-context attention, `embed_dim` other than
  the first stage dim, a downsampling factor other than 1 or the largest,
  mixed query head dims, language conditioning, unknown keys, and
  checkpoint tensors it does not convert. The loader refuses the same
  stage geometry, `causal_frontend=false`, and names the array and lengths
  on a stage-array mismatch. The F32 GGUF is byte-identical
  (`6cd32ae7…cd745`).
- **Python tests.** `scripts/lib/test_gigaam_hf.py` failed on the v4
  manifest (it expects every manifest in `gigaam_hf.VARIANTS`); it now
  checks only author-dumper manifests. `scripts/test_gigaam_v4.py` (in the
  python-bindings workflow) tests the pin, the snapshot fetch, the
  converter's and the dumper's source refusals, and the config refusals.
  The v4 snapshot is fetched through `hf_source.download_snapshot`
  (new `allow_patterns`), so an offline miss names the directory.
- **Compute context back to 4 MiB.** The 8 MiB was not needed: the
  Zapformer graph builds in 4 MiB, including with dumps on.
- **Fixture loader smoke.** `transcribe_gigaam_smoke` (default build)
  loads a toy Zapformer GGUF generated by `tests/fixtures/make_gguf_fixtures.py`
  (d_model 8, stages 1,2,1), runs 1 s of silence through it, and checks that
  eight one-change mutants (odd qdim, even conv kernel, downsampling 0, an
  intermediate factor, mixed qdim, `causal_frontend=false`, a short stage
  array, an unknown encoder type) fail with `TRANSCRIBE_ERR_GGUF`. The loader
  also refuses `feat_in` differing from `stt.frontend.num_mels`.
