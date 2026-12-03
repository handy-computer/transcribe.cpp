# gigaam / gigaam-v4-e2e-rnnt porting log

Surprises worth feeding back into the docs and tooling.

- **The family reference package cannot build v4.** `gigaam` at 6e4b027c
  has no `ZapformerEncoder`, and the v4 config uses a different schema
  (`cfg.encoder` / `cfg.heads` / `cfg.decodings`, two heads). The reference
  is the `modeling_gigaam.py` that the HF repo ships, in its own env
  (`scripts/envs/gigaam-v4`), so the v3 env and pin do not move.
- **A separate converter.** The weights are `model.safetensors`, the tensor
  names share nothing with the Conformer's, and the stage scalars go to
  GGUF KVs so quantization does not round them.
- **`main` and `rnnt` are different commits with the same files.** Every
  file's blob / LFS id is equal. The pin is `main` (180301a1).
- **The encoder is F16 in the checkpoint**, including the stage scalars and
  the output RmsNorm's learned scale (0.9951) and eps (7.7e-6). The
  module's constructor defaults (0.2 and 0.1) are not what the checkpoint
  holds.
- **The reference rotates by the checkpoint's F16 RoPE tables.**
  `ggml_rope_ext` computes them in F32, which was nearly all of the encoder
  drift (`enc.out` 5.7e-4 on `ru`). C++ now builds the tables at run time,
  rounded through F16, and applies them as one `mul_mat` per layer.
  `enc.out` drift is 1.0e-5.
- **Odd frame counts take a padded path.** The middle stage pairs frames,
  so an odd `T_enc` is padded by one frame and masked in the full-rate
  stages. `samples/ru.wav` (`T_enc` = 113) covers it.
- **Long-form windows must start on an even frame.** Otherwise the
  half-rate stage pairs different frames than whole-clip inference. On 12
  concatenated FLEURS clips with odd window starts, C++ was 22 word edits
  from the reference before the fix and equal after it. The smoke test
  checks `samples/dots.wav`.
- **The stage projections cancel the residual.** In stages 0 and 2,
  `proj_out * proj` is close to the identity, and the stage subtracts its
  input through it. At Q4_K about 10% of the input leaks through, which
  cost 0.74pp on FLEURS en. The quantizer keeps these six tensors at Q8_0
  in Q5_K_M and Q4_K_M (+2.8 MB).
- **Batching stays serial.** A packed-batch prototype was no faster on
  Metal (M1). It was 1.33x faster on CPU Q8_0 with length-sorted input,
  but its Q8_0 output also drifted from the serial path; not adopted.
- **Converter and loader accept only what the graph implements.** Other
  activations, a non-causal frontend, limited context, language
  conditioning, other downsampling factors, unknown config keys and
  unconverted tensors are refused.
- **`scripts/lib/test_gigaam_hf.py` expects every gigaam manifest in
  `gigaam_hf.VARIANTS`.** It now checks only author-dumper manifests;
  `scripts/test_gigaam_v4.py` covers the v4 pin.
- **`uv run scripts/wer/ingest.py fleurs` fails under Python 3.14**
  (`datasets` pickling error). `uv run --python 3.12` works.
- **The converter output is byte-identical** to the GGUFs published by the
  author of the Zapformer port
  (https://huggingface.co/70sh1/gigaam-v4-e2e-rnnt-gguf).
