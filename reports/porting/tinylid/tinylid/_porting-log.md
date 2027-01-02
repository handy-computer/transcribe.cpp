# tinylid / tinylid porting log

Surprises worth feeding back into the docs and tooling.

- **TLID v1 is a custom binary, not HF config/safetensors.** The model is a
  single `models/tinylid.bin.gz` (~4.4 MB) with a small header and 4-bit
  grouped weights (fp16 scales). `scripts/convert-tinylid.py` parses the
  header, asserts shapes, dequantizes to F32, and writes the `tinylid` GGUF.
  There is no `config.json`, `preprocessor_config.json`, or tokenizer.
- **Whisper-tiny encoder + attention pooling.** Four pre-LN layers
  (d=384, 6 heads, ffn=1536), conv stem (k=3, stride 1 then stride 2), learned
  sinusoidal positions, attention pooling over the frames that saw real audio,
  and a 79-label linear head. The QKV matrix is fused by the converter with
  the `1/sqrt(d_head)` Q scale baked in.
- **Fast mode geometry.** The dispatcher crops to 30 s; the family pads the
  clip to whole 20 ms encoder frames and pools only over `valid` frames
  (`n_samples / 320`, clamped to `[1, t_enc]`). Upstream `Mode::Exact`
  (zero-pad to 30 s) is not exposed.
- **Labels use model codes with aliases.** The 79 labels are the TLID code
  table (including `other`); modern spellings are stored as aliases
  (`ckb=ku-Sorani`, `kmr=ku-Kurmanji`, `nb=no`, `fil=tl`, `iw=he`).
- **Reference is the author Rust runtime.** The canonical oracle is
  `dkaraush/tinyasr` `tinyasr::lid::Model::predict(..., Mode::Fast)` at
  `c2e03f26`. `scripts/envs/tinylid/author_oracle.patch` adds gated tensor
  dumps and `examples/dump_lid.rs`; `scripts/dump_reference_tinylid_author.py`
  builds it and writes the tensors plus `prediction.json`.
- **Parity surface.** The C++ and Rust dumps cover `enc.mel.in`,
  `enc.stem.out`, `enc.layer.0..2.out`, `enc.norm.out`, `enc.pool.score`,
  `enc.pooled`, and `enc.logits` (pre-softmax). The final layer is not dumped
  because Rust computes only `valid` rows there while C++ computes all
  `t_enc` rows before slicing; the post-norm `enc.norm.out` is the matching
  `valid`-row tensor. Drift is dominated by the C++ F64 mixed-radix mel FFT
  vs the author F32 FFT and accumulation order; top-1 matches on all eight
  FLEURS clips. Layer-2/norm-out absolute drift (max ~4.8) is amplified by
  outlier activations and is not fully isolated yet; tolerances remain
  pending human sign-off.
- **LANGID role differences.** The role masks logits to the allowed set and
  applies a softmax; upstream `restrict()` can transfer a language's
  probability to a sister language, which is intentionally not reproduced.
  No built-in Silero VAD; callers can run `silero_vad` first.
- **Quant policy.** `enc.pool.weight` stays F32; the remaining linear weights
  follow the standard policy. `transcribe-quantize` F16/Q8_0 builds were
  smoke-tested and match the F32 top-1 on the committed clips.
