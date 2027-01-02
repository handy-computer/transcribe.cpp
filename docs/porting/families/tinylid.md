# TinyLID (language ID)

Status: implemented (LANGID role); tolerance sign-off pending human review.
Ported from TinyASR's `tinylid` model
(`dkaraush/tinyasr` `c2e03f26`, `TelegramMessenger/TinyASR` revision
`0b8ad96c`).

TinyLID is a small spoken-language classifier: a Whisper-tiny encoder
(4 pre-LN layers, d=384, 6 heads), attention pooling over the valid encoder
frames, and a linear head over 79 labels (78 languages plus `other`). It is
not a transcription model. The family only produces logits; the LANGID role
dispatcher (`src/transcribe-langid.cpp`) owns the crop to the first
`transcribe_langid_info::max_audio_ms` (30 s), the allowed set, softmax,
`allowed_mass` and ranking (`docs/langid.md`).

The shipped model is `models/tinylid.bin.gz` (~4.4 MB, 4-bit grouped weights)
inside the TinyASR repository. The converter parses the TLID v1 binary,
dequantizes the weights to F32, and writes a GGUF for this family. Block
quantization belongs to `tools/transcribe-quantize`.

## Identity

- Family key / GGUF architecture: `tinylid`
- Upstream runtime: `https://github.com/dkaraush/tinyasr` (`src/lid/mod.rs`)
- Model repo: `TelegramMessenger/TinyASR` (`models/tinylid.bin.gz`)
- Model revision: `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`
- License: Apache-2.0
- Variants: `tinylid` (79 labels)

## Reference

- Canonical reference: `tinyasr::lid::Model::predict` in `Mode::Fast`
  (`dkaraush/tinyasr` `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`).
- Front end: Whisper log-mel (`400`-point Hann window, hop `160`, `80` mel
  bins, reflect padding, `10*log10(max(x, 1e-10))`, clamp to `max - 8`,
  `(x + 4) / 4`) implemented by the shared `transcribe-mel` (`normalize =
  "per_utterance"`, `window = "hann_periodic"`, `pad_mode = "reflect"`).
  The filterbank is the model's own and is stored in the GGUF.
- Fast mode pads the clip to whole 20 ms encoder frames and pools only over
  the frames that saw real audio; the dispatcher's 30 s crop bounds the
  encoder to at most 1500 frames.

## GGUF contract

Keys: `stt.variant`, `stt.frontend.*` (`sample_rate = 16000`,
`n_fft = 400`, `hop_length = 160`, `win_length = 400`, `num_mels`,
`window = hann_periodic`, `pad_mode = reflect`, `log_clamp_min = 1e-10`,
`top_db = 0`, `normalize = per_utterance`), `stt.tinylid.*` (`d_model`,
`n_heads`, `n_layers`, `max_positions`, `ffn_dims`), and
`stt.langid.labels.{codes,names,aliases}`.

Tensors (names follow the `tools/transcribe-quantize` rules):

- `frontend.mel_filterbank` F32, ne `[201, n_mels]`
- `enc.conv.{0,1}.weight` conv bucket, ne `[3, IC, OC]`; biases F32
- `enc.layers.<i>.{norm1,norm2}.{weight,bias}` F32
- `enc.layers.<i>.qkv.weight` linear, ne `[d, 3d]` (Q carries the
  `1/sqrt(d_head)` scale from the converter's fused QKV weights), `.bias` F32
- `enc.layers.<i>.o.weight`, `fc1.weight`, `fc2.weight` linear; biases F32
- `enc.norm_out.{weight,bias}` F32
- `enc.pool.weight` F32 (kept out of quantization by `policy.cpp`), `.bias` F32
- `enc.pool_norm.{weight,bias}` F32
- `enc.head.weight` linear, ne `[d, n_labels]`; `.bias` F32

Label aliases: `ckb=ku-Sorani`, `kmr=ku-Kurmanji`, `nb=no`, `fil=tl`,
`iw=he`.

## Commands

Conversion (F32 reference; quantize afterwards):

```bash
uv run --project scripts/envs/tinylid scripts/convert-tinylid.py \
  /path/to/tinylid.bin --out models/tinylid/tinylid-F32.gguf
build/bin/transcribe-quantize models/tinylid/tinylid-F32.gguf \
  models/tinylid/tinylid-Q8_0.gguf --quant Q8_0
```

The converter also accepts `TelegramMessenger/TinyASR` and downloads
`models/tinylid.bin.gz` at the pinned revision.

CLI:

```bash
build/bin/transcribe-cli -m models/tinylid/tinylid-F32.gguf \
  --allow en,es,fr,nl samples/fleurs-fr.wav
```

Tests:

```bash
build/bin/transcribe_tinylid_smoke
TRANSCRIBE_TINYLID_GGUF=$PWD/models/tinylid/tinylid-F32.gguf \
  build/bin/transcribe_tinylid_real_smoke
uv run scripts/test_convert_tinylid.py
```

Numerical validation against the author Rust runtime (all eight committed
FLEURS clips, tensor parity plus top-1 label parity):

```bash
uv run scripts/validate.py all --family tinylid --variant tinylid
```

## Capability Validation

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Language ID | open set | `transcribe-cli -m models/tinylid/tinylid-F32.gguf samples/fleurs-*.wav` | top-1 en/es/fr/de on the committed FLEURS clips | MUST PASS | PASS — F32 top-1 matches the Rust reference on en/es/fr/de; p within ~0.003; held-out jfk/german/ja/ru clips also match in `transcribe_tinylid_real_smoke` |
| Language ID | allowed set | `transcribe_tinylid_real_smoke` (`en,es,fr,nl` on `fleurs-en.wav`) | `en`, 4 candidates, high `allowed_mass` | MUST PASS | PASS |
| Alias table | labels | `transcribe_tinylid_real_smoke` | `ckb/kmr/nb/fil/iw` resolve to their model codes | MUST PASS | PASS |
| Determinism / threads | CPU | `transcribe_tinylid_smoke` | same ranking and logits within 1e-4 across 1 and 4 threads | MUST PASS | PASS |
| Minimum length | 500 ms | `transcribe_tinylid_smoke` | `INPUT_TOO_SHORT` below 500 ms | MUST PASS | PASS |
| Crop | first 30 s | dispatcher-owned (`docs/langid.md`) | longer input scored on its first 30 s | MUST PASS | covered by the LANGID dispatcher |
| Transcribe / translate / timestamps / streaming | n/a | `transcribe_session_init` | `UNSUPPORTED_ROLE` | OUT OF SCOPE — not an ASR model | SKIP — not exposed by runtime |

## Known differences from the upstream runtime

- **No sister-language redistribution.** Upstream `tinylid_restrict` can move
  a language's probability to its close allowed language (e.g. Ukrainian
  speech with only `ru` allowed). The LANGID role applies a masked softmax
  over the allowed labels instead, so `allowed_mass` reports the out-of-set
  probability rather than transferring it. The four-language case
  (`en/es/fr/nl`) has no sister pairs.
- **No built-in Silero VAD.** The role scores the clip directly; callers can
  run the `silero_vad` family first if they want to drop non-speech.
- **Fast mode only.** The dispatcher crops at 30 s and the family pads to
  whole 20 ms frames, matching upstream `Mode::Fast`. `Mode::Exact`
  (zero-pad to 30 s) is not exposed.
