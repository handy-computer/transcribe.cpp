# Porting log — nemotron-labs-unified-asr-0.6b

Issue: https://github.com/handy-computer/transcribe.cpp/issues/250.
Checkpoint: `nvidia/nemotron-labs-unified-asr-0.6b` at
`023ce907267a09a308a5cb69239447cb3d0c1597` (`.nemo`, produced by NeMo 3.1.0).
Family: `parakeet`. Nearest siblings: `parakeet-unified-en-0.6b` (same
encoder style and streaming menu) and `nemotron-3.5-asr-streaming-0.6b`
(same `EncDecRNNTBPEModelWithPrompt` language prompt).

## Architecture

24-layer FastConformer, d_model 1024, 128 mels, `use_bias=true`,
`xscaling=true`, plain RNN-T head (vocab 4095, no TDT durations). The
encoder output is concatenated with a 128-slot one-hot language prompt and
projected by a two-layer MLP before the joint. The prompt dictionary has
118 keys; `auto` is slot 127. No `<lang-XX>` tokens exist.

`att_context_style=chunked_limited_with_rc`, `att_context_size=[-1, -1]`,
buffered streaming menu `L ∈ {70}`, `C ∈ {1, 2, 7, 13}`,
`R ∈ {0, 1, 2, 3, 4, 7, 13}`, the same as parakeet-unified-en.
`conv_context_style=dcc` is stored by NeMo but never read at inference;
the depthwise conv is plain symmetric `[4, 4]`.

## Decisions

- **Native attention style.** The first version of this port forced
  `regular` attention (`offline_only`), which disabled streaming and applied
  the `[256, 256]` long-form window to clips over 20.5 s. The converter now
  keeps `chunked_limited_with_rc`: offline is full attention as in NeMo,
  and buffered streaming is available.
- **Language prompt in buffered streaming.** `emit_buffered_chunk` fills
  the prompt one-hot for every chunk, over the whole
  `[left | chunk | right]` window before the left frames are dropped, as
  NeMo's buffered loop does. It was previously left uninitialized.
- **Languages.** Comparing each prompt-kernel column with the untouched
  slots shows trained prompts for the 25 card languages and `auto` (plus
  ar, tr, no and weakly ko, which are not advertised). `es-ES` (slot 2),
  `en-GB`, `pt-BR`, `fr-CA` and the other inherited keys are untrained.
  The GGUF advertises the 25 bare codes. Dictionary keys on an advertised
  slot (`en-US`, `fr-FR`, ...) and `auto` are accepted as aliases through
  the new family alias hook; everything else returns
  `TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE`.
- **Long audio.** NeMo's offline full attention needs 43 GB at 14 min and
  runs out of memory past about 21 min on a 128 GB Mac. Its `[256, 256]`
  window is as accurate on long-form sets (TED-LIUM 3.46% vs 3.50%,
  Earnings-22 16.19% vs 17.53%). The C++ encoder stays near-linear in
  memory under full attention, but its time grows quadratically (M4 Max
  CPU, 20 min: 233 s full vs 30 s windowed). Unified checkpoints therefore
  run full attention up to 120 s and the `[256, 256]` window above
  (`TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S`). This also applies to
  parakeet-unified-en, re-validated on the same sets (TED-LIUM 3.14% =
  NeMo window; Earnings-22 14.38% vs NeMo window 14.40%; LibriSpeech
  unchanged).
- **Buffered geometry.** Any `(L, C, R)` with `C >= 1` frame runs (NeMo's
  loop accepts any tuple, and the card's 560ms row, `(70, 2, 5)`, is off
  the training menu). Windows over 120 s are rejected.
- **Quantization.** Standard recipes for all six presets. A per-tensor
  Q4_K_M recipe search recovered part of its multilingual loss at +32 MB
  and was not adopted.

## Reference

Tensor dumps use the in-tree NeMo 2.8 env (`scripts/envs/parakeet`) with
`--offline-only` and no attention override. Stock NeMo 3.1 running the
card's `transcribe(..., target_lang=...)` recipe agrees with it to 2.7e-5
on the encoder output and gives identical LibriSpeech transcripts.

LibriSpeech test-clean: NeMo 1.7017% under `scripts/wer/score.py`. The
card's 1.38% comes from the Open ASR Leaderboard scorer, which counts
joined and split compounds as matches; the same NeMo output scores 1.377%
under it.

## CUDA batch divergence

A variable-length batch whose lengths differ by more than the
`[256, 256]` band gives padded queries of short utterances an all -inf
flash-attention mask row after the F16 cast. CPU and Metal flash kernels
return 0 for a zero row sum; CUDA divides 0/0. The NaN reaches real frames
through the conv module and the next layer's padded keys, and the
utterance decodes empty. The fix clamps the scaled mask to -3e4 when a
key-pad mask is present (`src/conformer/conformer.cpp`); rows with a real
key are unchanged. The PR author found the same cause independently and
reported it on nemotron-3.5; the clamp replaces both the variant-string
serial fallback and the author's sentinel change. Modal L4, Q8_0, 512
unsorted LibriSpeech utterances, WER batch 1 / batch 8:

| Build | nemotron-labs-unified | nemotron-3.5 | parakeet-tdt-0.6b-v3 |
| --- | --- | --- | --- |
| no fix | 1.35 / 1.35 | 2.15 / 45.0 (283 empty) | 1.58 / 9.76 |
| clamp | 1.35 / 1.35 | 2.15 / 2.13 | 1.58 / 1.56 |

parakeet-ultra builds a key-pad mask for single utterances; its
`validate.py all` (jfk, dots, dots-full) is bit-identical with and without
the clamp.

## Evidence

| Check | Result |
| --- | --- |
| `validate.py all` (jfk, fleurs-fr, fleurs-es, ru-long-padded) | all compared tensors within tolerance, exact transcripts |
| LibriSpeech test-clean, F32 | 1.7017% = NeMo |
| FLEURS, 25 languages, F32 vs NeMo 3.1 | within ±0.04 pp everywhere, language given and `auto` (means 12.13 / 13.23 vs 12.13 / 13.24) |
| FLEURS quant means (language given) | F16 12.13, Q8_0 12.12, Q6_K 12.18, Q5_K_M 12.22, Q4_K_M 12.58 |
| Buffered streaming parity, en/fr/es at (70,13,13), (70,7,7), (70,2,5), (70,1,1) | every chunk within tolerance, transcripts equal apart from a trailing `.` from the end-of-stream handling |
| Streaming WER at (70,7,7), F32 vs NeMo | LibriSpeech-512 1.40% vs 1.36%; FLEURS fr-256 8.32% vs 8.09% |
| Long-form, F32 vs NeMo `[256, 256]` | TED-LIUM 3.44% vs 3.46%; Earnings-22 (3 calls) 16.19% = 16.19% |
| Word timestamps vs NeMo `timestamps=True` | jfk, fleurs-fr, fleurs-es: 63/63 words, 0 ms difference |
| Batch 2/4/8 | text equal to serial on CPU and Metal (F32, F16); CUDA batch 8 WER = batch 1 |
| ctest | default suite and parakeet real-model tests pass |

`auto` mode returns empty transcripts for some FLEURS clips in el (20),
ru (10), bg (6) and uk (4), and writes part of the Greek output in Latin
script; NeMo does the same. The tokenizer has no final sigma, which
roughly doubles the Greek WER (29.06% vs 13.89% with ς ignored).

Q8_0 CPU batch output differs from serial on 2 of 8 clips of a long mixed
list (`product-names`, `ja-long`); encoder outputs differ by up to 7.2e-3,
the same order as parakeet-unified-en Q8_0 on main. F32 and F16 are equal.

## Artifacts

`handy-computer/nemotron-labs-unified-asr-0.6b-gguf`:

| File | Bytes | SHA256 |
| --- | ---: | --- |
| F32 | 2506964864 | `994283d557f12a6e792ec2131109ae3b883a3207066c037a75aa8619087d4f42` |
| F16 | 1255980928 | `f6db5a525812823401d369654c83d0842527932ee384c24161b8d4ad99c94c8b` |
| Q8_0 | 740361088 | `53af479a0b724cf53a4c60931bac1808f5cee6d3c0fe52bbd29a310ad8fd662c` |
| Q6_K | 610686848 | `66a69231e2eb2f420a1749b9eaa52b26bb5376e3fd0c15c00e6508de42df581d` |
| Q5_K_M | 549012352 | `d2c12832ead59a37f4702cc36fdbbc748b44aa7dba6c6fd41899d2675068c409` |
| Q4_K_M | 485229440 | `60135c7fea8cfcce6df60da3edfc2de7cd372238b6dc32f8308d1e1b78eb3e21` |

Speed rows: Apple M4 Max, Ryzen 7 PRO 4750U, and an Apple M1 standing in
for the base Apple M4 (`speed_opt_in`, with a base-M4 speed exception).

## Replay

```bash
uv run --project scripts/envs/parakeet scripts/convert-parakeet.py \
  nvidia/nemotron-labs-unified-asr-0.6b
uv run scripts/quantize-all.py \
  models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf
uv run scripts/validate.py all --family parakeet --variant nemotron-labs-unified-asr-0.6b \
  --model <pinned .nemo>
uv run --project scripts/envs/parakeet scripts/validate_buffered_streaming.py \
  --nemo <pinned .nemo> \
  --gguf models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf \
  --audio samples/fleurs-fr.wav --language fr --out <dir>
```
