# nemotron-labs-unified-asr-0.6b: reference baseline (review findings 2 and 5)

Checkpoint: `nvidia/nemotron-labs-unified-asr-0.6b` @ `023ce907267a09a308a5cb69239447cb3d0c1597`
(`model_config.yaml`: `nemo_version: 3.1.0+7be3e2bf6`, class `EncDecRNNTBPEModelWithPrompt`).

## Bottom line

- **The model and every reference config we tried are correct. The gap between 1.70 and 1.38 comes from
  the scorer, not from the model.** Stock NeMo Speech 3.1, run as the card documents it, gets
  **1.7017%** under `scripts/wer/score.py`. The same hypotheses get **1.3774% (1.38)** under the
  HF Open ASR Leaderboard scorer, which is the publisher's number.
- Nearly all of the 0.32 pp comes from the leaderboard's
  `kaldialign.edit_distance(..., merge_compounds=True)`. With it, split and joined compounds
  ("break water"/"breakwater", "horse play", "co exist", "water mill") count as 0 errors.
  Its normalizer differs from the `whisper_normalizer` package by only +0.015 pp.
- NeMo 2.8 with `_patch_conformer_for_offline` (regular style, dcc dropped) and **full attention**
  gives **byte-identical hypotheses** to stock NeMo 3.1 on all 2620 utterances. Encoder outputs
  agree to ≤3e-5 abs.
- The PR oracle's 1.7055% comes entirely from `--att-context 256,256`. That flag changes 23 of
  the 73 utterances longer than 256 encoder frames (all ≥ 20.8 s), for a net +2 word errors. The
  same window in NeMo 3.1 reproduces 1.7055% byte for byte.

## Environment

- `scripts/envs/parakeet-nemo31`: Python 3.12, `nemo-toolkit[asr]` from
  `NVIDIA-NeMo/Speech@025b61cb8` (head of the `r3.1.0` release branch; it contains the producer
  commit `7be3e2bf6`; reports `3.1.0+025b61cb8`), torch 2.15.0. `uv sync` worked unchanged on macOS.
- `scripts/wer/run_reference_parakeet_nemo_stock.py` runs the card's recipe exactly:
  `ASRModel.restore_from(<pinned .nemo>)`, `.eval()`,
  `transcribe(paths, batch_size=N, target_lang=...)`. There is no patch and no encoder bypass.
  `--att-context L,R` exists only for the ablation.
- `scripts/wer/score_open_asr_leaderboard.py` re-scores any run.py JSONL with the leaderboard's own
  normalizer and alignment (`huggingface/open_asr_leaderboard@cea6c49`, cloned on first use). It
  prints whisper_norm+jiwer, oal_norm+jiwer, oal_norm+kaldi and oal_norm+kaldi_merge.
- The runs used `--device mps` because CPU was ~0.09 utt/s on the loaded shared machine; MPS ran at
  ~8 utt/s. On the first 64 utterances, CPU and MPS hypotheses are identical, and the NeMo 2.8
  (MPS) and 3.1 (MPS) full-attention runs match on all 2620. The NeMo 2.8 runs use the existing
  `scripts/wer/run_reference_parakeet_nemo.py` (PR oracle path:
  preprocessor → encoder → `apply_prompt` → greedy).

## Results: LibriSpeech test-clean, all 2620 utterances

| Config | NeMo | target_lang | bs | attention | score.py | OAL (merge) | hyps ≠ stock |
|---|---|---|---|---|---|---|---|
| **stock (card recipe)** | 3.1 | en | 16 | full (native `chunked_limited_with_rc`, [-1,-1,-1]) | **1.7017** | **1.3774** | — |
| stock | 3.1 | en | 1 | full | 1.7017 | 1.3774 | 0 |
| stock | 3.1 | auto | 16 | full | 1.7055 | 1.3849 | 210 (mostly punctuation/case) |
| stock + window | 3.1 | en | 16 | rel_pos_local_attn [256,256] | 1.7055 | 1.3811 | 23 |
| PR offline patch, full | 2.8 | en | 16 | regular, full | 1.7017 | 1.3774 | 0 |
| **PR oracle** | 2.8 | en | 16 | regular + [256,256] | 1.7055 | 1.3811 | 23 (= the 3.1 window run) |

Scorer breakdown for the stock run:

| Scorer | WER % |
|---|---|
| whisper_normalizer (score.py) + jiwer | 1.7017 |
| OAL `EnglishTextNormalizer` + jiwer | 1.7170 |
| OAL normalizer + kaldialign, no compound merge | 1.7170 (S708 D100 I102) |
| OAL normalizer + kaldialign `merge_compounds=True` (leaderboard) | **1.3774** (S617 D55 I58) |

Publisher card: 1.38. Matched.

Files (gitignored, under `reports/wer/`, each with `.score.json` and `.oal-score.json`):
`nemotron-labs-unified-asr-0.6b-REF-{nemo31-stock-en-bs16, nemo31-stock-en-bs1, nemo31-stock-auto-bs16,
nemo31-local256-en-bs16, nemo28-proracle-en-bs16, nemo28-regular-full-en-bs16}.librispeech-test-clean.jsonl`.

## How NeMo 3.1 configures this encoder offline (r3.1.0 @ 025b61cb8)

`nemo/collections/asr/modules/conformer_encoder.py`:
- L993-994 (`_calc_context_sizes`): with `att_context_style == "chunked_limited_with_rc"`, the code
  sets `att_context_size_all = [[-1, -1, -1]]` regardless of the cfg's `att_context_size: [-1,-1]`.
  The default `self.att_context_size` therefore becomes `[-1,-1,-1]`, confirmed at runtime.
- L697-702 (`forward_internal`): eval always uses `self.att_context_size`. Random context sampling
  only happens when `self.training`.
- L906 (`_create_masks`): the chunked mask is built only when
  `sum(att_context_size) != -3`. With `[-1,-1,-1]` the mask is all-ones and only padding is
  masked, so offline is **full attention**. This is the same mask as `regular` with [-1,-1].
- L389-390: `conv_context_style` is asserted in {regular, dcc} and stored. **No code in the
  released NeMo reads it**: `git grep conv_context_style` and `git grep dcc` over `nemo/` and
  `examples/` find nothing else at r3.1.0, at the producer commit `7be3e2bf6`, or on main
  `4b4930a5c`. The conv padding comes from `conv_context_size`, which defaults (L1019-1021) to
  symmetric `[4, 4]` for kernel 9, the same as `regular`. **dcc does nothing at inference** in
  public NeMo, offline or streaming. Dynamic Chunked Convolution lives only in the (unreleased)
  training code.
- L393-403: `att_chunk_context_size` is validated and stored. Nothing in public NeMo reads it
  either, so it is training-only metadata.
- Streaming (for the stream workstream):
  `examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py` L373-376 sets
  `encoder.set_default_att_context_size([left, chunk, right])` in encoder frames when
  `att_context_size_as_chunk=true`. This is the only place the `chunked_limited_with_rc` mask
  (L906-930) is active at inference.

Prompt path, `rnnt_bpe_models_prompt.py`:
- `transcribe()` forwards `target_lang` (L637-690).
- `_transcribe_forward` (L621-634) resolves it through `resolve_prompt_language` (`en` → 0,
  `auto` → 127).
- `forward()` encodes (L404), concatenates the one-hot prompt and applies `prompt_kernel`
  (L407-430). This matches `apply_prompt` in `scripts/dump_reference_parakeet_nemo.py`.
- Dither is off at inference in two ways: `transcription.py` L457-459 sets it to 0 inside
  `transcribe()`, and `features.py` L640-642 applies it only when training.

Tensor check: mel and prompt-conditioned encoder output from stock 3.1 `model.forward(...)` vs
NeMo 2.8 + offline patch + `encoder` + `apply_prompt`, en prompt, CPU:

| Clip | mel max abs diff | encoder max abs diff |
|---|---|---|
| `jfk` (138 enc frames) | 1.9e-6 | 1.4e-6 |
| `ru-long-padded` (424 frames, full attention) | 2.9e-6 | 2.1e-6 |
| `fleurs-fr` | 3.3e-4 (of 18.7) | 2.7e-5 |

## What later gates should use

- **Reference for offline gates (tensor dumps, WER): full attention, no 256 window.** This is
  NeMo's stock offline behaviour for this checkpoint. Either env produces it:
  - stock 3.1 via `run_reference_parakeet_nemo_stock.py`, or
  - NeMo 2.8 + `--offline-only` **without** `--att-context`.
  The two are numerically equivalent. Drop `--att-context 256,256` from the oracle. On test-clean
  it costs only +0.004 pp, but it is not what NeMo/the card does, and on long-form audio it diverges
  materially.
- The C++ side must match this. `offline_only`/`regular` must not trigger the
  `kLongformAttContext` [256,256] default for this variant (finding 2), or the WER gate should pin
  full attention (`TRANSCRIBE_PARAKEET_ATT_CONTEXT=-1,-1` equivalent). Full attention on very long
  inputs is then a memory question, not a correctness one.
- **WER target:** compare C++ against the stock reference hypotheses: 1.7017% under `score.py`,
  1.3774% under the OAL scorer. Quote the card comparison with
  `scripts/wer/score_open_asr_leaderboard.py`, not `score.py`.
- **`scripts/dump_reference_parakeet_nemo.py` does not need to change to dump stock-3.1 tensors.**
  On NeMo 2.8, its offline patch gives the same encoder as stock 3.1, because dcc and
  `att_chunk_context_size` are inert at inference and full-context `chunked_limited_with_rc`
  equals regular/full. Only the oracle invocation changes: drop `--att-context 256,256`.
  - For the tensor dumps it is still worth recording which NeMo produced them. The 3.1 env is
    available if anyone wants to dump there. On 3.1 the patch is unnecessary but harmless. Its
    `att_context_style` checks would see `chunked_limited_with_rc`, so dumping on 3.1 without
    `--offline-only` would need the style check relaxed. On 2.8 nothing changes.
- **Streaming references should use NeMo 3.1, the producer version.** The 2.8rc0 pin does have
  the `chunked_limited_with_rc` mask (its `conformer_encoder.py` L843), but its prompt plumbing
  differs: `transcribe` defaults `target_lang` to "auto", the dataloader defaults to 'en-US', and
  bare codes are not resolved. The card documents the 3.1 chunked script with
  `att_context_size_as_chunk=true` and `target_lang`. Since dcc is a no-op in public NeMo, the C++
  buffered path should use plain symmetric conv on the buffer.
