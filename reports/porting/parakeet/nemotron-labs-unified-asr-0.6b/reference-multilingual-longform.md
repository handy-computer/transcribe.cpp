# nemotron-labs-unified-asr-0.6b: NeMo 3.1 multilingual and long-form references

Env: `scripts/envs/parakeet-nemo31` (NeMo Speech r3.1.0 `025b61cb8`), stock `transcribe()`.
MPS, fp32, run serially. Checkpoint @ `023ce907`. Hyp/score files live under `reports/wer/` (gitignored).

## 1. FLEURS test, 25 languages, offline: explicit `target_lang` vs `auto`

- Driver: `scripts/wer/sweep_reference_nemo31_fleurs.sh <manifest dir>`, batch size 16.
- Manifests: nlu-lang's `tc-nlu-lang/samples/wer/fleurs-<lang>.manifest.jsonl`, read in place.
- Scoring: `score.py --language <lang>`, which uses BasicTextNormalizer outside English.
- Outputs: `reports/wer/nemotron-labs-unified-asr-0.6b-REF-nemo31-stock-<lang|auto>.fleurs-<lang>.{jsonl,score.json}`.
  The names pair 1:1 with the C++ runs.
- Comparison: `scripts/wer/compare_target_lang.py --prefix reports/wer/nemotron-labs-unified-asr-0.6b-REF-nemo31-stock`
  produces the table below and writes `…-stock.fleurs-target-lang-compare.json` with examples.

Column definitions:
- **empty e/a**: empty hypotheses, explicit / auto.
- **wrong script**: most letters are outside the language's script.
- **other lang**: langid.py, restricted to the 25 languages, tags the auto hypothesis as a
  different language from the explicit one.

| lang | n | explicit % | auto % | Δ pp | hyps differ | auto worse | empty e/a | wrong script e/a | auto other lang (langid) |
|---|---|---|---|---|---|---|---|---|---|
| bg | 658 | 11.60 | 13.52 | +1.92 | 289 | 136 | 0/6 | 0/0 | 1 (ru:1) |
| cs | 723 | 11.60 | 11.73 | +0.13 | 198 | 58 | 0/1 | 0/0 | 3 (sk:3) |
| da | 930 | 17.86 | 18.25 | +0.39 | 464 | 170 | 1/1 | 0/0 | 4 (de:1, en:1, es:1, sv:1) |
| de | 862 | 5.28 | 5.40 | +0.12 | 134 | 41 | 0/0 | 0/0 | 0  |
| el | 650 | 29.06 | 45.54 | +16.48 | 621 | 532 | 0/20 | 0/27 | 1 (sl:1) |
| en | 647 | 4.74 | 4.84 | +0.10 | 76 | 17 | 0/1 | 0/0 | 0  |
| es | 908 | 3.42 | 3.49 | +0.07 | 105 | 25 | 0/0 | 0/0 | 0  |
| et | 893 | 16.65 | 16.90 | +0.25 | 308 | 106 | 0/0 | 0/0 | 1 (fi:1) |
| fi | 918 | 12.48 | 13.00 | +0.52 | 298 | 122 | 0/0 | 0/0 | 0  |
| fr | 676 | 6.14 | 6.53 | +0.39 | 156 | 46 | 0/2 | 0/0 | 0  |
| hr | 914 | 10.50 | 10.64 | +0.14 | 209 | 60 | 0/1 | 0/0 | 1 (sl:1) |
| hu | 905 | 17.01 | 17.39 | +0.38 | 432 | 142 | 0/0 | 0/0 | 0  |
| it | 865 | 3.24 | 3.34 | +0.10 | 245 | 35 | 0/0 | 0/0 | 0  |
| lt | 986 | 19.87 | 20.57 | +0.70 | 535 | 209 | 0/0 | 0/0 | 0  |
| lv | 851 | 21.20 | 21.80 | +0.60 | 509 | 187 | 0/0 | 0/0 | 0  |
| mt | 926 | 18.23 | 18.50 | +0.27 | 393 | 133 | 0/0 | 0/0 | 0  |
| nl | 364 | 7.75 | 8.23 | +0.48 | 102 | 31 | 0/1 | 0/0 | 0  |
| pl | 758 | 7.26 | 7.40 | +0.14 | 201 | 61 | 0/0 | 0/0 | 0  |
| pt | 919 | 4.82 | 4.90 | +0.08 | 137 | 44 | 0/0 | 0/0 | 0  |
| ro | 883 | 10.64 | 11.16 | +0.52 | 345 | 132 | 0/1 | 0/0 | 0  |
| ru | 775 | 7.14 | 8.48 | +1.34 | 216 | 82 | 0/10 | 0/0 | 0  |
| sk | 792 | 9.75 | 9.85 | +0.10 | 186 | 55 | 4/4 | 0/0 | 1 (sl:1) |
| sl | 834 | 22.72 | 23.03 | +0.31 | 371 | 128 | 0/1 | 9/9 | 5 (hr:2, bg:1, pl:1, uk:1) |
| sv | 759 | 15.05 | 15.36 | +0.31 | 316 | 111 | 0/1 | 0/0 | 1 (da:1) |
| uk | 750 | 9.30 | 11.09 | +1.79 | 304 | 149 | 0/4 | 0/0 | 0  |
| **mean** | | 12.13 | 13.24 | +1.11 | | | | | |

Findings:
- **Drift to English (issue #250) does not happen in offline mode.** Across 20 146
  utterances, langid tags only about 25 auto hypotheses as a wrong language, mostly near neighbours
  (cs→sk, sl→hr) on already-garbled outputs. Only 1 drifted to English (da).
- **`auto` costs +1.11 pp on average, but the cost is concentrated:**
  - el +16.5 pp
  - bg +1.9 pp
  - uk +1.8 pp
  - ru +1.3 pp
  - Latin-script languages ≤ +0.7 pp
- **The non-Latin-script cost has two failure modes in `auto`:**
  1. **Empty output.** el 20, ru 10, bg 6, uk 4 utterances (plus 1–2 in some Latin-script languages).
     This is reproducible at batch size 1 and on CPU, so it is model behaviour. With the explicit
     prompt the same utterances decode fine.
  2. **Mixed or romanized Greek.** 27/650 el auto hypotheses are mostly Latin script, e.g.
     "Stoρμό τη Mésa Ana." against an explicit "Στο θερμό κλίμα τη Μέση Ανατολή…".

  The C++ `--language auto` reference must therefore expect empty and mixed-script outputs here.
  Recommend an explicit language whenever it is known.
- **Greek WER is inflated by the tokenizer, not by decoding.** The SentencePiece vocabulary has no
  final sigma `ς`, so the model never emits it, while FLEURS refs contain 2709 of them.
  - Stripping `ς` from refs takes el explicit from 29.06% to 13.89% (card el: 13.36).
  - Stripping it takes el auto from 45.54% to 34.28%.
  - Report Greek with a `ς`-stripped (or σ-folded on both sides) normalizer when comparing to the card.
  - Other vocabulary gaps are negligible: ru `ё` (154 ref chars, emitted as `е`), el `ΐ` (7),
    and stray `ğ`/`ş` in foreign names.

## 2. Long-form: offline full attention vs [256,256] local vs buffered streaming

- Driver: `scripts/wer/longform_reference_nemo31.py`, one subprocess per file and mode.
- Peak memory is `/usr/bin/time -l` "peak memory footprint", which includes MPS buffers and the
  ~5–7 GB load baseline.
- `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6` caps MPS at 64.5 GiB so a run cannot swap the shared machine.
- Modes:
  - **full**: card offline, native full attention.
  - **local256**: `rel_pos_local_attn [256,256]`.
  - **buffered**: the NeMo 3.1 `speech_to_text_streaming_infer_rnnt.py` at the pinned sha, with
    left/chunk/right 5.6/1.04/1.04 s = (70,13,13) frames, `att_context_size_as_chunk=true`,
    `target_lang=en`, fp32.
- Sets:
  - `tedlium-longform`: 11 TED-LIUM 3 talks, 0.1–25.1 min, 148 min total.
  - `earnings22-full-3`: the 3 shortest full Earnings-22 calls, 14.6/19.9/20.2 min,
    `ingest.py earnings22-full --count 3`, soxr resampling.
- Output: `reports/wer/nemotron-labs-unified-asr-0.6b-REF-nemo31-{full,local256,buffered}.{tedlium-longform,earnings22-full-3}.jsonl`
  (+ `.score.json`). Rows carry `duration_s`, `wall_s`, `peak_footprint_mb`, plus `transcribe_s` and
  `mps_driver_peak_mb` for full/local256.

| Set | Mode | WER (common files) | WER (all files) | Max peak | Speed (RTFx) |
|---|---|---|---|---|---|
| TED-LIUM | full | 3.50 (10 files) | **OOM on 25.1 min** | 64.9 GB (at the cap) | 26 |
| TED-LIUM | local256 | 3.33 | 3.46 (11) | 19.3 GB | 99 |
| TED-LIUM | buffered | 3.22 | 3.40 (11) | 6.7 GB | 10–19 |
| Earnings-22 ×3 | full | 17.53 | 17.53 | 73.3 GB | 25 |
| Earnings-22 ×3 | local256 | **16.19** | 16.19 | 16.9 GB | 97 |
| Earnings-22 ×3 | buffered | 17.58 | 17.58 | 6.6 GB | 16–18 |

Full-attention memory and time per file (MPS driver peak / transcribe seconds):

| Length | Peak | Transcribe time |
|---|---|---|
| 5.7 min | 11 GB | 6 s |
| 7.7 min | 17 GB | 7 s |
| 13.9 min | 43 GB | 19 s |
| 15.4 min | 51 GB | 23 s |
| 16.4 min | 56 GB | 23 s |
| 18.3 min | 62 GB | 58 s |
| 19.5 min | 65 GB | 59 s |
| 20.8 min | 63 GB | 79 s |
| 25.1 min | OOM | — |

- Above ~18 min, time jumps 2.5× (allocator pressure at the cap).
- The 25.1 min OOM was trying to allocate 10.75 GiB for one `softmax(scores)` (8 heads × 18.8k² fp32).
- NeMo's `rel_pos` materialises several T² tensors per layer.

Findings:
- **Full attention on long audio is impractical in NeMo on MPS, and it is not more accurate.**
  - Memory grows quadratically: ~3 GB/min² scale, ~65 GB at 20 min.
  - The practical limit on this 128 GB machine is ≈15–16 min at full speed and ≈21 min at the 64.5 GiB cap.
  - WER on 10–20 min talks is equal or worse than the local window (TED 3.50 vs 3.33; Earnings 17.53 vs 16.19).
- **local256 is the best long-audio offline mode.** It is fastest (RTFx ~98), its memory grows
  linearly (NeMo ~0.6 GB/min plus the baseline), and its WER is best or near-best.
- **Buffered streaming (70,13,13)** has flat memory (~6.6 GB), is ~6× slower than local256, and
  matches or slightly beats it on TED but not on Earnings.

**Recommendation for C++ long audio:** keep full attention for short inputs, so offline gates match
NeMo stock exactly, and switch to the [256,256] local window above a threshold.

- The existing `kLongformAttContext` mechanism is the right one.
- The threshold is the open question:
  - The current >20.5 s threshold costs +0.004 pp on LibriSpeech (23 utterances change).
  - Raising it to a few minutes makes it bit-match NeMo stock on every normal-length eval set
    (FLEURS/LibriSpeech max 35 s) while bounding memory.
- Either way, the reference for the long-form gate should be NeMo with `--att-context 256,256` (local256 above).
- Buffered streaming is the streaming path, not a better offline long-audio mode.
