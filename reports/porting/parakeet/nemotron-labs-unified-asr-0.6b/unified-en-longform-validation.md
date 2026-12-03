# parakeet-unified-en-0.6b: validating c19938cd (full attention ≤ 120 s, [256,256] window above)

Setup:
- Build: a clean worktree `tc-nlu-val` at `c19938cd`, Release, Metal.
- GGUF: F32, reconverted at c19938cd from `nvidia/parakeet-unified-en-0.6b@d4ac9928`, the golden
  manifest's pinned revision.
- Runs: Metal, batch size 1, run serially.
- NeMo reference: `scripts/wer/longform_reference_nemo31.py --model nvidia/parakeet-unified-en-0.6b
  --target-lang none`, NeMo 3.1 stock, MPS fp32. NeMo full attention skips files over 21 min.

## Long-form WER (score.py)

| Set | C++ default (window > 120 s) | C++ forced full (`…_FULL_ATTENTION_MAX_S=100000`) | NeMo local256 | NeMo full |
|---|---|---|---|---|
| TED-LIUM, 11 talks | **3.14** | 3.17 | 3.14 | OOM-skipped on 25.1 min |
| TED-LIUM, the 10 talks ≤ 21 min | 2.95 | 2.98 | 2.95 | 2.98 |
| Earnings-22 ×3 | **14.38** | 15.61 | 14.40 | 15.61 |

- **Parity: C++ default matches NeMo local256.**
  - TED: 0 normalized word differences; 10/11 talks are byte-identical.
  - Earnings: 3 normalized word differences over 55 min.
- **Parity: C++ forced full matches NeMo full.** 0 word differences on every file NeMo could run.
- **The window is as good as full attention for unified-en, or better:**
  - TED: 2.95 vs 2.98.
  - Earnings: 14.38 vs 15.61.
  - This matches nemotron-labs-unified (TED 3.33 vs 3.50, Earnings 16.19 vs 17.53).
- **Speed, C++ Metal encode time summed over the set:**

| Set | Window | Full |
|---|---|---|
| TED | 61 s | 386 s |
| Earnings | 20 s | 160 s |

## Short clips unchanged

- `validate.py all --family parakeet --variant parakeet-unified-en-0.6b` (jfk): 18/18 tensors within
  tolerance, exact transcript.
- LibriSpeech test-clean, all 2620, F32, Metal, bs1:

| Build | WER | Sub / Del / Ins |
|---|---|---|
| `c19938cd` | 1.57% | 638/108/82 |
| parent `33f3a4ce` | 1.57% | 638/108/82 |

  The hypotheses are byte-identical between the two builds, 0/2620 different. Every clip is
  ≤ 35 s, so the new code path is never taken.
  - The catalog's 1.59% is a legacy-published row with an unknown engine and backend, so it is not
    comparable.
- There is no unified-en batch golden in `tests/golden/batch/`.

Files are in `reports/wer/` (gitignored):
- `parakeet-unified-en-0.6b-F32-{c19938cd,33f3a4ce}-metal-bs1.librispeech-test-clean.jsonl`
- `parakeet-unified-en-0.6b-F32-c19938cd-metal-{default,full}.{tedlium-longform,earnings22-full-3}.jsonl`
- `parakeet-unified-en-0.6b-REF-nemo31-{local256,full}.{tedlium-longform,earnings22-full-3}.jsonl`
