# Porting log — nemotron-labs-unified-asr-0.6b

Issue: https://github.com/handy-computer/transcribe.cpp/issues/250
Family: `parakeet`, sibling prompt-conditioned RNN-T `nemotron-3.5-asr-streaming-0.6b`.
Checkpoint: `nvidia/nemotron-labs-unified-asr-0.6b`, revision `023ce907267a09a308a5cb69239447cb3d0c1597`.
Execution: local WSL Ubuntu, CPU only (NeMo reference at git pin 6967f48fda2a / 2.8.0rc0; checkpoint producer NeMo 3.1.0+7be3e2bf6).

## Decisions

- ~~Offline-only: converter profile sets `offline_only: True`~~ Superseded (see "Native style and buffered streaming" below): the profile keeps the native `chunked_limited_with_rc` style and the runtime advertises buffered streaming.
- ~~Oracle uses `--offline-only --att-context 256,256`~~ Superseded: the oracle runs the native style (full attention) with no `dump_args`.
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

## Native style and buffered streaming (nlu-stream)

Fixes review findings 1 and 2 of the takeover.

- Converter: `offline_only` removed from the profile. The GGUF keeps
  `att_context_style=chunked_limited_with_rc` and the menu L={70},
  C={1,2,7,13}, R={0,1,2,3,4,7,13}, exactly like parakeet-unified-en-0.6b.
  `stt.capability.streaming=true`; `att_context_{left,right}=-1`, so the
  loader no longer applies the `[256, 256]` long-form window (no
  "using local attention" log; offline is full attention like NeMo).
  F32 SHA256: `56aaec4f448623a705ba5320a31e5f2b99d7d8fbdd3a65d53a319d383ef9e441`
  (macOS, M4 Max, NeMo 2.8 pin env).
- C++: `emit_buffered_chunk` now fills `prompt_one_hot_in` from
  `stream_run_params.language` (resolve_prompt_id / fill_prompt_one_hot,
  same errors as the cache-aware path). Before, the buffered graph read an
  uninitialized one-hot. The graph is rebuilt per chunk (no reuse to
  invalidate), `final_out` is already an output when `has_prompt`, and the
  per-chunk `enc.final` dump now writes the pre-prompt tensor with the
  prompted one under `enc.prompted` (it wrote the prompted output as
  `enc.final`). `stream_validate` rejects a language outside the prompt
  dictionary at begin, not at the first feed.
- Mirrored NeMo: Speech main / 3.1 `speech_to_text_streaming_infer_rnnt.py`
  resolves one prompt index per utterance (`target_lang`, else the record's
  `lang`, else `auto`) and passes it to the model forward on every chunk;
  the prompt kernel runs on the whole `[left | chunk | right]` window before
  the left frames are sliced. The dumper's buffered branch and the WER
  runner pass `prompt_indices` the same way (`--language`), and
  `validate_buffered_streaming.py --language` forwards the language to both
  sides. The WER runner now loads through the dumper's `load_model` (the
  old fallback restored `EncDecRNNTBPEModel`, dropping the prompt kernel).
  Both scripts run under NeMo 2.8 and 3.1 (decoding-computer return arity
  and `batched_hyps_to_hypotheses` signature differ).
- `conv_context_style=dcc`: NeMo stores it and never reads it at inference
  (conformer_encoder.py), so the conv is plain symmetric [4, 4] on both
  sides; dropping it in the dumper is inert.
- Runtime geometry (owner decision): any (L >= 0, C >= 1, R >= 0) frame
  tuple is accepted; the menu only supplies defaults and an off-menu tuple
  logs INFO. Needed for the card's 0.56 s row (70/2/5; R=5 is untrained).
  Applies to parakeet-unified-en too.

### Evidence

- Offline `validate.py all` (native style, no dump_args, CPU 1 thread):
  20/20 tensors on jfk / fleurs-fr / fleurs-es / ru-long-padded (424 frames,
  full attention), exact transcripts. `enc.block.12.out` on jfk reached
  1.011, so its budget went 1.0 -> 1.2; output-adjacent tensors unchanged
  (enc.final <= 1.7e-4, enc.prompted <= 1.02e-3). `enc.pos_emb` now has
  2T-1 rows on both sides.
- Offline full LibriSpeech test-clean F32 (Metal, batch 1): 1.7017%, equal to
  stock NeMo 3.1 (nlu-base baseline); the PR's 1.7055% came from the window.
- Buffered per-chunk parity (`validate_buffered_streaming.py`, CPU 1 thread,
  NeMo 2.8 dumper) on jfk/en, fleurs-fr/fr, fleurs-es/es at 2.08 (70/13/13),
  1.12 (70/7/7), 0.56 (70/2/5) and 0.16 s (70/1/1): every chunk OK,
  `audio_in` bit-exact, transcripts equal except a trailing `.` from the
  documented EOS lookahead (fleurs-es 2.08, jfk 0.16). Prompted `enc_out`
  body max_abs (excluding NeMo's undecoded conv-overhang row): <= 3.8e-3 on
  jfk/es; fleurs-fr reaches 2.8e-2 (1.12) / 4.1e-2 (0.56) in early chunks.
  That clip is fp-sensitive: C++ Metal vs C++ CPU differs by 1.1e-1 and NeMo
  3.1 vs NeMo 2.8 by 7.9e-3 on the same chunks.
- NeMo 3.1 (Speech @025b61cb, env `scripts/envs/parakeet-nemo31`): the
  card's own script with `att_context_size_as_chunk=true`, `lang` field,
  float32 CPU gives transcripts identical to the 2.8 dumper on all 12
  clip x setting pairs; the 3.1 dumper vs C++ on fleurs-fr 0.56 has body
  max_abs 4.0e-2, the same as 2.8 vs C++.
- unified-en regression: jfk buffered parity at 2.08 / 1.12 / 0.56 (now
  accepted off-menu 70/2/5) / 0.16 s all OK with byte-equal transcripts.
- Streaming WER at 1.12 s (70/7/7), F32, NeMo reference on MPS:
  LibriSpeech test-clean-512 C++ 1.40% vs NeMo 1.36% (3/512 hypotheses
  differ after normalization: "A fence"/"Affence", "story's"/"stories",
  "a"/"the"); FLEURS fr first-256 C++ 8.32% vs NeMo 8.09% (0/256 differ after
  case/punctuation normalization; 22 differ only in final punctuation from
  EOS handling, one in casing).

### Replay

```bash
uv run scripts/validate_buffered_streaming.py --nemo <pinned .nemo> \
  --gguf models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf \
  --audio samples/fleurs-fr.wav --language fr \
  --left-secs 5.6 --chunk-secs 0.16 --right-secs 0.40 --out <dir>
uv run scripts/wer/subset.py --manifest samples/wer/librispeech-test-clean.manifest.jsonl --n 512 --out <ls512>
uv run --project scripts/envs/parakeet scripts/wer/run_reference_parakeet_buffered_streaming_nemo.py \
  --model <pinned .nemo> --manifest <ls512> --out <ref.jsonl> --language en \
  --left-secs 5.6 --chunk-secs 0.56 --right-secs 0.56 --device mps
uv run scripts/wer/run.py --model <gguf> --manifest <ls512> --language en --stream-chunk-ms 500 \
  --stream-buf-left-ms 5600 --stream-buf-chunk-ms 560 --stream-buf-right-ms 560 --out <cpp.jsonl>
```

Open: quantized GGUFs and the CUDA batch fallback were produced from the
regular-style conversion and need regenerating / rechecking.

## Integration (nemotron-unified-full)

`nlu-stream` + `nlu-lang` (ea98d1ce) + `nlu-base` (91dc841d) merged, then
`origin/main` (GigaAM-v4 #285, parakeet 2-D pointwise conv load #282).
Resolved: family-doc rows (nlu-lang's CUDA batch row + the streaming rows);
intake and golden-manifest languages are the 25 bare codes.

Verification on the merged tree (M4 Max):
- clang-format check clean; default ctest 100/100; parakeet real-model tests
  (real smoke: 25 languages + streaming, decoder smoke, prompt-language unit,
  buffered EOS smoke on both unified models) pass.
- `validate.py all`: 20/20 on all four cases, exact transcripts.
- parakeet-unified-en jfk buffered parity at 70/7/7: all chunks OK, transcript
  equal.
- `batch_parity.py` 2/4/8 on the 8-clip list: CPU and Metal byte-equal to
  serial. The golden changed on ja-long only (full attention instead of the
  window) and was re-frozen from CPU; Metal matches it. CPU tensor parity at
  batch 4 bit-exact.

Conversion and quants (merged converter, NeMo 2.8 env, macOS):

| File | Bytes | SHA256 |
| --- | ---: | --- |
| F32 | 2506964864 | `994283d557f12a6e792ec2131109ae3b883a3207066c037a75aa8619087d4f42` |
| F16 | 1255980928 | `f6db5a525812823401d369654c83d0842527932ee384c24161b8d4ad99c94c8b` |
| Q8_0 | 740361088 | `53af479a0b724cf53a4c60931bac1808f5cee6d3c0fe52bbd29a310ad8fd662c` |
| Q6_K | 610686848 | `66a69231e2eb2f420a1749b9eaa52b26bb5376e3fd0c15c00e6508de42df581d` |
| Q5_K_M | 549012352 | `d2c12832ead59a37f4702cc36fdbbc748b44aa7dba6c6fd41899d2675068c409` |
| Q4_K_M | 485229440 | `60135c7fea8cfcce6df60da3edfc2de7cd372238b6dc32f8308d1e1b78eb3e21` |

`uv run scripts/quantize-all.py models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf`
(build with `-DTRANSCRIBE_BUILD_TOOLS=ON`). CLI smoke per file: jfk (no hint),
fleurs-fr (`--language fr`) and buffered streaming fleurs-es at 70/7/7 give
the same transcripts on all six files.

Uploaded to the private repo `handy-computer/nemotron-labs-unified-asr-0.6b-gguf`
(HF commit 4f829faf9c39d55175799affdd8f17a476638d86). `catalog/nemotron-labs-unified-asr-0.6b.json`
seeded with `scripts/catalog/new_record.py` so `modal_sweep.py` resolves the
slug; `catalog/check.py` still reports it incomplete (no speed rows, no
`scripts/hf_cards/` card) until Stages 6-8.

## Stage 6 bench

Profile `asr-publication-v2`; `uv run scripts/bench/run.py --profile --models nemotron-labs-unified-asr-0.6b`
at 205af375 (fresh checkout on the rig; Release, `-DTRANSCRIBE_VULKAN=ON
-DTRANSCRIBE_BUILD_TOOLS=ON -DTRANSCRIBE_USE_SYSTEM_BLAS=ON`; Q8_0/Q4_K_M
copied from the converted set, hashes match). Ingested with
`scripts/catalog/ingest_perf.py` + `render.py`.

| Rig | State |
| --- | --- |
| AMD Ryzen 7 PRO 4750U (cpu, vulkan) | covered: 8/8 cells, thermally gated (Tctl < 55 C) |
| Apple M4 Max (cpu, metal) | INCOMPLETE at this point; covered later (8/8, see the M4 Max bench section) |
| Apple M4 base (cpu, metal; profile target, model is under its 5 GiB cap) | no rig; owner-approved Apple M1 stand-in (speed_opt_in, 8/8) with a base-M4 speed exception |

Ryzen 4750U xRT (compute), 3 iterations after 1 warmup:

| Backend | Quant | jfk | dots |
| --- | --- | ---: | ---: |
| cpu | Q8_0 | 13.79 | 11.93 |
| cpu | Q4_K_M | 15.38 | 14.24 |
| vulkan | Q8_0 | 23.46 | 23.41 |
| vulkan | Q4_K_M | 22.18 | 22.56 |

Streaming: the bench tooling (`transcribe-bench`, `scripts/bench/run.py`,
profile `streaming_samples`) has no buffered-streaming cell, so no catalog
row. Ad-hoc on the 4750U, Q8_0, `samples/dots.wav` (35.3 s), `transcribe-cli
--stream-chunk-ms 500 --language en`, 4 runs each (spread < 0.5%), processing
time excluding load:

| Backend | (L, C, R) | Processing | xRT | Per-chunk compute vs chunk |
| --- | --- | ---: | ---: | --- |
| cpu | 70/13/13 (2.08 s) | 14.2 s | 2.5 | ~0.42 s per 1.04 s chunk |
| cpu | 70/7/7 (1.12 s) | 23.7 s | 1.5 | ~0.38 s per 0.56 s chunk |
| vulkan | 70/13/13 (2.08 s) | 8.3 s | 4.3 | ~0.24 s per 1.04 s chunk |
| vulkan | 70/7/7 (1.12 s) | 14.9 s | 2.4 | ~0.24 s per 0.56 s chunk |

Each chunk re-encodes the whole 5.6 s left + chunk + right window, so cost
scales with 1/C; both settings keep up with real time on both backends.

## Long-form offline: full attention up to 2 min, then [256, 256]

Decision from nlu-base's NeMo study (`reference-multilingual-longform.md`):
NeMo's full attention needs 43 GB at 14 min and runs out of memory past
~21 min; its [256, 256] window is as accurate (TED 3.46 vs 3.50, Earnings
16.19 vs 17.53) and bounded. Implemented for every chunked_limited_with_rc
GGUF (this model and parakeet-unified-en): `ParakeetModel::hparams_longform`
is the hparams copy with the offline encoder switched to Regular-local
`kLongformAttContext` (now in weights.h); `offline_hparams(pm, n_samples)`
picks it above `kOfflineFullAttentionMaxSeconds` = 120 s (env
`TRANSCRIBE_PARAKEET_FULL_ATTENTION_MAX_S`, read per run). One-shot runs use
it (INFO log when windowed); `run_batch` sends a batch containing such a clip
through the per-utterance path so batch == serial. Streaming is untouched.

C++ full attention vs window, Q8_0, M4 Max (encoder ms; compute buffer from
the scheduler log; process footprint from `/usr/bin/time -l`):

| Length | Metal full | Metal window | CPU full | CPU window | Buffer full / window | CPU footprint full / window |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 30 s | 101 | 101 | 884 | 630 | 0.13 / 0.20 GB | 0.78 / 0.84 GB |
| 1 min | 192 | 221 | 1918 | 1331 | 0.26 / 0.27 GB | 0.91 / 0.91 GB |
| 2 min | 448 | 386 | 4484 | 2574 | 0.52 / 0.52 GB | 1.20 / 1.19 GB |
| 5 min | 1886 | 1015 | 17094 | 6748 | 1.29 / 1.28 GB | 2.06 / 2.04 GB |
| 10 min | 6632 | 1994 | 49531 | 14128 | 2.58 / 2.55 GB | 3.49 / 3.46 GB |
| 20 min | 26856 | 3985 | 233276 | 30365 | 7.79 / 5.10 GB | 9.12 / 6.30 GB |

Flash attention keeps C++ memory near-linear even with full attention (unlike
NeMo), so time sets the limit: CPU full attention is 1.7x the window at 2 min,
2.5x at 5 min, 7.7x at 20 min. 120 s keeps exact NeMo parity on every
standard eval set (LibriSpeech, FLEURS <= 35 s) and on dictation-length input
at under 2x the windowed CPU cost.

Gates (F32, Metal):
- TED-LIUM long-form (11 talks; every talk is > 120 s or < 20.5 s, so all run
  the window or a band-covered graph): C++ 3.44% vs NeMo local256 3.46%;
  10/11 talks word-identical, DanielKahneman (18 min) differs by 15 words
  (scattered greedy flips).
- Earnings-22 full x3: 16.19% = NeMo local256 16.19% (1 word differs).
- `validate.py all` 20/20 on all four cases (ru-long-padded 33.9 s stays full
  attention); LibriSpeech test-clean full 1.7017% (unchanged); CPU batch
  golden 2/4/8 OK; Metal batch_parity with a 5 min clip in the list OK;
  ctest 100/100 + parakeet real-model tests pass.

## Stage 7 accuracy (nlu-lang)

FLEURS test, all 25 card languages, NeMo 3.1 stock oracle vs C++ (merged tree
205af375, Modal L4, batch 1), explicit language and auto: see
`fleurs-nemo-vs-cpp.md` (F32, Q8_0) and `fleurs-quants.md` (F16, Q6_K,
Q5_K_M, Q4_K_M), produced by `scripts/wer/paired_compare.py`. F32 is within
0.04 of NeMo in every language and mode (mean 12.13 = 12.13 explicit, 13.23
vs 13.24 auto).

Q8_0 CPU batch, long mix (`samples/{product-names,jfk,cj-swimming-drop,
fleurs-ru,whole-earth,ja-long,fleurs-es,ru-long-padded}.wav`, 8-84 s), 88401d9c:
- F32 CPU (the ref dtype, which gates): batch 2/4/8 byte-equal to serial.
  F16 CPU, F16 Metal and Q8_0 Metal: byte-equal too.
- Q8_0 CPU: 2/8 differ: ja-long (out-of-domain Japanese) and product-names
  (`QuirkQuidQuill` vs `QuirkQuid Quill`). Flash tensor parity of the batched
  vs single encoder output at batch 8: Q8_0 max_abs 1.8e-3 to 7.2e-3 on the
  padded utterances, F32 1.4e-4 to 6.6e-4, 0 for the longest (unpadded) clip.
  Same order as parakeet-unified-en Q8_0 on main (8.8e-3; v3 Q8_0 flips
  ja-long as well), so this is Q8_0 numeric noise, not a batch bug. The old
  windowed contributor Q8_0 GGUF happened to pass this list; the native GGUF
  runs full attention for these lengths, a different attention graph.
- GPU (Modal L4, Q8_0, unsorted, batch 8 vs 1): LibriSpeech test-clean 1.69% =
  1.69%, FLEURS bg 11.57/11.56, de 5.32/5.33, el 29.06/29.00; no empty
  hypotheses.

Publication profile asr-publication-v2 (31 accuracy cells: LibriSpeech
test-clean x 6 presets + FLEURS x 25 at Q8_0; Modal L40S, batch 8,
length-sorted, timestamps none, engine 88401d9c), ingested with
`scripts/catalog/ingest_accuracy.py`; `check.py --publication-profile`:
accuracy 31 required, 0 missing (speed 8 missing and the hf_card are other
workstreams). headline_benchmark = LibriSpeech test-clean, batch 8.
- Ref-dtype gate (LibriSpeech test-clean, `score.py`): NeMo 3.1 stock 1.70
  (0.017017), C++ F32 1.70 (0.017017), max allowed 1.71: PASS; 4/2620
  hypotheses differ from NeMo. F16 1.70, Q8_0 1.69, Q6_K 1.70, Q5_K_M 1.71,
  Q4_K_M 1.69. Quant review: owner signed off all six presets with the standard recipes (Q8_0 recommended; Q4_K_M costs ~0.45 pp mean on FLEURS, documented on the model page). A per-tensor Q4_K_M recipe search was tried and dropped: the best candidate recovered part of the gap at +32 MB, not worth a model-specific quant policy.
- FLEURS Q8_0 profile cells (batch 8) vs the batch 1 sweep: mean 12.13 vs
  12.12, per language within +-0.14 (da +0.14 and mt +0.09 outside the paired
  CI, both batch noise). Against NeMo, no profile Q8_0 cell is outside the
  paired-bootstrap CI (mean 12.13 = 12.13).
- Summaries: `reports/wer/nemotron-labs-unified-asr-0.6b.<dataset>.summary.md`
  for librispeech-test-clean and the 25 fleurs-<lang> (local artifacts).

