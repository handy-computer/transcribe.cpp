# TinyASR

Status: validation (CPU, en-ru-uk)

## Identity

- Family key `tinyasr`, variant `tinyasr-en-ru-uk`.
- Encoder-transducer. The pack's `architecture` is `zipformer` (v9a).
  It has six stacks, an LSTM predictor and separate token and duration heads.
- [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e)
  at `72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e`.
  [Apache 2.0](https://huggingface.co/TelegramMessenger/TinyASR/blob/72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e/LICENSE).
- The converter reads `checkpoints/float32/en-ru-uk/`. It verifies the
  downloaded checkpoint, configuration and vocabulary against pinned hashes.
  No Rust library or separate model assets are required at inference time.

## References

The accuracy reference uses the author's
[PyTorch modules](https://huggingface.co/TelegramMessenger/TinyASR/tree/72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e/train/zipformer_v9a)
and Lhotse Fbank. `scripts/lib/tinyasr_reference.py` assembles them,
selects the recipe's CPU evaluation functions, applies the language mask
and implements greedy token-duration search. The dumper instruments that
same path. The Python reference imports code from the pinned snapshot.
Only point `--model` at a trusted local snapshot with both `train/` and
`checkpoints/`. For a local snapshot the reference dumps and WER header
leave the revision null and record SHA-256 hashes of the weights, config,
vocabulary and six imported Python source files. The converter records
its input hashes in `reports/convert/tinyasr/tinyasr-en-ru-uk-F32.json`.

The separate [TinyASR runtime](https://github.com/dkaraush/tinyasr)
uses compressed weights and can use beam search and a second pass.
Its final output and published error rates can differ from this F32
greedy reference. See the [forward map](../../../reports/porting/tinyasr/forward-map.md)
for operation order, cache layout and tensor names.

## Commands

From the repository root, build the CLI, model tests and quantizer.
The reference environment is locked under `scripts/envs/tinyasr/`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_METAL=OFF \
  -DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON -DTRANSCRIBE_BUILD_TOOLS=ON
cmake --build build -j 4
v=tinyasr-en-ru-uk
m="models/$v/$v-F32.gguf"
uv run scripts/preflight.py --family tinyasr --variant "$v" --gate A
uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py
uv run scripts/preflight.py --family tinyasr --variant "$v" --gate B --gguf "$m"
build/bin/transcribe-cli -m "$m" --backend cpu --language ru samples/fleurs-ru.wav
```

Dump an individual reference stage with `encoder` or `decode`. Add
`--streaming` for cached inference. The full validator runs both stages
for every case in the golden manifest.

```bash
uv run --project scripts/envs/tinyasr scripts/dump_reference_tinyasr_hf.py \
  decode --audio samples/fleurs-ru.wav --language ru --out build/tinyasr-ref
uv run scripts/validate.py all --family tinyasr --variant "$v" --gguf "$m" --report
TRANSCRIBE_TINYASR_GGUF="$PWD/$m" ctest --test-dir build -R tinyasr --output-on-failure
uv run scripts/batch_parity.py --model "$m" --list "tests/golden/batch/$v.list" \
  --language ru --backend cpu --batch-sizes 2,4,8 --golden-in "tests/golden/batch/$v.cpu.json"
uv run scripts/batch_tensor_parity.py --model "$m" --list "tests/golden/batch/$v.list" \
  --batch 8 --backend cpu --dump-name enc.final
```

For performance and accuracy checks, use the standard benchmark and WER
tools with a prepared manifest. Set `dataset=fleurs-ru` to measure Russian.

```bash
uv run scripts/bench/run.py --models "$m" --samples jfk --backends cpu --iters 5 --warmup 1 --name tinyasr-cpu
uv run scripts/quantize-all.py "$m"
dataset=librispeech-test-clean
manifest="samples/wer/$dataset.manifest.jsonl"
uv run --project scripts/envs/tinyasr scripts/wer/run_reference_tinyasr_hf.py \
  --manifest "$manifest" --out "reports/wer/$v-REF.$dataset.jsonl"
uv run scripts/wer/run.py --backend cpu --model "$m" --manifest "$manifest" \
  --out "reports/wer/$v-F32.$dataset.jsonl"
uv run scripts/wer/score.py "reports/wer/$v-REF.$dataset.jsonl"
uv run scripts/wer/score.py "reports/wer/$v-F32.$dataset.jsonl"
```

## Derived models

Keep `TRANSCRIBE_TINYASR_GGUF` pointed at F32. Its tests check F32 tensor
types, exact transcripts and token counts. A lossy preset can change a
word or punctuation. After `quantize-all.py`, use the separate CPU test
to check the five preset tags and run every offline and streaming case
in the golden manifest. Each case must return a successful, nonempty
transcript. An unset directory skips this test. A missing preset in a
configured directory fails it.

```bash
v=tinyasr-en-ru-uk
dir="models/$v"
TRANSCRIBE_TINYASR_QUANT_DIR="$PWD/$dir" \
  ctest --test-dir build -R tinyasr_quant_smoke --output-on-failure --no-tests=error
# To check just one file, e.g. after quantizing to Q4_K_M:
uv run scripts/check-tinyasr-quants.py --model-dir "$dir" --preset Q4_K_M
```

Run `uv run scripts/test_tinyasr_quants.py` to test the report checks
without downloading models or audio.

For word accuracy, run all six files on the same 775-clip Russian FLEURS
test split. Use a fresh output directory and the same CLI for every run.
This measures offline WER. The short streaming cases above check
transcript validity only.

```bash
uv run scripts/wer/ingest.py fleurs --lang ru --split test
scores="build/wer/$v"
mkdir -p "$scores"
for q in F32 F16 Q8_0 Q6_K Q5_K_M Q4_K_M; do
  out="$scores/$v-$q.fleurs-ru.jsonl"
  uv run scripts/wer/run.py --backend cpu --language ru --model "$dir/$v-$q.gguf" \
    --manifest samples/wer/fleurs-ru.manifest.jsonl --out "$out" || exit 1
  uv run scripts/wer/score.py "$out" || exit 1
done
uv run scripts/check-tinyasr-quants.py --scores-dir "$scores"
```

The comparison checks the architecture, variant and file type recorded
from each GGUF and requires offline decoding. Regenerate older reports
without this metadata using both `run.py` and `score.py`. All runs must
have zero CLI failures, matching clip IDs, references and decode settings.
The comparison reports the difference from F32 in percentage points.
For a local regression check, add `--max-increase-pp 0.30`
to allow up to three additional word errors per thousand reference words.
This optional limit applies to the corpus, not individual clips. Release
decisions still require human review of each preset.

## Capability Validation

| Capability | Mode | Command / test | Expected observable | Target | Status |
|------------|------|----------------|---------------------|--------|--------|
| Transcribe | Explicit en, ru, uk | `validate.py all`, cases fleurs-en, fleurs-ru, uk-short | Exact reference text and all tensors in tolerance | MUST PASS | PASS |
| Transcribe | No hint, defaults to en | `transcribe_tinyasr_e2e_smoke`, jfk | Exact English text and 32 tokens | MUST PASS | PASS |
| Streaming | Cached first pass | `validate.py all`, stream-ru (80 ms), stream-en (320 ms) | Exact streaming reference text and matching cache probes | MUST PASS | PASS |
| Streaming | Irregular feeds and cancellation | `transcribe_tinyasr_e2e_smoke` | Stable prefix, identical final text across packet sizes, completed chunks readable after abort | MUST PASS | PASS |
| Batch (offline) | Two workers with independent graphs | `batch_parity.py` and `batch_tensor_parity.py` above | Byte-identical text for sizes 2, 4 and 8, bit-exact CPU encoder outputs | MUST PASS | PASS |

## Notes

- Use `--language ru` for Russian and `--language uk` for Ukrainian.
  Each hint selects an encoder embedding and a vocabulary range. English
  and shared pieces remain available. No hint selects English. This pack
  provides no automatic language detection, translation or word alignment.
- The API expects mono audio at 16 kHz. Offline input must contain at
  least nine mel frames (1,360 samples) and at most 35 seconds per item.
  The upper bound limits the attention workspace. `n_ctx` does not change it.
  Batch calls use at most two workers, with serial execution for a single
  item, one thread or an installed abort callback.
- For longer audio use `--stream-chunk-ms 80` or the streaming API.
  The encoder consumes 320 ms per step after the first 7,320 samples.
  It retains a bounded window, attention and convolution caches, predictor
  state and duration spill. Output tokens and text grow with the transcript.
  Finalization drains the first pass with one second of silence. Streaming
  punctuation and words can differ from full-context inference.
- Automatic backend selection uses the CPU path. Explicit GPU requests
  fail. The optional voice activity detector, endpoint model, custom
  vocabulary boosting and beam-search rescoring are separate from this
  checkpoint's greedy inference path.
