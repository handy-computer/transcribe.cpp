# nemotron-labs-unified-asr-0.6b

Candidate GGUF release for issue #250.

- Family: `parakeet`
- Upstream: `nvidia/nemotron-labs-unified-asr-0.6b` at `023ce907267a09a308a5cb69239447cb3d0c1597`
- License: OpenMDW-1.1
- Runtime: offline full-context attention (no long-form window, as in NeMo) and buffered streaming with the language prompt on every chunk
- Candidate GGUFs: https://huggingface.co/evanslur/nemotron-labs-unified-asr-0.6b-gguf (six downloads, checksums, pinned license); these are the PR's regular-style, offline-only conversions and do not stream

## Usage

```bash
build/bin/transcribe-cli -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf --language fr --timestamps word samples/fleurs-fr.wav
```

`auto` is expressed by omitting `--language`; literal `--language auto` is normalized to the same null hint.

Buffered streaming (default `(L, C, R)` = 5.6 / 1.04 / 1.04 s; the card's
other rows, e.g. 1.12 s and 0.56 s, are selected in milliseconds):

```bash
build/bin/transcribe-cli -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf \
  --language fr --stream-chunk-ms 500 \
  --stream-buf-left-ms 5600 --stream-buf-chunk-ms 560 --stream-buf-right-ms 560 samples/fleurs-fr.wav
```

Any tuple with chunk >= 80 ms and left/right >= 0, in 80 ms steps, runs;
the card's 0.56 s row (5.6 / 0.16 / 0.40 s) is outside the training menu
and is accepted with an INFO log line. Pass the language explicitly for
low-latency streaming (the card's recommendation); no hint uses the
`auto` prompt.

## Validation

- F32: 20/20 comparator tensors within tolerance on four cases (15 value comparisons on each short clip, 16 on the padded long clip); exact transcripts.
- Word timestamps matched NeMo on 19/19 French words within 80 ms.
- Full LibriSpeech test-clean WER, offline, F32 on M4 Max Metal with the native-style GGUF (full attention): 1.7017%, equal to stock NeMo 3.1 (1.7017%, 1.38% under the Open ASR Leaderboard scorer).
- PR-era numbers with the `[256, 256]` long-form window (superseded; the window changed 23 of the 73 clips over 20.5 s), 2620 utterances, batch 1, CUDA: NeMo reference 1.7055%; F32 1.7055%, F16 1.7036%, Q8_0 1.7017%, Q6_K 1.6885%, Q5_K_M 1.7055%, Q4_K_M 1.6923%. Quantized GGUFs need regenerating from the native-style F32.
- Buffered streaming at 1.12 s (70/7/7 frames): LibriSpeech test-clean-512 C++ F32 1.40% vs NeMo 1.36%; FLEURS fr-256 8.32% vs 8.09%. Per-chunk parity vs NeMo on en/fr/es at 2.08 / 1.12 / 0.56 / 0.16 s.

Canonical publication remains pending: per-quant FLEURS results and the M4/M4 Max/Ryzen speed matrix.

## Reproduce validation

```bash
hf download nvidia/nemotron-labs-unified-asr-0.6b \
  nemotron-labs-unified-asr-0.6b.nemo \
  --revision 023ce907267a09a308a5cb69239447cb3d0c1597 \
  --local-dir ./upstream-nemotron-labs-unified-asr-0.6b
# Build the CLI with TRANSCRIBE_ENABLE_VALIDATION_HOOKS=ON for --report.
uv run --project scripts/envs/parakeet scripts/convert-parakeet.py \
  nvidia/nemotron-labs-unified-asr-0.6b \
  --revision 023ce907267a09a308a5cb69239447cb3d0c1597
uv run scripts/validate.py all --family parakeet --variant nemotron-labs-unified-asr-0.6b \
  --model ./upstream-nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b.nemo \
  --gguf models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-F32.gguf \
  --report
```

The default Parakeet oracle needs the downloaded `.nemo` passed via `--model`;
a bare repo ID resolves the default branch and is not revision-pinned.
