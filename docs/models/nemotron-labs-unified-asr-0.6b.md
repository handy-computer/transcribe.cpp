# nemotron-labs-unified-asr-0.6b

Candidate GGUF release for issue #250.

- Family: `parakeet`
- Upstream: `nvidia/nemotron-labs-unified-asr-0.6b` at `023ce907267a09a308a5cb69239447cb3d0c1597`
- License: OpenMDW-1.1
- Runtime: offline, full-context attention with the standard `[256, 256]` long-form window
- Candidate GGUFs: https://huggingface.co/evanslur/nemotron-labs-unified-asr-0.6b-gguf (six downloads, checksums, pinned license)

## Usage

```bash
build/bin/transcribe-cli -m models/nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b-Q8_0.gguf --language fr --timestamps word samples/fleurs-fr.wav
```

Languages: the card's 25 (`bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk`),
advertised as bare codes. Omitting `--language` and `--language auto` both select the
trained language-agnostic prompt slot (127). Region forms that select the same prompt slot
as an advertised code (`en-US`, `English`, `fr-FR`, `de-DE`, `pt-PT`, ...) are accepted
aliases. Other keys of the inherited 118-key prompt dictionary are rejected
(`TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE`): their slots are untrained in this checkpoint, e.g.
`es-ES` is slot 2 (init-level weights) while `es` is the trained Spanish slot 3; likewise
`en-GB`, `pt-BR`, `fr-CA`. No `<lang-XX>` tokens exist, so `transcribe_detected_language`
stays empty in auto mode.

## Validation

- F32: 20/20 comparator tensors within tolerance on four cases (15 value comparisons on each short clip, 16 on the padded long clip); exact transcripts.
- Word timestamps matched NeMo on 19/19 French words within 80 ms.
- Full LibriSpeech test-clean WER (2620 utterances, batch 1, CUDA): NeMo reference 1.7055%; F32 1.7055%, F16 1.7036%, Q8_0 1.7017%, Q6_K 1.6885%, Q5_K_M 1.7055%, Q4_K_M 1.6923%.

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
