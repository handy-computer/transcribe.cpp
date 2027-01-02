# Porting log: granite-speech-5.0-2b

Issue: https://github.com/handy-computer/transcribe.cpp/issues/237
Checkpoint: `ibm-granite/granite-speech-5.0-2b` at
`cf467f6cc2698739019113bc71739c4663b81d80`. `model.safetensors` sha256
`4151269881d2dd825d45ca75d6552b2a20e6e39d0934ed84c4db826af8bf6d88`, equal to the
Hugging Face LFS oid. `out_llm.safetensors` (100353x1024 F32 plus a bias) is not the
LLM head (100353x2048 BF16, in `model.safetensors`) and is not used.
Family: `granite`. Nearest sibling: `granite-speech-4.1-2b`.
Reference: transformers 5.8.1, eager attention, BF16.

## Differences from 4.1-2b

- **Decoder RoPE.** YaRN, factor 4 over 4096 positions, 16,384-token context.
  Written as optional `stt.granite.decoder.rope_*` KVs. 4.x GGUFs do not have
  them, and the runtime then issues the same `ggml_rope_ext` arguments as before
  (`tests/granite_rope_scaling_unit.cpp`, bit-identical). ggml applies the YaRN
  mscale itself, so `attn_factor` is 1, not transformers' 1.1386.
- **Pretokenizer.** transformers loads 4.0/4.1 as `GPT2Tokenizer` (`"?\n"` ->
  30, 198) and 5.0 as `PreTrainedTokenizerFast`, which applies the
  `tokenizer.json` regex in full (`"?\n"` -> 5380). 5.0 GGUFs carry
  `tokenizer.ggml.pre = "llama-bpe"`; `"granite"` is unchanged for 4.x
  (`tests/granite_pretok_unit.cpp`).
- **Prompt.** Same punctuated-ASR instruction as 4.1-2b. Keyword lists are also
  accepted with translation.
- **Input limit.** `max_audio_ms` follows the context: 1,606,200 ms.

## Results

Linux aarch64 (NVIDIA GB10), CPU and CUDA builds.

- `ctest`: 110 tests, 73 passed, 37 skipped, 0 failed.
- `validate.py all` on jfk, CPU, BF16: 15/15 tensors within tolerance,
  `dec.token_emb` exact, transcript exact.
- Tolerances: four `max_abs` budgets are wider than `granite.json`. The excess is
  BF16 activation rounding in the reference: with F32 activations the same
  reference is within 4.13 / 16.4 / 12.3 of C++ on `enc.out` /
  `dec.block.20.out` / `dec.block.39.out`, against 15.07 / 97.8 / 148.6 for the
  BF16 reference. Details in `tests/tolerances/granite-speech-5.0-2b.json`.
- WER, full LibriSpeech test-clean (2,620 utterances), CUDA, zero errors:

| Run | WER | 95% CI | Transcripts differing from the reference |
| --- | ---: | --- | ---: |
| transformers 5.8.1, BF16, batch size 1 | 1.30% | 1.17-1.43% | - |
| transcribe.cpp BF16, batch size 1 | 1.31% | 1.18-1.44% | 168 of 2,620 (16 after normalization) |
| transcribe.cpp BF16, batch size 8 | 1.31% | 1.17-1.44% | 169 of 2,620 (17 after normalization) |

  At batch size 1 that is 692 word errors against 686 for the reference, out of
  52,835 (1.3097% and 1.2984%). Five of the six extra errors are a scoring
  artefact on `5142-36377-0014`: C++ puts "a rare thing in America" in
  parentheses, transformers uses commas, and `EnglishTextNormalizer` deletes
  parenthesised text. With the parentheses kept as spaces the counts are 680 and
  679. Batch size 8 differs from batch size 1 on 12 utterances, one of them after
  normalization (`8224-274381-0017`, "determined" / "determine").
- WER, first 128 utterances, batch size 1, CUDA, zero errors:

| Run | WER | 95% CI | Transcripts differing from the reference |
| --- | ---: | --- | ---: |
| transformers 5.8.1, BF16 | 1.68% | 0.96-2.52% | - |
| transcribe.cpp BF16 | 1.64% | 0.95-2.48% | 9 of 128 (1 after normalization) |
| transcribe.cpp Q8_0 | 1.68% | 0.96-2.52% | 13 of 128 (0 after normalization) |

- Batch parity: serial, 2, 4 and 8 give identical text on the 24 golden
  utterances, on CPU and on CUDA, and equals the golden on both.
- 4.x regression, base build against this change, published Q4_K_M GGUFs, CPU:
  identical transcripts for 4.1-2b (10 clips, serial and batch 4, one translation,
  one keyword run), 4.0-1b (5 clips) and 4.1-2b-plus (5 clips, one `--diarize`).
  The 4.1-2b tensor dumps on jfk are byte-identical.
- Preflight A: WARN, only because the capabilities check is skipped at that gate.
  Preflight B on the final BF16 GGUF: WARN on `frontend.normalization`, accepted
  in `intake.json`; all other checks pass.
- GGUF sha256: BF16
  `abf5ea4bab0be3dcb3e370e9318901b3f24637f1aae0b5abd55dc65dc3e88e38`, Q8_0
  `ac16ca15320d99d47f0e3a999995c7bdd641172623aafda38d3da7277aa10a17`.
- Capabilities: see the table in `docs/porting/families/granite.md`.

## Long audio

Single-pass greedy decode, BF16, same prompt on both sides. C++ on CUDA,
transformers on CPU:

| clip | length | C++ | transformers |
| --- | ---: | --- | --- |
| `samples/death.wav` | 233 s | 398 words | 398 words, identical text |
| `samples/dots-full.wav` | 306 s | 481 words | 422 words; both omit, invent and repeat text |
| death + dots-full + jfk | 550 s | 787 words, 36% repeated 8-grams | 779 words, 44% repeated 8-grams |

At the 1,606 s cap the prompt leaves about 300 positions for the transcript and
the run ends with `TRANSCRIBE_ERR_OUTPUT_TRUNCATED`. This is a limitation of the
model, so the 16k context is documented as an input cap only.

## Replay

```bash
uv run --project scripts/envs/granite scripts/convert-granite.py \
  ibm-granite/granite-speech-5.0-2b --repo-id ibm-granite/granite-speech-5.0-2b
uv run scripts/validate.py all --family granite --variant granite-speech-5.0-2b
uv run scripts/batch_parity.py \
  --model models/granite-speech-5.0-2b/granite-speech-5.0-2b-BF16.gguf \
  --list tests/golden/batch/granite-speech-5.0-2b.list --batch-sizes 2,4,8 \
  --backend cpu --golden-in tests/golden/batch/granite-speech-5.0-2b.cpu.json
```

## Open

- Full 2,620-utterance WER for Q8_0, and WER for the other quants and languages.
- Quant matrix beyond Q8_0, publication benchmarks, catalog record, HF card and
  upload.
- No real-model smoke test for the granite family.
