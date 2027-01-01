# TinyASR / tinyasr-tr-az porting log

- Source: `TelegramMessenger/TinyASR` @ `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, pack `tr-az` (zipformer).
- GGUF weight source: released `models/tr-az.tzf.gz` (TZF4), 795 F32 tensors. The float32 checkpoint (manifest `weight_origin`: dequantized) is not the source.
- Canonical reference: pinned `train/zipformer_v9a` PyTorch modules with Lhotse Fbank. k2/icefall are replaced by inference-only shims (`scripts/lib/tinyasr_reference.py`).
- Adapter supports full-context and cached streaming greedy decoding, tensor dumps and transcript JSON with `scripts/dump_reference_tinyasr_hf.py`.
- AI-assisted port (coding agents); human review and maintainer sign-off are pending.
- The weights have 1056 vocabulary rows and `tokens.json` lists 2080 entries (padded `<unused>` blocks); the GGUF tokenizer holds the 1056 active tokens.
- All-variant oracle coverage and transcript notes are recorded in the family note and local validation artifacts (not committed).
