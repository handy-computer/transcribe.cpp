#!/usr/bin/env python3
"""
run_reference_parakeet_nemo_stock.py: stock NeMo transcribe() WER runner.

Runs a checkpoint exactly as its model card documents it: ASRModel
restore_from / from_pretrained, then model.transcribe(paths, batch_size=N,
target_lang=...). No offline patch, no attention override, no encoder
bypass. Built for prompt-conditioned unified checkpoints
(nvidia/nemotron-labs-unified-asr-0.6b) whose producer NeMo (3.1) loads the
.nemo cfg unchanged. Use the NeMo Speech 3.1 env:

    uv run --project scripts/envs/parakeet-nemo31 \\
      scripts/wer/run_reference_parakeet_nemo_stock.py \\
        --model nvidia/nemotron-labs-unified-asr-0.6b \\
        --revision 023ce907267a09a308a5cb69239447cb3d0c1597 \\
        --manifest samples/wer/librispeech-test-clean.manifest.jsonl \\
        --target-lang en \\
        --out reports/wer/nemotron-labs-unified-asr-0.6b-REF-nemo31.librispeech-test-clean.jsonl

Ablation knobs (all off by default = stock):
  --att-context L,R   switch to rel_pos_local_attn [L, R] (the C++ long-form
                      window); reuses dump_reference_parakeet_nemo.switch_attention.
Output is run.py-compatible JSONL for scripts/wer/score.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def resolve_model_path(model: str, revision: str | None) -> Path | None:
    local = Path(model).expanduser()
    if local.exists():
        return local
    if revision:
        from huggingface_hub import hf_hub_download
        name = model.split("/")[-1] + ".nemo"
        return Path(hf_hub_download(repo_id=model, filename=name, revision=revision))
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True, help="HF repo id or local .nemo")
    p.add_argument("--revision", default=None,
                   help="HF revision: resolves <repo>.nemo at that commit and restores it.")
    p.add_argument("--target-lang", default="en",
                   help="transcribe(target_lang=...): 'en', 'auto', ... "
                        "'none' passes nothing (NeMo default: manifest lang or auto).")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--device", default="cpu", help="cpu | mps | cuda")
    p.add_argument("--torch-threads", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--att-context", default=None,
                   help="ABLATION: 'L,R' switches to rel_pos_local_attn [L,R].")
    args = p.parse_args()

    import torch
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    import nemo
    from nemo.collections.asr.models import ASRModel

    t0 = time.monotonic()
    path = resolve_model_path(args.model, args.revision)
    if path is not None:
        model = ASRModel.restore_from(str(path), map_location="cpu")
    else:
        model = ASRModel.from_pretrained(args.model, map_location="cpu")
    model.eval()
    enc = model.encoder
    info = {
        "nemo_version": nemo.__version__,
        "torch": torch.__version__,
        "class": type(model).__name__,
        "att_context_style": enc.att_context_style,
        "att_context_size": list(enc.att_context_size),
        "self_attention_model": enc.self_attention_model,
        "conv_context_style": getattr(enc, "conv_context_style", None),
        "conv_context_size": list(enc.conv_context_size),
        "att_chunk_context_size": getattr(enc, "att_chunk_context_size", None),
        "dither": float(getattr(model.preprocessor.featurizer, "dither", 0.0)),
    }
    if args.att_context:
        left, right = (int(x) for x in args.att_context.split(","))
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from dump_reference_parakeet_nemo import switch_attention
        info["att_override"] = switch_attention(model, left, right)
    model = model.to(args.device)
    load_ms = (time.monotonic() - t0) * 1000
    print(json.dumps(info, default=str))

    with open(args.manifest) as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        manifest = manifest[: args.limit]
    total = len(manifest)

    kw = {}
    if args.target_lang.lower() != "none":
        kw["target_lang"] = args.target_lang

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bs = max(1, args.batch_size)
    # NeMo's transcribe() batches internally; feed it slices so progress
    # is visible and the per-utterance time is measurable.
    chunk = max(bs, 64)
    t_loop = time.monotonic()
    n_done = 0
    with open(args.out, "w") as fout:
        fout.write(json.dumps({
            "type": "batch_header", "load_ms": round(load_ms, 1),
            "framework": "nemo-stock", "model": args.model,
            "revision": args.revision, "target_lang": args.target_lang,
            "batch_size": bs, "device": args.device, **info,
        }, default=str) + "\n")
        for start in range(0, total, chunk):
            group = manifest[start:start + chunk]
            ts = time.monotonic()
            out = model.transcribe([e["audio"] for e in group], batch_size=bs,
                                   verbose=False, **kw)
            if isinstance(out, tuple):
                out = out[0]
            per_ms = round((time.monotonic() - ts) * 1000 / len(group), 1)
            for e, h in zip(group, out):
                text = h.text if hasattr(h, "text") else str(h)
                fout.write(json.dumps({
                    "id": e["id"], "ref_text": e.get("ref_text", ""),
                    "hyp_text": text.strip(), "raw_text": text,
                    "mel_ms": 0, "encode_ms": 0, "decode_ms": per_ms,
                    "latency_ms": per_ms, "error": "",
                }) + "\n")
            fout.flush()
            n_done += len(group)
            wall = time.monotonic() - t_loop
            print(f"  [{n_done}/{total}] {n_done / wall:.2f} utt/s", flush=True)
    print(f"done: {n_done} utts in {time.monotonic() - t_loop:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
