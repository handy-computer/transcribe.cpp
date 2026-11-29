#!/usr/bin/env python3
"""
run_reference_gigaam_v4_hf.py — GigaAM-v4 PyTorch batch transcribe.

Builds GigaAMDualASR once through scripts/lib/gigaam_v4_hf.py, the loader
the reference dumper uses, and runs the same offline forward and greedy
RNN-T decode as scripts/dump_reference_gigaam_v4_hf.py over a WER manifest.
Writes run.py-compatible JSONL so scripts/wer/score.py can score the output
the same way it scores the C++ port's report.

The model runs in F32 on CPU, as in the reference dumps. Each clip is
decoded whole (no VAD segmentation; FLEURS clips are under 30 s).

Usage (from repo root):

    uv run --project scripts/envs/gigaam-v4 \\
      scripts/wer/run_reference_gigaam_v4_hf.py \\
        --variant v4_e2e_rnnt \\
        --manifest samples/wer/fleurs-ru.manifest.jsonl \\
        --out      reports/wer/gigaam-v4-e2e-rnnt-REF.fleurs-ru.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo scripts/
from lib.gigaam_v4_hf import REPO_ID, REVISION, load_model, snapshot_dir  # noqa: E402

# variant key -> RNN-T head of the dual checkpoint (same as the dumper).
VARIANT_HEADS = {"v4_e2e_rnnt": "e2e"}


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--manifest", type=Path, required=True,
                   help="Input manifest JSONL (id/audio/ref_text).")
    p.add_argument("--out", type=Path, required=True,
                   help="Output JSONL path (run.py-compatible).")
    p.add_argument("--variant", required=True, choices=sorted(VARIANT_HEADS),
                   help="GigaAM-v4 variant key.")
    p.add_argument("--torch-threads", type=int, default=1,
                   help="torch intra-op threads for deterministic runs.")
    p.add_argument("--limit", type=int, default=0,
                   help="Process only the first N utterances (0 = all).")
    args = p.parse_args()

    if not args.manifest.exists():
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)

    import soundfile as sf
    import torch
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    head_name = VARIANT_HEADS[args.variant]
    t0 = time.monotonic()
    model, _ = load_model(snapshot_dir())
    head = model.heads[head_name]
    decoding = model.decodings[head_name]
    load_ms = (time.monotonic() - t0) * 1000

    with open(args.manifest) as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        manifest = manifest[: args.limit]
    total = len(manifest)
    print(f"manifest: {args.manifest} ({total} utterances)")
    print(f"output:   {args.out}")

    n_done = 0
    n_errors = 0
    t_loop = time.monotonic()

    with open(args.out, "w") as fout:
        fout.write(json.dumps({
            "type": "batch_header",
            "load_ms": round(load_ms, 1),
            "framework": "hf_modeling_gigaam",
            "model": f"{REPO_ID}:{args.variant}",
            "model_revision": REVISION,
            "head": head_name,
            "torch_threads": args.torch_threads,
        }) + "\n")
        fout.flush()

        for entry in manifest:
            uid = entry["id"]
            ref_text = entry.get("ref_text", "")

            t_start = time.monotonic()
            err = ""
            hyp_text = ""
            try:
                pcm, sr = sf.read(entry["audio"], dtype="float32", always_2d=False)
                if sr != 16000 or pcm.ndim != 1:
                    raise ValueError(f"expected 16 kHz mono, got sr={sr} shape={pcm.shape}")
                wav = torch.from_numpy(pcm).unsqueeze(0)
                length = torch.full([1], wav.shape[-1], dtype=torch.long)
                with torch.inference_mode():
                    feats, feat_lengths = model.preprocessor(wav, length)
                    encoded, encoded_len = model.encoder(feats, feat_lengths)
                    hyp_text = decoding.decode(head, encoded, encoded_len)[0][0]
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                n_errors += 1

            elapsed_ms = round((time.monotonic() - t_start) * 1000, 1)
            rec = {
                "id": uid,
                "ref_text": ref_text,
                "hyp_text": hyp_text.strip(),
                "raw_text": hyp_text,
                "mel_ms": 0,
                "encode_ms": 0,
                "decode_ms": elapsed_ms,
                "latency_ms": elapsed_ms,
                "error": err,
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += 1

            if n_done % 25 == 0 or n_done == total:
                wall = time.monotonic() - t_loop
                rate = n_done / wall if wall > 0 else 0
                eta = (total - n_done) / rate if rate > 0 else 0
                print(
                    f"  [{n_done}/{total}] {rate:.2f} utt/s, "
                    f"ETA {eta/60:.1f} min, errors={n_errors}",
                    flush=True,
                )

    wall = time.monotonic() - t_loop
    print(
        f"\ndone. {n_done} utterances in {wall:.1f}s "
        f"({n_done / wall:.2f} utt/s), {n_errors} errors"
    )
    print(f"report: {args.out}")
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
