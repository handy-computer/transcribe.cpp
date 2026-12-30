#!/usr/bin/env python3
"""run_reference_tinyasr_author.py - TinyASR author-runtime WER baseline.

Runs the pinned author Rust runtime (same F32 TZF3 oracle as
scripts/dump_reference_tinyasr_author.py) over a WER manifest JSONL and writes
run.py-compatible JSONL for scripts/wer/score.py.

Usage (from repo root):

    uv run --project scripts/envs/tinyasr \\
      scripts/wer/run_reference_tinyasr_author.py \\
        --model TelegramMessenger/TinyASR \\
        --manifest samples/wer/fleurs-en.manifest.jsonl \\
        --out reports/wer/tinyasr-en-es-it-pt-REF.fleurs-en.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo scripts/
import dump_reference_tinyasr_author as tinyasr_ref  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True, help="Input manifest JSONL (id/audio/ref_text/language).")
    p.add_argument("--out", type=Path, required=True, help="Output JSONL path (run.py-compatible).")
    p.add_argument("--model", required=True, help="HF repo id or local checkpoint/snapshot directory.")
    p.add_argument("--revision", default=tinyasr_ref.DEFAULT_REVISION, help="Pinned Hugging Face revision.")
    p.add_argument("--pack", default="en-es-it-pt", help="Checkpoint pack under checkpoints/float32/.")
    p.add_argument("--language", default=None, help="Fallback language code when a manifest row omits language.")
    p.add_argument("--device", default="cpu", help="Accepted for the uniform runner contract (author runtime is CPU).")
    p.add_argument("--batch-size", type=int, default=1, help="Accepted for the uniform runner contract (sequential).")
    p.add_argument("--torch-threads", type=int, default=1, help="Accepted for runner parity (ignored).")
    p.add_argument("--limit", type=int, default=0, help="Process only the first N utterances (0 = all).")
    args = p.parse_args()

    if not args.manifest.exists():
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)

    cfg_path, tokens_path, weights_path, repo_from_model = tinyasr_ref.resolve_pack(
        SimpleNamespace(model=args.model, pack=args.pack, revision=args.revision)
    )
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw_cfg.get("text_config") or {}
    rc = raw_cfg.get("runtime_config") or {}
    languages = [str(text_cfg.get(f"lang.{i}", "")).strip() for i in range(int(rc.get("n_langs", 0)))]
    tzf_path = tinyasr_ref.build_f32_tzf(
        cfg_path, tokens_path, weights_path,
        tinyasr_ref.f32_tzf_cache_path(args.pack, args.revision, weights_path),
    )
    oracle = tinyasr_ref.ensure_author_oracle()

    with open(args.manifest) as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        manifest = manifest[: args.limit]
    total = len(manifest)
    fallback_lang = args.language or (languages[0] if languages else "en")
    print(f"manifest: {args.manifest} ({total} utterances)")
    print(f"pack: {args.pack}; languages: {languages}; output: {args.out}")

    t_loop = time.monotonic()
    n_done = 0
    n_errors = 0
    with tempfile.TemporaryDirectory(prefix="tinyasr-wer.") as tmp, open(args.out, "w") as fout:
        tmp_dir = Path(tmp)
        fout.write(json.dumps({
            "type": "batch_header",
            "load_ms": 0,
            "framework": "tinyasr-author",
            "model": repo_from_model or args.model,
            "model_revision": args.revision,
            "pack": args.pack,
            "language": fallback_lang,
        }) + "\n")
        fout.flush()
        for entry in manifest:
            uid = entry["id"]
            ref_text = entry.get("ref_text", "")
            language = entry.get("language") or fallback_lang
            t_start = time.monotonic()
            err = ""
            hyp_text = ""
            try:
                if language not in languages:
                    raise ValueError(f"language {language!r} not in pack languages {languages}")
                lang_index = languages.index(language)
                pcm, sample_rate = sf.read(entry["audio"], dtype="float32", always_2d=False)
                if pcm.ndim > 1:
                    pcm = pcm[:, 0]
                if sample_rate != 16000:
                    raise ValueError(f"expected 16 kHz audio, got {sample_rate}")
                pcm_path = tmp_dir / "audio.f32"
                np.asarray(pcm, dtype="<f4").tofile(pcm_path)
                result = subprocess.run(
                    [str(oracle), str(tzf_path), str(pcm_path), str(int(pcm.size)), "-", str(lang_index), "4"],
                    check=True, capture_output=True, text=True,
                )
                for line in result.stdout.splitlines():
                    if line.startswith("TEXT\t"):
                        hyp_text = line[len("TEXT\t"):]
                        break
                if not hyp_text and result.stdout.strip():
                    raise ValueError("author runtime produced no transcript text")
            except Exception as e:  # keep one-for-one error rows like the other runners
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
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 25 == 0 or n_done == total:
                wall = time.monotonic() - t_loop
                rate = n_done / wall if wall > 0 else 0
                eta = (total - n_done) / rate if rate > 0 else 0
                print(f"  [{n_done}/{total}] {rate:.2f} utt/s, ETA {eta/60:.1f} min, errors={n_errors}", flush=True)

    wall = time.monotonic() - t_loop
    print(f"done. {n_done} utterances in {wall:.1f}s ({n_done / wall:.2f} utt/s), {n_errors} errors")
    print(f"report: {args.out}")
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
