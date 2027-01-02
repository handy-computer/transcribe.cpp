#!/usr/bin/env python3
"""run_reference_tinyasr_author.py — tinyasr reference WER run (pinned Rust runtime, shipped INT4 pack).

Runs the same reference as scripts/dump_reference_tinyasr_author.py (scripts/lib/tinyasr_oracle.py: the runtime pack
models/<pack>.tzf.gz through github.com/dkaraush/tinyasr at the pinned commit + oracle.patch, TINYASR_KERNEL=f32) over
a WER manifest: each clip decoded whole at the Model level (no VAD, no pause compression, no piece cutting), beam 4 by
default (the runtime's default decode). Writes run.py-compatible JSONL for scripts/wer/score.py.

The manifest is split into --jobs shards, each one driver process (single-threaded; the result does not depend on the
split). Output order follows the manifest.

Usage (repo root):
  uv run --project scripts/envs/tinyasr scripts/wer/run_reference_tinyasr_author.py \\
      --variant tinyasr-en-ru-uk --language en \\
      --manifest samples/wer/librispeech-test-clean.manifest.jsonl \\
      --out reports/wer/tinyasr-en-ru-uk-REF.librispeech-test-clean.jsonl
  uv run scripts/wer/score.py reports/wer/tinyasr-en-ru-uk-REF.librispeech-test-clean.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo scripts/
from lib import tinyasr_oracle as oracle  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True, help="WER manifest JSONL (id/audio/ref_text)")
    p.add_argument("--out", type=Path, required=True, help="output JSONL (run.py-compatible)")
    p.add_argument("--variant", default=None, help="tinyasr-en-ru-uk | tinyasr-hu-fi-et")
    p.add_argument("--pack", default=None, help="pack id instead of --variant")
    p.add_argument("--model", default=None, help=f"must be {oracle.HF_REPO} when given")
    p.add_argument("--language", default=None, help="language code (default: the manifest's, else the pack's first)")
    p.add_argument("--beam", type=int, default=4, help="beam width (1 = greedy); default 4 as upstream")
    p.add_argument("--jobs", type=int, default=6, help="parallel driver processes")
    p.add_argument("--limit", type=int, default=0, help="first N utterances only (0 = all)")
    p.add_argument("--device", default="cpu", help="ignored (CPU runtime); uniform runner contract")
    p.add_argument("--batch-size", type=int, default=1, help="ignored; uniform runner contract")
    args = p.parse_args()

    if args.model not in (None, oracle.HF_REPO):
        p.error(f"--model must be {oracle.HF_REPO}")
    pack = oracle.resolve_pack(args.variant, args.pack)
    tzf = oracle.pack_path(pack)
    exe = oracle.ensure_driver()

    entries = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit > 0:
        entries = entries[: args.limit]
    info = oracle.run_driver(["info", "--model", str(tzf)])
    language = args.language or (entries[0].get("language") if entries else None) or info["langs"][0]
    print(f"manifest: {args.manifest} ({len(entries)} utterances)  pack: {pack}  language: {language}  beam: {args.beam}")

    jobs = max(1, min(args.jobs, len(entries)))
    t0 = time.monotonic()
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        procs = []
        for j in range(jobs):
            shard = entries[j::jobs]
            lst = Path(td) / f"shard{j}.jsonl"
            lst.write_text("".join(json.dumps({"id": e["id"], "audio": e["audio"]}) + "\n" for e in shard))
            out = open(Path(td) / f"out{j}.jsonl", "w")
            cmd = [str(exe), "batch", "--model", str(tzf), "--lang", language, "--beam", str(args.beam), "--list", str(lst)]
            procs.append((subprocess.Popen(cmd, env=oracle.driver_env(), stdout=out), out))
        failed = 0
        for proc, out in procs:
            failed += proc.wait() != 0
            out.close()
        for j in range(jobs):
            for line in (Path(td) / f"out{j}.jsonl").read_text().splitlines():
                r = json.loads(line)
                results[r["id"]] = r
    wall = time.monotonic() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_err = 0
    with open(args.out, "w") as f:
        f.write(json.dumps({
            "type": "batch_header",
            "framework": "author_repo_tinyasr",
            "model": f"{oracle.HF_REPO}:models/{pack}.tzf.gz",
            "model_revision": oracle.HF_REVISION,
            "runtime": oracle.UPSTREAM_URL,
            "runtime_revision": oracle.UPSTREAM_REV,
            "runtime_patch_sha256": oracle.source_info()["runtime_patch_sha256"],
            "kernel": oracle.KERNEL,
            "language": language,
            "beam": args.beam,
            "decode": "Model::encode_audio + Model::search on the whole clip (no VAD / compression / pieces)",
            "jobs": jobs,
            "wall_s": round(wall, 1),
        }) + "\n")
        for e in entries:
            r = results.get(e["id"])
            err = "" if r is not None else "no result (driver failed)"
            n_err += r is None
            text = r["text"] if r else ""
            ms = round(r["ms"], 1) if r else 0
            f.write(json.dumps({
                "id": e["id"], "ref_text": e.get("ref_text", ""), "hyp_text": text.strip(), "raw_text": text,
                "mel_ms": 0, "encode_ms": 0, "decode_ms": ms, "latency_ms": ms, "error": err,
            }, ensure_ascii=False) + "\n")
    print(f"done: {len(entries)} utterances in {wall:.1f}s with {jobs} jobs, {n_err} errors -> {args.out}")
    return 0 if n_err == 0 and failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
