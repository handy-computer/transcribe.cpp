#!/usr/bin/env python3
"""
longform_reference_nemo31.py: long-audio reference modes for
nemotron-labs-unified-asr-0.6b under stock NeMo Speech 3.1, with per-file
wall time and peak memory, to pick the C++ long-audio behaviour.

Modes (one subprocess per file and mode, so memory peaks are per file):
  full      offline transcribe(), native full attention (the card's offline mode)
  local256  offline transcribe() with rel_pos_local_attn [256, 256]
  buffered  NeMo's buffered streaming script
            (examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py
            at the env's NeMo pin) with left/chunk/right = 5.6/1.04/1.04 s
            = (70, 13, 13) encoder frames, att_context_size_as_chunk=true

Each subprocess runs under /usr/bin/time -l (macOS): "peak memory footprint"
(includes Metal/MPS allocations) and wall seconds. full/local256 also record
the in-process MPS driver peak and transcribe-only latency.

Writes reports/wer/<model>-REF-nemo31-<mode>.<set>.jsonl (+ score.py), one
row per file with peak_footprint_mb / wall_s. Run serially (shared machine).

    uv run scripts/wer/longform_reference_nemo31.py \\
        --manifest samples/wer/tedlium-longform.manifest.jsonl --set tedlium-longform \\
        [--modes full,local256,buffered] [--max-full-min 30]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENV = "scripts/envs/parakeet-nemo31"
MODEL = "nvidia/nemotron-labs-unified-asr-0.6b"
REV = "023ce907267a09a308a5cb69239447cb3d0c1597"
NEMO_SHA = "025b61cb865ad0af6ce6200687f1f3f1230e2406"  # = scripts/envs/parakeet-nemo31 pin
# The env's interpreter directly (after `uv sync --project ENV`), so
# /usr/bin/time measures the python process, not the uv launcher.
PY = str(REPO / ENV / ".venv" / "bin" / "python")
EXAMPLE = "examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py"


def example_script() -> Path:
    dst = Path.home() / ".cache" / "transcribe" / f"nemo-speech@{NEMO_SHA[:9]}" / EXAMPLE
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/NVIDIA-NeMo/Speech/{NEMO_SHA}/{EXAMPLE}"
        urllib.request.urlretrieve(url, dst)
    return dst


def nemo_path(model: str, rev: str) -> str:
    out = subprocess.run(
        ["uv", "run", "--project", ENV, "python", "-c",
         f"from huggingface_hub import hf_hub_download as d;"
         f"print(d('{model}','{model.split('/')[1]}.nemo',revision='{rev}'))"],
        cwd=REPO, check=True, capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1]


def timed(cmd: list[str], env: dict) -> tuple[int, float, float, str]:
    t0 = time.monotonic()
    p = subprocess.run(["/usr/bin/time", "-l", *cmd], cwd=REPO, env=env,
                       capture_output=True, text=True)
    wall = time.monotonic() - t0
    log = p.stdout + p.stderr
    m = re.search(r"(\d+)\s+peak memory footprint", log)
    peak = int(m.group(1)) / 2**20 if m else -1.0
    return p.returncode, wall, peak, log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--set", required=True, help="dataset tag used in output names")
    ap.add_argument("--modes", default="full,local256,buffered")
    ap.add_argument("--model", default=MODEL, help="HF repo id (<repo>.nemo is fetched)")
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--target-lang", default="en",
                    help="'none' for models without a language prompt (parakeet-unified-en)")
    ap.add_argument("--left-secs", type=float, default=5.6)
    ap.add_argument("--chunk-secs", type=float, default=1.04)
    ap.add_argument("--right-secs", type=float, default=1.04)
    ap.add_argument("--max-full-min", type=float, default=1e9,
                    help="skip 'full' for files longer than this (minutes)")
    ap.add_argument("--mps-watermark", default="0.6",
                    help="PYTORCH_MPS_HIGH_WATERMARK_RATIO: OOM instead of "
                         "swapping a shared machine")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.manifest.open() if l.strip()]
    for r in rows:
        with wave.open(r["audio"]) as w:
            r["dur_s"] = w.getnframes() / w.getframerate()
    rows.sort(key=lambda r: r["dur_s"])
    hi = float(args.mps_watermark)
    env = dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO=str(hi),
               PYTORCH_MPS_LOW_WATERMARK_RATIO=str(round(hi * 0.8, 3)))
    nemo = nemo_path(args.model, args.revision)
    slug = args.model.split("/")[1]
    prompt = args.target_lang.lower() != "none"
    tmp = Path(tempfile.mkdtemp(prefix="nlu-longform-"))

    for mode in args.modes.split(","):
        out = REPO / f"reports/wer/{slug}-REF-nemo31-{mode}.{args.set}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as fout:
            fout.write(json.dumps({
                "type": "batch_header", "framework": "nemo-3.1-stock", "model": args.model,
                "revision": args.revision, "mode": mode, "target_lang": args.target_lang,
                "language": "en", "device": args.device,
                "buffered_ctx_s": [args.left_secs, args.chunk_secs, args.right_secs]
                if mode == "buffered" else None,
            }) + "\n")
            for r in rows:
                rec = {"id": r["id"], "ref_text": r["ref_text"], "hyp_text": "",
                       "duration_s": round(r["dur_s"], 2), "error": ""}
                one = tmp / f"{mode}-{r['id']}.jsonl"
                if mode == "full" and r["dur_s"] / 60 > args.max_full_min:
                    rec["error"] = f"skipped: > --max-full-min {args.max_full_min}"
                    fout.write(json.dumps(rec) + "\n")
                    continue
                if mode in ("full", "local256"):
                    one.write_text(json.dumps({k: r[k] for k in ("id", "audio", "ref_text")}) + "\n")
                    hyp_out = tmp / f"{mode}-{r['id']}.hyp.jsonl"
                    cmd = [PY, "scripts/wer/run_reference_parakeet_nemo_stock.py",
                           "--model", nemo, "--manifest", str(one), "--out", str(hyp_out),
                           "--device", args.device, "--batch-size", "1", "--chunk", "1",
                           "--target-lang", args.target_lang, "--score-language", "en"]
                    if mode == "local256":
                        cmd += ["--att-context", "256,256"]
                    rc, wall, peak, log = timed(cmd, env)
                    if rc == 0:
                        h = [json.loads(l) for l in hyp_out.open()][1]
                        rec.update(hyp_text=h["hyp_text"], raw_text=h["raw_text"],
                                   transcribe_s=round(h["latency_ms"] / 1000, 2),
                                   mps_driver_peak_mb=h.get("peak_mem_mb"))
                elif mode == "buffered":
                    item = {"audio_filepath": r["audio"], "duration": r["dur_s"],
                            "text": r["ref_text"]}
                    if prompt:
                        item["lang"] = args.target_lang
                    one.write_text(json.dumps(item) + "\n")
                    hyp_out = tmp / f"{mode}-{r['id']}.out.jsonl"
                    cmd = [PY, str(example_script()),
                           f"model_path={nemo}", f"dataset_manifest={one}",
                           f"output_filename={hyp_out}", "batch_size=1",
                           f"left_context_secs={args.left_secs}",
                           f"chunk_secs={args.chunk_secs}",
                           f"right_context_secs={args.right_secs}",
                           "att_context_size_as_chunk=true",
                           *([f"target_lang={args.target_lang}"] if prompt else []),
                           "compute_dtype=float32", "matmul_precision=highest",
                           "calculate_wer=false", "calculate_rtfx=true",
                           *(["cuda=-1"] if args.device == "mps" else [])]
                    rc, wall, peak, log = timed(cmd, env)
                    if rc == 0:
                        h = json.loads(hyp_out.read_text().splitlines()[0])
                        rec.update(hyp_text=h.get("pred_text", ""))
                        m = re.search(r"RTFx[^0-9]*([0-9.]+)", log)
                        if m:
                            rec["rtfx_logged"] = float(m.group(1))
                else:
                    raise SystemExit(f"unknown mode {mode}")
                rec.update(wall_s=round(wall, 1), peak_footprint_mb=round(peak, 1))
                if rc != 0:
                    tail = "\n".join(l for l in log.strip().splitlines()
                                      if not re.match(r"\s+\d+\s+[a-z ]+$", l))
                    rec["error"] = f"rc={rc}: {tail[-1200:]}"
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print(f"{mode:9s} {r['id']:45s} {r['dur_s'] / 60:5.1f} min  wall {wall:6.1f}s  "
                      f"peak {peak / 1024:6.1f} GB  {'ERR ' + rec['error'][:120] if rc else ''}",
                      flush=True)
        subprocess.run(["uv", "run", "scripts/wer/score.py", str(out)], cwd=REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
