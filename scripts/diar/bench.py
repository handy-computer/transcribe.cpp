#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "soundfile"]
# ///
"""
bench.py - diarizer speed cells through the Python binding (tools/transcribe-bench
is ASR-only). Same report shape as scripts/vad/bench.py.

  uv run scripts/diar/bench.py --variant Nemotron-3-Diarization \\
      --library build-shared/src/libtranscribe.dylib            # publication cells
  uv run scripts/diar/bench.py --variant Nemotron-3-Diarization --library ... \\
      --quants Q8_0 --samples nemotron3-diar-8spk-mix@low_latency-100ms

A sample is <clip>[@<preset>][-<N>ms]:
  <clip>[@<preset>]       transcribe_diarize_run over samples/<clip>.wav (native mel + encode)
  <clip>[@<preset>]-<N>ms one stream pass in N ms feeds + flush; total_ms is the whole
                          pass (wall), summary also keeps the mean / max feed
Without --samples/--quants the cells are this machine's publication profile cells and
the report is profile-stamped (scripts/catalog/ingest_perf.py takes only those).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RE = re.compile(r"^(?P<clip>[^@]+?)(?:@(?P<preset>[a-z_]+))?(?:-(?P<ms>\d+)ms)?$")
FAMILY_OPTIONS = {"nemotron3_diar": "Nemotron3DiarDiarizeOptions", "sortformer": "SortformerDiarizeOptions"}


def bench_driver():
    """scripts/bench/run.py, for its profiles and machine detection."""
    spec = importlib.util.spec_from_file_location("bench_driver", REPO_ROOT / "scripts" / "bench" / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True)
    p.add_argument("--library", type=Path, help="a shared libtranscribe (TRANSCRIBE_LIBRARY)")
    p.add_argument("--quants", help="comma list (default: profile cells)")
    p.add_argument("--samples", help="comma list (default: profile cells)")
    p.add_argument("--backends", help="comma list (default: profile cells)")
    p.add_argument("--iters", type=int)
    p.add_argument("--warmup", type=int)
    p.add_argument("--threads", type=int, default=0, help="0 -> library default")
    p.add_argument("--name", help="report name (default <variant>-publication / -explore)")
    args = p.parse_args(argv)

    driver = bench_driver()
    profiles = driver.benchmark_profiles
    machine = driver.detect_machine()
    record = driver.catalog_common.load_record(args.variant)
    profile_id, profile = profiles.profile_for(record)
    target = profiles.target_for_machine(profile, machine["slug"])
    cells = [c for c in profiles.expected_speed(record, profile)
             if target is not None and c["machine"] == target["machine"]]
    custom = any((args.quants, args.samples, args.backends, args.iters, args.warmup, args.threads))
    if not custom and not cells:
        p.error(f"no publication cells for {args.variant} on {machine['slug']}; pass --quants/--samples")
    quants = args.quants.split(",") if args.quants else list(dict.fromkeys(c["quant"] for c in cells))
    samples = args.samples.split(",") if args.samples else list(dict.fromkeys(c["sample"] for c in cells))
    backends = args.backends.split(",") if args.backends else list(dict.fromkeys(c["backend"] for c in cells))
    files = {d["quant"]: d["filename"] for d in record["downloads"]}
    ggufs = [REPO_ROOT / "models" / args.variant / files.get(q, f"{args.variant}-{q}.gguf") for q in quants]
    warmup = args.warmup if args.warmup is not None else int(profile["speed"]["warmup"])
    repeat = args.iters if args.iters is not None else int(profile["speed"]["iterations"])

    if args.library is not None:
        os.environ["TRANSCRIBE_LIBRARY"] = str(args.library.resolve())
    sys.path.insert(0, str(REPO_ROOT / "bindings" / "python" / "src"))
    import numpy as np
    import soundfile as sf
    import transcribe_cpp as t

    options = getattr(t, FAMILY_OPTIONS[record["family"]])
    timestamp = driver.now_utc_iso()
    commit = t.native_commit()
    name = args.name or f"{args.variant}-{'explore' if custom else 'publication'}"
    for backend in backends:
        runs = []
        for gguf in ggufs:
            t0 = time.perf_counter()
            model = t.Model(str(gguf), backend=backend)
            load_ms = (time.perf_counter() - t0) * 1000
            sess = model.diarize_session(n_threads=args.threads)
            for sample in samples:
                m = SAMPLE_RE.match(sample)
                sample_path = REPO_ROOT / "samples" / f"{m['clip']}.wav"
                pcm, sr = sf.read(str(sample_path), dtype="float32")
                assert sr == 16000 and pcm.ndim == 1
                audio = np.ascontiguousarray(pcm)
                fam = options(preset=m["preset"]) if m["preset"] else None
                if m["ms"]:
                    feed = int(m["ms"]) * 16
                    chunks = [audio[i:i + feed] for i in range(0, len(audio), feed)]

                    def once(chunks=chunks, fam=fam, sess=sess):
                        feeds = []
                        with sess.stream(family=fam) as st:
                            for chunk in chunks:
                                w0 = time.perf_counter()
                                st.feed(chunk)
                                feeds.append((time.perf_counter() - w0) * 1000)
                            w0 = time.perf_counter()
                            st.flush()
                            flush = (time.perf_counter() - w0) * 1000
                        total = sum(feeds) + flush
                        return {"encode_ms": total, "decode_ms": 0.0, "total_ms": total, "wall_ms": total,
                                "feed_ms_mean": statistics.fmean(feeds), "feed_ms_max": max(feeds)}
                else:
                    def once(audio=audio, fam=fam, sess=sess):
                        w0 = time.perf_counter()
                        sess.run(audio, family=fam)
                        wall = (time.perf_counter() - w0) * 1000
                        tm = sess.timings
                        enc = tm.mel_ms + tm.encode_ms
                        return {"encode_ms": enc, "decode_ms": tm.decode_ms,
                                "total_ms": enc + tm.decode_ms, "wall_ms": wall}
                for _ in range(warmup):
                    once()
                per_iter = [once() for _ in range(repeat)]
                runs.append({
                    "model_path": str(gguf.relative_to(REPO_ROOT)),
                    "sample": sample,
                    "sample_path": str(sample_path.relative_to(REPO_ROOT)),
                    "sample_duration_s": len(audio) / 16000,
                    "backend": model.backend,
                    "threads": args.threads,
                    "load_ms": round(load_ms, 1),
                    "per_iter": per_iter,
                    "summary": {f: {"mean": statistics.fmean(it[f] for it in per_iter)} for f in per_iter[0]},
                })
                s = runs[-1]["summary"]
                print(f"{gguf.name:40} {backend:6} {sample:44} {s['total_ms']['mean']:10.1f} ms "
                      f"(RTF {s['total_ms']['mean'] / 1000 / runs[-1]['sample_duration_s']:.4f})", flush=True)
            sess.close()
            model.close()

        out = REPO_ROOT / "reports" / "perf" / machine["slug"] / \
            f"{driver.slugify(name)}_{args.variant}_{backend}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "schema": "transcribe-bench-driver-v1",
            "timestamp": timestamp,
            "name": name,
            "machine": machine,
            "git_sha": commit if commit != "unknown" else driver.get_git_sha(REPO_ROOT),
            "variant": args.variant,
            "backend": backend,
            "iters": repeat,
            "warmup": warmup,
            "tool": "scripts/diar/bench.py",
            "runs": runs,
        }
        if not custom:
            report["publication_profile"] = profile_id
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
