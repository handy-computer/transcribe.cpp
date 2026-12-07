#!/usr/bin/env python3
"""
run_cohere_v2_f64_oracle.py - float64 evaluation of the cohere_v2 reference,
as Stage 4 tolerance EVIDENCE (never a gate).

Runs the reference dumper with `--dtype f64` (every module in float64, the
float32-pinned RMSNorm / rotary / eager-softmax steps patched to follow
float64; the mel is the same float32 feature-extractor output) for every
manifest case that dumps tensors, with the same arguments `validate.py ref`
passes, into a parallel tree:

    build/validate/<family>/<variant>.f64/<case>/ref/

`scripts/analyze_cohere_v2_drift.py --f64-root <that tree>` then measures the
fp32 reference's own rounding error |ref32 - ref64| next to the C++'s
|cpp - ref64| for every gated tensor.

    uv run scripts/run_cohere_v2_f64_oracle.py --variant cohere-transcribe-2.0-nano -j 6
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate as V  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="cohere_v2")
    ap.add_argument("--variant", default="cohere-transcribe-2.0-nano")
    ap.add_argument("--case", action="append", default=None)
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--dtype", default="f64", choices=["f32", "f64"],
                    help="f64 (default) = the float64 evaluation; f32 with --features-root = the fp32 "
                         "reference on given features")
    ap.add_argument("--features-root", default=None,
                    help="evaluate on <features-root>/<case>/cpp/enc.mel.in.f32 (e.g. the C++ mel) "
                         "instead of the processor's features; single-piece cases only")
    ap.add_argument("--features-name", default="enc.mel.in.f32",
                    help="file under <features-root>/<case>/cpp/ (default enc.mel.in.f32; enc.mel.in.f64 = a "
                         "float64 frontend's mel, see scripts/cohere_v2_mel64.py)")
    ap.add_argument("--suffix", default=None, help="output tree suffix (default: .<dtype>[.cppmel])")
    args = ap.parse_args()

    repo = V.find_repo_root(Path(__file__).parent)
    manifest = V.load_manifest(repo, args.family, args.variant)
    reference = V.manifest_reference(manifest)
    model = V.manifest_source_model(manifest)
    dump_script = V.manifest_dump_script(repo, manifest)
    env_dir = V.manifest_env_dir(repo, manifest, args.family)
    suffix = args.suffix or (f".{args.dtype}" + (".cppmel" if args.features_root else ""))
    root = repo / "build" / "validate" / args.family / f"{manifest['variant']}{suffix}"

    jobs = []
    for case in manifest["cases"]:
        cid = V.case_id(case)
        if args.case and cid not in args.case:
            continue
        if isinstance(case, dict) and case.get("diagnostic"):
            continue
        dump_args = list(reference.get("dump_args") or []) + V.case_list(case, "dump_args")
        levels = [dump_args[i + 1] for i, a in enumerate(dump_args[:-1]) if a == "--tensors"]
        if (levels[-1] if levels else "light") == "none":
            continue
        # --dtype f64 last: argparse keeps the last value (the manifest says f32).
        out_dir = root / cid / "ref"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["uv", "run", "--project", str(env_dir), str(dump_script)]
        stages = V.case_stages(case, ["encoder", "decode"])
        stage = "longform" if "longform" in stages else "decode"
        feats = []
        if args.features_root:
            mel = Path(args.features_root) / cid / "cpp" / args.features_name
            if stage == "longform" or not mel.exists():
                continue
            feats = ["--input-features-from", str(mel)]
        cmd += [stage, "--model", str(model), "--audio", str(V.case_audio_path(repo, manifest, case)),
                "--out", str(out_dir), "--torch-threads", "1"]
        lang = V.case_language(case)
        if lang is not None:
            cmd += ["--language", lang]
        cmd += dump_args + ["--dtype", args.dtype] + feats
        jobs.append((cid, cmd, out_dir))

    def run(job):
        cid, cmd, out_dir = job
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
        (out_dir / "run.log").write_text(r.stdout + r.stderr)
        return cid, r.returncode

    failed = []
    with ThreadPoolExecutor(max_workers=args.j) as ex:
        for cid, rc in ex.map(run, jobs):
            print(f"{'ok ' if rc == 0 else 'FAIL'} {cid}", flush=True)
            if rc != 0:
                failed.append(cid)
    print(f"{len(jobs) - len(failed)}/{len(jobs)} cases -> {root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
