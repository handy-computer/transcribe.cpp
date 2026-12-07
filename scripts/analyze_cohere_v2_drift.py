#!/usr/bin/env python3
"""
analyze_cohere_v2_drift.py - Stage 4 tolerance evidence for cohere_v2.

For every tensor name in the tolerance file, over every non-diagnostic case of
a variant that has both a C++ dump (`<case>/cpp`) and an fp32 reference dump
(`<case>/ref`), reports:

  obs       |cpp - ref32|      (what validate.py compare gates)
  ref_err   |ref32 - ref64|    (the fp32 reference's own rounding error, from
                                an float64 evaluation of the same model on the
                                same inputs; optional, --f64-root)
  cpp_err   |cpp - ref64|      (the C++'s own error vs the float64 evaluation)
  noise     M1-vs-M4 fp32 reference noise floor (Stage 2 file)
  budget    the tolerance-file entry

as max_abs / mean_abs / p99 / p999 of the absolute difference, plus where the
max sits (row = frame/token index). Writes a JSON report.

    uv run scripts/analyze_cohere_v2_drift.py --variant cohere-transcribe-2.0-nano \
        [--f64-root build/validate/cohere_v2/cohere-transcribe-2.0-nano.f64] \
        --out reports/porting/cohere_v2/cohere-transcribe-2.0-nano/tolerances/drift.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load(d: Path, name: str):
    meta = d / f"{name}.json"
    raw = d / f"{name}.f32"
    if not meta.exists() or not raw.exists():
        return None
    shape = tuple(json.loads(meta.read_text())["shape"])
    return np.fromfile(raw, dtype="<f4").reshape(shape).astype(np.float64)


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    flat = d.reshape(-1)
    arg = int(np.argmax(flat))
    idx = np.unravel_index(arg, d.shape)
    # Localization-robust views: the worst frame's (row's) median |diff| over
    # its channels, and the worst channel's (column's) median over frames.
    # A mask / position / padding bug corrupts whole frames or channels and
    # moves these; isolated amplified elements do not.
    if d.ndim == 2 and d.shape[0] > 1 and d.shape[1] > 1:
        row_med = float(np.median(d, axis=1).max())
        col_med = float(np.median(d, axis=0).max())
    elif d.ndim == 2 and d.shape[0] == 1:
        row_med = col_med = float(np.median(flat))
    else:
        row_med = col_med = float(np.median(flat))
    # Scale-relative row view (compare_tensors.py `row_median_rel`, same
    # definition): per row, median |diff| / median |b|, the denominator floored
    # at 1e-3 x the tensor's median |b|; the max over rows.
    rows = d.reshape(-1, d.shape[-1]) if d.ndim >= 2 and d.shape[-1] > 0 else d.reshape(1, -1)
    babs = np.abs(b).reshape(rows.shape)
    floor = max(1e-3 * float(np.median(babs)), np.finfo(np.float64).tiny)
    rel = np.median(rows, axis=1) / np.maximum(np.median(babs, axis=1), floor)
    return {
        "row_median_rel_max": float(rel.max()),
        "row_median_rel_argmax": int(np.argmax(rel)),
        "row_median_max": row_med,
        "col_median_max": col_med,
        "max_abs": float(flat.max()),
        "mean_abs": float(flat.mean()),
        "p99": float(np.quantile(flat, 0.99)),
        "p999": float(np.quantile(flat, 0.999)),
        "argmax": [int(i) for i in idx],
        "ref_at_max": float(b.reshape(-1)[arg]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="cohere_v2")
    ap.add_argument("--variant", default="cohere-transcribe-2.0-nano")
    ap.add_argument("--tolerances", default="tests/tolerances/cohere_v2.json")
    ap.add_argument("--f64-root", default=None)
    ap.add_argument("--ref-root", default=None,
                    help="read the fp32 reference from <ref-root>/<case>/ref (default: the variant tree)")
    ap.add_argument("--cpp-root", default=None,
                    help="read C++ dumps from <cpp-root>/<case>/cpp instead of the variant tree "
                         "(e.g. a TRANSCRIBE_MEL_FROM_REF run)")
    ap.add_argument("--cpp-subdir", default="cpp",
                    help="subdirectory of <cpp-root>/<case>/ holding the 'cpp' side (default cpp; 'ref' to compare "
                         "two reference trees, e.g. the float64 reference on the C++ mel vs on the torch mel)")
    ap.add_argument("--noise", default="reports/porting/cohere_v2/cohere-transcribe-2.0-nano/oracle/"
                                       "ref_noise_floor.M1-vs-M4.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = REPO / "build" / "validate" / args.family / args.variant
    manifest = json.loads((REPO / "tests" / "golden" / args.family / f"{args.variant}.manifest.json").read_text())
    tol = json.loads((REPO / args.tolerances).read_text())
    names = [k for k in tol if not k.startswith("_")]
    noise = json.loads((REPO / args.noise).read_text())["tensors"] if args.noise else {}
    f64_root = Path(args.f64_root) if args.f64_root else None

    per_name: dict[str, dict] = {n: {"cases": {}} for n in names}
    for case in manifest["cases"]:
        cid = case["id"] if isinstance(case, dict) else case
        if isinstance(case, dict) and case.get("diagnostic"):
            continue
        cpp_dir = (Path(args.cpp_root) / cid / args.cpp_subdir) if args.cpp_root else root / cid / "cpp"
        ref_dir = (Path(args.ref_root) / cid / "ref") if args.ref_root else root / cid / "ref"
        f64_dir = (f64_root / cid / "ref") if f64_root else None
        for n in names:
            c, r = load(cpp_dir, n), load(ref_dir, n)
            if c is None or r is None or c.shape != r.shape:
                continue
            entry = {"obs": stats(c, r), "ref_absmax": float(np.abs(r).max()),
                     "ref_p99_abs": float(np.quantile(np.abs(r), 0.99))}
            if f64_dir is not None:
                r64 = load(f64_dir, n)
                if r64 is not None and r64.shape == r.shape:
                    entry["ref_err"] = stats(r, r64)
                    entry["cpp_err"] = stats(c, r64)
            per_name[n]["cases"][cid] = entry

    summary = {}
    for n, v in per_name.items():
        cases = v["cases"]
        if not cases:
            continue
        s = {"n_cases": len(cases), "budget": {k: tol[n].get(k) for k in ("max_abs", "mean_abs")}}
        for key in ("obs", "ref_err", "cpp_err"):
            vals = [(cid, e[key]) for cid, e in cases.items() if key in e]
            if not vals:
                continue
            cid_max, worst = max(vals, key=lambda kv: kv[1]["max_abs"])
            s[key] = {
                "max_abs": worst["max_abs"], "case_max": cid_max, "argmax": worst["argmax"],
                "mean_abs": max(e["mean_abs"] for _, e in vals),
                "p99": max(e["p99"] for _, e in vals),
                "p999": max(e["p999"] for _, e in vals),
                "row_median_max": max(e["row_median_max"] for _, e in vals),
                "col_median_max": max(e["col_median_max"] for _, e in vals),
                "row_median_rel_max": max(e["row_median_rel_max"] for _, e in vals),
            }
        if n in noise:
            s["noise"] = {"max_abs": noise[n]["max_abs"], "mean_abs": noise[n]["mean_abs"]}
        s["ref_absmax"] = max(e["ref_absmax"] for e in cases.values())
        s["ref_p99_abs"] = max(e["ref_p99_abs"] for e in cases.values())
        summary[n] = s

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "per_case": per_name}, indent=1) + "\n")

    hdr = f"{'tensor':<28} {'n':>3} {'obs_max':>9} {'obs_mean':>9} {'obs_p999':>9} {'bud_max':>9} {'bud_mean':>9}"
    hdr += f" {'noise':>9} {'refErr':>9} {'cppErr':>9}  case@max"
    print(hdr)
    for n, s in sorted(summary.items()):
        o = s["obs"]
        print(f"{n:<28} {s['n_cases']:>3} {o['max_abs']:9.2e} {o['mean_abs']:9.2e} {o['p999']:9.2e} "
              f"{s['budget']['max_abs']:9.2e} {s['budget']['mean_abs']:9.2e} "
              f"{s.get('noise', {}).get('max_abs', float('nan')):9.2e} "
              f"{s.get('ref_err', {}).get('max_abs', float('nan')):9.2e} "
              f"{s.get('cpp_err', {}).get('max_abs', float('nan')):9.2e}  {o['case_max']}@{o['argmax']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
