#!/usr/bin/env python3
"""Unit test for compare_tensors.py's optional localization-robust keys
(p99_abs, row_median_abs, col_median_abs, row_median_rel): families without
them behave as before; each key catches the corruption it is meant to catch.

    uv run --with numpy python scripts/test_compare_tensors_robust.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent / "compare_tensors.py"


def write(d: Path, name: str, a: np.ndarray) -> None:
    a.astype("<f4").tofile(d / f"{name}.f32")
    (d / f"{name}.json").write_text(json.dumps({"name": name, "shape": list(a.shape), "dtype": "f32",
                                                 "layout": "row-major"}))


def run(left: Path, right: Path, tol: dict) -> int:
    t = left.parent / "tol.json"
    t.write_text(json.dumps(tol))
    return subprocess.run([sys.executable, str(SCRIPT), str(left), str(right), "--tolerances", str(t), "--quiet"],
                          capture_output=True, text=True).returncode


def main() -> int:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(50, 64)).astype(np.float32)
    base = ref + rng.normal(scale=1e-6, size=ref.shape).astype(np.float32)
    cases = {
        "spike": base.copy(),        # one extreme element (an outlier channel / ill-conditioned frame)
        "bad_row": base.copy(),      # one corrupted frame
        "bad_col": base.copy(),      # one corrupted channel
        "broad": base.copy(),        # a small error on 5% of the elements
    }
    cases["spike"][3, 7] += 0.5
    cases["bad_row"][10, :] += 0.01
    cases["bad_col"][:, 5] += 0.01
    flat = cases["broad"].reshape(-1)
    flat[rng.choice(flat.size, flat.size // 20, replace=False)] += 0.01
    loose = {"max_abs": 1.0, "mean_abs": 1.0}
    robust = {**loose, "p99_abs": 1e-4, "row_median_abs": 1e-4, "col_median_abs": 1e-4}
    want = {  # (rc with loose max/mean only, rc with the robust keys)
        "spike": (0, 0), "bad_row": (0, 1), "bad_col": (0, 1), "broad": (0, 1),
    }
    # row_median_rel: rows of very different scale (one loud frame, x1000). A
    # relative error of 1e-6 everywhere and 3e-4 on the loud frame passes an
    # absolute row budget taken from the loud frame AND the relative budget;
    # an additive 1e-2 on a quiet frame (relative ~1.5e-2) passes the
    # absolute row budget but not the relative one.
    scale = np.ones((50, 1), np.float32)
    scale[20] = 1000.0
    ref2 = (ref * scale).astype(np.float32)
    good2 = (ref2 * (1 + rng.normal(scale=1e-6, size=ref2.shape))).astype(np.float32)
    good2[20] = ref2[20] * (1 + 3e-4)
    quiet_bad = good2.copy()
    quiet_bad[5] += 1e-2
    abs_rows = {**loose, "row_median_abs": float(np.median(np.abs(good2 - ref2), axis=1).max()) * 1.5}
    rel_rows = {**abs_rows, "row_median_rel": 5e-4}
    rel_cases = {"loud_frame_ok": (good2, (0, 0)), "quiet_frame_corrupted": (quiet_bad, (0, 1))}
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case, c in cases.items():
            left, right = Path(tmp) / case / "l", Path(tmp) / case / "r"
            left.mkdir(parents=True)
            right.mkdir(parents=True)
            write(left, "t", c)
            write(right, "t", ref)
            got = (run(left, right, {"t": loose}), run(left, right, {"t": robust}))
            ok = got == want[case]
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {case}: rc={got} want={want[case]}")
        for case, (c, w) in rel_cases.items():
            left, right = Path(tmp) / case / "l", Path(tmp) / case / "r"
            left.mkdir(parents=True)
            right.mkdir(parents=True)
            write(left, "t", c)
            write(right, "t", ref2)
            got = (run(left, right, {"t": abs_rows}), run(left, right, {"t": rel_rows}))
            ok = got == w
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {case}: rc={got} want={w} (absolute row budget, + row_median_rel)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
