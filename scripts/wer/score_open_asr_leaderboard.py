#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "jiwer>=3.0",
#     "kaldialign>=0.12.0",
#     "regex",
#     "whisper-normalizer",
# ]
# ///
"""
score_open_asr_leaderboard.py: score a run.py-style JSONL the way the HF
Open ASR Leaderboard does, to separate normalizer/scorer effects from model
effects when comparing against a publisher's card number.

Uses the leaderboard's own code from a pinned checkout of
https://github.com/huggingface/open_asr_leaderboard (cloned on first use into
~/.cache/transcribe/open_asr_leaderboard@<sha>, or --oal-dir):
  normalizer.EnglishTextNormalizer   (leaderboard copy, with its compound /
                                       spelling / name tables)
  kaldialign.edit_distance(..., merge_compounds=True)
                                     (normalizer/eval_utils.py _align_pair: split
                                       vs joined compounds count as 0 errors)

Prints four corpus WERs so each effect is visible on its own:
  whisper_norm+jiwer      = scripts/wer/score.py (whisper_normalizer package)
  oal_norm+jiwer          = leaderboard normalizer, plain WER
  oal_norm+kaldi          = leaderboard normalizer, kaldialign, no compound merge
  oal_norm+kaldi_merge    = the leaderboard's score (merge_compounds=True)

Usage:
    uv run scripts/wer/score_open_asr_leaderboard.py reports/wer/<run>.jsonl
Writes <run>.oal-score.json next to the input.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

OAL_REPO = "https://github.com/huggingface/open_asr_leaderboard.git"
OAL_SHA = "cea6c49"  # main as of 2026-12-02


def ensure_checkout(path: Path | None) -> Path:
    if path is not None:
        return path
    dest = Path.home() / ".cache" / "transcribe" / f"open_asr_leaderboard@{OAL_SHA}"
    if not (dest / "normalizer").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", OAL_REPO, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", OAL_SHA], check=True)
    return dest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", type=Path)
    p.add_argument("--oal-dir", type=Path, default=None)
    args = p.parse_args()

    oal = ensure_checkout(args.oal_dir)
    sys.path.insert(0, str(oal / "normalizer"))
    # Import the module file directly: the package __init__ pulls unrelated
    # helpers (model ids, armenian) that need extra dependencies.
    import importlib.util
    pkg = oal / "normalizer"
    spec_abbr = importlib.util.spec_from_file_location(
        "english_abbreviations", pkg / "english_abbreviations.py")
    abbr = importlib.util.module_from_spec(spec_abbr)
    spec_abbr.loader.exec_module(abbr)
    src = (pkg / "normalizer.py").read_text().replace(
        "from .english_abbreviations import", "from english_abbreviations import")
    sys.modules["english_abbreviations"] = abbr
    mod = type(sys)("oal_normalizer")
    exec(compile(src, str(pkg / "normalizer.py"), "exec"), mod.__dict__)
    oal_norm = mod.EnglishTextNormalizer()

    import jiwer
    from kaldialign import edit_distance
    from whisper_normalizer.english import EnglishTextNormalizer as WN  # noqa: F401
    rows = [json.loads(l) for l in args.report.open() if l.strip()]
    rows = [r for r in rows if r.get("type") != "batch_header"]
    refs = [r["ref_text"] for r in rows]
    hyps = [r.get("hyp_text") or "" for r in rows]

    out = {"report": str(args.report), "n": len(rows), "oal_sha": OAL_SHA}
    try:
        wn = WN()
        r_w = [wn(x) for x in refs]
        h_w = [wn(x) for x in hyps]
        out["whisper_norm+jiwer"] = 100 * jiwer.wer(r_w, h_w)
    except Exception as e:  # pragma: no cover
        out["whisper_norm+jiwer"] = f"unavailable: {e}"

    r_o = [oal_norm(x) for x in refs]
    h_o = [oal_norm(x) for x in hyps]
    keep = [i for i, r in enumerate(r_o) if r.strip()]
    r_o = [r_o[i] for i in keep]
    h_o = [h_o[i] for i in keep]
    out["oal_norm+jiwer"] = 100 * jiwer.wer(r_o, h_o)
    for merge, key in ((False, "oal_norm+kaldi"), (True, "oal_norm+kaldi_merge")):
        tot = {"ins": 0, "del": 0, "sub": 0, "total": 0, "ref_len": 0}
        for r, h in zip(r_o, h_o):
            c = edit_distance(tuple(r.split()), tuple(h.split()), merge_compounds=merge)
            for k in tot:
                tot[k] += c[k]
        out[key] = 100 * tot["total"] / tot["ref_len"]
        out[key + "_counts"] = tot
    dst = args.report.with_suffix(".oal-score.json")
    dst.write_text(json.dumps(out, indent=2) + "\n")
    for k in ("whisper_norm+jiwer", "oal_norm+jiwer", "oal_norm+kaldi", "oal_norm+kaldi_merge"):
        v = out[k]
        print(f"{k:22s} {v:.4f}%" if isinstance(v, float) else f"{k:22s} {v}")
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
