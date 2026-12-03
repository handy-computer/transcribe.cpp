#!/usr/bin/env python3
"""paired_compare.py - per-language WER/CER table with a paired bootstrap
against a reference column (e.g. the NeMo oracle vs C++ quants).

Each column is LABEL=TEMPLATE, where TEMPLATE is a run.py / reference JSONL
path containing `{lang}`. Columns whose label starts with `REF` are
references; a column `X@mode` is compared with `REF@mode` (or `REF` when it
has no `@mode`). Every JSONL is scored with scripts/wer/score.py when its
`.score.json` is missing or older, and the comparison uses that score's
normalized per-utterance rows joined by id, so it measures exactly what the
catalog reports.

A cell is starred when the 95% paired-bootstrap CI of (column - reference)
excludes zero; the flags column prints the delta and its CI. Missing files
show as `-`. A reference JSONL with a `.done` sibling convention can be
required with --require-done (reference runners that write incrementally).

Example (25-language FLEURS, explicit and auto, NeMo vs C++ F32 and Q8_0):

    uv run scripts/wer/paired_compare.py \\
      --langs bg,cs,da,de \\
      --col 'REF@exp=../ref/m-REF-nemo-{lang}.fleurs-{lang}.jsonl' \\
      --col 'F32@exp=reports/wer/m-F32.fleurs-{lang}.jsonl' \\
      --col 'REF@auto=../ref/m-REF-nemo-auto.fleurs-{lang}.jsonl' \\
      --col 'F32@auto=reports/wer/m-F32.fleurs-{lang}.lang-auto.jsonl'
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_score(jsonl: Path) -> tuple[dict[str, tuple[int, int]], float] | None:
    """{id: (errors, ref_units)} and the score's error_rate_pct."""
    if not jsonl.exists():
        return None
    sj = jsonl.with_suffix(".score.json")
    if not sj.exists() or sj.stat().st_mtime < jsonl.stat().st_mtime:
        r = subprocess.run(["uv", "run", str(REPO / "scripts/wer/score.py"), str(jsonl)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not sj.exists():
            print(f"warning: score.py failed for {jsonl}: {r.stderr.strip()[-300:]}", file=sys.stderr)
            return None
    d = json.loads(sj.read_text())
    metric = d["metric"]
    per: dict[str, tuple[int, int]] = {}
    for u in d["per_utterance"]:
        ref = u["ref"]
        n = len(ref) if metric == "cer" else len(ref.split())
        if n == 0:
            continue
        per[u["id"]] = (round(u[metric] * n), n)
    return per, float(d["error_rate_pct"])


def paired(ref: dict, cur: dict, iters: int, seed: int) -> tuple[float, float, float, int]:
    ids = sorted(set(ref) & set(cur))
    if not ids:
        return 0.0, 0.0, 0.0, 0
    er = [ref[i][0] for i in ids]
    ec = [cur[i][0] for i in ids]
    n = [ref[i][1] for i in ids]
    rng = random.Random(seed)
    N = len(ids)
    deltas = []
    for _ in range(iters):
        s = [rng.randrange(N) for _ in range(N)]
        deltas.append(100.0 * sum(ec[k] - er[k] for k in s) / sum(n[k] for k in s))
    deltas.sort()
    delta = 100.0 * (sum(ec) - sum(er)) / sum(n)
    return delta, deltas[int(0.025 * iters)], deltas[int(0.975 * iters) - 1], N


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", required=True, help="comma-separated language codes")
    p.add_argument("--col", action="append", required=True, help="LABEL=TEMPLATE (repeatable, in column order)")
    p.add_argument("--require-done", action="store_true",
                   help="treat a REF file as missing until <file>.done exists")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    cols = []
    for spec in args.col:
        label, _, tmpl = spec.partition("=")
        if not tmpl:
            p.error(f"--col needs LABEL=TEMPLATE: {spec!r}")
        cols.append((label, tmpl))
    labels = [c[0] for c in cols]

    def ref_label(label: str) -> str | None:
        if label.startswith("REF"):
            return None
        mode = label.split("@", 1)[1] if "@" in label else None
        want = f"REF@{mode}" if mode else "REF"
        return want if want in labels else None

    means: dict[str, list[float]] = {label: [] for label in labels}
    print("| lang | " + " | ".join(labels) + " | flags |")
    print("|---|" + "---|" * (len(labels) + 1))
    for lang in langs:
        scores = {}
        for label, tmpl in cols:
            path = Path(tmpl.format(lang=lang))
            if label.startswith("REF") and args.require_done and not Path(str(path) + ".done").exists():
                scores[label] = None
            else:
                scores[label] = load_score(path)
        cells, flags = [lang], []
        for label in labels:
            s = scores[label]
            if s is None:
                cells.append("-")
                continue
            means[label].append(s[1])
            txt = f"{s[1]:.2f}"
            rl = ref_label(label)
            if rl and scores.get(rl):
                ref = scores[rl][0]
                d, lo, hi, n = paired(ref, s[0], args.iters, args.seed)
                if n != len(ref):
                    flags.append(f"{label}: {n}/{len(ref)} ids shared")
                if lo > 0 or hi < 0:
                    txt += "*"
                    flags.append(f"{label} {d:+.2f} [{lo:+.2f},{hi:+.2f}]")
            cells.append(txt)
        print("| " + " | ".join(cells) + " | " + "; ".join(flags) + " |")
    row = ["**mean**"]
    for label in labels:
        v = means[label]
        row.append(f"{sum(v) / len(v):.2f}" if v and len(v) == len(langs) else "-")
    print("| " + " | ".join(row) + " | |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
