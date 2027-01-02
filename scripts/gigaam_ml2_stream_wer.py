#!/usr/bin/env python3
"""WER of streamed GigaAM-Multilingual-v2 text (transcribe-stream-bench JSON Lines)
against ground truth and against the F32 reference stream.

Inputs:
  --runs        one or more JSONL files from tools/transcribe-stream-bench
                (a {"model": ...} line, then one object per WAV);
  --truth       JSON {clip: text or {"text": ...}} (clip = WAV stem); clips without
                one are scored against the F32 reference only;
  --oracle      directory of the reference outputs
                (<clip>/stream_<ctx>_<lang>.json, scripts/gigaam_ml2_stream_reference.py);
                the e2e text there is what an F32 GGUF produces byte for byte
                (tests/gigaam_ml2_stream_real_smoke.cpp), so it stands in for F32.

Normalization (same as the oracle's report): lowercase, every run of
characters other than letters, digits and apostrophes becomes one space. No
number verbalization or spelling normalization. Corpus WER = total word
errors / total reference words. Standard library only.

    uv run scripts/gigaam_ml2_stream_wer.py --runs q4.jsonl q8.jsonl --truth transcripts.json \\
        --oracle oracle/out [--groups nl-fleurs nl-mls] [--json-out wer.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def normalize(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'").replace("`", "'")
    text = re.sub(r"[^\w']+", " ", text)
    return text.replace("_", " ").split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def quant_label(model: str) -> str:
    m = re.search(r"-(F32|F16|Q\d_\w+?|Q\d_K(?:_[SML])?)\.gguf$", model)
    return m.group(1) if m else Path(model).stem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--truth", type=Path)
    ap.add_argument("--oracle", type=Path)
    ap.add_argument("--groups", nargs="*", default=["nl-fleurs", "nl-mls", "nl-", "jfk", "en-short", "ru-short"],
                    help="clip-name prefixes to aggregate")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()

    truth = {}
    if args.truth:
        raw = json.loads(args.truth.read_text(encoding="utf-8"))
        truth = {k: (v["text"] if isinstance(v, dict) else v) for k, v in raw.items() if not k.startswith("_")}

    # (quant, ctx, lang) -> clip -> text
    runs: dict[tuple[str, int, str], dict[str, str]] = defaultdict(dict)
    for path in args.runs:
        model = "?"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "model" in row:
                model = row["model"]
                continue
            if "wav" not in row or "text" not in row:
                continue
            clip = Path(row["wav"]).stem
            runs[(quant_label(model), int(row["context_ms"]), row["language"] or "auto")][clip] = row["text"]

    # F32 reference rows from the oracle.
    if args.oracle:
        wanted = {(ctx, lang, c) for (_, ctx, lang), texts in runs.items() for c in texts}
        for ctx, lang, clip in sorted(wanted):
            if True:
                ref = args.oracle / clip / f"stream_{ctx}_{lang}.json"
                if ref.is_file():
                    data = json.loads(ref.read_text(encoding="utf-8"))
                    runs[("F32-ref", ctx, lang)][clip] = data["heads"]["formatted"]["text"]

    results = []
    for (quant, ctx, lang), texts in sorted(runs.items()):
        f32 = runs.get(("F32-ref", ctx, lang), {})
        for group in args.groups:
            clips = sorted(c for c in texts if c.startswith(group))
            if not clips:
                continue
            row = {"quant": quant, "context_ms": ctx, "language": lang, "group": group, "clips": len(clips)}
            gt = [c for c in clips if c in truth]
            if gt:
                errs = sum(edit_distance(normalize(truth[c]), normalize(texts[c])) for c in gt)
                words = sum(len(normalize(truth[c])) for c in gt)
                row.update(wer_gt=100.0 * errs / max(1, words), gt_words=words, gt_errors=errs)
            vs = [c for c in clips if c in f32]
            if vs and quant != "F32-ref":
                errs = sum(edit_distance(normalize(f32[c]), normalize(texts[c])) for c in vs)
                words = sum(len(normalize(f32[c])) for c in vs)
                row.update(wer_vs_f32=100.0 * errs / max(1, words), identical_to_f32=sum(f32[c] == texts[c] for c in vs),
                           compared=len(vs))
            results.append(row)

    print("| quant | ctx | lang | group | clips | WER vs GT % | WER vs F32 % | identical to F32 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        gt = f"{r['wer_gt']:.1f} ({r['gt_errors']}/{r['gt_words']})" if "wer_gt" in r else "-"
        vf = f"{r['wer_vs_f32']:.1f}" if "wer_vs_f32" in r else "-"
        ident = f"{r['identical_to_f32']}/{r['compared']}" if "compared" in r else "-"
        print(f"| {r['quant']} | {r['context_ms']} | {r['language']} | {r['group']} | {r['clips']} | {gt} | {vf} | {ident} |")
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
