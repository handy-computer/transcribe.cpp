#!/usr/bin/env python3
"""Write the case file for tests/gigaam_ml2_stream_real_smoke.cpp.

Reads the GigaAMStreaming reference outputs (one `<clip>/stream_<ctx>_<lang>.json`
per run, as written by the ML-v2 streaming oracle) and the matching
`<clip>.wav` files, and writes one `C` line per run, a `T` line with the e2e
token ids and their encoder frames (comma-separated), and one `P` line per
100 ms packet with the e2e ("formatted") text published so far (the
concatenated deltas). Standard library only.

    uv run scripts/gigaam_ml2_stream_cases.py --oracle oracle/out --wavs testdata \
        --out cases.tsv [--clips jfk nl-fleurs-1] [--contexts 160 640] [--languages nl auto]
"""

import argparse
import json
import pathlib
import sys


def esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--oracle", required=True, type=pathlib.Path)
    ap.add_argument("--wavs", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--contexts", nargs="*", type=int)
    ap.add_argument("--languages", nargs="*")
    args = ap.parse_args()

    lines = []
    for run in sorted(args.oracle.glob("*/stream_*_*.json")):
        clip = run.parent.name
        _, ctx, lang = run.stem.split("_", 2)
        if args.clips and clip not in args.clips:
            continue
        if args.contexts and int(ctx) not in args.contexts:
            continue
        if args.languages and lang not in args.languages:
            continue
        wav = (args.wavs / f"{clip}.wav").resolve()
        if not wav.is_file():
            print(f"skip {run}: no {wav}", file=sys.stderr)
            continue
        ref = json.loads(run.read_text(encoding="utf-8"))
        if ref.get("packet_samples") != 1600:
            print(f"skip {run}: packets are not 100 ms", file=sys.stderr)
            continue
        e2e = ref["heads"]["formatted"]
        lines.append(f"C\t{esc(str(wav))}\t{ctx}\t{esc(lang)}\t{esc(e2e['text'])}")
        lines.append(f"T\t{','.join(map(str, e2e['tokens']))}\t{','.join(map(str, e2e['frames']))}")
        published = ""
        for i, packet in enumerate(ref["packets"]):
            published += packet["formatted"]["text"]
            lines.append(f"P\t{i}\t{esc(published)}")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{sum(1 for l in lines if l.startswith('C'))} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
