#!/usr/bin/env python3
"""Kroko canonical reference: sherpa-onnx on the original ONNX package.

The transcript and WER oracle for this family. Never use a dequantized
graph here: the pinned source package is the source of truth.

Run:
  uv run --project scripts/envs/kroko \
    scripts/dump_reference_kroko_sherpa.py decode \
    --model-dir models/kroko-asr-xl-en-offline --audio samples/jfk.wav \
    --out build/validate/kroko/kroko-asr-xl-en-offline/jfk/ref
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx
import soundfile as sf

_REF = Path(__file__).resolve().parent / "lib" / "ref_dump.py"
_spec = importlib.util.spec_from_file_location("transcribe_ref_dump", _REF)
_ref_dump = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref_dump)
write_transcript = _ref_dump.write_transcript


def make_recognizer(model_dir: Path, args: argparse.Namespace):
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / "encoder.onnx"),
        decoder=str(model_dir / "decoder.onnx"),
        joiner=str(model_dir / "joiner.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        decoding_method=args.decoding_method,
        num_threads=args.threads,
    )


def transcribe_file(rec, path: Path) -> dict[str, Any]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] != 1:
        audio = audio.mean(axis=1, keepdims=True)
    stream = rec.create_stream()
    stream.accept_waveform(sr, audio[:, 0])
    rec.decode_stream(stream)
    result = stream.result
    tokens = list(result.tokens)
    return {"text": result.text, "tokens": tokens}


def cmd_decode(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir).resolve()
    rec = make_recognizer(model_dir, args)
    out = transcribe_file(rec, Path(args.audio).resolve())
    source = {
        "framework": "sherpa_onnx",
        "model": str(model_dir),
        "revision": args.revision,
        "decoding_method": args.decoding_method,
        "tokens_table": "tokens.txt",
        "notes": "canonical reference; original ONNX graphs",
    }
    write_transcript(
        Path(args.out), out["text"], source=source, tokens=[t for t in out["tokens"] if t]
    )
    (Path(args.out) / "reference.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"text": out["text"]}, ensure_ascii=False))


def cmd_wer(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir).resolve()
    rec = make_recognizer(model_dir, args)
    rows = []
    with open(args.manifest, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    hyps = []
    for i, row in enumerate(rows):
        audio = Path(row["audio"])
        if not audio.is_absolute():
            audio = (Path(args.manifest).resolve().parent / audio).resolve()
        result = transcribe_file(rec, audio)
        hyps.append({"id": row["id"], "ref_text": row["ref_text"], "hyp_text": result["text"], "status": "ok"})
        if (i + 1) % 100 == 0:
            print(f"[{i+1}/{len(rows)}]")
    (out_dir / "hypotheses.jsonl").write_text(
        "\n".join(json.dumps(h, ensure_ascii=False) for h in hyps) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir / 'hypotheses.jsonl'} ({len(hyps)} utterances)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--decoding-method", choices=("greedy_search", "modified_beam_search"), default="greedy_search")
    p.add_argument("--revision", default="ed4e1293ec57ee878b493420f63d92fca5d4d998")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--model-dir", required=True)
    d.add_argument("--audio", required=True)
    d.add_argument("--out", required=True)
    d.set_defaults(func=cmd_decode)
    w = sub.add_parser("wer")
    w.add_argument("--model-dir", required=True)
    w.add_argument("--manifest", required=True)
    w.add_argument("--out", required=True)
    w.set_defaults(func=cmd_wer)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
