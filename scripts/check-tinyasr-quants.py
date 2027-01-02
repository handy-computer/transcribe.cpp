#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf>=0.17.1"]
# ///
"""Check TinyASR presets independently of the exact F32 reference tests."""

import argparse
import json
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from gguf import GGUFReader, LlamaFileType
from lib.quant_policy import derived_presets_for_arch

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "tinyasr-en-ru-uk"
PRESETS = derived_presets_for_arch("tinyasr")


def expected_gguf(preset: str) -> dict:
    file_type = LlamaFileType.ALL_F32 if preset == "F32" else LlamaFileType[f"MOSTLY_{preset}"]
    return {"general.architecture": "tinyasr", "stt.variant": VARIANT, "general.file_type": file_type}


def smoke(cli: Path, directory: Path, preset: str, cases: list[dict]) -> None:
    model = directory / f"{VARIANT}-{preset}.gguf"
    fields = GGUFReader(str(model)).fields
    if any(fields[key].contents() != value for key, value in expected_gguf(preset).items()):
        raise ValueError(f"{model}: unexpected architecture, variant or preset")

    for case in cases:
        name = case.get("id", case["audio"])
        args = [str(cli), "-q", "--backend", "cpu", "--threads", "4", "-m", str(model)]
        if case["language"]:
            args.extend(["--language", case["language"]])
        args.extend(case.get("cpp_args", []))
        args.append(str(ROOT / "samples" / (case["audio"] + ".wav")))
        result = subprocess.run(args, capture_output=True, encoding="utf-8", timeout=60)
        lines = result.stdout.splitlines()
        text = next((s[6:].strip() for s in lines if s.startswith("text: ")), "")
        if (result.returncode or "run: ok" not in lines or text == "(empty)"
                or not any(c.isalpha() for c in text) or "\ufffd" in text):
            raise ValueError(f"{preset}/{name}: invalid transcript (exit {result.returncode})\n"
                             f"{result.stderr[-500:]}\n{result.stdout[-300:]}")
        print(f"{preset}/{name}: OK")


def load_score(directory: Path, preset: str) -> tuple[dict, dict, Decimal]:
    stem = f"{VARIANT}-{preset}.fleurs-ru"
    path = directory / f"{stem}.score.json"
    score = json.loads(path.read_text(encoding="utf-8"))
    if Path(score["report_file"]).name != f"{stem}.jsonl":
        raise ValueError(f"{path}: wrong source report for {preset}")
    recipe = score["recipe"]
    # Validate the model separately. Only the decode settings must match F32.
    gguf = recipe.pop("gguf", None)
    if not gguf or "stream_chunk_ms" not in recipe:
        raise ValueError(f"{path}: missing GGUF or streaming metadata, rerun run.py and score.py")
    if any(gguf.get(key) != value for key, value in expected_gguf(preset).items()):
        raise ValueError(f"{path}: expected {VARIANT} {preset} GGUF")
    if recipe["stream_chunk_ms"] != 0:
        raise ValueError(f"{path}: expected an offline run")
    rows = score["per_utterance"]
    refs = {row["id"]: row["ref"] for row in rows}
    if (score["metric"] != "wer" or score["language"] != "ru" or score["dediarized"]
            or recipe["backend"] != "cpu" or not recipe.get("engine_sha")
            or recipe["language"] != "ru" or score["n_errors"] != 0
            or not (score["n"] == len(rows) == len(refs) == 775)
            or any(not uid.startswith("fleurs-ru-") or not ref.strip() for uid, ref in refs.items())):
        raise ValueError(f"{path}: expected all 775 unique Russian FLEURS test clips on CPU without errors")
    # Use the corpus edit counts, not rounded percentages or an average of clip WERs.
    errors = sum(score[k] for k in ("substitutions", "deletions", "insertions"))
    words = sum(len(ref.split()) for ref in refs.values())
    rate = Decimal(errors) / words
    if rate < 0 or round(rate, 6) != Decimal(str(score["error_rate"])):
        raise ValueError(f"{path}: error counts disagree with the reported WER")
    return recipe, refs, rate * 100


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path, help="directory produced by quantize-all.py")
    source.add_argument("--scores-dir", type=Path, help="compare existing FLEURS ru score.py reports to F32")
    parser.add_argument("--cli", type=Path, default=ROOT / "build/bin/transcribe-cli")
    parser.add_argument("--preset", choices=PRESETS, help="check only this preset (default: all)")
    parser.add_argument("--max-increase-pp", help="optional local WER increase limit in percentage points")
    args = parser.parse_args()
    limit = None
    if args.max_increase_pp is not None:
        try:
            limit = Decimal(args.max_increase_pp)
        except InvalidOperation:
            parser.error("--max-increase-pp must be a number")
        if not args.scores_dir or not limit.is_finite() or limit < 0:
            parser.error("--max-increase-pp requires --scores-dir and a finite nonnegative value")

    presets = [args.preset] if args.preset else PRESETS
    if args.scores_dir:
        recipe, refs, base = load_score(args.scores_dir, "F32")
        print(f"F32: {base:.4f}% WER on {len(refs)} clips")
        print("Report only" if limit is None else f"Local increase limit: {limit} pp")
        failed = False
        for preset in presets:
            config, labels, rate = load_score(args.scores_dir, preset)
            if config != recipe or labels != refs:
                raise ValueError(f"{preset}: recipe, clip IDs or references differ from F32")
            delta = rate - base
            over = limit is not None and delta > limit
            print(f"{preset}: {rate:.4f}% WER ({delta:+.4f} pp)" + (" OVER LIMIT" if over else ""))
            failed |= over
        return int(failed)

    manifest = ROOT / "tests/golden/tinyasr" / f"{VARIANT}.manifest.json"
    cases = json.loads(manifest.read_text(encoding="utf-8"))["cases"]
    if not cases:
        raise ValueError(f"{manifest}: missing test cases")
    for preset in presets:
        smoke(args.cli, args.model_dir, preset, cases)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, InvalidOperation, subprocess.TimeoutExpired) as exc:
        sys.exit(f"FAIL: {exc}")
