"""Transcribe a WER manifest with the TinyASR F32 CPU reference recipe.

    uv run --project scripts/envs/tinyasr scripts/wer/run_reference_tinyasr_hf.py \\
        --manifest samples/wer/fleurs-ru.manifest.jsonl \\
        --out reports/wer/tinyasr-en-ru-uk-REF.fleurs-ru.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.tinyasr_reference import LANGUAGES, REPO, REVISION, TinyASR  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=REPO, help="HF repo or trusted local snapshot root")
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cpu", choices=["cpu"])
    parser.add_argument("--batch-size", type=int, default=1, choices=[1])
    parser.add_argument("--language", choices=LANGUAGES, help="Defaults to manifest language, then en")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()

    with args.manifest.open() as f:
        entries = [json.loads(line) for line in f if line.strip()]
    if not entries:
        parser.error("empty manifest")
    languages = {e["language"] for e in entries if e.get("language")}
    language = args.language or next(iter(languages), "en")
    if language not in LANGUAGES or languages - {language}:
        parser.error("expected a single supported language matching --language")

    torch.set_num_threads(args.torch_threads)
    start = time.monotonic()
    model = TinyASR(args.model, args.revision)
    header = {
        "type": "batch_header",
        "framework": "tinyasr_zipformer_v9a",
        "model": args.model,
        "model_revision": model.revision,
        "source_sha256": model.source_sha256,
        "language": language,
        "torch_threads": args.torch_threads,
        "load_ms": round((time.monotonic() - start) * 1000, 1),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        print(json.dumps(header), file=out)
        for i, entry in enumerate(entries, 1):
            start = time.monotonic()
            pcm, sr = sf.read(entry["audio"], dtype="float32")
            if sr != 16000 or pcm.ndim != 1:
                raise ValueError(f"{entry['id']}: expected mono 16 kHz audio")
            encoded = model.encode(torch.from_numpy(pcm), language)
            text, _ = model.decode(encoded, language)
            record = {
                "id": entry["id"],
                "ref_text": entry["ref_text"],
                "hyp_text": text,
                "latency_ms": round((time.monotonic() - start) * 1000, 1),
            }
            print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
            if i % 50 == 0 or i == len(entries):
                print(f"{i}/{len(entries)} utterances", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
