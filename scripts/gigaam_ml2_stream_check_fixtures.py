#!/usr/bin/env python3
"""Reproduces `models["multilingual-v2-rnnt"].{formatted,raw}.streaming.{160,320,640}` of the gigaam-swift fixtures.

The fixtures (pantafive/gigaam-swift-fixtures, generator tools/gigaam_tools/real.py) stream `ru-short.wav` in packets
of 2400 samples with the default language and word timestamps, and record text and words of every packet plus flush.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from gigaam_ml2_stream_reference import load_cdn_model, load_hf_model, read_wav, stream_clip  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True, help="pantafive/gigaam-swift-fixtures checkout")
    parser.add_argument("--model-dir", type=Path, help="HF snapshot directory")
    parser.add_argument("--cdn-checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True, help="report JSON")
    args = parser.parse_args()
    fixtures = args.fixtures
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    reference = json.loads((fixtures / "GigaAMModelTests" / "reference.json").read_text())
    expected = reference["models"]["multilingual-v2-rnnt"]
    model = load_cdn_model(args.cdn_checkpoint) if args.cdn_checkpoint else load_hf_model(args.model_dir)

    report = {"source": "cdn" if args.cdn_checkpoint else "hf", "results": {}}
    ok_all = True
    for context in ("160", "320", "640"):
        want = expected["formatted"]["streaming"][context]
        samples = read_wav(fixtures / "GigaAMTests" / "audio" / f"{want['clip']}.wav")
        result, _ = stream_clip(model, samples, int(context), None, want["packet_samples"], word_timestamps=True)
        for style in ("formatted", "raw"):
            want_packets = expected[style]["streaming"][context]["packets"]
            got_packets = [{"text": p[style]["text"], "words": p[style]["words"]} for p in result["packets"]]
            mismatches = [
                {"packet": i, "want": w, "got": g}
                for i, (w, g) in enumerate(zip(want_packets, got_packets, strict=False))
                if w != g
            ]
            ok = len(want_packets) == len(got_packets) and not mismatches
            ok_all &= ok
            report["results"][f"{style}.{context}"] = {
                "exact": ok,
                "packets_want": len(want_packets),
                "packets_got": len(got_packets),
                "text": "".join(p["text"] for p in got_packets),
                "mismatches": mismatches[:5],
            }
            print(f"{style:9s} {context}: {'EXACT' if ok else 'MISMATCH'} :: {''.join(p['text'] for p in got_packets)}")
    report["all_exact"] = ok_all
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
