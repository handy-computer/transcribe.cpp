#!/usr/bin/env python3
"""
run_reference_cohere_v2_transformers.py - Cohere Transcribe 2.0 WER baseline.

Loads a cohere_v2 variant through Cohere's Transformers implementation
(`CohereAsrV2ForConditionalGeneration` + `CohereAsrV2Processor`, model_type
`cohere_asr_v2`) and runs greedy decode over a WER manifest, the README path:
`processor.apply_transcription_request` (which also runs the 35 s energy-split
chunker for long audio) -> `model.generate` -> `processor.decode(...,
audio_chunk_index=...)`. Writes run.py-compatible JSONL for scripts/wer/score.py.

The feature extractor's dither is forced to 0.0 (owner decision, as in the
reference dumps and the C++ frontend); the checkpoint config ships 1e-5.

Usage (from repo root):

    uv run --project scripts/envs/cohere_v2 \\
      scripts/wer/run_reference_cohere_v2_transformers.py \\
        --model CohereLabs/cohere-transcribe-2.0-nano \\
        --revision f99c59783033a47d6258fc658ed64b6e5be9c2de \\
        --manifest samples/wer/librispeech-test-clean.manifest.jsonl \\
        --out reports/wer/cohere-transcribe-2.0-nano-REF.librispeech-test-clean.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--manifest", type=Path, required=True,
                   help="Input manifest JSONL (id/audio/ref_text/language).")
    p.add_argument("--out", type=Path, required=True,
                   help="Output JSONL path (run.py-compatible).")
    p.add_argument("--model", required=True,
                   help="HF repo id or local directory.")
    p.add_argument("--revision", default=None,
                   help="HF revision to pin (ignored for local paths).")
    p.add_argument("--language", default=None,
                   help="Force one language (a code or 'auto') for every "
                        "utterance. Default: each entry's manifest `language`, "
                        "else 'auto'.")
    p.add_argument("--style", default="verbatim", choices=["verbatim", "clean"],
                   help="transcript_mode prompt slot (default: verbatim, the "
                        "reference default).")
    p.add_argument("--device", default="cpu",
                   help="torch device (default: cpu).")
    p.add_argument("--torch-threads", type=int, default=0,
                   help="torch.set_num_threads (0 = unchanged).")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "f32"],
                   help="Model dtype (default bf16 = checkpoint dtype).")
    p.add_argument("--limit", type=int, default=0,
                   help="Process only the first N utterances (0 = all).")
    p.add_argument("--resume", action="store_true",
                   help="Append to --out, skipping ids already in it.")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Utterances per generate() call (default 1: no "
                        "padding, the configuration the oracle dumps use). "
                        "On a batch error it falls back to per-utterance.")
    args = p.parse_args()

    if not args.manifest.exists():
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)

    import torch
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
        torch.set_num_interop_threads(1)

    import soundfile as sf
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    local_only = Path(args.model).is_dir()
    revision = args.revision if not local_only else None
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[args.dtype]

    print(f"loading: {args.model}@{revision}  (transformers {transformers.__version__}, "
          f"device={args.device}, dtype={args.dtype})")
    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(
        args.model, revision=revision, local_files_only=local_only)
    processor.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model, revision=revision, local_files_only=local_only, dtype=dtype,
    ).eval().to(args.device)
    load_ms = (time.monotonic() - t0) * 1000

    with open(args.manifest) as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        manifest = manifest[:args.limit]

    done_ids: set[str] = set()
    if args.resume and args.out.exists():
        with open(args.out) as f:
            for line in f:
                rec = json.loads(line)
                if "id" in rec and not rec.get("error"):
                    done_ids.add(rec["id"])
    todo = [e for e in manifest if e["id"] not in done_ids]
    total = len(manifest)
    print(f"manifest: {args.manifest} ({total} utterances, {len(todo)} to run)")
    print(f"output:   {args.out}")

    def entry_language(entry: dict) -> str:
        return args.language or entry.get("language") or "auto"

    def load_pcm(audio_path: str):
        pcm, sr = sf.read(audio_path, dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if sr != 16000:
            raise RuntimeError(f"cohere_asr_v2 expects 16 kHz; got {sr} Hz")
        return pcm

    def infer_group(entries: list) -> list:
        language = entry_language(entries[0])
        if any(entry_language(e_) != language for e_ in entries):
            raise RuntimeError("mixed languages in one batch group")
        pcms = [load_pcm(e_["audio"]) for e_ in entries]
        inputs = processor.apply_transcription_request(
            pcms if len(pcms) > 1 else pcms[0],
            language=language, transcript_mode=args.style,
        ).to(args.device, dtype=model.dtype)
        with torch.inference_mode():
            seqs = model.generate(**inputs)
        seqs = seqs.sequences if hasattr(seqs, "sequences") else seqs
        texts = processor.decode(seqs, skip_special_tokens=True,
                                 audio_chunk_index=inputs["audio_chunk_index"])
        return [t.strip() for t in texts]

    n_done = 0
    n_errors = 0
    t_loop = time.monotonic()
    mode = "a" if args.resume and args.out.exists() else "w"
    with open(args.out, mode) as fout:
        if mode == "w":
            fout.write(json.dumps({
                "type": "batch_header",
                "load_ms": round(load_ms, 1),
                "framework": "transformers (cohere_asr_v2, pre-release)",
                "transformers_version": transformers.__version__,
                "torch_version": torch.__version__,
                "model": args.model,
                "revision": revision,
                "language": args.language,
                "transcript_style": args.style,
                "dtype": args.dtype,
                "device": args.device,
                "dither": 0.0,
                "batch_size": args.batch_size,
            }) + "\n")
            fout.flush()

        bs = max(1, args.batch_size)
        for start in range(0, len(todo), bs):
            group = todo[start:start + bs]
            k = len(group)
            t_start = time.monotonic()
            hyps = [""] * k
            errs = [""] * k
            try:
                hyps = infer_group(group)
            except Exception:
                if k == 1:
                    e = sys.exc_info()[1]
                    errs[0] = f"{type(e).__name__}: {e}"
                    n_errors += 1
                else:
                    for i, e_ in enumerate(group):
                        try:
                            hyps[i] = infer_group([e_])[0]
                        except Exception as e2:
                            errs[i] = f"{type(e2).__name__}: {e2}"
                            n_errors += 1
            per_ms = round((time.monotonic() - t_start) * 1000 / k, 1)

            for i, entry in enumerate(group):
                rec = {
                    "id": entry["id"],
                    "ref_text": entry.get("ref_text", ""),
                    "hyp_text": (hyps[i] or "").strip(),
                    "language": entry_language(entry),
                    "mel_ms": 0,
                    "encode_ms": 0,
                    "decode_ms": per_ms,
                    "latency_ms": per_ms,
                    "error": errs[i],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1

            if (start // bs) % 20 == 0 or n_done == len(todo):
                wall = time.monotonic() - t_loop
                rate = n_done / wall if wall > 0 else 0
                eta = (len(todo) - n_done) / rate if rate > 0 else 0
                print(f"  [{n_done}/{len(todo)}] {rate:.2f} utt/s, "
                      f"ETA {eta / 60:.1f} min, errors={n_errors}", flush=True)

    wall = time.monotonic() - t_loop
    print(f"\ndone. {n_done} utterances in {wall:.1f}s, {n_errors} errors")
    print(f"report: {args.out}")
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
