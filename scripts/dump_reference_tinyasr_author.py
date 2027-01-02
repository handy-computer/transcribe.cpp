#!/usr/bin/env python3
"""dump_reference_tinyasr_author.py — tinyasr reference dumps (pinned Rust runtime, shipped INT4 pack).

The reference is the shipped runtime pack models/<pack>.tzf.gz run by github.com/dkaraush/tinyasr at the pinned commit
with scripts/envs/tinyasr/oracle.patch (scripts/lib/tinyasr_oracle.py builds it), on the runtime's exact kernel path
(TINYASR_KERNEL=f32). Calls are Model-level on the whole clip: no VAD, no pause compression, no piece cutting.

Subcommands (validate.py runs `encoder` and `decode` unless a case sets `stages`):
  decode   Greedy run with tensor dumps (frontend, encoder, joiner, the first --joint-max greedy joint steps), then
           the transcript decode at --beam (default 4, the runtime default; beam_tdt + greedy fallback) into
           transcript.json, with optional context phrases (--phrases / --phrases-file, --score).
  encoder  Alias of decode (single-pass dumper).
  stream   Model streaming (Stream::accept in --push sample pieces, then finish): transcript.json and the chunked
           encoder output (stream.enc.out).
  turn     End-of-turn head (Model::full_head) on the last 30 s of the clip: turn.json {p, ended} + transcript.json
           of its greedy decode.

Usage (repo root):
  uv run --project scripts/envs/tinyasr scripts/dump_reference_tinyasr_author.py decode \\
      --variant tinyasr-en-ru-uk --audio samples/jfk.wav --language en \\
      --out build/validate/tinyasr/tinyasr-en-ru-uk/jfk/ref
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repo scripts/
from lib import tinyasr_oracle as oracle  # noqa: E402
from lib.ref_dump import write_tensor, write_transcript  # noqa: E402

TURN_MAX_SAMPLES = 30 * 16000  # transcribe_turn_info::max_audio_ms = 30000 (upstream asks the head on <= 30 s)
TURN_THRESHOLD = 0.5  # upstream: p > 0.5


def load_pcm16k(path: Path) -> np.ndarray:
    import soundfile as sf

    pcm, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != 16000 or pcm.ndim != 1:
        raise SystemExit(f"error: {path} must be 16 kHz mono (got sr={sr}, shape={pcm.shape})")
    return np.ascontiguousarray(pcm, dtype=np.float32)


def write_wav_f32(path: Path, pcm: np.ndarray) -> None:
    import soundfile as sf

    sf.write(str(path), pcm, 16000, subtype="FLOAT")


def check_model_args(args: argparse.Namespace) -> None:
    if args.model not in (None, oracle.HF_REPO):
        raise SystemExit(f"error: tinyasr loads {oracle.HF_REPO} at {oracle.HF_REVISION}, got --model {args.model!r}")
    if args.revision not in (None, oracle.HF_REVISION):
        raise SystemExit(f"error: pinned revision is {oracle.HF_REVISION}, got --revision {args.revision}")


def phrases_of(args: argparse.Namespace) -> list[str]:
    out: list[str] = []
    if args.phrases:
        out += [p.strip() for p in args.phrases.split("|") if p.strip()]
    if args.phrases_file:
        out += [p.strip() for p in Path(args.phrases_file).read_text().splitlines() if p.strip()]
    return out


class Run:
    """Common per-invocation state: pack, language, audio, output dir, provenance."""

    def __init__(self, args: argparse.Namespace) -> None:
        check_model_args(args)
        self.pack = oracle.resolve_pack(args.variant, args.pack)
        self.tzf = oracle.pack_path(self.pack)
        info = oracle.run_driver(["info", "--model", str(self.tzf)])
        self.langs: list[str] = info["langs"]
        # No hint: the pack's first language (tinyasr takes exactly one code; upstream "auto" is the default variant).
        self.language = args.language if args.language else self.langs[0]
        self.audio_path = Path(args.audio).expanduser().resolve()
        self.out_dir = Path(args.out).expanduser().resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.pcm = load_pcm16k(self.audio_path)
        self.info = info
        self.source: dict[str, Any] = {
            **oracle.source_info(),
            "pack": self.pack,
            "pack_file": f"models/{self.pack}.tzf.gz",
            "language": self.language,
            "language_hint": args.language,
            "audio": self.audio_path.name,
            "n_samples": int(self.pcm.size),
            "sample_rate": 16000,
        }
        print(f"tinyasr oracle: pack={self.pack} langs={self.langs} language={self.language} "
              f"audio={self.audio_path.name} samples={self.pcm.size}")

    def driver(self, cmd: str, *extra: str, audio: Path | None = None) -> dict[str, Any]:
        args = [cmd, "--model", str(self.tzf), "--lang", self.language, "--audio", str(audio or self.audio_path)]
        return oracle.run_driver(args + list(extra))

    def write_dumps(self, dump_dir: Path, hook_prefix: str = "") -> int:
        index = json.loads((dump_dir / "index.json").read_text())
        n = 0
        for t in index["tensors"]:
            name, stage, shape = t["name"], t["stage"], t["shape"]
            a = np.fromfile(dump_dir / f"{name}.f32", dtype="<f4").reshape(shape).astype(np.float32)
            print(f"  {name}: shape={list(a.shape)} min={a.min():.4e} max={a.max():.4e} rms={np.sqrt(np.mean(a.astype(np.float64)**2)):.4e}")
            write_tensor(name, a, stage=stage, source={**self.source, "hook": hook_prefix + name}, out_dir=self.out_dir)
            n += 1
        return n


def words_payload(r: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"text": w["text"], "start": round(float(w["start"]), 6), "end": round(float(w["end"]), 6),
             "join": bool(w["join"])} for w in r["words"]]


def write_decode_transcript(run: Run, r: dict[str, Any], decoder: str, extra: dict[str, Any]) -> None:
    write_transcript(
        run.out_dir,
        r["text"],
        source={**run.source, "decoder": decoder, "token_frames": r["token_frames"], "token_logp": r["token_logp"],
                "frame_s": 0.04, **extra},
        tokens=r["tokens"],
    )
    # validate.py reads `words` from transcript.json for word-timestamp gates.
    p = run.out_dir / "transcript.json"
    d = json.loads(p.read_text())
    d["words"] = words_payload(r)
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")


def cmd_decode(args: argparse.Namespace) -> int:
    run = Run(args)
    with tempfile.TemporaryDirectory() as td:
        g = run.driver("offline", "--beam", "1", "--dump", td, "--joint-max", str(args.joint_max))
        n = run.write_dumps(Path(td))
    print(f"greedy: {g['text']!r} ({len(g['tokens'])} tokens, {n} tensors)")
    phrases = phrases_of(args)
    extra_args: list[str] = ["--beam", str(args.beam)]
    pf = None
    if phrases:
        pf = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        pf.write("\n".join(phrases) + "\n")
        pf.close()
        extra_args += ["--phrases-file", pf.name, "--score", str(args.score)]
    r = g if (args.beam == 1 and not phrases) else run.driver("offline", *extra_args)
    if pf:
        Path(pf.name).unlink()
    decoder = "greedy_tdt" if args.beam == 1 else f"beam_tdt(beam={args.beam}) + lost_text greedy fallback"
    extra: dict[str, Any] = {
        "beam": args.beam,
        "greedy_text": g["text"],
        "greedy_tokens": g["tokens"],
        "greedy_token_frames": g["token_frames"],
        "greedy_words": words_payload(g),
        "word_times": "text::spans(words, 0, no VAD flags): lag 0.32 s, 40 ms frames",
    }
    if phrases:
        extra.update({"phrases": phrases, "phrase_seqs": r.get("phrase_seqs"),
                      "context_score": args.score if args.score > 0 else 1.3})
    write_decode_transcript(run, r, decoder, extra)
    print(f"transcript ({decoder}): {r['text']!r}")
    if phrases:
        print(f"phrases: {phrases} -> {r.get('phrase_seqs')}")
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    run = Run(args)
    push = args.push or 2 * int(run.info["chunk"]) * 160
    with tempfile.TemporaryDirectory() as td:
        r = run.driver("stream", "--push", str(push), "--dump", td)
        enc = np.fromfile(Path(td) / "stream.enc.out.f32", dtype="<f4")
    width = 512
    if enc.size % width:
        raise SystemExit(f"error: stream encoder output of {enc.size} values is not a multiple of {width}")
    enc = enc.reshape(-1, width).astype(np.float32)
    write_tensor("stream.enc.out", enc, stage="stream", source={**run.source, "hook": "Stream.enc (keep_enc)",
                                                                  "push": push}, out_dir=run.out_dir)
    write_decode_transcript(run, r, "Stream::accept/finish + greedy", {
        "push_samples": push, "chunk_50hz": r["chunk"], "left_context_50hz": r["left"],
        "finish": "Stream::finish pads max(window * 160, 16000) zero samples",
        "word_times": "text::spans(words, 0, no VAD flags): lag 0.32 s, 40 ms frames",
    })
    print(f"stream: {r['text']!r} ({len(r['tokens'])} tokens, enc {list(enc.shape)})")
    return 0


def cmd_turn(args: argparse.Namespace) -> int:
    run = Run(args)
    if not run.info["has_head"]:
        raise SystemExit(f"error: pack {run.pack} has no end-of-turn head")
    pcm = run.pcm
    crop = max(0, pcm.size - TURN_MAX_SAMPLES)
    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip.wav"
        write_wav_f32(clip, pcm[crop:])
        r = run.driver("head", audio=clip)
    p = r["p"]
    turn = {
        "p": p,
        "ended": p is not None and p > TURN_THRESHOLD,
        "threshold": TURN_THRESHOLD,
        "rule": "file.rs / session.rs: the speaker has finished when p > 0.5",
        "n_samples": int(pcm.size),
        "window": "crop" if crop else "exact",
        "crop_samples": int(crop),
        "max_audio_samples": TURN_MAX_SAMPLES,
        "greedy_text": r["text"],
        "source": {**run.source, "entry": "Model::full_head (greedy decode + eou head on the last 50 encoder frames)"},
    }
    (run.out_dir / "turn.json").write_text(json.dumps(turn, indent=2, ensure_ascii=False) + "\n")
    write_decode_transcript(run, r, "greedy_tdt (full_head)", {})
    print(f"turn: p={p:.6f} ended={turn['ended']} text={r['text']!r}")
    return 0


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--variant", default=None, help="tinyasr-en-ru-uk | tinyasr-hu-fi-et (or give --pack)")
    p.add_argument("--pack", default=None, help="pack id, e.g. en-ru-uk (models/<pack>.tzf.gz)")
    p.add_argument("--audio", required=True, help="16 kHz mono WAV")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--language", default=None, help="language code (default: the pack's first language)")
    p.add_argument("--model", default=None, help=f"must be {oracle.HF_REPO} (validate.py passes it)")
    p.add_argument("--revision", default=None, help=f"must be {oracle.HF_REVISION} when given")
    p.add_argument("--torch-threads", type=int, default=1, help="ignored (validate.py passes it)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("decode", "encoder"):
        sp = sub.add_parser(name, help="greedy tensor dumps + transcript at --beam")
        add_common(sp)
        sp.add_argument("--beam", type=int, default=4, help="transcript beam (1 = greedy); default 4 as upstream")
        sp.add_argument("--phrases", default=None, help="context phrases separated by |")
        sp.add_argument("--phrases-file", default=None, help="context phrases, one per line")
        sp.add_argument("--score", type=float, default=0.0, help="context score (<= 0: upstream default 1.3)")
        sp.add_argument("--joint-max", type=int, default=16, help="greedy joint steps to dump")
        sp.set_defaults(func=cmd_decode)
    sp = sub.add_parser("stream", help="model streaming transcript + chunked encoder output")
    add_common(sp)
    sp.add_argument("--push", type=int, default=0, help="samples per accept() call (default: one chunk, 2*chunk*160)")
    sp.set_defaults(func=cmd_stream)
    sp = sub.add_parser("turn", help="end-of-turn head on the last 30 s")
    add_common(sp)
    sp.set_defaults(func=cmd_turn)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
