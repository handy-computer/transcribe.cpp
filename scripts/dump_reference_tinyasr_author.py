#!/usr/bin/env python3
"""dump_reference_tinyasr_author.py - TinyASR reference tensors from the author runtime.

The canonical TinyASR implementation is the author's Rust/C library
(dkaraush/tinyasr). Its public runtime reads the quantized TZF runtime format;
for the F32 numerical oracle this dumper builds a TZF3 file whose tensors are
the original FP32 checkpoint values (kind=f32), runs the pinned author runtime
on the whole clip (no VAD/sentence splitting, matching the C++ family's
full-context pass), and writes the runtime's encoder intermediates plus its
transcript.

The author repository is checked out at the pinned commit into
build/reference/tinyasr-author/<rev>/ (sparse: Cargo.toml, src, LICENSE) and
instrumented with scripts/envs/tinyasr/author_oracle.patch, which exposes the
existing encode/search entry points and adds gated tensor dumps under
TINYASR_DEBUG_DIR. A Rust toolchain is required for the reference run.

Usage:

    uv run --project scripts/envs/tinyasr \\
      scripts/dump_reference_tinyasr_author.py decode \\
      --model TelegramMessenger/TinyASR \\
      --pack en-es-it-pt \\
      --language en \\
      --audio samples/jfk.wav \\
      --out build/validate/tinyasr/tinyasr-en-es-it-pt/ref
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from safetensors import safe_open

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
from lib.ref_dump import write_tensor, write_transcript  # noqa: E402

REPO_ROOT = _THIS_DIR.parent
DEFAULT_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
AUTHOR_REPO_URL = "https://github.com/dkaraush/tinyasr.git"
AUTHOR_REVISION = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
AUTHOR_PATCH = REPO_ROOT / "scripts" / "envs" / "tinyasr" / "author_oracle.patch"
AUTHOR_CACHE = REPO_ROOT / "build" / "reference" / "tinyasr-author" / AUTHOR_REVISION[:12]
TZF_CACHE = REPO_ROOT / "build" / "reference" / "tinyasr"

TZF_SKIP_PREFIXES = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder")
TZF_SKIP_SUFFIXES = (".bypass_scale_unused",)
TZF_BUILDER_VERSION = "2"
_ZAP_PROJ = re.compile(r"^encoder\.encoders\.\d+\.proj\.weight$")


WEIGHT_FILES = ("model.safetensors", "model.dequantized.safetensors")


def resolve_pack(args: argparse.Namespace) -> tuple[Path, Path, Path, str | None]:
    """Return (config.json, tokens.json, weights, repo_id)."""
    local = Path(args.model).expanduser()
    if local.is_dir():
        for candidate in (local, local / "checkpoints" / "float32" / args.pack):
            cfg, tok = candidate / "config.json", candidate / "tokens.json"
            for weight_name in WEIGHT_FILES:
                weights = candidate / weight_name
                if cfg.is_file() and tok.is_file() and weights.is_file():
                    return cfg, tok, weights, None
        raise SystemExit(
            f"error: {local} has no config.json/tokens.json/{' or '.join(WEIGHT_FILES)} "
            f"(tried {local} and {local / 'checkpoints/float32' / args.pack})"
        )

    prefix = f"checkpoints/float32/{args.pack}"
    def fetch(name: str) -> Path:
        return Path(hf_hub_download(args.model, f"{prefix}/{name}", revision=args.revision))
    weights: Path | None = None
    for weight_name in WEIGHT_FILES:
        try:
            weights = fetch(weight_name)
            break
        except Exception:
            continue
    if weights is None:
        raise SystemExit(
            f"error: {args.model} pack {args.pack} has no {' or '.join(WEIGHT_FILES)} at {args.revision}"
        )
    return fetch("config.json"), fetch("tokens.json"), weights, args.model


def f32_tzf_cache_path(pack: str, revision: str, weights_path: Path) -> Path:
    return TZF_CACHE / f"{pack}-{revision[:12]}-{weights_path.stat().st_size}-{TZF_BUILDER_VERSION}.tzf"


def build_f32_tzf(config_path: Path, tokens_path: Path, weights_path: Path, cache_path: Path) -> Path:
    """Write a TZF3 file with the checkpoint's original F32 tensors."""
    if cache_path.is_file():
        return cache_path
    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    rc = raw_cfg.get("runtime_config") or {}
    text = raw_cfg.get("text_config") or {}
    is_zap = raw_cfg.get("architecture") == "zapformer" or int(rc.get("arch", 0)) == 1
    cfg = {k: int(v) for k, v in rc.items()}
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as out:
        out.write(b"TZF3")
        out.write(len(cfg).to_bytes(4, "little"))
        for key, value in cfg.items():
            b = key.encode()
            out.write(len(b).to_bytes(2, "little") + b + int(value).to_bytes(4, "little", signed=True))
        out.write(len(text).to_bytes(4, "little"))
        for key, value in text.items():
            b, t = key.encode(), str(value).encode()
            out.write(len(b).to_bytes(2, "little") + b + len(t).to_bytes(2, "little") + t)
        with safe_open(str(weights_path), framework="np") as st:
            names = [k for k in sorted(st.keys())
                     if not k.startswith(TZF_SKIP_PREFIXES) and not k.endswith(TZF_SKIP_SUFFIXES)]
            out.write(len(names).to_bytes(4, "little"))
            for name in names:
                arr = np.asarray(st.get_tensor(name), dtype="<f4")
                if arr.ndim == 0:
                    arr = arr.reshape(1)
                # export_tzf_zapformer.py folds the projection normalization
                # into proj.weight before writing TZF7; mirror it so F32
                # oracle tensors are numerically faithful to the author model.
                if is_zap and _ZAP_PROJ.match(name):
                    arr = arr * ((arr.shape[1] ** -0.5) / 0.3)
                arr = np.ascontiguousarray(arr, dtype="<f4")
                b = name.encode()
                out.write(len(b).to_bytes(2, "little") + b + bytes([0, arr.ndim]))
                out.write(np.asarray(arr.shape, dtype="<u4").tobytes())
                out.write(b"\0" * (-out.tell() % 4))
                out.write(arr.tobytes())
        out.write(len(tokens).to_bytes(4, "little"))
        for piece in tokens:
            b = piece.encode()
            out.write(len(b).to_bytes(2, "little") + b)
    tmp_path.replace(cache_path)
    return cache_path


def ensure_author_oracle() -> Path:
    """Checkout the pinned author runtime, apply the debug patch, build dump."""
    marker = AUTHOR_CACHE / ".oracle_ready"
    if marker.is_file():
        return AUTHOR_CACHE / "target" / "release" / "examples" / "dump"

    if not (AUTHOR_CACHE / ".git").is_dir():
        AUTHOR_CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(AUTHOR_CACHE)], check=True)
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "remote", "add", "origin", AUTHOR_REPO_URL], check=True)
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "fetch", "--depth", "1", "--filter=blob:none",
                        "origin", AUTHOR_REVISION], check=True)
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "checkout", "-q", "FETCH_HEAD", "--",
                        "Cargo.toml", "src", "LICENSE"], check=True)

    if not (AUTHOR_CACHE / "examples" / "dump.rs").is_file():
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "apply", str(AUTHOR_PATCH)], check=True)

    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("error: cargo is required to build the pinned author TinyASR runtime")
    subprocess.run([cargo, "build", "--release", "--example", "dump"], cwd=AUTHOR_CACHE, check=True)
    marker.write_text("ok\n")
    return AUTHOR_CACHE / "target" / "release" / "examples" / "dump"


def stage_for(name: str) -> str:
    if name == "enc.mel.in":
        return "encoder.mel"
    if name == "enc.subsample.out":
        return "encoder.subsample"
    if name.startswith("enc.stage."):
        return "encoder.stage"
    if name == "enc.out":
        return "encoder.out"
    if name == "enc.projected":
        return "encoder.projected"
    return "encoder"


def run_dump(args: argparse.Namespace) -> int:
    cfg_path, tokens_path, weights_path, repo_from_model = resolve_pack(args)
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw_cfg.get("text_config") or {}
    rc = raw_cfg.get("runtime_config") or {}
    languages = [str(text_cfg.get(f"lang.{i}", "")).strip() for i in range(int(rc.get("n_langs", 0)))]
    if args.language in (None, "", "auto"):
        language_index = 0
    elif args.language in languages:
        language_index = languages.index(args.language)
    else:
        raise SystemExit(f"error: language {args.language!r} is not in this pack's languages {languages}")

    audio_path = Path(args.audio).expanduser().resolve()
    pcm, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if sample_rate != 16000 or pcm.ndim != 1:
        raise SystemExit(f"error: {audio_path} must be 16 kHz mono (got sr={sample_rate}, shape={pcm.shape})")

    cache_path = f32_tzf_cache_path(args.pack, args.revision, weights_path)
    tzf_path = build_f32_tzf(cfg_path, tokens_path, weights_path, cache_path)
    oracle = ensure_author_oracle()

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source: dict[str, Any] = {
        "framework": "author_repo_tinyasr",
        "source": AUTHOR_REPO_URL,
        "revision": AUTHOR_REVISION,
        "hf_repo": repo_from_model or args.repo,
        "hf_revision": args.revision,
        "pack": args.pack,
        "language": languages[language_index] if languages else args.language,
        "model_dtype": "f32",
        "beam": 4,
        "audio": audio_path.name,
        "n_samples": int(pcm.size),
        "sample_rate": sample_rate,
        "notes": "whole-clip full-context pass (no VAD/sentence splitting); F32 checkpoint tensors in TZF3",
    }

    with tempfile.TemporaryDirectory(prefix="tinyasr-oracle.") as tmp:
        tmp_dir = Path(tmp)
        pcm_path = tmp_dir / "audio.f32"
        pcm.astype("<f4", copy=False).tofile(pcm_path)
        dump_dir = tmp_dir / "dump"
        dump_dir.mkdir()
        result = subprocess.run(
            [str(oracle), str(tzf_path), str(pcm_path), str(int(pcm.size)), str(dump_dir), str(language_index), "4"],
            check=True, capture_output=True, text=True,
        )
        tokens = []
        frames = []
        for line in result.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                frames.append(int(parts[0]))
                tokens.append(int(parts[1]))
        text_path = dump_dir / "transcript.txt"
        text = text_path.read_text(encoding="utf-8") if text_path.is_file() else ""

        for shape_path in sorted(dump_dir.glob("*.shape")):
            name = shape_path.stem
            shape = tuple(int(x) for x in shape_path.read_text().strip().split(",") if x)
            data = np.fromfile(dump_dir / f"{name}.f32", dtype="<f4")
            if int(np.prod(shape)) != data.size:
                raise SystemExit(f"error: {name} shape {shape} does not match {data.size} floats")
            write_tensor(name, data.reshape(shape), stage_for(name), source, out_dir=out_dir)
            print(f"  {name}: shape={shape}")

        write_transcript(
            out_dir,
            text,
            source={**source, "decoder": "author Model::search beam=4"},
            tokens=tokens,
        )
        print(f"transcript: {text!r}")
        print(f"wrote {len(list(dump_dir.glob('*.shape')))} tensors and transcript.json to {out_dir}")
    return 0


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="HF repo id or local checkpoint/snapshot directory")
    p.add_argument("--audio", required=True, help="16 kHz mono WAV path")
    p.add_argument("--out", required=True, help="Output directory for dumps")
    p.add_argument("--language", default="en", help="Language code from the pack (default: en; auto = first)")
    p.add_argument("--pack", default="en-es-it-pt", help="Checkpoint pack under checkpoints/float32/")
    p.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned Hugging Face revision")
    p.add_argument("--repo", default="TelegramMessenger/TinyASR", help="Source HF repo id for provenance")
    p.add_argument("--torch-threads", type=int, default=1, help="Accepted for dumper CLI parity (ignored)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TinyASR reference dumper (author Rust runtime).")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_text in (("decode", "Full pass: frontend, encoder dumps and transcript"),
                            ("encoder", "Alias for decode (single-pass dumper)")):
        sp = sub.add_parser(name, help=help_text)
        add_common_args(sp)
        sp.set_defaults(func=run_dump)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
