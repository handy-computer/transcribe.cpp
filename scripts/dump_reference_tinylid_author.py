#!/usr/bin/env python3
"""dump_reference_tinylid_author.py - TinyLID reference tensors from the author runtime.

TinyLID's canonical reference is the author's Rust crate (dkaraush/tinyasr,
`tinyasr::lid::Model::predict` in `Mode::Fast`). The dumper checks out the
pinned commit into build/reference/tinylid-author/<rev>/, applies
scripts/envs/tinylid/author_oracle.patch (which adds tensor dumps and
examples/dump_lid.rs), builds the example, and writes the intermediate tensors
plus prediction.json.

Usage:

    uv run --project scripts/envs/tinylid \\
      scripts/dump_reference_tinylid_author.py encoder \\
      --model TelegramMessenger/TinyASR \\
      --audio samples/fleurs-en.wav \\
      --out build/validate/tinylid/tinylid/fleurs-en/ref
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
from lib.ref_dump import write_tensor  # noqa: E402

REPO_ROOT = _THIS_DIR.parent
DEFAULT_REPO = "TelegramMessenger/TinyASR"
DEFAULT_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
AUTHOR_REPO_URL = "https://github.com/dkaraush/tinyasr.git"
AUTHOR_REVISION = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
AUTHOR_PATCH = REPO_ROOT / "scripts" / "envs" / "tinylid" / "author_oracle.patch"
AUTHOR_CACHE = REPO_ROOT / "build" / "reference" / "tinylid-author" / AUTHOR_REVISION[:12]
MODEL_FILE = "models/tinylid.bin.gz"


def resolve_model_file(args: argparse.Namespace) -> tuple[Path, str | None]:
    local = Path(args.model).expanduser()
    if local.is_file():
        return local, None
    if local.is_dir():
        for name in ("tinylid.bin", "tinylid.bin.gz"):
            candidate = local / name
            if candidate.is_file():
                return candidate, None
            candidate = local / "models" / name
            if candidate.is_file():
                return candidate, None
        raise SystemExit(f"error: {local} has no tinylid.bin or tinylid.bin.gz")
    path = Path(hf_hub_download(args.model, MODEL_FILE, revision=args.revision))
    return path, args.model


def ensure_author_oracle() -> Path:
    marker = AUTHOR_CACHE / ".oracle_ready"
    binary = AUTHOR_CACHE / "target" / "release" / "examples" / "dump_lid"
    if marker.is_file() and binary.is_file():
        return binary

    if not (AUTHOR_CACHE / ".git").is_dir():
        AUTHOR_CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(AUTHOR_CACHE)], check=True)
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "remote", "add", "origin", AUTHOR_REPO_URL], check=True)
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "fetch", "--depth", "1", "--filter=blob:none",
                        "origin", AUTHOR_REVISION], check=True)
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "checkout", "-q", "FETCH_HEAD", "--",
                        "Cargo.toml", "src", "LICENSE"], check=True)

    if not (AUTHOR_CACHE / "examples" / "dump_lid.rs").is_file():
        subprocess.run(["git", "-C", str(AUTHOR_CACHE), "apply", str(AUTHOR_PATCH)], check=True)

    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("error: cargo is required to build the pinned author TinyLID runtime")
    subprocess.run([cargo, "build", "--release", "--example", "dump_lid"], cwd=AUTHOR_CACHE, check=True)
    marker.write_text("ok\n")
    return binary


def stage_for(name: str) -> str:
    if name == "enc.mel.in":
        return "encoder.mel"
    if name.startswith("enc.layer."):
        return "encoder.layer"
    if name in ("enc.pool.score", "enc.pooled"):
        return "encoder.pool"
    if name == "enc.logits":
        return "classifier"
    return "encoder"


def run_dump(args: argparse.Namespace) -> int:
    model_path, repo_from_model = resolve_model_file(args)
    audio_path = Path(args.audio).expanduser().resolve()
    pcm, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if sample_rate != 16000 or pcm.ndim != 1:
        raise SystemExit(f"error: {audio_path} must be 16 kHz mono (got sr={sample_rate}, shape={pcm.shape})")

    with tempfile.TemporaryDirectory(prefix="tinylid-oracle.") as tmp:
        tmp_dir = Path(tmp)
        if model_path.suffix == ".gz":
            bin_path = tmp_dir / "tinylid.bin"
            with gzip.open(model_path, "rb") as src, open(bin_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            bin_path = model_path
        pcm_path = tmp_dir / "audio.f32"
        pcm.astype("<f4", copy=False).tofile(pcm_path)
        dump_dir = tmp_dir / "dump"
        dump_dir.mkdir()

        oracle = ensure_author_oracle()
        result = subprocess.run(
            [str(oracle), str(bin_path), str(pcm_path), str(int(pcm.size)), str(dump_dir)],
            check=True, capture_output=True, text=True,
        )
        pred = None
        for line in result.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) == 4 and parts[0] == "PRED":
                pred = {"label_index": int(parts[1]), "code": parts[2], "p": float(parts[3])}
                break
        if pred is None:
            raise SystemExit("error: author TinyLID dumper did not emit a PRED line")

        out_dir = Path(args.out).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        source: dict[str, Any] = {
            "framework": "author_repo_tinyasr",
            "source": AUTHOR_REPO_URL,
            "revision": AUTHOR_REVISION,
            "hf_repo": repo_from_model or args.repo,
            "hf_revision": args.revision,
            "model_dtype": "dequantized_f32_from_int4",
            "mode": "Fast",
            "audio": audio_path.name,
            "n_samples": int(pcm.size),
            "sample_rate": sample_rate,
        }
        n_tensors = 0
        for shape_path in sorted(dump_dir.glob("*.shape")):
            name = shape_path.stem
            shape = tuple(int(x) for x in shape_path.read_text().strip().split(",") if x)
            data = np.fromfile(dump_dir / f"{name}.f32", dtype="<f4")
            if int(np.prod(shape)) != data.size:
                raise SystemExit(f"error: {name} shape {shape} does not match {data.size} floats")
            write_tensor(name, data.reshape(shape), stage_for(name), source, out_dir=out_dir)
            print(f"  {name}: shape={shape}")
            n_tensors += 1
        (out_dir / "prediction.json").write_text(json.dumps(pred, indent=2) + "\n")
        print(f"prediction: {pred['code']} index={pred['label_index']} p={pred['p']:.4f}")
        print(f"wrote {n_tensors} tensors and prediction.json to {out_dir}")
    return 0


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=DEFAULT_REPO, help="HF repo id or local tinylid.bin/.bin.gz")
    p.add_argument("--audio", required=True, help="16 kHz mono WAV path")
    p.add_argument("--out", required=True, help="Output directory for dumps")
    p.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned Hugging Face revision")
    p.add_argument("--repo", default=DEFAULT_REPO, help="Source HF repo id for provenance")
    p.add_argument("--torch-threads", type=int, default=1, help="Accepted for dumper CLI parity (ignored)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TinyLID reference dumper (author Rust runtime).")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_text in (("encoder", "Single-pass frontend, encoder dumps and prediction"),
                            ("decode", "Alias for encoder")):
        sp = sub.add_parser(name, help=help_text)
        add_common_args(sp)
        sp.set_defaults(func=run_dump)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
