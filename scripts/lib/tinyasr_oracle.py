"""tinyasr reference (oracle) plumbing shared by the dumper and the WER runner.

The tinyasr family's reference is the shipped INT4 runtime pack (models/<pack>.tzf.gz in TelegramMessenger/TinyASR)
run by the author's Rust runtime (github.com/dkaraush/tinyasr) at a pinned commit, with
scripts/envs/tinyasr/oracle.patch applied. The patch adds an `oracle` cargo feature: a Model-level API (no VAD, no pause
compression, no piece cutting) and env-free tensor dump hooks. scripts/envs/tinyasr/oracle/ is the driver binary.

Everything built or fetched lives under build/tinyasr-oracle/ (gitignored):
    upstream/   sparse checkout of the pinned commit, patched
    target/     cargo target dir (driver: target/release/tinyasr-oracle)
    packs/      gunzipped .tzf files, checked against checkpoints/manifest.json runtime_sha256

Every driver run sets TINYASR_KERNEL=f32: the runtime's exact path (integer weights widened to f32, f32 activations),
the same result on every CPU. The default integer kernels (int8 activations, chosen per CPU) are not the oracle.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

HF_REPO = "TelegramMessenger/TinyASR"
HF_REVISION = "688bb321efd4609a4ff1378647faba0a6ce4e48e"
UPSTREAM_URL = "https://github.com/dkaraush/tinyasr"
UPSTREAM_REV = "82df8aaa266baacd80f54f80459028dd24e55b31"
KERNEL = "f32"

REPO = Path(__file__).resolve().parents[2]
ENV_DIR = REPO / "scripts" / "envs" / "tinyasr"
PATCH = ENV_DIR / "oracle.patch"
DRIVER_DIR = ENV_DIR / "oracle"
WORK = REPO / "build" / "tinyasr-oracle"
UPSTREAM = WORK / "upstream"
TARGET = WORK / "target"
PACKS = WORK / "packs" / HF_REVISION

# variant name -> pack id (the file stem under models/ and checkpoints/float32/)
VARIANT_PACKS = {
    "tinyasr-en-ru-uk": "en-ru-uk",
    "tinyasr-hu-fi-et": "hu-fi-et",
}


def source_info() -> dict[str, Any]:
    return {
        "framework": "author_repo_tinyasr",
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "runtime": UPSTREAM_URL,
        "runtime_revision": UPSTREAM_REV,
        "runtime_patch_sha256": hashlib.sha256(PATCH.read_bytes()).hexdigest(),
        "kernel": KERNEL,
    }


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_upstream() -> Path:
    """Sparse checkout of the pinned runtime with oracle.patch applied (re-created if the patch changed)."""
    stamp = UPSTREAM / ".oracle-patch-sha256"
    want = hashlib.sha256(PATCH.read_bytes()).hexdigest()
    if stamp.exists() and stamp.read_text().strip() == want:
        return UPSTREAM
    if UPSTREAM.exists():
        shutil.rmtree(UPSTREAM)
    WORK.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", UPSTREAM_URL, str(UPSTREAM)])
    _run(["git", "sparse-checkout", "set", "--no-cone", "/Cargo.toml", "/src/", "/LICENSE"], cwd=UPSTREAM)
    _run(["git", "checkout", "-q", UPSTREAM_REV], cwd=UPSTREAM)
    _run(["git", "apply", str(PATCH)], cwd=UPSTREAM)
    stamp.write_text(want + "\n")
    return UPSTREAM


def ensure_driver() -> Path:
    """Build (incrementally) and return the driver binary."""
    ensure_upstream()
    env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET))
    res = subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=DRIVER_DIR, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        raise SystemExit(f"error: building the tinyasr oracle driver failed:\n{res.stdout}")
    return TARGET / "release" / "tinyasr-oracle"


def pack_path(pack: str) -> Path:
    """The uncompressed .tzf of `pack` at the pinned HF revision, verified against checkpoints/manifest.json."""
    out = PACKS / f"{pack}.tzf"
    if out.exists():
        return out
    from huggingface_hub import hf_hub_download

    gz = Path(hf_hub_download(HF_REPO, f"models/{pack}.tzf.gz", revision=HF_REVISION))
    manifest = json.loads(Path(hf_hub_download(HF_REPO, "checkpoints/manifest.json", revision=HF_REVISION)).read_text())
    entry = next((m for m in manifest if m["model"] == f"{pack}.tzf.gz"), None)
    if entry is None:
        raise SystemExit(f"error: {pack}.tzf.gz is not in checkpoints/manifest.json")
    data = gzip.decompress(gz.read_bytes())
    digests = {hashlib.sha256(data).hexdigest(), hashlib.sha256(gz.read_bytes()).hexdigest()}
    if entry.get("runtime_sha256") not in digests:
        raise SystemExit(f"error: {pack}: sha256 does not match manifest runtime_sha256 {entry.get('runtime_sha256')}")
    PACKS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


def resolve_pack(variant: str | None, pack: str | None) -> str:
    if pack:
        return pack
    if variant in VARIANT_PACKS:
        return VARIANT_PACKS[variant]
    raise SystemExit(f"error: give --pack or a known --variant ({', '.join(sorted(VARIANT_PACKS))})")


def driver_env() -> dict[str, str]:
    return dict(os.environ, TINYASR_KERNEL=KERNEL)


def run_driver(args: list[str]) -> dict[str, Any]:
    """Run the driver once and parse its single JSON line."""
    exe = ensure_driver()
    res = subprocess.run([str(exe), *args], env=driver_env(), check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(res.stdout.strip().splitlines()[-1])
