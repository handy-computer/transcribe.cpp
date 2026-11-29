"""Where GigaAM-v4 comes from, and how to build its PyTorch reference.

GigaAM-v4 replaces the v3 Conformer with a Zapformer encoder. The `gigaam`
package pinned in scripts/envs/gigaam (salute-developers/GigaAM 6e4b027c)
has no Zapformer, so v4 does not go through scripts/lib/gigaam_hf.py. The
Hugging Face repo ships its own `modeling_gigaam.py` (the transformers
remote-code module), `config.json`, `model.safetensors` and both
SentencePiece tokenizers; the reference is `GigaAMDualASR` from that module
at the pinned commit, built locally without `trust_remote_code` or any
download besides the snapshot itself.

The converter (scripts/convert-gigaam-v4.py), the reference dumper
(scripts/dump_reference_gigaam_v4_hf.py) and the golden manifest
tests/golden/gigaam/gigaam-v4-e2e-rnnt.manifest.json name the same commit.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

REPO_ID = "ai-sage/GigaAM-v4"
# main, "Add GigaAM-v4: ru-en, streaming, onnx" (2026-11-27).
REVISION = "180301a192bb45bc2b2ca122e0d4aab24ffe7a96"

# Files the converter and the reference read; the snapshot download is
# limited to them so the VAD weights (vad.safetensors) are not fetched.
SNAPSHOT_FILES = [
    "config.json",
    "model.safetensors",
    "modeling_gigaam.py",
    "e2e_tokenizer.model",
    "raw_tokenizer.model",
]

# RNN-T heads in the dual checkpoint. `e2e` emits cased, punctuated text;
# `raw` emits lowercase text without punctuation.
HEADS = ("e2e", "raw")


def check_revision(revision: str | None) -> None:
    """Raise ValueError when `revision` (e.g. a golden manifest's
    `source_model.hf_revision`) differs from the pin."""
    if revision is not None and revision != REVISION:
        raise ValueError(
            f"revision {revision} differs from the commit pinned in "
            f"scripts/lib/gigaam_v4_hf.py, {REVISION}. Change the pin and the "
            f"golden manifest together."
        )


def snapshot_dir(revision: str | None = None) -> Path:
    """Download (or reuse) the pinned snapshot and return its directory."""
    check_revision(revision)
    from huggingface_hub import snapshot_download

    from lib.gguf_common import slug_from_repo_id

    models_root = os.environ.get("TRANSCRIBE_MODELS_DIR")
    local_dir = None
    if models_root:
        local_dir = Path(models_root) / f"{slug_from_repo_id(REPO_ID)}@{REVISION}"
        local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID}@{REVISION} from Hugging Face...")
    return Path(snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        allow_patterns=SNAPSHOT_FILES,
        local_dir=str(local_dir) if local_dir is not None else None,
    ))


def import_modeling(path: Path):
    """Import `modeling_gigaam.py` from a snapshot directory as a module."""
    spec = importlib.util.spec_from_file_location("gigaam_v4_modeling", path / "modeling_gigaam.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path / 'modeling_gigaam.py'}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve string annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_model(path: Path, device: str = "cpu"):
    """Build GigaAMDualASR in F32 and eval mode from a snapshot directory.

    Mirrors GigaAMModel.__init__ / from_pretrained in modeling_gigaam.py
    without transformers' loader: the tokenizer paths point into `path`,
    and the safetensors keys lose the `model.` prefix the wrapper adds.
    """
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    modeling = import_modeling(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg = OmegaConf.create(config["cfg"])
    for decoding in cfg.decodings.values():
        decoding.model_path = str(path / Path(decoding.model_path).name)
    model = modeling.GigaAMDualASR(cfg)

    state = load_file(str(path / "model.safetensors"))
    state = {k.removeprefix("model."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The RoPE tables are computed buffers; anything else unmatched means
    # the module and the checkpoint disagree.
    missing = [k for k in missing if "rope_bank" not in k]
    unexpected = [k for k in unexpected if "rope_bank" not in k]
    if missing or unexpected:
        raise RuntimeError(
            f"state dict mismatch: missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    return model.float().to(torch.device(device)).eval(), modeling
