#!/usr/bin/env python3
"""Convert the TinyASR en-ru-uk Zipformer v9a master checkpoint to F32 GGUF.

Run with uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py
--model TelegramMessenger/TinyASR or pass a local snapshot root. Only the
ASR network is used. The optional end-of-utterance head is a separate model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from gguf import GGMLQuantizationType, LlamaFileType
from safetensors import safe_open

from lib.gguf_common import (
    TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_UNKNOWN,
    add_general_identity,
    encode_for_gguf,
    gguf_name,
    gguf_writer,
    reference_dtype_for,
)
from lib.hf_source import download_snapshot
from lib.tinyasr_reference import CHECKPOINT, EOU, LANGUAGES, REPO, REVISION

VARIANT = "tinyasr-en-ru-uk"
# A local snapshot may contain fine-tuned weights. Attribute only an exact
# match to the pinned Hub revision in the conversion report.
SOURCE_SHA256 = {
    "config.json": "cef99850fb16254d358eeab9153c60947e45a57544afb219e67d8637278f5a99",
    "tokens.json": "008f37348ae8075df2ba0ad6a0772d5a924dfe54da2c23948d9e34cc4032093d",
    "model.safetensors": "e5c47d158af0c31fe0dde7471876b967f6b0cadb99964caa9e2e3108dc72f461",
}


def tensor_name(name: str) -> str:
    # Keep names below GGML_MAX_NAME. Only downsampled stacks wrap their
    # layers in an additional "encoder" module.
    if not name.startswith("encoder."):
        return name
    name = re.sub(r"^encoder\.encoders\.(\d+)\.(?:encoder\.)?layers\.", r"enc.\1.", name)
    return (name.replace("encoder.encoders.", "enc.")
                .replace("encoder.downsample_output.", "enc.downsample_output.")
                .replace("conv_module", "conv").replace("depthwise_conv.", "dw.")
                .replace("feed_forward", "ff").replace("nonlin_attention", "nlin")
                .replace("self_attn_weights", "attn").replace("self_attn", "sa"))


def write_metadata(writer, config: dict, tokens: list[str]) -> None:
    cfg = config["runtime_config"]
    languages = [config["text_config"][f"lang.{i}"] for i in range(cfg["n_langs"])]
    if config["architecture"] != "zipformer" or tuple(languages) != LANGUAGES or cfg["n_stacks"] != 6:
        raise ValueError("Expected the en-ru-uk Zipformer v9a checkpoint")
    if (cfg["blank"] != 0 or cfg["vocab"] != len(tokens) or len(tokens) != 3104
            or tokens[:4] != ["<blk>", "<sos/eos>", "<unk>", "\u2581"] or tokens[EOU] != '"'):
        raise ValueError("Unexpected TinyASR vocabulary or special token IDs")

    add_general_identity(
        writer, name="TinyASR en-ru-uk", basename="tinyasr", languages=languages,
        organization="TelegramMessenger", license="apache-2.0",
        repo_url=f"https://huggingface.co/{REPO}", file_type=LlamaFileType.ALL_F32,
    )
    writer.add_string("stt.variant", VARIANT)
    writer.add_bool("stt.capability.streaming", True)
    writer.add_bool("stt.capability.timestamps", False)
    writer.add_bool("stt.capability.word_timestamps", False)

    # Lhotse Fbank(FbankConfig(num_mel_bins=80)) from zipformer_v9a.
    writer.add_uint32("stt.frontend.sample_rate", 16000)
    writer.add_uint32("stt.frontend.num_mels", 80)
    writer.add_uint32("stt.frontend.hop_length", 160)
    writer.add_uint32("stt.frontend.n_fft", 512)
    writer.add_uint32("stt.frontend.win_length", 400)
    writer.add_string("stt.frontend.window", "povey")
    writer.add_string("stt.frontend.normalize", "none")
    writer.add_float32("stt.frontend.pre_emphasis", 0.97)
    writer.add_float32("stt.frontend.dither", 0.0)

    for key in ("shared", "lang_size", "vocab", "decoder_dim", "joiner_dim",
                "context", "left_context", "chunk", "pos_dim"):
        writer.add_uint32(f"stt.tinyasr.{key}", cfg[key])
    for key in ("query_head_dim", "value_head_dim", "pos_head_dim"):
        value = cfg[f"{key}.0"]
        if any(cfg[f"{key}.{i}"] != value for i in range(cfg["n_stacks"])):
            raise ValueError(f"Expected uniform {key} across stacks")
        writer.add_uint32(f"stt.tinyasr.{key}", value)
    for key in ("encoder_dim", "num_encoder_layers", "downsampling_factor",
                "num_heads", "feedforward_dim", "cnn_module_kernel"):
        writer.add_array(f"stt.tinyasr.{key}", [cfg[f"{key}.{i}"] for i in range(cfg["n_stacks"])])

    # The merged table includes the shared symbols, then language-specific
    # pieces. The separate SentencePiece models do not have these global IDs.
    writer.add_string("tokenizer.ggml.model", "bpe")
    writer.add_array("tokenizer.ggml.tokens", tokens)
    token_types = [TOKEN_TYPE_NORMAL] * len(tokens)
    token_types[0] = token_types[1] = token_types[EOU] = TOKEN_TYPE_CONTROL
    token_types[2] = TOKEN_TYPE_UNKNOWN
    writer.add_array("tokenizer.ggml.token_type", token_types)
    writer.add_uint32("tokenizer.ggml.blank_token_id", cfg["blank"])
    writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.unknown_token_id", 2)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=REPO, help="HF repo ID or local TinyASR snapshot root")
    parser.add_argument("--outfile", type=Path, default=Path("models") / VARIANT / gguf_name(VARIANT, "F32"))
    args = parser.parse_args()
    root = Path(args.model).expanduser()
    if args.model == REPO:
        root = download_snapshot(REPO, REVISION, [f"{CHECKPOINT}/{name}" for name in SOURCE_SHA256])
    elif not root.is_dir():
        parser.error(f"Expected {REPO} or a local directory")
    checkpoint = root / CHECKPOINT
    hashes = {name: sha256(checkpoint / name) for name in SOURCE_SHA256}
    if args.model == REPO and hashes != SOURCE_SHA256:
        raise ValueError(f"TinyASR source files differ from {REPO}@{REVISION}")
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    tokens = json.loads((checkpoint / "tokens.json").read_text(encoding="utf-8"))
    output = args.outfile.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf_writer(str(output), "tinyasr")
    write_metadata(writer, config, tokens)

    skipped = []
    count = 0
    with safe_open(checkpoint / "model.safetensors", framework="numpy") as weights:
        for key in weights.keys():
            if key.startswith(("simple_am_proj.", "simple_lm_proj.")):  # training loss only
                skipped.append(key)
                continue
            name = tensor_name(key)
            array = weights.get_tensor(key)
            # Scalar gates and log scales have no axes in PyTorch.
            if array.ndim == 0:
                array = array.reshape(1)
            dtype = reference_dtype_for(name, GGMLQuantizationType.F32)
            data, raw_dtype = encode_for_gguf(array, dtype)
            writer.add_tensor(name, data, raw_dtype=raw_dtype)
            count += 1
        if count != 794:
            raise ValueError(f"Expected 794 inference tensors, found {count}")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=False)
    report = {
        "family": "tinyasr", "variant": VARIANT, "refdtype": "F32",
        "source_hf_repo": REPO, "source_hf_revision": REVISION if hashes == SOURCE_SHA256 else None,
        "source_files": {str(checkpoint / name): digest for name, digest in hashes.items()},
        "converter_script": "scripts/convert-tinyasr.py",
        "converter_commit": revision.stdout.strip() or None,
        "converter_sha256": sha256(Path(__file__)), "command": sys.argv,
        "gguf_path": str(output), "gguf_bytes": output.stat().st_size,
        "gguf_sha256": sha256(output), "tensor_count": count,
        "skipped": skipped, "tied": [], "fused": [],
    }
    manifest = Path("reports/convert/tinyasr") / f"{VARIANT}-F32.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{output}: {count} F32 tensors, {report['gguf_bytes']} bytes")
    print(f"SHA256: {report['gguf_sha256']}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
