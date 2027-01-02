#!/usr/bin/env python3
"""convert-tinyasr.py - convert a TinyASR FP32 checkpoint pack to F32 GGUF.

Source layout (TelegramMessenger/TinyASR at the pinned revision):

    checkpoints/float32/<pack>/config.json
    checkpoints/float32/<pack>/tokens.json
    checkpoints/float32/<pack>/model.safetensors

The converter preserves the reference F32 dtype. Block quantization belongs to
tools/transcribe-quantize. Tensor names are mapped from the training layout
(encoder.encoders.<s>...[encoder].layers.<l>) to the runtime GGUF names used by
src/arch/tinyasr/weights.cpp. Unused training heads (simple_am_proj,
simple_lm_proj) and the unused per-layer bypass_scale are dropped.

Configuration is embedded as the flattened runtime config.json consumed by
read_tinyasr_header, and tokens.json is copied verbatim as an embedded file.

Usage:

    uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py \
      TelegramMessenger/TinyASR --pack en-es-it-pt --variant tinyasr-en-es-it-pt

    uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py \
      /path/to/checkpoints/float32/en-es-it-pt --variant tinyasr-en-es-it-pt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, LlamaFileType
from huggingface_hub import hf_hub_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.gguf_common import (  # noqa: E402
    add_general_identity,
    encode_for_gguf,
    gguf_name,
    gguf_writer,
    reference_dtype_for,
    slug_from_repo_id,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
REFERENCE_DTYPE_LABEL = "F32"
REFERENCE_FILE_TYPE = LlamaFileType.ALL_F32
REFERENCE_GGML_TYPE = GGMLQuantizationType.F32

# Original packs ship model.safetensors; the packs marked weight_origin
# "dequantized" in checkpoints/manifest.json ship model.dequantized.safetensors.
WEIGHT_FILES = ("model.safetensors", "model.dequantized.safetensors")

SKIP_PREFIXES = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder")
SKIP_SUFFIXES = (".bypass_scale_unused",)
# The training checkpoint keeps one extra bypass_scale per layer that the
# inference graph does not read (the two used scales are bypass.bypass_scale
# and bypass_mid.bypass_scale). It is present once per layer across the 15
# layers of en-es-it-pt.
_UNUSED_LAYER_BYPASS = re.compile(r"^encoder\.encoders\.\d+\.(?:encoder\.)?layers\.\d+\.bypass_scale$")
_ZAP_PROJ = re.compile(r"^encoder\.encoders\.\d+\.proj\.weight$")


# Checkpoint language blocks that config.json and tokens.json no longer list.
# uz was trained as en, ru, uz-Latn, uz-Latin-Russian, uz-Cyrl; the release
# drops ru. The published quantized uz pack holds blocks 0, 2, 3 and 4.
DROPPED_LANGUAGE_BLOCKS = {"uz": (1,)}
UNUSED_TOKEN = "<unused>"
UNUSED_BIAS = -10000.0  # the author's exporter gives rows without a token this bias
VOCAB_TENSORS = ("decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias")
LANGUAGE_TENSORS = ("lang_embed.weight", "lang_dec.weight")


def vocab_rows(pack: str, tokens: list[str], checkpoint_rows: int, shared: int, block: int) -> list[int]:
    """Checkpoint rows behind the leading runtime token ids, in order.

    Runtime ids past the returned rows are "<unused>" and have no weights.
    """
    dropped = DROPPED_LANGUAGE_BLOCKS.get(pack, ())
    rows = [i for i in range(checkpoint_rows) if i < shared or block == 0 or (i - shared) // block not in dropped]
    if len(rows) > len(tokens) or any(t != UNUSED_TOKEN for t in tokens[len(rows):]):
        raise SystemExit(
            f"error: {pack}: vocab mismatch tokens={len(tokens)} checkpoint={checkpoint_rows} usable={len(rows)}"
        )
    return rows


def select_rows(name: str, arr: np.ndarray, pack: str, rows: list[int], vocab: int) -> np.ndarray:
    """Reorder one vocabulary or language tensor from checkpoint to runtime rows."""
    if name in VOCAB_TENSORS:
        fill = UNUSED_BIAS if name.endswith(".bias") else 0.0
        out = np.full((vocab, *arr.shape[1:]), fill, dtype=arr.dtype)
        out[: len(rows)] = arr[rows]
        return out
    if name in LANGUAGE_TENSORS:
        return np.delete(arr, DROPPED_LANGUAGE_BLOCKS.get(pack, ()), axis=0)
    return arr


def _is_zap_proj(name: str) -> bool:
    return _ZAP_PROJ.match(name) is not None


def _scale_zap_proj(arr: np.ndarray) -> np.ndarray:
    """Match export_tzf_zapformer.py's folded projection normalization."""
    return arr * ((arr.shape[1] ** -0.5) / 0.3)


def _squeeze_pointwise(arr: np.ndarray) -> np.ndarray:
    """Drop HF Conv2d 1x1's trailing [1, 1] from [out, in, 1, 1]."""
    if arr.ndim == 4 and arr.shape[2:] == (1, 1):
        return arr[..., 0, 0]
    return arr


def resolve_source(model: str, pack: str, revision: str) -> tuple[Path, Path, Path, str | None]:
    """Return (config_path, tokens_path, safetensors_path, repo_id)."""
    local = Path(model).expanduser()
    if local.is_dir():
        # Accept either the checkpoint pack directory or a full HF snapshot root.
        for candidate in (local, local / "checkpoints" / "float32" / pack):
            cfg = candidate / "config.json"
            tok = candidate / "tokens.json"
            for weight_name in WEIGHT_FILES:
                weights = candidate / weight_name
                if cfg.is_file() and tok.is_file() and weights.is_file():
                    return cfg, tok, weights, None
        raise SystemExit(
            f"error: {local} has no config.json/tokens.json/model.safetensors "
            f"(tried {local} and {local / 'checkpoints/float32' / pack})"
        )

    def fetch(rel: str) -> Path:
        return Path(hf_hub_download(model, rel, revision=revision))

    prefix = f"checkpoints/float32/{pack}"
    cfg = fetch(f"{prefix}/config.json")
    tok = fetch(f"{prefix}/tokens.json")
    weights: Path | None = None
    for weight_name in WEIGHT_FILES:
        try:
            weights = fetch(f"{prefix}/{weight_name}")
            break
        except Exception:
            continue
    if weights is None:
        raise SystemExit(
            f"error: {model} pack {pack} has no {' or '.join(WEIGHT_FILES)} at {revision}"
        )
    return cfg, tok, weights, model


def flatten_config(raw: dict, pack: str, *, token_count: int, shapes: dict[str, tuple[int, ...]]) -> dict:
    arch = raw.get("architecture")
    rc = raw.get("runtime_config") or {}
    text = raw.get("text_config") or {}
    is_zap = arch == "zapformer" or int(rc.get("arch", 0)) == 1
    if arch not in (None, "zipformer", "zapformer"):
        raise SystemExit(
            f"error: TinyASR pack {pack} uses unknown architecture {arch!r}"
        )
    n_stacks = int(rc["n_stacks"])
    langs = [str(text.get(f"lang.{i}", "")).strip() for i in range(int(rc["n_langs"]))]
    if not all(langs):
        raise SystemExit(f"error: {pack}: text_config is missing a lang.<i> entry")

    def arr(key: str) -> list[int]:
        return [int(rc[f"{key}.{i}"]) for i in range(n_stacks)]

    def shape(key: str) -> tuple[int, ...]:
        if key not in shapes:
            raise SystemExit(f"error: {pack}: checkpoint is missing {key}")
        return shapes[key]

    dec_shape = shape("decoder.embedding.weight")
    join_shape = shape("joiner.output_linear.weight")
    if len(dec_shape) != 2 or len(join_shape) != 2:
        raise SystemExit(f"error: {pack}: unexpected decoder/joiner weight shapes {dec_shape} {join_shape}")
    vocab_size = int(rc.get("vocab", token_count))
    decoder_dim = int(rc.get("decoder_dim", dec_shape[1]))
    joiner_dim = int(rc.get("joiner_dim", join_shape[1]))
    if dec_shape[0] != join_shape[0]:
        raise SystemExit(f"error: {pack}: embedding rows {dec_shape[0]} != joiner rows {join_shape[0]}")

    cfg = {
        "model_type": "tinyasr_zapformer_tdt" if is_zap else "tinyasr_zipformer2_tdt",
        "languages": langs,
        "vocab_size": vocab_size,
        "shared_tokens": int(rc["shared"]),
        "tokens_per_language": int(rc.get("lang_size", 0)),
        "blank_id": int(rc.get("blank", 0)),
        "context_size": int(rc["context"]),
        "decoder_dim": decoder_dim,
        "joiner_dim": joiner_dim,
        "pos_dim": int(rc.get("pos_dim", 0)),
        "num_encoder_layers": arr("num_encoder_layers"),
        "downsampling_factors": arr("downsampling_factor"),
        "encoder_dims": arr("encoder_dim"),
        "num_heads": arr("num_heads"),
        "query_head_dims": arr("query_head_dim"),
        "value_head_dims": arr("value_head_dim"),
        "pos_head_dims": arr("pos_head_dim"),
        "cnn_module_kernels": arr("cnn_module_kernel"),
    }
    for key in ("chunk", "left_context"):
        if key in rc:
            cfg[key] = int(rc[key])
    if all(f"feedforward_dim.{i}" in rc for i in range(n_stacks)):
        cfg["feedforward_dims"] = arr("feedforward_dim")
    if "first_block_all" in rc:
        cfg["first_block_all"] = int(rc["first_block_all"])
    own = [str(text.get(f"lang.{i}.own", "")) for i in range(int(rc["n_langs"]))]
    if any(own):
        cfg["language_own"] = own
    if is_zap:
        cfg["zapformer_arch"] = 1
        cfg["output_downsampling_factor"] = int(rc.get("output_downsampling_factor", 1))
        if "dec_conv2_k" in rc:
            cfg["dec_conv2_k"] = int(rc["dec_conv2_k"])
    return cfg


def map_tensor_name(name: str) -> str | None:
    if name.startswith(SKIP_PREFIXES) or name.endswith(SKIP_SUFFIXES):
        return None
    if _UNUSED_LAYER_BYPASS.match(name):
        return None
    out = name
    out = re.sub(r"^encoder\.encoders\.(\d+)\.encoder\.layers\.", r"encoder.\1.layer.", out)
    out = re.sub(r"^encoder\.encoders\.(\d+)\.layers\.", r"encoder.\1.layer.", out)
    out = re.sub(r"^encoder\.encoders\.(\d+)\.encoder\.downsample\.", r"encoder.\1.downsample.", out)
    out = re.sub(r"^encoder\.encoders\.(\d+)\.downsample\.", r"encoder.\1.downsample.", out)
    out = re.sub(r"^encoder\.encoders\.(\d+)\.encoder\.out_combiner\.", r"encoder.\1.out_combiner.", out)
    out = re.sub(r"^encoder\.encoders\.(\d+)\.out_combiner\.", r"encoder.\1.out_combiner.", out)
    out = re.sub(r"^encoder\.encoders\.(\d+)\.", r"encoder.\1.", out)
    out = out.replace(".conv_module1.depthwise_conv.", ".conv_module1.")
    out = out.replace(".conv_module2.depthwise_conv.", ".conv_module2.")
    return out


def convert(cfg_path: Path, tokens_path: Path, weights_path: Path,
            out_path: Path, *, pack: str, repo_id: str | None, revision: str) -> None:
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tokens_bytes = tokens_path.read_bytes()
    tokens = json.loads(tokens_bytes)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with safe_open(str(weights_path), framework="np") as st:
        shapes = {name: tuple(st.get_slice(name).get_shape()) for name in st.keys()}
        cfg = flatten_config(raw_cfg, pack, token_count=len(tokens), shapes=shapes)
        if len(tokens) != cfg["vocab_size"]:
            raise SystemExit(
                f"error: tokens.json has {len(tokens)} entries, config vocab_size is {cfg['vocab_size']}"
            )
        is_zap = cfg.get("zapformer_arch") == 1
        rows = vocab_rows(pack, tokens, shapes["decoder.embedding.weight"][0],
                          cfg["shared_tokens"], cfg["tokens_per_language"])

        config_bytes = json.dumps(cfg, separators=(",", ":")).encode("utf-8")
        embedded = config_bytes + tokens_bytes
        offsets = [0, len(config_bytes), len(embedded)]

        writer = gguf_writer(str(out_path), "audiocpp")
        add_general_identity(
            writer,
            name=f"TinyASR {pack}",
            basename="tinyasr",
            file_type=REFERENCE_FILE_TYPE,
            languages=cfg["languages"],
            license="apache-2.0",
            license_name="Apache License 2.0",
            license_link="https://www.apache.org/licenses/LICENSE-2.0",
            repo_url=f"https://huggingface.co/{repo_id or 'TelegramMessenger/TinyASR'}",
            source_url="https://huggingface.co/TelegramMessenger/TinyASR",
            description="TinyASR offline TDT speech recognition model.",
        )
        writer.add_string("audiocpp.model_spec.family", "tinyasr")
        writer.add_uint32("audiocpp.model_spec.version", 1)
        writer.add_bool("stt.capability.translate", False)
        writer.add_bool("stt.capability.lang_detect", False)
        writer.add_bool("stt.capability.streaming", True)
        writer.add_array("audiocpp.embedded_files.names", ["config.json", "tokens.json"])
        writer.add_array("audiocpp.embedded_files.offsets", offsets)
        writer.add_array("audiocpp.embedded_files.data", embedded)

        n_added = 0
        skipped: list[str] = []
        for src_name in sorted(st.keys()):
            dst_name = map_tensor_name(src_name)
            if dst_name is None:
                skipped.append(src_name)
                continue
            arr = np.asarray(st.get_tensor(src_name), dtype=np.float32)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            arr = select_rows(src_name, arr, pack, rows, len(tokens))
            # HF Conv2d 1x1 pointwise weights arrive as [out, in, 1, 1]; the
            # runtime expects the equivalent 2-D [out, in] tensor.
            arr = _squeeze_pointwise(arr)
            # TinyASR's Zapformer exporter folds input normalization into the
            # stack projection (export_tzf_zapformer.py); match its 0.3 scale.
            if is_zap and _is_zap_proj(src_name):
                arr = _scale_zap_proj(arr)
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            target = reference_dtype_for(dst_name, REFERENCE_GGML_TYPE)
            encoded, raw_dtype = encode_for_gguf(arr, target)
            writer.add_tensor(dst_name, encoded, raw_dtype=raw_dtype)
            n_added += 1
            if is_zap and _is_zap_proj(src_name):
                proj_t = np.ascontiguousarray(arr.T, dtype=np.float32)
                proj_t_name = dst_name[: -len(".proj.weight")] + ".proj_t.weight"
                target_t = reference_dtype_for(proj_t_name, REFERENCE_GGML_TYPE)
                encoded_t, raw_dtype_t = encode_for_gguf(proj_t, target_t)
                writer.add_tensor(proj_t_name, encoded_t, raw_dtype=raw_dtype_t)
                n_added += 1

    if n_added == 0:
        raise SystemExit("error: no tensors were mapped from the checkpoint")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(
        f"Wrote {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MiB), "
        f"{n_added} tensors, {len(skipped)} skipped source tensors"
    )
    print(f"Pack {pack}; source revision {revision}; languages {cfg['languages']}")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="HF repo id or local checkpoint pack directory")
    p.add_argument("out_path", type=Path, nargs="?", help="Optional output .gguf path")
    p.add_argument("--pack", default="en-es-it-pt", help="Pack name under checkpoints/float32/<pack> (default: en-es-it-pt)")
    p.add_argument("--variant", default=None, help="Variant slug (default: tinyasr-<pack>)")
    p.add_argument("--repo-id", default=None, help="HF repo id for provenance when converting a local path")
    p.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned Hugging Face revision")
    args = p.parse_args(argv[1:])

    cfg_path, tokens_path, weights_path, repo_from_model = resolve_source(args.model, args.pack, args.revision)
    repo_id = args.repo_id or repo_from_model
    variant = args.variant or f"tinyasr-{args.pack}"
    out_path = args.out_path
    if out_path is None:
        slug = variant if variant else (slug_from_repo_id(repo_id) if repo_id else f"tinyasr-{args.pack}")
        out_path = REPO_ROOT / "models" / slug / gguf_name(slug, REFERENCE_DTYPE_LABEL)
    convert(cfg_path, tokens_path, weights_path, out_path,
            pack=args.pack, repo_id=repo_id, revision=args.revision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
