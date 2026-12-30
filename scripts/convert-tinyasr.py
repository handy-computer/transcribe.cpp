#!/usr/bin/env python3
"""Convert Telegram TinyASR ASR packs to reference-dtype (F32) GGUF.

Supports all 38 shipped ASR packs from the pinned snapshot
TelegramMessenger/TinyASR @ 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239:
both Zipformer v9a (6 stacks) and Zapformer v10 c6 (4 stacks), both
shared+lang_size and shared-only vocabularies, and both original and
dequantized checkpoints (selected via checkpoints/manifest.json).

The metadata/tensor contract is documented in
docs/porting/families/tinyasr.md and the forward maps under
reports/porting/tinyasr/. Metadata fields, tensor naming and
fixture/policy slices adapt the en-ru-uk Zipformer work from
transcribe.cpp PR #350 by vitarg, with credit, extended to all 38 packs
and both architectures.

Example:
    uv run --project scripts/envs/tinyasr scripts/convert-tinyasr.py \
        --snapshot <pinned-TinyASR-snapshot> \
        --checkpoints-dir <safetensors-dir> \
        --models-dir models \
        --variant tinyasr-en-ru-uk

    # all 38 packs
    ... --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFValue, GGUFValueType, LlamaFileType
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.gguf_common import (  # noqa: E402
    TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_UNKNOWN,
    add_general_identity,
    encode_for_gguf,
    gguf_writer,
    reference_dtype_for,
)
from lib.hf_source import download_snapshot, looks_like_repo_id  # noqa: E402

REPO = "TelegramMessenger/TinyASR"
REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
REFDTYPE = "F32"
REPORT_REL = Path("reports/convert/tinyasr")

SKIP_PREFIXES = (
    "simple_am_proj.",
    "simple_lm_proj.",
    "ctc_output.",
    "attention_decoder.",
)

STACK_KEYS = (
    "encoder_dim",
    "num_encoder_layers",
    "downsampling_factor",
    "num_heads",
    "query_head_dim",
    "value_head_dim",
    "pos_head_dim",
    "feedforward_dim",
    "cnn_module_kernel",
)

SCALAR = "scalar"  # source tensor may be 0-d () or 1-element (1,)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr


def normalize_variant(value: str) -> str:
    value = value.strip()
    return value if value.startswith("tinyasr-") else f"tinyasr-{value}"


def pack_from_variant(value: str) -> str:
    if not value.startswith("tinyasr-") or value == "tinyasr-":
        raise ValueError(f"invalid variant {value!r}; expected tinyasr-<pack>")
    return value[len("tinyasr-") :]


def layer_suffix(rest: str) -> str:
    return (
        rest.replace("conv_module", "conv")
        .replace("depthwise_conv.", "dw.")
        .replace("weighted_mean.", "wmean.")
        .replace("feed_forward", "ff")
        .replace("nonlin_attention", "nlin")
        .replace("self_attn_weights", "attn")
        .replace("self_attn", "sa")
    )


def tensor_name(source_key: str) -> str | None:
    """Map a training-layout safetensors key to a <=63-byte GGUF name.

    Returns None for training-only projections that are skipped.
    """
    if source_key.startswith(SKIP_PREFIXES):
        return None
    if source_key.startswith("encoder.encoders."):
        m = re.match(
            r"^encoder\.encoders\.(\d+)\.(?:encoder\.)?layers\.(\d+)\.(.*)$",
            source_key,
        )
        if m:
            stack, layer, rest = m.groups()
            return f"enc.{stack}.{layer}.{layer_suffix(rest)}"
        rest = source_key[len("encoder.encoders.") :]
        return "enc." + layer_suffix(rest)
    if source_key.startswith("encoder.downsample_output."):
        return "enc.downsample_output." + source_key[len("encoder.downsample_output.") :]
    if source_key.startswith("encoder.out_norm."):
        return "enc.out_norm." + source_key[len("encoder.out_norm.") :]
    if source_key.startswith("encoder."):
        raise ValueError(f"unexpected top-level encoder tensor: {source_key}")
    return source_key


def token_types(tokens: list[str]) -> list[int]:
    types = [TOKEN_TYPE_NORMAL] * len(tokens)
    reserved = re.compile(r"^<reserved\d+>$")
    special_control = {"<pad>", "<s>", "</s>", "<unused>"}
    for i, piece in enumerate(tokens):
        if i == 2:
            types[i] = TOKEN_TYPE_UNKNOWN
        elif i in (0, 1, 12):
            types[i] = TOKEN_TYPE_CONTROL
        elif (
            piece in special_control
            or reserved.match(piece)
            or (piece.startswith("<dup:") and piece.endswith(">"))
        ):
            types[i] = TOKEN_TYPE_CONTROL
    return types


# ---------------------------------------------------------------------------
# validation / planning
# ---------------------------------------------------------------------------


def _expected_shapes_zipformer(rc: dict, arrays: dict) -> tuple[dict, set]:
    shapes: dict[str, object] = {}
    required: set[str] = set()

    def add(name: str, shape, required_flag: bool = True) -> None:
        shapes[name] = shape
        if required_flag:
            required.add(name)

    d0 = arrays["encoder_dim"][0]
    # stem (Zipformer Conv2dSubsampling indices 0/4/7)
    add("encoder_embed.conv.0.weight", (8, 1, 3, 3))
    add("encoder_embed.conv.0.bias", (8,))
    add("encoder_embed.conv.4.weight", (32, 8, 3, 3))
    add("encoder_embed.conv.4.bias", (32,))
    add("encoder_embed.conv.7.weight", (128, 32, 3, 3))
    add("encoder_embed.conv.7.bias", (128,))
    add("encoder_embed.convnext.depthwise_conv.weight", (128, 1, 7, 7))
    add("encoder_embed.convnext.depthwise_conv.bias", (128,))
    add("encoder_embed.convnext.pointwise_conv1.weight", (384, 128, 1, 1))
    add("encoder_embed.convnext.pointwise_conv1.bias", (384,))
    add("encoder_embed.convnext.pointwise_conv2.weight", (128, 384, 1, 1))
    add("encoder_embed.convnext.pointwise_conv2.bias", (128,))
    add("encoder_embed.out.weight", (d0, 2432))
    add("encoder_embed.out.bias", (d0,))
    add("encoder_embed.out_norm.bias", (d0,))
    add("encoder_embed.out_norm.log_scale", SCALAR)

    decoder_dim = int(rc["decoder_dim"])
    joiner_dim = int(rc["joiner_dim"])
    pos_dim = int(rc["pos_dim"])
    n_stacks = int(rc["n_stacks"])

    add("lang_embed.weight", (16, d0))
    # optional: present in dequantized ar/zh, absent in original en-ru-uk/en-es-it-pt
    shapes["lang_dec.weight"] = (16, decoder_dim)

    for s in range(n_stacks):
        d = arrays["encoder_dim"][s]
        h = arrays["num_heads"][s]
        f = arrays["feedforward_dim"][s]
        k = arrays["cnn_module_kernel"][s]
        qd = arrays["query_head_dim"][s]
        vd = arrays["value_head_dim"][s]
        pd = arrays["pos_head_dim"][s]
        if s > 0:
            add(f"enc.{s}.downsample.bias", (arrays["downsampling_factor"][s],))
            add(f"enc.{s}.out_combiner.bypass_scale", (d,))
        for j in range(arrays["num_encoder_layers"][s]):
            p = f"enc.{s}.{j}."
            add(p + "bypass.bypass_scale", (d,))
            add(p + "bypass_mid.bypass_scale", (d,))
            add(p + "bypass_scale", (d,))
            add(p + "norm.bias", (d,))
            add(p + "norm.log_scale", SCALAR)
            add(p + "attn.in_proj.weight", (h * (2 * qd + pd), d))
            add(p + "attn.in_proj.bias", (h * (2 * qd + pd),))
            add(p + "attn.linear_pos.weight", (h * pd, pos_dim))
            add(p + "nlin.in_proj.weight", (3 * (3 * d // 4), d))
            add(p + "nlin.in_proj.bias", (3 * (3 * d // 4),))
            add(p + "nlin.out_proj.weight", (d, 3 * d // 4))
            add(p + "nlin.out_proj.bias", (d,))
            for n in (1, 2, 3):
                width = f * (n + 2) // 4
                add(p + f"ff{n}.in_proj.weight", (width, d))
                add(p + f"ff{n}.in_proj.bias", (width,))
                add(p + f"ff{n}.out_proj.weight", (d, width))
                add(p + f"ff{n}.out_proj.bias", (d,))
            for n in (1, 2):
                sa = p + f"sa{n}."
                add(sa + "in_proj.weight", (h * vd, d))
                add(sa + "in_proj.bias", (h * vd,))
                add(sa + "out_proj.weight", (d, h * vd))
                add(sa + "out_proj.bias", (d,))
                conv = p + f"conv{n}."
                add(conv + "in_proj.weight", (2 * d, d))
                add(conv + "in_proj.bias", (2 * d,))
                add(conv + "out_proj.weight", (d, d))
                add(conv + "out_proj.bias", (d,))
                add(conv + "dw.causal_conv.weight", (d, 1, k // 2 + 1))
                add(conv + "dw.causal_conv.bias", (d,))
                add(conv + "dw.chunkwise_conv.weight", (d, 1, k))
                add(conv + "dw.chunkwise_conv.bias", (d,))
                add(conv + "dw.chunkwise_conv_scale", (2, d, k))
    add("enc.downsample_output.bias", (2,))

    add("decoder.embedding.weight", (None, decoder_dim), required_flag=False)  # rows checked per vocab
    add("decoder.conv.weight", (decoder_dim, 4, int(rc["context"])))
    # optional LSTM bits (absent in en-es-it-pt)
    shapes["decoder.lstm.weight_ih_l0"] = (4 * decoder_dim, decoder_dim)
    shapes["decoder.lstm.weight_hh_l0"] = (4 * decoder_dim, decoder_dim)
    shapes["decoder.lstm.bias_ih_l0"] = (4 * decoder_dim,)
    shapes["decoder.lstm.bias_hh_l0"] = (4 * decoder_dim,)
    shapes["decoder.lstm_gate_m.g"] = SCALAR
    shapes["decoder.lstm_proj.weight"] = (decoder_dim, decoder_dim)

    add("joiner.encoder_proj.weight", (joiner_dim, max(arrays["encoder_dim"])))
    add("joiner.encoder_proj.bias", (joiner_dim,))
    add("joiner.decoder_proj.weight", (joiner_dim, decoder_dim))
    add("joiner.decoder_proj.bias", (joiner_dim,))
    add("joiner.output_linear.weight", (None, joiner_dim), required_flag=False)
    add("joiner.output_linear.bias", (None,), required_flag=False)
    shapes["joiner.duration_linear.weight"] = (5, joiner_dim)
    shapes["joiner.duration_linear.bias"] = (5,)
    return shapes, required


def _expected_shapes_zapformer(rc: dict, arrays: dict, shapes_header: dict):
    shapes: dict[str, object] = {}
    required: set[str] = set()

    def add(name: str, shape, required_flag: bool = True) -> None:
        shapes[name] = shape
        if required_flag:
            required.add(name)

    d0 = arrays["encoder_dim"][0]
    decoder_dim = 512
    # decoder_dim / joiner_dim derived from weights later; validate fixed 512 observed
    # stem (Zapformer Conv2dSubsampling indices 0/3/5)
    add("encoder_embed.conv.0.weight", (16, 1, 3, 3))
    add("encoder_embed.conv.0.bias", (16,))
    add("encoder_embed.conv.3.weight", (64, 16, 3, 3))
    add("encoder_embed.conv.3.bias", (64,))
    add("encoder_embed.conv.5.weight", (128, 64, 3, 3))
    add("encoder_embed.conv.5.bias", (128,))
    add("encoder_embed.convnext.depthwise_conv.weight", (128, 1, 7, 7))
    add("encoder_embed.convnext.depthwise_conv.bias", (128,))
    add("encoder_embed.convnext.pointwise_conv1.weight", (384, 128, 1, 1))
    add("encoder_embed.convnext.pointwise_conv1.bias", (384,))
    add("encoder_embed.convnext.pointwise_conv2.weight", (128, 384, 1, 1))
    add("encoder_embed.convnext.pointwise_conv2.bias", (128,))
    add("encoder_embed.out.weight", (d0, 2432))
    add("encoder_embed.out.bias", (d0,))

    add("enc.out_norm.eps", SCALAR)
    add("enc.out_norm.scale", SCALAR)

    add("lang_embed.weight", (16, d0))
    shapes["lang_dec.weight"] = (16, decoder_dim)

    # derive num_freqs from every rel_pos.weight shape
    freq_dims = set()
    for s in range(int(rc["n_stacks"])):
        h = arrays["num_heads"][s]
        pd = arrays["pos_head_dim"][s]
        for key, info in shapes_header.items():
            if key.startswith(f"encoder.encoders.{s}.layers.") and key.endswith(
                ".self_attn.rel_pos.weight"
            ):
                sh = info["shape"]
                if len(sh) != 3 or sh[0] != h or sh[1] != pd or sh[2] % 2 != 0:
                    raise ValueError(f"unexpected rel_pos shape {key}: {sh}")
                freq_dims.add(sh[2] // 2)
    if len(freq_dims) != 1:
        raise ValueError(f"Inconsistent/absent zapformer num_freqs: {freq_dims}")
    num_freqs = freq_dims.pop()
    if num_freqs != 64:
        raise ValueError(f"unexpected zapformer num_freqs {num_freqs} (expected 64)")

    # derive feedforward_dim from weights per stack
    ff_dims = []
    for s in range(int(rc["n_stacks"])):
        dims = set()
        for key, info in shapes_header.items():
            if re.match(
                rf"^encoder\.encoders\.{s}\.layers\.\d+\.feed_forward[12]\.in_proj\.weight$",
                key,
            ):
                dims.add(info["shape"][0])
        if len(dims) != 1:
            raise ValueError(f"stack {s}: inconsistent/absent feedforward_dim {dims}")
        ff_dims.append(dims.pop())
    for s in range(int(rc["n_stacks"])):
        arrays["feedforward_dim"][s] = ff_dims[s]

    for s in range(int(rc["n_stacks"])):
        d = arrays["encoder_dim"][s]
        h = arrays["num_heads"][s]
        ff = arrays["feedforward_dim"][s]
        k = arrays["cnn_module_kernel"][s]
        qd = arrays["query_head_dim"][s]
        vd = arrays["value_head_dim"][s]
        pd = arrays["pos_head_dim"][s]
        ds = arrays["downsampling_factor"][s]
        add(f"enc.{s}.proj.weight", (d, d0 * ds))
        add(f"enc.{s}.residual_scales", (arrays["num_encoder_layers"][s] + 1,))
        add(f"enc.{s}.input_scale", (1,))
        for j in range(arrays["num_encoder_layers"][s]):
            p = f"enc.{s}.{j}."
            add(p + "norm.ballast_frames", SCALAR)
            add(p + "norm.ballast_rms", SCALAR)
            add(p + "norm.offset", SCALAR)
            add(p + "norm.scale", SCALAR)
            for n in (1, 2):
                # ZapformerEncoderLayer only builds feed_forward2 when
                # conv_params (cnn_module_kernel) > 0 (stack 2 has kernel 0).
                req = (n == 1) or (k > 0)
                add(p + f"ff{n}.in_proj.weight", (ff, d), required_flag=req)
                add(p + f"ff{n}.in_proj.bias", (ff,), required_flag=req)
                add(p + f"ff{n}.out_proj.weight", (d, ff), required_flag=req)
                add(p + f"ff{n}.out_proj.bias", (d,), required_flag=req)
            add(p + "sa.in_norm.eps", SCALAR)
            add(p + "sa.in_norm.scale", SCALAR)
            add(p + "sa.qkp_in_proj.weight", (h * (2 * qd + pd), d))
            add(p + "sa.qkp_in_proj.bias", (h * (2 * qd + pd),))
            add(p + "sa.vg_in_proj.weight", (3 * h * vd, d))
            add(p + "sa.vg_in_proj.bias", (3 * h * vd,))
            add(p + "sa.out_proj.weight", (d, h * vd))
            add(p + "sa.out_proj.bias", (d,))
            add(p + "sa.rel_pos.weight", (h, pd, 2 * num_freqs))
            add(p + "sa.wmean.weights", (h * vd,))
            if k > 0:
                conv = p + "conv."
                add(conv + "in_proj.weight", (2 * d, d))
                add(conv + "in_proj.bias", (2 * d,))
                add(conv + "out_proj.weight", (d, d))
                add(conv + "out_proj.bias", (d,))
                add(conv + "dw.weight", (d, 1, k))
                add(conv + "wmean.weights", (d,))

    add("decoder.embedding.weight", (None, decoder_dim), required_flag=False)
    dec_conv2_k = int(rc.get("dec_conv2_k", 0))
    context = int(rc["context"])
    k1 = context - dec_conv2_k + 1 if dec_conv2_k > 1 else context
    add("decoder.conv.weight", (decoder_dim, 4, k1))
    if dec_conv2_k > 1:
        add("decoder.conv2_dw.weight", (decoder_dim, 1, dec_conv2_k))
        add("decoder.conv2_dw.bias", (decoder_dim,))
        add("decoder.conv2_in.weight", (decoder_dim, decoder_dim))
        add("decoder.conv2_in.bias", (decoder_dim,))
        add("decoder.conv2_out.weight", (decoder_dim, decoder_dim // 2))
        add("decoder.conv2_gate.g", SCALAR)
    # optional LSTM (should be absent in zapformer, tolerated if present)
    shapes["decoder.lstm.weight_ih_l0"] = (4 * decoder_dim, decoder_dim)
    shapes["decoder.lstm.weight_hh_l0"] = (4 * decoder_dim, decoder_dim)
    shapes["decoder.lstm.bias_ih_l0"] = (4 * decoder_dim,)
    shapes["decoder.lstm.bias_hh_l0"] = (4 * decoder_dim,)
    shapes["decoder.lstm_gate_m.g"] = SCALAR
    shapes["decoder.lstm_proj.weight"] = (decoder_dim, decoder_dim)

    add("joiner.encoder_proj.weight", (decoder_dim, max(arrays["encoder_dim"])))
    add("joiner.encoder_proj.bias", (decoder_dim,))
    add("joiner.decoder_proj.weight", (decoder_dim, decoder_dim))
    add("joiner.decoder_proj.bias", (decoder_dim,))
    add("joiner.output_linear.weight", (None, decoder_dim), required_flag=False)
    add("joiner.output_linear.bias", (None,), required_flag=False)
    shapes["joiner.duration_linear.weight"] = (5, decoder_dim)
    shapes["joiner.duration_linear.bias"] = (5,)
    return shapes, required, num_freqs


def validate_pack(
    pack: str,
    entry: dict,
    config: dict,
    tokens_all: list[str],
    header: dict,
    weight_path: Path | None = None,
    own: dict | None = None,
):
    """Validate config/tokens/weight header and return metadata plan."""
    arch = config["architecture"]
    if arch != entry["architecture"]:
        raise ValueError(f"architecture mismatch: config={arch} manifest={entry['architecture']}")
    if arch not in ("zipformer", "zapformer"):
        raise ValueError(f"unsupported architecture {arch}")
    rc = config["runtime_config"]
    tc = config["text_config"]
    n_stacks = int(rc["n_stacks"])
    n_langs = int(rc["n_langs"])
    languages = [tc[f"lang.{i}"] for i in range(n_langs)]
    if len(languages) != n_langs or any(not isinstance(x, str) for x in languages):
        raise ValueError("bad language list")
    # Per-language own-character strings for the Zapformer exclusive-character
    # token mask. Match A's reference allowed_mask semantics: exact config tag
    # lookup in own.json, empty string when the tag is absent.
    own = own or {}
    own_rows = []
    for lang in languages:
        chars = own.get(lang, "")
        if not isinstance(chars, str):
            raise ValueError(f"own.json entry for {lang!r} is not a string")
        own_rows.append(chars)

    if tokens_all[:4] != ["<blk>", "<sos/eos>", "<unk>", "\u2581"]:
        raise ValueError(f"unexpected tokens[:4]: {tokens_all[:4]}")
    if len(tokens_all) <= 12 or tokens_all[12] != '"':
        raise ValueError("tokens[12] must be EOU marker '\"'")

    active_vocab = len(tokens_all) - sum(t == "<unused>" for t in tokens_all)
    dead_expected = len(tokens_all) - active_vocab
    if dead_expected and tokens_all[active_vocab:] != ["<unused>"] * dead_expected:
        raise ValueError("non-trailing <unused> token entries")
    tokens = tokens_all[:active_vocab]

    shared = int(rc["shared"])
    lang_size = int(rc["lang_size"])
    if "vocab" in rc:
        runtime_vocab = int(rc["vocab"])
    else:
        runtime_vocab = shared + (n_langs * lang_size if lang_size else 0)
    if runtime_vocab != len(tokens_all):
        raise ValueError(
            f"runtime vocab {runtime_vocab} != tokens.json length {len(tokens_all)}"
        )
    dead_vocab = runtime_vocab - active_vocab
    if dead_vocab != dead_expected:
        raise ValueError(f"dead vocab mismatch {dead_vocab} != {dead_expected}")
    if lang_size == 0:
        if active_vocab != shared:
            raise ValueError(f"shared-only pack: active vocab {active_vocab} != shared {shared}")
        active_lang_blocks = 0
    else:
        if active_vocab < shared or (active_vocab - shared) % lang_size != 0:
            raise ValueError(
                f"active vocab {active_vocab} incompatible with shared={shared} lang_size={lang_size}"
            )
        active_lang_blocks = (active_vocab - shared) // lang_size
        if active_lang_blocks < 1:
            raise ValueError("no active language blocks")
        if active_lang_blocks != n_langs:
            # alias / shared-block layout: upstream v5tok has one real block at block 0
            if active_lang_blocks != 1:
                raise ValueError(
                    f"unsupported partial active language blocks {active_lang_blocks}/{n_langs}"
                )

    arrays: dict[str, list[int]] = {}
    for base in STACK_KEYS:
        vals = []
        for i in range(n_stacks):
            key = f"{base}.{i}"
            if key in rc:
                vals.append(int(rc[key]))
            elif base in rc:
                vals.append(int(rc[base]))
            else:
                vals.append(None)
        arrays[base] = vals
    if arch == "zipformer":
        for base in STACK_KEYS:
            if any(v is None for v in arrays[base]):
                raise ValueError(f"missing zipformer stack field {base}")

    # Header tensors mapped to canonical names; skip skips.
    source_keys = sorted(k for k in header if k != "__metadata__")
    for k in source_keys:
        if header[k].get("dtype") != "F32":
            raise ValueError(f"unsupported source dtype {header[k].get('dtype')} for {k}")
    mapping: dict[str, str] = {}
    skipped: list[str] = []
    for k in source_keys:
        name = tensor_name(k)
        if name is None:
            skipped.append(k)
            continue
        if not name.isascii():
            raise ValueError(f"non-ASCII tensor name: {name}")
        if len(name.encode("utf-8")) > 63:
            raise ValueError(f"tensor name too long ({len(name)}): {name}")
        if name in mapping.values():
            raise ValueError(f"tensor name collision: {name}")
        mapping[k] = name
    canonical_shapes = {mapping[k]: tuple(header[k]["shape"]) for k in mapping}
    raw_vocab_rows = int(canonical_shapes["decoder.embedding.weight"][0])
    for vocab_name in ("joiner.output_linear.weight", "joiner.output_linear.bias"):
        if int(canonical_shapes[vocab_name][0]) != raw_vocab_rows:
            raise ValueError(
                f"weight vocab row mismatch: decoder.embedding={raw_vocab_rows} "
                f"{vocab_name}={canonical_shapes[vocab_name][0]}"
            )
    trimmed_vocab_rows = 0
    keep_rows: list[int] | None = None
    dropped_blocks: list[int] = []
    block_joiner_rms: list[float] = []
    vocab_remap: dict | None = None
    if raw_vocab_rows != active_vocab:
        # uz: original training checkpoint has 5 token blocks (en, ru, uz,
        # uz_mix, uz_cyrillic) while config/tokens.json reflect the runtime
        # export with the ru block dropped (4 blocks, 4128 rows). The dead
        # block has a ~10x lower joiner-output RMS than the live blocks.
        # Match A's reference adapter: detect the low-energy block(s), drop
        # them from the decoder/output rows, remap the remaining rows in
        # order, and drop the corresponding rows from lang_embed/lang_dec
        # (shifting later rows down and zero-padding the tail).
        if weight_path is None:
            raise ValueError(
                f"weight vocab rows {raw_vocab_rows} != active token vocab {active_vocab}"
            )
        if (
            raw_vocab_rows > active_vocab
            and lang_size > 0
            and (raw_vocab_rows - active_vocab) % lang_size == 0
        ):
            trimmed_vocab_rows = raw_vocab_rows - active_vocab
            n_extra = trimmed_vocab_rows // lang_size
            if (raw_vocab_rows - shared) % lang_size != 0:
                raise ValueError("raw vocab rows incompatible with shared/lang_size")
            n_blocks = (raw_vocab_rows - shared) // lang_size
            if n_extra <= 0 or n_extra >= n_blocks:
                raise ValueError("bad extra block count")
            with safe_open(str(weight_path), framework="numpy") as wf:
                jw = wf.get_tensor("joiner.output_linear.weight").astype(np.float64)
            for k in range(n_blocks):
                sl = jw[shared + k * lang_size : shared + (k + 1) * lang_size]
                block_joiner_rms.append(float(np.sqrt(np.mean(sl * sl))))
            ranked = sorted(range(n_blocks), key=lambda k: block_joiner_rms[k])
            dropped_blocks = sorted(ranked[:n_extra])
            kept_rms = [block_joiner_rms[k] for k in range(n_blocks) if k not in dropped_blocks]
            dropped_rms = max(block_joiner_rms[k] for k in dropped_blocks)
            if dropped_rms >= 0.5 * min(kept_rms):
                raise ValueError(
                    f"cannot identify dropped token block(s) by joiner RMS: "
                    f"{block_joiner_rms} dropped={dropped_blocks}"
                )
            keep_rows = list(range(shared)) + [
                shared + k * lang_size + i
                for k in range(n_blocks)
                if k not in dropped_blocks
                for i in range(lang_size)
            ]
            if len(keep_rows) != active_vocab:
                raise ValueError(
                    f"vocab remap keep_rows={len(keep_rows)} != active_vocab={active_vocab}"
                )
            if active_lang_blocks != n_blocks - n_extra:
                raise ValueError("active_lang_blocks inconsistent with remap")
            vocab_remap = {
                "weight_vocab": raw_vocab_rows,
                "token_vocab": active_vocab,
                "dropped_blocks": dropped_blocks,
                "block_joiner_rms": [round(v, 6) for v in block_joiner_rms],
            }
        else:
            raise ValueError(
                f"weight vocab rows {raw_vocab_rows} != active token vocab {active_vocab} "
                "(unsupported mismatch)"
            )

    if arch == "zipformer":
        shapes, required = _expected_shapes_zipformer(rc, arrays)
        num_freqs = None
        decoder_dim = int(rc["decoder_dim"])
        joiner_dim = int(rc["joiner_dim"])
        pos_dim = int(rc["pos_dim"])
        blank = int(rc["blank"])
    else:
        shapes, required, num_freqs = _expected_shapes_zapformer(rc, arrays, header)
        # derive decoder_dim / joiner_dim from weights
        dec_emb_shape = canonical_shapes["decoder.embedding.weight"]
        joiner_out_shape = canonical_shapes["joiner.output_linear.weight"]
        decoder_dim = int(dec_emb_shape[1])
        if decoder_dim != 512:
            raise ValueError(f"unexpected zapformer decoder_dim {decoder_dim}")
        joiner_dim = int(joiner_out_shape[1])
        if joiner_dim != 512:
            raise ValueError(f"unexpected zapformer joiner_dim {joiner_dim}")
        pos_dim = 2 * int(num_freqs)
        blank = 0

    # shape validation
    missing = sorted(required - set(canonical_shapes))
    if missing:
        raise ValueError(f"missing required tensors ({len(missing)}): {missing[:10]}")
    unexpected = sorted(set(canonical_shapes) - set(shapes))
    if unexpected:
        raise ValueError(f"unexpected tensors ({len(unexpected)}): {unexpected[:10]}")
    for name, got in canonical_shapes.items():
        want = shapes[name]
        if want == SCALAR:
            if got not in ((), (1,)):
                raise ValueError(f"{name}: expected scalar shape, got {got}")
        elif want[0] is None:
            if len(got) != len(want) or got[1:] != want[1:]:
                raise ValueError(f"{name}: shape {got} incompatible with {want}")
        elif name in ("decoder.embedding.weight", "joiner.output_linear.weight"):
            continue
        else:
            if got != want:
                raise ValueError(f"{name}: shape {got} != expected {want}")
    # vocab rows checks (raw checkpoint rows; trimmed rows removed at write)
    if canonical_shapes["decoder.embedding.weight"][0] != raw_vocab_rows:
        raise ValueError("decoder.embedding rows != checkpoint vocab rows")
    if canonical_shapes["joiner.output_linear.weight"][0] != raw_vocab_rows:
        raise ValueError("joiner.output_linear weight rows != checkpoint vocab rows")
    if canonical_shapes["joiner.output_linear.bias"][0] != raw_vocab_rows:
        raise ValueError("joiner.output_linear.bias length != checkpoint vocab rows")
    # optional pairing checks
    for a, b in (
        ("decoder.lstm.weight_ih_l0", "decoder.lstm.weight_hh_l0"),
        ("decoder.lstm.bias_ih_l0", "decoder.lstm.bias_hh_l0"),
        ("joiner.duration_linear.weight", "joiner.duration_linear.bias"),
    ):
        if (a in canonical_shapes) != (b in canonical_shapes):
            raise ValueError(f"partial optional tensor pair {a}/{b}")
    if arch == "zipformer" and "decoder.lstm.weight_ih_l0" in canonical_shapes:
        for extra in ("decoder.lstm_gate_m.g", "decoder.lstm_proj.weight"):
            if extra not in canonical_shapes:
                raise ValueError(f"lstm present but missing {extra}")

    scalars: dict[str, int] = {}
    for key, value in rc.items():
        if "." in key:
            continue
        if key == "arch":
            scalars["runtime_arch"] = int(value)
        elif key == "vocab":
            scalars["runtime_vocab"] = int(value)
        else:
            scalars[key] = int(value)
    scalars["vocab"] = int(active_vocab)
    scalars["runtime_vocab"] = int(runtime_vocab)
    scalars["dead_vocab"] = int(dead_vocab)
    scalars["active_lang_blocks"] = int(active_lang_blocks)
    scalars["checkpoint_vocab_rows"] = int(raw_vocab_rows)
    scalars["trimmed_vocab_rows"] = int(trimmed_vocab_rows)
    scalars["dropped_vocab_blocks"] = int(len(dropped_blocks))
    scalars["decoder_dim"] = int(decoder_dim)
    scalars["joiner_dim"] = int(joiner_dim)
    scalars["pos_dim"] = int(pos_dim)
    scalars["blank"] = int(blank)
    scalars["n_stacks"] = int(n_stacks)
    scalars["n_langs"] = int(n_langs)
    scalars["shared"] = int(shared)
    scalars["lang_size"] = int(lang_size)
    if arch == "zapformer":
        scalars["num_freqs"] = int(num_freqs)
    for k, v in scalars.items():
        if v < 0 or v > 0xFFFFFFFF:
            raise ValueError(f"scalar stt.tinyasr.{k}={v} out of uint32 range")

    has_duration_head = "joiner.duration_linear.weight" in canonical_shapes
    flags = {
        "has_lang_dec": "lang_dec.weight" in canonical_shapes,
        "has_lstm": "decoder.lstm.weight_ih_l0" in canonical_shapes,
        "has_duration_head": has_duration_head,
        "tdt": has_duration_head,
        "has_decoder_conv2": "decoder.conv2_dw.weight" in canonical_shapes,
    }
    return {
        "arch": arch,
        "languages": languages,
        "own_rows": own_rows,
        "tokens": tokens,
        "token_types": token_types(tokens),
        "scalars": scalars,
        "arrays": {base: [int(x) for x in arrays[base]] for base in STACK_KEYS},
        "flags": flags,
        "mapping": mapping,
        "skipped": skipped,
        "canonical_shapes": canonical_shapes,
        "max_name_len": max(len(n.encode()) for n in mapping.values()),
        "active_vocab": active_vocab,
        "runtime_vocab": runtime_vocab,
        "dead_vocab": dead_vocab,
        "active_lang_blocks": active_lang_blocks,
        "checkpoint_vocab_rows": raw_vocab_rows,
        "trimmed_vocab_rows": trimmed_vocab_rows,
        "keep_rows": keep_rows,
        "dropped_blocks": dropped_blocks,
        "vocab_remap": vocab_remap,
        "decoder_dim": decoder_dim,
        "joiner_dim": joiner_dim,
        "num_freqs": num_freqs,
    }


# ---------------------------------------------------------------------------
# metadata + tensor writing
# ---------------------------------------------------------------------------


def write_metadata(writer, pack: str, variant: str, plan: dict) -> list[str]:
    arch = plan["arch"]
    add_general_identity(
        writer,
        name=f"TinyASR {pack}",
        basename="tinyasr",
        languages=plan["languages"],
        organization="TelegramMessenger",
        license="apache-2.0",
        repo_url=f"https://huggingface.co/{REPO}",
        file_type=LlamaFileType.ALL_F32,
    )
    writer.add_string("stt.variant", variant)
    writer.add_bool("stt.capability.streaming", True)
    writer.add_bool("stt.capability.timestamps", False)
    writer.add_bool("stt.capability.word_timestamps", False)

    # Lhotse Fbank(FbankConfig(num_mel_bins=80)) defaults, both arch datamodules.
    frontend = (
        ("sample_rate", 16000, "uint32"),
        ("num_mels", 80, "uint32"),
        ("hop_length", 160, "uint32"),
        ("n_fft", 512, "uint32"),
        ("win_length", 400, "uint32"),
        ("window", "povey", "string"),
        ("normalize", "none", "string"),
        ("pre_emphasis", 0.97, "float32"),
        ("dither", 0.0, "float32"),
    )
    for key, value, kind in frontend:
        if kind == "uint32":
            writer.add_uint32(f"stt.frontend.{key}", value)
        elif kind == "string":
            writer.add_string(f"stt.frontend.{key}", value)
        else:
            writer.add_float32(f"stt.frontend.{key}", value)

    writer.add_string("stt.tinyasr.arch", arch)
    for key in sorted(plan["scalars"]):
        writer.add_uint32(f"stt.tinyasr.{key}", plan["scalars"][key])
    for base in STACK_KEYS:
        writer.add_array(f"stt.tinyasr.{base}", plan["arrays"][base])
    for key in sorted(plan["flags"]):
        writer.add_bool(f"stt.tinyasr.{key}", bool(plan["flags"][key]))
    for i, chars in enumerate(plan["own_rows"]):
        key = f"stt.tinyasr.own.{i}"
        if chars:
            writer.add_string(key, chars)
        else:
            # gguf.GGUFWriter.add_string silently drops empty strings; write
            # the empty-string KV directly so every row has an own.<i> key.
            writer.kv_data[0][key] = GGUFValue(value="", type=GGUFValueType.STRING)

    writer.add_string("tokenizer.ggml.model", "bpe")
    writer.add_array("tokenizer.ggml.tokens", plan["tokens"])
    writer.add_array("tokenizer.ggml.token_type", plan["token_types"])
    writer.add_uint32("tokenizer.ggml.blank_token_id", 0)
    writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.unknown_token_id", 2)
    return []


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def load_pack_inputs(
    pack: str,
    snapshot_root: Path,
    checkpoints_dir: Path | None,
    weights_override: Path | None,
    remote_repo: str | None,
) -> tuple[dict, dict, list, Path, dict]:
    manifest_path = snapshot_root / "checkpoints" / "manifest.json"
    if remote_repo is not None and not manifest_path.exists():
        snap = download_snapshot(
            remote_repo,
            REVISION,
            allow_patterns=["checkpoints/manifest.json", "REVISION"],
        )
        snapshot_root = Path(snap)
        manifest_path = snapshot_root / "checkpoints" / "manifest.json"
    rev_path = snapshot_root / "REVISION"
    if rev_path.exists():
        rev = rev_path.read_text(encoding="utf-8").strip()
        if rev != REVISION:
            raise ValueError(f"snapshot REVISION {rev!r} != pinned {REVISION}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [
        e
        for e in manifest
        if e.get("architecture") in ("zipformer", "zapformer")
        and e["model"].removesuffix(".tzf.gz") == pack
    ]
    if len(entries) != 1:
        raise ValueError(f"pack {pack} not uniquely present in manifest")
    entry = entries[0]

    pack_dir = snapshot_root / "checkpoints" / "float32" / pack
    config_path = pack_dir / "config.json"
    tokens_path = pack_dir / "tokens.json"
    if remote_repo is not None and not (config_path.exists() and tokens_path.exists()):
        snap = download_snapshot(
            remote_repo,
            REVISION,
            allow_patterns=[
                f"checkpoints/float32/{pack}/config.json",
                f"checkpoints/float32/{pack}/tokens.json",
                f"checkpoints/float32/{pack}/tokenizer/own.json",
            ],
        )
        snapshot_root = Path(snap)
        pack_dir = snapshot_root / "checkpoints" / "float32" / pack
        config_path = pack_dir / "config.json"
        tokens_path = pack_dir / "tokens.json"

    rel_checkpoint = entry["checkpoint"]
    weight_path: Path | None = None
    candidates: list[Path] = []
    if weights_override is not None:
        candidates.append(weights_override)
    candidates.append(snapshot_root / rel_checkpoint)
    if checkpoints_dir is not None:
        candidates.append(checkpoints_dir / f"{pack}.safetensors")
        candidates.append(checkpoints_dir / Path(rel_checkpoint).name)
    env_dir = os.environ.get("TRANSCRIBE_TINYASR_CHECKPOINTS_DIR")
    if env_dir:
        d = Path(env_dir)
        candidates.append(d / f"{pack}.safetensors")
        candidates.append(d / Path(rel_checkpoint).name)
    seen = set()
    for c in candidates:
        c = c.expanduser()
        if c in seen:
            continue
        seen.add(c)
        if c.is_file():
            weight_path = c
            break
    if weight_path is None and remote_repo is not None:
        snap = download_snapshot(remote_repo, REVISION, allow_patterns=[rel_checkpoint])
        snapshot_root = Path(snap)
        cand = snapshot_root / rel_checkpoint
        if cand.is_file():
            weight_path = cand
    if weight_path is None:
        raise FileNotFoundError(
            f"{pack}: checkpoint not found. Looked at: {[str(x) for x in candidates]}. "
            "Pass --checkpoints-dir with <pack>.safetensors or a full snapshot."
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    own_path = pack_dir / "tokenizer" / "own.json"
    own = json.loads(own_path.read_text(encoding="utf-8")) if own_path.exists() else {}
    header = read_safetensors_header(weight_path)
    source_hashes = {
        str(manifest_path.relative_to(snapshot_root)): sha256_file(manifest_path),
        str(config_path.relative_to(snapshot_root)): sha256_file(config_path),
        str(tokens_path.relative_to(snapshot_root)): sha256_file(tokens_path),
    }
    if own_path.exists():
        source_hashes[str(own_path.relative_to(snapshot_root))] = sha256_file(own_path)
    got_sha = sha256_file(weight_path)
    if got_sha != entry["sha256"]:
        raise ValueError(
            f"{pack}: checkpoint sha256 {got_sha} != manifest {entry['sha256']} ({weight_path})"
        )
    source_hashes[rel_checkpoint] = got_sha
    meta = {
        "entry": entry,
        "checkpoint_sha256": got_sha,
        "checkpoint_local_path": str(weight_path),
        "source_files": source_hashes,
        "manifest_sha256": source_hashes[str(manifest_path.relative_to(snapshot_root))],
    }
    return config, header, tokens, weight_path, meta, own


def convert_pack(
    pack: str,
    *,
    snapshot_root: Path,
    checkpoints_dir: Path | None,
    models_dir: Path,
    report_dir: Path,
    weights_override: Path | None,
    outfile_override: Path | None,
    remote_repo: str | None,
) -> dict:
    variant = f"tinyasr-{pack}"
    config, header, tokens_all, weight_path, source_meta, own = load_pack_inputs(
        pack, snapshot_root, checkpoints_dir, weights_override, remote_repo
    )
    entry = source_meta["entry"]
    plan = validate_pack(pack, entry, config, tokens_all, header, weight_path, own)

    output = (
        outfile_override.expanduser()
        if outfile_override is not None
        else models_dir.expanduser() / variant / f"{variant}-{REFDTYPE}.gguf"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    writer = gguf_writer(str(output), "tinyasr")
    write_metadata(writer, pack, variant, plan)

    count = 0
    with safe_open(str(weight_path), framework="numpy") as weights:
        src_keys = sorted(weights.keys())
        for key in src_keys:
            if key.startswith(SKIP_PREFIXES):
                continue
            name = plan["mapping"][key]
            arr = weights.get_tensor(key)
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            if plan["keep_rows"] is not None and name in (
                "decoder.embedding.weight",
                "joiner.output_linear.weight",
                "joiner.output_linear.bias",
            ):
                if arr.shape[0] != plan["checkpoint_vocab_rows"]:
                    raise ValueError(f"{key}: unexpected vocab rows {arr.shape[0]}")
                arr = np.ascontiguousarray(arr[np.asarray(plan["keep_rows"], dtype=np.int64)])
            elif plan["dropped_blocks"] and name in ("lang_embed.weight", "lang_dec.weight"):
                keep_lang = [
                    i for i in range(arr.shape[0]) if i not in plan["dropped_blocks"]
                ]
                new = np.zeros_like(arr)
                new[: len(keep_lang)] = arr[keep_lang]
                arr = np.ascontiguousarray(new)
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite tensor {key}")
            dtype = reference_dtype_for(name, GGMLQuantizationType.F32)
            data, raw_dtype = encode_for_gguf(arr, dtype)
            writer.add_tensor(name, data, raw_dtype=raw_dtype)
            count += 1
        if count != len(plan["mapping"]):
            raise ValueError(f"wrote {count} tensors, expected {len(plan['mapping'])}")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    gguf_sha = sha256_file(output)
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    report = {
        "family": "tinyasr",
        "variant": variant,
        "architecture": plan["arch"],
        "refdtype": REFDTYPE,
        "gguf_path": str(output),
        "gguf_bytes": output.stat().st_size,
        "gguf_sha256": gguf_sha,
        "tensor_count": count,
        "skipped": plan["skipped"],
        "skipped_count": len(plan["skipped"]),
        "max_tensor_name_len": plan["max_name_len"],
        "languages": plan["languages"],
        "own_rows": plan["own_rows"],
        "active_vocab": plan["active_vocab"],
        "runtime_vocab": plan["runtime_vocab"],
        "dead_vocab": plan["dead_vocab"],
        "active_lang_blocks": plan["active_lang_blocks"],
        "checkpoint_vocab_rows": plan["checkpoint_vocab_rows"],
        "trimmed_vocab_rows": plan["trimmed_vocab_rows"],
        "vocab_remap": plan["vocab_remap"],
        "flags": plan["flags"],
        "metadata_scalars": plan["scalars"],
        "metadata_arrays": plan["arrays"],
        "source_hf_repo": REPO,
        "source_hf_revision": REVISION,
        "source_checkpoint": entry["checkpoint"],
        "source_checkpoint_origin": entry.get("weight_origin"),
        "source_checkpoint_sha256": source_meta["checkpoint_sha256"],
        "source_checkpoint_local_path": source_meta["checkpoint_local_path"],
        "manifest_sha256": source_meta["manifest_sha256"],
        "manifest_hash_verified": True,
        "source_files": source_meta["source_files"],
        "converter_script": "scripts/convert-tinyasr.py",
        "converter_sha256": sha256_file(Path(__file__).resolve()),
        "converter_commit": git.stdout.strip() or None,
        "command": sys.argv,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{variant}-{REFDTYPE}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{variant}: {plan['arch']} tensors={count} skipped={len(plan['skipped'])} "
        f"bytes={report['gguf_bytes']} max_name={plan['max_name_len']} "
        f"vocab={plan['active_vocab']}/{plan['runtime_vocab']} flags={plan['flags']} "
        f"sha256={gguf_sha}",
        flush=True,
    )
    print(f"  gguf: {output}", flush=True)
    print(f"  report: {report_path}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert TinyASR ASR packs to F32 GGUF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model_pos",
        nargs="?",
        default=None,
        help=f"HF repo id or local snapshot root ({REPO})",
    )
    parser.add_argument("--model", dest="model_opt", default=None, help="HF repo id or local snapshot root")
    parser.add_argument("--snapshot", dest="snapshot_opt", default=None, help="local TinyASR snapshot root")
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="variant (tinyasr-<pack>) or pack name; repeatable/comma-separated",
    )
    parser.add_argument("--pack", action="append", default=[], help="pack alias for --variant")
    parser.add_argument("--all", action="store_true", help="convert all 38 ASR packs")
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="directory holding <pack>.safetensors (or env TRANSCRIBE_TINYASR_CHECKPOINTS_DIR)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "models",
        help="output root; writes <models-dir>/<variant>/<variant>-F32.gguf (default: repo models/)",
    )
    parser.add_argument("--outfile", type=Path, default=None, help="explicit output GGUF path (one variant only)")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPO_ROOT / REPORT_REL,
        help="conversion report directory",
    )
    parser.add_argument("--weights", type=Path, default=None, help="explicit checkpoint path (one variant only)")
    parser.add_argument("--repo-id", default=None, help="HF repo id override for provenance (default pinned REPO)")
    args = parser.parse_args(argv)

    model_arg = args.snapshot_opt or args.model_opt or args.model_pos or os.environ.get(
        "TRANSCRIBE_TINYASR_SNAPSHOT"
    )
    remote_repo: str | None = None
    if model_arg is None:
        model_arg = args.repo_id or REPO
    model_path = Path(model_arg).expanduser()
    if model_path.is_dir():
        snapshot_root = model_path.resolve()
    elif looks_like_repo_id(model_arg):
        if args.repo_id and model_arg != args.repo_id:
            remote_repo = model_arg
        else:
            remote_repo = model_arg
        snapshot_root = Path(".")  # filled by loader
    else:
        parser.error(f"snapshot/repo not found: {model_arg}")

    manifest_pack_list: list[str] | None = None
    if args.all:
        manifest_path = (
            snapshot_root / "checkpoints" / "manifest.json"
            if remote_repo is None
            else download_snapshot(remote_repo, REVISION, allow_patterns=["checkpoints/manifest.json"])
        )
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        manifest_pack_list = sorted(
            e["model"].removesuffix(".tzf.gz")
            for e in manifest
            if e.get("architecture") in ("zipformer", "zapformer")
        )

    requested = []
    for raw in args.variant + args.pack:
        for piece in raw.split(","):
            if piece.strip():
                requested.append(normalize_variant(piece))
    if args.all:
        variants = [f"tinyasr-{p}" for p in manifest_pack_list]
        if requested:
            extra = set(requested) - set(variants)
            if extra:
                parser.error(f"unknown variant(s): {sorted(extra)}")
    else:
        if not requested:
            parser.error("provide --variant tinyasr-<pack>, --pack <pack>, or --all")
        variants = requested

    if args.outfile is not None and len(variants) != 1:
        parser.error("--outfile requires exactly one variant")
    if args.weights is not None and len(variants) != 1:
        parser.error("--weights requires exactly one variant")

    failures: list[tuple[str, str]] = []
    for variant in variants:
        pack = pack_from_variant(variant)
        try:
            convert_pack(
                pack,
                snapshot_root=snapshot_root,
                checkpoints_dir=args.checkpoints_dir,
                models_dir=args.models_dir,
                report_dir=args.report_dir,
                weights_override=args.weights,
                outfile_override=args.outfile,
                remote_repo=remote_repo,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append((variant, str(exc)))
            print(f"ERROR {variant}: {exc}", file=sys.stderr, flush=True)
            if not args.all:
                raise
    if failures:
        print(f"{len(failures)} variant(s) failed:", file=sys.stderr)
        for v, e in failures:
            print(f"  {v}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
