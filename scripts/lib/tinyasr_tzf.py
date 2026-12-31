"""Read the shipped TinyASR runtime INT4 ``.tzf[.gz]`` models and expand them
to the training-layout float32 tensors used by the converter and the reference
adapter.

The container (TZF3..TZF7: config map, text config strings, quantized/float32
tensors, tokenizer pieces) and the training-layout transform (Zapformer stack
projection unfolding, scalar parameter shape restoration, unused vocabulary
block removal) follow the Apache-2.0 ``TelegramMessenger/TinyASR`` snapshot
``train/model_io.py`` and ``train/dequantize.py --training-layout``.  No code
is taken from the ``dkaraush/tinyasr`` runtime.
"""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

import numpy as np

TRAINING_ONLY_PREFIXES = (
    "simple_am_proj.",
    "simple_lm_proj.",
    "ctc_output.",
    "attention_decoder.",
)
# EOU head weights are present in en-ru-uk and en-es-it-pt only; the runtime
# port does not implement the EOU head, so they are dropped explicitly.
UNSUPPORTED_PREFIXES = ("eou_head.",)
_SCALAR_SUFFIXES = {"ballast_frames", "ballast_rms", "eps", "g", "offset", "scale"}


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("truncated TZF model")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def number(self, fmt: str):
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.take(size))[0]

    def string(self) -> str:
        return self.take(self.number("H")).decode("utf-8")

    def align(self) -> None:
        self.take(-self.pos % 4)


def _unpack_codes(raw: bytes, bits: int) -> np.ndarray:
    if bits == 8:
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if bits != 4:
        raise ValueError(f"unsupported quantization: {bits} bits")
    packed = np.frombuffer(raw, dtype=np.uint8)
    codes = np.empty(len(packed) * 2, dtype=np.float32)
    codes[0::2] = (packed & 15).astype(np.float32) - 8
    codes[1::2] = (packed >> 4).astype(np.float32) - 8
    return codes


def read_tzf(path: Path | str):
    """Parse a TZF3..TZF7 runtime model.

    Returns ``(config, weights, storage)`` where ``config`` has ``format``,
    ``runtime_config``, ``text_config``, ``tokens`` and ``tensor_storage``;
    ``weights`` maps tensor names to float32 numpy arrays in runtime layout.
    """
    path = Path(path)
    data = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    r = _Reader(data)
    magic = r.take(4).decode("ascii")
    if magic not in ("TZF3", "TZF4", "TZF5", "TZF6", "TZF7"):
        raise ValueError(f"unsupported TZF format: {magic!r}")

    runtime_config: dict[str, int] = {}
    for _ in range(r.number("I")):
        key = r.string()
        runtime_config[key] = r.number("i")
    text_config: dict[str, str] = {}
    for _ in range(r.number("I")):
        key = r.string()
        text_config[key] = r.string()

    weights: dict[str, np.ndarray] = {}
    storage: dict[str, dict] = {}
    for _ in range(r.number("I")):
        key = r.string()
        kind, ndim = r.number("B"), r.number("B")
        shape = [r.number("I") for _ in range(ndim)]
        count = math.prod(shape)
        if key in weights or not all(shape):
            raise ValueError(f"invalid tensor: {key}")
        if kind == 0:
            r.align()
            arr = np.frombuffer(r.take(count * 4), dtype="<f4").copy().reshape(shape)
            storage[key] = {"kind": "float32"}
        elif kind == 1:
            bits, group, scale_bits = r.number("B"), r.number("I"), r.number("B")
            if not shape or bits not in (4, 8) or group < 1 or scale_bits not in (0, 1):
                raise ValueError(f"invalid quantization header: {key}")
            rows, cols = shape[0], math.prod(shape[1:])
            padded = (cols + group - 1) // group * group
            r.align()
            raw = r.take((rows * padded * bits + 7) // 8)
            r.align()
            scales = np.frombuffer(
                r.take(rows * padded // group * (2 if scale_bits else 4)),
                dtype="<f2" if scale_bits else "<f4",
            ).astype(np.float32)
            expanded = _unpack_codes(raw, bits)[: rows * padded].reshape(-1, group) * scales[:, None]
            arr = expanded.reshape(rows, padded)[:, :cols].copy().reshape(shape)
            storage[key] = {
                "kind": "quantized",
                "bits": bits,
                "group": group,
                "scale_type": "float16" if scale_bits else "float32",
            }
        else:
            raise ValueError(f"unknown tensor storage kind {kind} for {key}")
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite tensor: {key}")
        weights[key] = arr

    pieces = [r.string() for _ in range(r.number("I"))]
    if r.pos != len(data):
        raise ValueError("unexpected trailing bytes in TZF model")
    config = {
        "format": magic,
        "runtime_config": runtime_config,
        "text_config": text_config,
        "tokens": pieces,
        "tensor_storage": storage,
    }
    return config, weights, storage


def training_layout(config: dict, weights: dict[str, np.ndarray]):
    """Expand runtime-layout tensors to training layout and drop heads the
    runtime port deliberately does not implement.

    Mirrors upstream ``train/dequantize.py --training-layout`` and removes
    ``eou_head.*`` (unsupported EOU head) and training-only projections.
    Returns ``(weights, info)``; ``weights`` is modified in place.
    """
    dropped_unsupported = sorted(k for k in weights if k.startswith(UNSUPPORTED_PREFIXES))
    dropped_training = sorted(k for k in weights if k.startswith(TRAINING_ONLY_PREFIXES))
    for key in dropped_unsupported + dropped_training:
        del weights[key]

    transforms: list[str] = []
    if config["text_config"].get("arch") == "zapformer":
        for key, value in list(weights.items()):
            if key.startswith("encoder.encoders.") and key.endswith(".proj.weight"):
                weights[key] = (value / np.float32((value.shape[1] ** -0.5) / 0.3)).astype(np.float32)
        transforms.append("unfolded Zapformer stack projection scales")
    for key, value in list(weights.items()):
        if value.shape == (1,) and key.rsplit(".", 1)[-1] in _SCALAR_SUFFIXES:
            weights[key] = value.reshape(())
    transforms.append("restored scalar parameter shapes")

    cfg, tokens = config["runtime_config"], config["tokens"]
    size, shared = cfg.get("lang_size", 0), cfg["shared"]
    if size:
        keep = list(range(shared))
        for start in range(shared, len(tokens), size):
            if set(tokens[start : start + size]) != {"<unused>"}:
                keep.extend(range(start, min(start + size, len(tokens))))
        if len(keep) != len(tokens):
            for key in (
                "decoder.embedding.weight",
                "joiner.output_linear.weight",
                "joiner.output_linear.bias",
            ):
                if key in weights and weights[key].shape[0] == len(tokens):
                    weights[key] = weights[key][keep].copy()
            transforms.append("removed exporter-only unused vocabulary blocks")

    if dropped_unsupported:
        transforms.append("dropped unsupported eou_head tensors")
    if dropped_training:
        transforms.append("dropped training-only heads")

    info = {
        "format": config["format"],
        "transforms": transforms,
        "dropped_unsupported": dropped_unsupported,
        "dropped_training_only": dropped_training,
    }
    return weights, info


def pad_language_rows(weights: dict[str, np.ndarray], rows: int = 16) -> None:
    """Pad lang_embed/lang_dec tables with zero rows to ``rows`` entries.

    The training-layout expansion leaves only the active language rows (uz has
    4); the GGUF contract and the reference model use a fixed 16-row table.
    """
    for key in ("lang_embed.weight", "lang_dec.weight"):
        arr = weights.get(key)
        if arr is None or arr.shape[0] >= rows:
            continue
        padded = np.zeros((rows, arr.shape[1]), dtype=np.float32)
        padded[: arr.shape[0]] = arr
        weights[key] = padded
