#!/usr/bin/env python3
"""convert-tinylid.py - convert TinyASR's TinyLID spoken-language model
(`models/tinylid.bin.gz`) into the F32 reference GGUF of the `tinylid` family.

TinyLID is a Whisper-tiny encoder (4 layers, d=384) with attention pooling and
a linear head over its language labels, stored as a TLID v1 binary with
4-bit-grouped weights. The converter dequantizes every tensor to F32; block
quantization belongs to tools/transcribe-quantize.

Usage:

    uv run --project scripts/envs/tinyasr scripts/convert-tinylid.py \
      /path/to/tinylid.bin --variant tinylid

    uv run --project scripts/envs/tinyasr scripts/convert-tinylid.py \
      TelegramMessenger/TinyASR --variant tinylid
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, LlamaFileType
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.gguf_common import (  # noqa: E402
    add_general_identity,
    encode_for_gguf,
    gguf_writer,
    slug_from_repo_id,
)

DEFAULT_REPO = "TelegramMessenger/TinyASR"
DEFAULT_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
DEFAULT_VARIANT = "tinylid"
ARCH = "tinylid"
MODEL_FILE = "models/tinylid.bin.gz"

N_FFT = 400
HOP = 160
WIN = 400
N_BINS = N_FFT // 2 + 1
SAMPLE_RATE = 16000
LOG_FLOOR = 1e-10
MAX_POSITIONS = 1500

# TinyLID codes that users / other models spell differently.
LABEL_ALIASES = ["ckb=ku-Sorani", "kmr=ku-Kurmanji", "nb=no", "fil=tl", "iw=he"]


class Reader:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            raise ValueError("tinylid file truncated")
        out = self.buf[self.pos:end]
        self.pos = end
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return int.from_bytes(self.take(4), "little")

    def f32s(self, n: int) -> np.ndarray:
        return np.frombuffer(self.take(n * 4), dtype="<f4").astype(np.float32)

    def mat(self, rows: int, cols: int) -> np.ndarray:
        kind = self.u8()
        r = self.u32()
        c = self.u32()
        if (r, c) != (rows, cols):
            raise ValueError(f"unexpected tensor shape {(r, c)}, expected {(rows, cols)}")
        n = rows * cols
        if kind == 0:
            data = self.f32s(n)
        elif kind == 1:
            group = self.u32()
            if group == 0 or n % group != 0 or n % 2 != 0:
                raise ValueError("bad quantization group")
            scales = np.frombuffer(self.take(n // group * 2), dtype="<f2").astype(np.float32)
            packed = np.frombuffer(self.take(n // 2), dtype=np.uint8)
            lo = (packed & 15).astype(np.int16) - 8
            hi = (packed >> 4).astype(np.int16) - 8
            q = np.empty(n, dtype=np.int16)
            q[0::2] = lo
            q[1::2] = hi
            data = (q.astype(np.float32) * np.repeat(scales, group)).astype(np.float32)
        else:
            raise ValueError(f"unknown tensor kind {kind}")
        return data.reshape(rows, cols)

    def vec(self, n: int) -> np.ndarray:
        return self.mat(n, 1).reshape(n)


def renamed(code: str) -> str:
    return {"ckb": "ku-Sorani", "kmr": "ku-Kurmanji"}.get(code, code)


def parse_tlid(buf: bytes) -> dict:
    r = Reader(buf)
    if r.take(4) != b"TLID" or r.u32() != 1:
        raise ValueError("not a tinylid v1 model file")
    n_mels, d, heads, n_layers, n_langs = (r.u32() for _ in range(5))
    if heads == 0 or d % heads != 0 or d % 2 != 0 or n_layers > 64 or n_langs > 4096:
        raise ValueError("bad model header")
    ffn = [r.u32() for _ in range(n_layers)]
    langs = []
    for _ in range(n_langs):
        raw = r.take(r.u8()).decode("utf-8")
        code = raw.split("\x00", 1)[0]
        langs.append(renamed(code))
    mel_filters = r.f32s(n_mels * N_BINS).reshape(n_mels, N_BINS)

    # Linear weights over the upstream im2col columns [in*3 + tap] reshape to
    # PyTorch conv layout [OC, IC, K] (ggml ne = [K, IC, OC]).
    conv1_w = r.mat(d, n_mels * 3).reshape(d, n_mels, 3)
    conv1_b = r.vec(d)
    conv2_w = r.mat(d, d * 3).reshape(d, d, 3)
    conv2_b = r.vec(d)

    layers = []
    q_scale = 1.0 / float(np.sqrt(d // heads))
    for _ in range(n_layers):
        ln1_w, ln1_b = r.vec(d), r.vec(d)
        q_w = r.mat(d, d)
        q_b = r.vec(d)
        k_w = r.mat(d, d)
        v_w = r.mat(d, d)
        v_b = r.vec(d)
        qkv_w = np.concatenate([q_w * q_scale, k_w, v_w], axis=0)
        qkv_b = np.concatenate([q_b * q_scale, np.zeros(d, np.float32), v_b])
        o_w, o_b = r.mat(d, d), r.vec(d)
        ln2_w, ln2_b = r.vec(d), r.vec(d)
        f = ffn[len(layers)]
        fc1_w, fc1_b = r.mat(f, d), r.vec(f)
        fc2_w, fc2_b = r.mat(d, f), r.vec(d)
        layers.append({
            "ln1_w": ln1_w, "ln1_b": ln1_b,
            "qkv_w": qkv_w, "qkv_b": qkv_b,
            "o_w": o_w, "o_b": o_b,
            "ln2_w": ln2_w, "ln2_b": ln2_b,
            "fc1_w": fc1_w, "fc1_b": fc1_b,
            "fc2_w": fc2_w, "fc2_b": fc2_b,
        })

    ln_out_w, ln_out_b = r.vec(d), r.vec(d)
    pool_w = r.mat(1, d)
    pool_b = r.vec(1)
    norm_w, norm_b = r.vec(d), r.vec(d)
    head_w, head_b = r.mat(n_langs, d), r.vec(n_langs)
    if r.pos != len(buf):
        raise ValueError("trailing bytes in tinylid model file")
    return {
        "n_mels": n_mels, "d": d, "heads": heads, "n_layers": n_layers,
        "n_langs": n_langs, "ffn": ffn, "langs": langs,
        "mel_filters": mel_filters, "conv1_w": conv1_w, "conv1_b": conv1_b,
        "conv2_w": conv2_w, "conv2_b": conv2_b, "layers": layers,
        "ln_out_w": ln_out_w, "ln_out_b": ln_out_b,
        "pool_w": pool_w, "pool_b": pool_b,
        "norm_w": norm_w, "norm_b": norm_b,
        "head_w": head_w, "head_b": head_b,
    }


def resolve_model(model: str, revision: str) -> tuple[bytes, str, str]:
    local = Path(model).expanduser()
    if local.is_file():
        data = local.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        return data, "local:" + str(local), None
    path = Path(hf_hub_download(model, MODEL_FILE, revision=revision))
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data, f"https://huggingface.co/{model}", model


def convert(m: dict, out_path: Path, *, variant: str, repo_id: str | None,
            source: str, revision: str | None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf_writer(str(out_path), ARCH)
    codes = m["langs"]
    aliases = [a for a in LABEL_ALIASES if a.split("=", 1)[1] in codes]
    add_general_identity(
        writer,
        name="TinyLID" if repo_id is None else repo_id,
        basename=slug_from_repo_id(repo_id or "tinylid"),
        size_label="8M",
        file_type=int(LlamaFileType.ALL_F32),
        license="apache-2.0",
        license_name="Apache License 2.0",
        license_link="https://www.apache.org/licenses/LICENSE-2.0",
        author="TinyASR",
        organization="TelegramMessenger",
        repo_url="https://huggingface.co/TelegramMessenger/TinyASR",
        source_url=source,
        languages=codes,
        tags=["language-identification", "tinylid", "whisper-tiny", "tinyasr"],
        description=(
            "TinyLID spoken-language identification (Whisper-tiny encoder with "
            "attention pooling, 79 labels) from TelegramMessenger/TinyASR, "
            "converted to transcribe.cpp for the LANGID role."
        ),
    )
    if revision:
        writer.add_string("general.source.commit", revision)

    writer.add_string("stt.variant", variant)
    writer.add_string("stt.frontend.type", "mel")
    writer.add_uint32("stt.frontend.sample_rate", SAMPLE_RATE)
    writer.add_uint32("stt.frontend.n_fft", N_FFT)
    writer.add_uint32("stt.frontend.hop_length", HOP)
    writer.add_uint32("stt.frontend.win_length", WIN)
    writer.add_uint32("stt.frontend.num_mels", m["n_mels"])
    writer.add_string("stt.frontend.window", "hann_periodic")
    writer.add_string("stt.frontend.pad_mode", "reflect")
    writer.add_float32("stt.frontend.log_clamp_min", LOG_FLOOR)
    writer.add_float32("stt.frontend.top_db", 0.0)
    writer.add_string("stt.frontend.normalize", "per_utterance")

    writer.add_uint32("stt.tinylid.d_model", m["d"])
    writer.add_uint32("stt.tinylid.n_heads", m["heads"])
    writer.add_uint32("stt.tinylid.n_layers", m["n_layers"])
    writer.add_uint32("stt.tinylid.max_positions", MAX_POSITIONS)
    writer.add_array("stt.tinylid.ffn_dims", m["ffn"])

    writer.add_array("stt.langid.labels.codes", codes)
    writer.add_array("stt.langid.labels.names", codes)
    writer.add_array("stt.langid.labels.aliases", aliases)

    def add(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr.astype(np.float32))
        encoded, raw_dtype = encode_for_gguf(a, GGMLQuantizationType.F32)
        writer.add_tensor(name, encoded, raw_dtype=raw_dtype)

    add("frontend.mel_filterbank", m["mel_filters"])
    add("enc.conv.0.weight", m["conv1_w"])
    add("enc.conv.0.bias", m["conv1_b"])
    add("enc.conv.1.weight", m["conv2_w"])
    add("enc.conv.1.bias", m["conv2_b"])
    for i, l in enumerate(m["layers"]):
        p = f"enc.layers.{i}"
        add(f"{p}.norm1.weight", l["ln1_w"])
        add(f"{p}.norm1.bias", l["ln1_b"])
        add(f"{p}.qkv.weight", l["qkv_w"])
        add(f"{p}.qkv.bias", l["qkv_b"])
        add(f"{p}.o.weight", l["o_w"])
        add(f"{p}.o.bias", l["o_b"])
        add(f"{p}.norm2.weight", l["ln2_w"])
        add(f"{p}.norm2.bias", l["ln2_b"])
        add(f"{p}.fc1.weight", l["fc1_w"])
        add(f"{p}.fc1.bias", l["fc1_b"])
        add(f"{p}.fc2.weight", l["fc2_w"])
        add(f"{p}.fc2.bias", l["fc2_b"])
    add("enc.norm_out.weight", m["ln_out_w"])
    add("enc.norm_out.bias", m["ln_out_b"])
    add("enc.pool.weight", m["pool_w"])
    add("enc.pool.bias", m["pool_b"])
    add("enc.pool_norm.weight", m["norm_w"])
    add("enc.pool_norm.bias", m["norm_b"])
    add("enc.head.weight", m["head_w"])
    add("enc.head.bias", m["head_b"])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="?", default=DEFAULT_REPO,
                    help="TLID v1 file, .bin.gz, or Hugging Face repo id")
    ap.add_argument("--variant", default=DEFAULT_VARIANT)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    data, source, repo_id = resolve_model(args.model, args.revision)
    m = parse_tlid(data)
    out = args.out or Path("models") / args.variant / f"{args.variant}-F32.gguf"
    convert(m, out, variant=args.variant, repo_id=repo_id, source=source,
            revision=args.revision if repo_id else None)
    print(f"wrote {out} ({m['n_mels']} mels, d={m['d']}, {m['n_layers']} layers, "
          f"{m['n_langs']} labels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
