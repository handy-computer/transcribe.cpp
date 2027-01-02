#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "gguf>=0.10",
#   "huggingface-hub",
#   "numpy",
# ]
# ///
"""Unit tests for convert-tinylid.py: TLID v1 parsing, int4 dequantization,
QKV fusion, label aliases, and GGUF metadata/tensor output.

Run standalone (exit-code driven):   uv run scripts/test_convert_tinylid.py
Or under pytest:                      pytest scripts/test_convert_tinylid.py
"""

from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gguf import GGUFReader

_SCRIPTS = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("convert_tinylid", _SCRIPTS / "convert-tinylid.py")
convert_tinylid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(convert_tinylid)

N_BINS = convert_tinylid.N_BINS


def _f32(values: np.ndarray) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


def _mat(values: np.ndarray, kind: int = 0) -> bytes:
    arr = np.asarray(values, dtype="<f4")
    rows, cols = arr.shape
    out = bytearray()
    out += bytes([kind])
    out += struct.pack("<II", rows, cols)
    if kind == 0:
        out += arr.astype("<f4").tobytes()
    elif kind == 1:
        n = rows * cols
        assert n % 2 == 0
        q = np.arange(n, dtype=np.int16).reshape(rows, cols) % 16 - 8
        out += struct.pack("<I", 2)  # group size
        out += np.full(n // 2, 0.5, dtype="<f2").tobytes()
        q_flat = q.reshape(-1)
        packed = (((q_flat[1::2] + 8) & 15) << 4) | ((q_flat[0::2] + 8) & 15)
        out += packed.astype(np.uint8).tobytes()
    else:
        raise ValueError(kind)
    return bytes(out)


def _vec(values: np.ndarray, kind: int = 0) -> bytes:
    return _mat(np.asarray(values, dtype="<f4").reshape(len(values), 1), kind=kind)


def _build_tlid(langs: list[str], *, quant_conv1: bool = False) -> tuple[bytes, dict]:
    n_mels, d, heads, n_layers = 2, 4, 2, 1
    n_langs = len(langs)
    ffn = 8
    out = bytearray(b"TLID")
    out += struct.pack("<I", 1)
    out += struct.pack("<IIIII", n_mels, d, heads, n_layers, n_langs)
    out += struct.pack("<I", ffn)
    for lang in langs:
        raw = lang.encode("utf-8")
        out += bytes([len(raw)]) + raw

    mel = np.arange(n_mels * N_BINS, dtype=np.float32).reshape(n_mels, N_BINS)
    out += _f32(mel)

    conv1 = (np.arange(d * n_mels * 3, dtype=np.float32).reshape(d, n_mels * 3) / 100.0)
    out += _mat(conv1, kind=1 if quant_conv1 else 0)
    conv1_b = np.arange(d, dtype=np.float32) / 10.0
    out += _vec(conv1_b)
    conv2 = np.arange(d * d * 3, dtype=np.float32).reshape(d, d * 3) / 100.0
    out += _mat(conv2)
    conv2_b = np.arange(d, dtype=np.float32) / 10.0
    out += _vec(conv2_b)

    ln1_w = np.arange(d, dtype=np.float32) / 10.0
    ln1_b = np.arange(d, dtype=np.float32) / 20.0
    q_w = np.arange(d * d, dtype=np.float32).reshape(d, d) / 100.0
    q_b = np.arange(d, dtype=np.float32) / 10.0
    k_w = np.arange(d * d, dtype=np.float32).reshape(d, d) / 100.0
    v_w = np.arange(d * d, dtype=np.float32).reshape(d, d) / 100.0
    v_b = np.arange(d, dtype=np.float32) / 10.0
    o_w = np.arange(d * d, dtype=np.float32).reshape(d, d) / 100.0
    o_b = np.arange(d, dtype=np.float32) / 10.0
    ln2_w = np.arange(d, dtype=np.float32) / 10.0
    ln2_b = np.arange(d, dtype=np.float32) / 20.0
    fc1_w = np.arange(ffn * d, dtype=np.float32).reshape(ffn, d) / 100.0
    fc1_b = np.arange(ffn, dtype=np.float32) / 10.0
    fc2_w = np.arange(d * ffn, dtype=np.float32).reshape(d, ffn) / 100.0
    fc2_b = np.arange(d, dtype=np.float32) / 10.0
    for value in (ln1_w, ln1_b, q_w, q_b, k_w, v_w, v_b, o_w, o_b, ln2_w, ln2_b,
                  fc1_w, fc1_b, fc2_w, fc2_b):
        out += _vec(value) if value.ndim == 1 else _mat(value)

    ln_out_w = np.arange(d, dtype=np.float32) / 10.0
    ln_out_b = np.arange(d, dtype=np.float32) / 20.0
    pool_w = np.arange(d, dtype=np.float32).reshape(1, d) / 100.0
    pool_b = np.array([0.25], dtype=np.float32)
    norm_w = np.arange(d, dtype=np.float32) / 10.0
    norm_b = np.arange(d, dtype=np.float32) / 20.0
    head_w = np.arange(n_langs * d, dtype=np.float32).reshape(n_langs, d) / 100.0
    head_b = np.arange(n_langs, dtype=np.float32) / 10.0
    for value in (ln_out_w, ln_out_b, pool_w, pool_b, norm_w, norm_b, head_w, head_b):
        out += _vec(value) if value.ndim == 1 else _mat(value)

    expected = {
        "mel": mel,
        "conv1": conv1,
        "conv1_b": conv1_b,
        "conv2": conv2,
        "q_w": q_w,
        "q_b": q_b,
        "k_w": k_w,
        "v_w": v_w,
        "v_b": v_b,
        "ffn": ffn,
        "n_mels": n_mels,
        "d": d,
        "n_langs": n_langs,
    }
    if quant_conv1:
        n = conv1.size
        q = np.arange(n, dtype=np.float32).reshape(conv1.shape) % 16 - 8
        expected["conv1"] = q * 0.5
    return bytes(out), expected


class ParseTlidTest(unittest.TestCase):
    def test_parses_f32_pack_and_fuses_qkv(self):
        buf, expected = _build_tlid(["ckb", "no"])
        m = convert_tinylid.parse_tlid(buf)
        self.assertEqual(m["langs"], ["ku-Sorani", "no"])
        self.assertEqual(m["n_mels"], expected["n_mels"])
        self.assertEqual(m["d"], expected["d"])
        self.assertEqual(m["heads"], 2)
        self.assertEqual(m["n_layers"], 1)
        self.assertEqual(m["ffn"], [expected["ffn"]])
        np.testing.assert_allclose(m["mel_filters"], expected["mel"])
        np.testing.assert_allclose(m["conv1_w"], expected["conv1"].reshape(expected["d"], expected["n_mels"], 3))
        np.testing.assert_allclose(m["conv2_w"], expected["conv2"].reshape(expected["d"], expected["d"], 3))

        q_scale = 1.0 / np.sqrt(expected["d"] / 2)
        layer = m["layers"][0]
        self.assertEqual(layer["qkv_w"].shape, (3 * expected["d"], expected["d"]))
        np.testing.assert_allclose(layer["qkv_w"][: expected["d"]], expected["q_w"] * q_scale)
        np.testing.assert_allclose(layer["qkv_w"][expected["d"]: 2 * expected["d"]], expected["k_w"])
        np.testing.assert_allclose(layer["qkv_w"][2 * expected["d"]:], expected["v_w"])
        np.testing.assert_allclose(layer["qkv_b"][: expected["d"]], expected["q_b"] * q_scale)
        np.testing.assert_allclose(layer["qkv_b"][expected["d"]: 2 * expected["d"]], 0.0)
        np.testing.assert_allclose(layer["qkv_b"][2 * expected["d"]:], expected["v_b"])

    def test_parses_int4_grouped_pack(self):
        buf, expected = _build_tlid(["no"], quant_conv1=True)
        m = convert_tinylid.parse_tlid(buf)
        np.testing.assert_allclose(m["conv1_w"], expected["conv1"].reshape(expected["d"], expected["n_mels"], 3))

    def test_rejects_bad_magic_and_trailing_bytes(self):
        buf, _ = _build_tlid(["no"])
        with self.assertRaises(ValueError):
            convert_tinylid.parse_tlid(b"NOPE" + buf[4:])
        with self.assertRaises(ValueError):
            convert_tinylid.parse_tlid(buf + b"\x00")


class ConvertGgufTest(unittest.TestCase):
    def test_writes_metadata_aliases_and_tensors(self):
        buf, expected = _build_tlid(["ckb", "no"])
        m = convert_tinylid.parse_tlid(buf)
        with tempfile.TemporaryDirectory(prefix="tinylid-convert.") as tmp:
            out = Path(tmp) / "tinylid-F32.gguf"
            convert_tinylid.convert(
                m, out, variant="tinylid", repo_id=None, source="test", revision=None
            )
            reader = GGUFReader(str(out))
            self.assertEqual(reader.fields["general.architecture"].contents(), "tinylid")
            self.assertEqual(reader.fields["stt.variant"].contents(), "tinylid")
            self.assertEqual(reader.fields["stt.tinylid.d_model"].contents(), expected["d"])
            self.assertEqual(reader.fields["stt.tinylid.n_heads"].contents(), 2)
            self.assertEqual(reader.fields["stt.tinylid.n_layers"].contents(), 1)
            self.assertEqual(reader.fields["stt.tinylid.ffn_dims"].contents(), [expected["ffn"]])
            self.assertEqual(
                reader.fields["stt.langid.labels.codes"].contents(), ["ku-Sorani", "no"]
            )
            self.assertEqual(
                reader.fields["stt.langid.labels.aliases"].contents(), ["ckb=ku-Sorani", "nb=no"]
            )
            names = {t.name for t in reader.tensors}
            self.assertIn("frontend.mel_filterbank", names)
            self.assertIn("enc.layers.0.qkv.weight", names)
            self.assertIn("enc.head.weight", names)


if __name__ == "__main__":
    unittest.main()
