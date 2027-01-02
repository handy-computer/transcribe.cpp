#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
make_gguf_fixtures.py - emit synthetic GGUF files for the loader tests.

We deliberately implement the GGUF binary format directly here instead
of pulling in a third-party gguf-py package. The format is documented
in ggml/include/gguf.h, and a from-scratch writer keeps the test
surface hermetic and uv-friendly (no dependency resolution at
configure time). Tensor data emission uses Python struct only — no
numpy dep — because the toy tensors are tiny (~3000 fp32 elements).

Fixtures emitted (see emit_fixtures for the full list):

  arch_parakeet.gguf       -- valid header, KV pairs:
                                general.architecture = "parakeet"
                                stt.variant          = "tdt-0.6b-v2"
                              No tokenizer KV. Used to assert the loader
                              recognizes the architecture and dispatches
                              to the Parakeet handler, which now
                              requires tokenizer KV and so returns
                              TRANSCRIBE_ERR_GGUF for this fixture.

  arch_unknown.gguf        -- valid header, KV pair:
                                general.architecture = "banana"
                              Used to assert the loader returns
                              TRANSCRIBE_ERR_UNSUPPORTED_ARCH for an
                              arch the registry does not know about.

  corrupt_magic.gguf       -- four bytes of garbage where "GGUF" should
                              be, followed by an otherwise plausible
                              header. Used to assert the loader returns
                              TRANSCRIBE_ERR_GGUF when
                              gguf_init_from_file rejects the file.

  tokenizer_minimal.gguf   -- a structurally complete minimal Parakeet
                              model: parakeet arch, stt.variant
                              "tdt-0.6b-v2", full tokenizer payload, the
                              full stt.parakeet.* / stt.frontend.* KV
                              block (toy hparams: 2 encoder layers,
                              d_model=8, n_heads=2, ...), and all 78
                              weight tensors with deterministic toy
                              float32 data. No capability KV and no
                              general.languages — exercises the
                              family-default code path. Despite the
                              "tokenizer_" name, this is now a complete
                              Parakeet model the loader walks
                              end-to-end (tokenizer + capabilities +
                              hparams + weights). Both
                              transcribe_tokenizer_smoke and
                              transcribe_parakeet_smoke load this file
                              and assert different things about it.

  tokenizer_minimal_v3.gguf -- structurally identical to
                              tokenizer_minimal.gguf except:
                                stt.variant              = "tdt-0.6b-v3"
                                stt.capability.lang_detect = true
                                general.languages = ["en","de","fr","es"]
                              Same toy vocabulary, same hparams, same
                              tensor catalog. The only behavioral
                              difference at the loader level is the
                              variant string + capability + language
                              KV — proves the v2 / v3 split is fully
                              KV-driven and shares the same code path.

  tokenizer_minimal_streaming.gguf
                           -- structurally identical to
                              tokenizer_minimal.gguf except:
                                stt.variant            = "tdt-0.6b-stream-toy"
                                stt.capability.streaming = true
                              The parakeet family has no streaming
                              hooks wired today, so this fixture pins
                              the "capability KV says yes but hooks
                              are missing" path: caps.supports_streaming
                              reads true at the model surface, and
                              transcribe_stream_begin still returns
                              NOT_IMPLEMENTED because the dispatcher
                              also checks that all three required
                              hooks (begin/feed/finalize) are wired.

  arch_cohere_minimal.gguf -- a structurally complete minimal Cohere ASR
                              model: cohere_asr arch, stt.variant
                              "cohere-asr-toy", full tokenizer payload
                              (BPE, 16-token toy vocab), full
                              stt.cohere.* / stt.frontend.* KV block
                              (toy hparams: 2 encoder layers + 2 decoder
                              layers, d_model=8, dec_hidden=8, ...), and
                              all weight tensors with deterministic toy
                              float32 data including the encoder-decoder
                              projection, decoder embed/blocks/final-norm,
                              and the head bias (head weight is tied to
                              dec.embed.token.weight per the family
                              default). Exercises the full
                              build_cohere_weights walk: pre_encode +
                              N_enc Conformer blocks (with FFN bias) +
                              enc_dec_proj + N_dec Transformer blocks
                              with self/cross-attention + tied head.

  arch_cohere_v2_minimal.gguf -- a structurally complete minimal Cohere
                              Transcribe 2.0 model: cohere_v2 arch, every
                              stt.cohere_v2.* / stt.frontend.* / tokenizer
                              KV the loader requires (22-token BPE vocab,
                              one-unit charsmap) and every tensor
                              build_weights binds (2 encoder layers with two
                              subsampling stages, 1 decoder layer, CTC and
                              boundary heads), all F32 at toy dims.

Run:

    uv run tests/fixtures/make_gguf_fixtures.py [output_dir]

If output_dir is omitted the script writes next to itself
(tests/fixtures/). It is also invoked from CMake as a custom target so
a local `cmake --build build --target fixtures` regenerates the files.
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

# These match the constants in ggml/include/gguf.h. Pinned here so the
# generator does not silently drift if upstream renumbers (it would just
# stop matching the loader, which the loader tests would catch).
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# gguf_type enum values (only the ones we use).
GGUF_TYPE_UINT8   = 0
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_FLOAT64 = 12

# ggml_type enum values used for tensor data. Pinned here so we are not
# at the mercy of upstream renumbering — a mismatch would surface as a
# loader test failure (the most useful possible signal).
GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
GGML_TYPE_Q8_0 = 8

# (bytes per block, elements per block) for each ggml_type we emit. Q8_0 is
# 32 int8 quants behind one fp16 scale, blocked along ne[0].
GGML_TYPE_SIZE = {
    GGML_TYPE_F32:  (4, 1),
    GGML_TYPE_F16:  (2, 1),
    GGML_TYPE_Q8_0: (34, 32),
}


def _pack_string(s: str) -> bytes:
    # GGUF strings: uint64 length followed by raw bytes (NO trailing null).
    data = s.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _pack_kv_string(key: str, value: str) -> bytes:
    return (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_STRING)
        + _pack_string(value)
    )


def _pack_kv_uint32(key: str, value: int) -> bytes:
    return (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_UINT32)
        + struct.pack("<I", value)
    )


def _pack_kv_int32(key: str, value: int) -> bytes:
    return (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_INT32)
        + struct.pack("<i", value)
    )


def _pack_kv_bool(key: str, value: bool) -> bytes:
    # GGUF stores bool values as int8 on the wire (see gguf.h: "All bool
    # values are stored as int8_t").
    return (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_BOOL)
        + struct.pack("<b", 1 if value else 0)
    )


def _pack_kv_float32(key: str, value: float) -> bytes:
    return (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_FLOAT32)
        + struct.pack("<f", value)
    )


def _pack_kv_float64(key: str, value: float) -> bytes:
    return (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_FLOAT64)
        + struct.pack("<d", value)
    )


def _pack_kv_array_string(key: str, values: list[str]) -> bytes:
    body = (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_ARRAY)
        + struct.pack("<i", GGUF_TYPE_STRING)
        + struct.pack("<Q", len(values))
    )
    for v in values:
        body += _pack_string(v)
    return body


def _pack_kv_array_float32(key: str, values: list[float]) -> bytes:
    body = (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_ARRAY)
        + struct.pack("<i", GGUF_TYPE_FLOAT32)
        + struct.pack("<Q", len(values))
    )
    for v in values:
        body += struct.pack("<f", v)
    return body


def _pack_kv_array_int32(key: str, values: list[int]) -> bytes:
    body = (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_ARRAY)
        + struct.pack("<i", GGUF_TYPE_INT32)
        + struct.pack("<Q", len(values))
    )
    for v in values:
        body += struct.pack("<i", v)
    return body


def _build_header(magic: bytes, kv_blobs: list[bytes]) -> bytes:
    """Build a complete GGUF file with N pre-encoded KV blobs and zero tensors.

    Each entry in `kv_blobs` is the full key+type+value byte sequence for
    one KV pair, as produced by one of the _pack_kv_* helpers above.
    Mixing string / array / scalar KV in one file would otherwise need a
    polymorphic representation that the test fixtures do not benefit from.

    Pads to GGUF_DEFAULT_ALIGNMENT after the KV section because the loader
    seeks to that aligned offset before declaring "data section starts
    here", even when there are no tensors. Without the padding the seek
    lands past EOF — POSIX permits that, but we are explicit.
    """
    body = bytearray()
    body += magic
    body += struct.pack("<I", GGUF_VERSION)
    body += struct.pack("<q", 0)  # n_tensors
    body += struct.pack("<q", len(kv_blobs))  # n_kv
    for blob in kv_blobs:
        body += blob
    # Pad to alignment so the (empty) tensor data section starts on a
    # boundary the loader is happy with.
    pad = (-len(body)) % GGUF_DEFAULT_ALIGNMENT
    body += b"\x00" * pad
    return bytes(body)


def _string_kvs(pairs: list[tuple[str, str]]) -> list[bytes]:
    return [_pack_kv_string(k, v) for k, v in pairs]


# ---------------------------------------------------------------------------
# Tensor emission
# ---------------------------------------------------------------------------
#
# A "Tensor" here is just a (name, ne, dtype, data_bytes) tuple. ne is
# fast-to-slow dim order matching ggml_tensor::ne[]. data_bytes is the
# raw little-endian bytes of the tensor's elements, length must equal
# product(ne) / block * block_bytes (GGML_TYPE_SIZE[dtype]).
#
# _build_full_gguf assembles header + KV section + tensor info section
# + aligned tensor data blob in one pass. The layout follows
# ggml/include/gguf.h section headers exactly (we read the format from
# there, not from any third-party gguf-py).


class Tensor:
    __slots__ = ("name", "ne", "dtype", "data")

    def __init__(
        self, name: str, ne: list[int], dtype: int, data: bytes
    ) -> None:
        block_bytes, block = GGML_TYPE_SIZE[dtype]
        if ne[0] % block != 0:
            raise ValueError(f"tensor {name!r}: ne[0]={ne[0]} is not a multiple of {block}")
        nbytes = 1
        for d in ne:
            nbytes *= d
        nbytes = nbytes // block * block_bytes
        if len(data) != nbytes:
            raise ValueError(
                f"tensor {name!r}: ne={ne} dtype={dtype} expects "
                f"{nbytes} bytes, got {len(data)}"
            )
        if not (1 <= len(ne) <= 4):
            raise ValueError(
                f"tensor {name!r}: ne must have 1..4 dims, got {len(ne)}"
            )
        self.name = name
        self.ne = list(ne)
        self.dtype = dtype
        self.data = data


def _ggml_pad(x: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    """Round x up to the next multiple of align."""
    return (x + align - 1) // align * align


def _pack_tensor_info(t: Tensor, data_offset: int) -> bytes:
    body = _pack_string(t.name)
    body += struct.pack("<I", len(t.ne))
    for d in t.ne:
        body += struct.pack("<q", d)
    body += struct.pack("<i", t.dtype)
    body += struct.pack("<Q", data_offset)
    return body


def _build_full_gguf(
    magic: bytes,
    kv_blobs: list[bytes],
    tensors: list[Tensor],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
    layout: dict | None = None,
) -> bytes:
    """Assemble a complete GGUF file with KV pairs AND tensor data.

    Layout (from gguf.h):
      header (24 bytes: magic, version, n_tensors, n_kv)
      KV section (concatenated kv_blobs)
      tensor info section (one entry per tensor)
      [pad to alignment]
      tensor data blob (each tensor's bytes at its declared offset
                        within the blob)

    Each tensor's data offset within the data blob is aligned to
    GGUF_DEFAULT_ALIGNMENT. ggml_get_alignment defaults to 32 when
    general.alignment is absent (we don't write it), so emitting at the
    same alignment matches what the loader expects. A caller that passes a
    different `alignment` must also put a matching general.alignment KV in
    kv_blobs. `layout`, when given, receives the file offset of the data
    section under "data_offset".
    """
    body = bytearray()
    body += magic
    body += struct.pack("<I", GGUF_VERSION)
    body += struct.pack("<q", len(tensors))  # n_tensors
    body += struct.pack("<q", len(kv_blobs))  # n_kv

    for blob in kv_blobs:
        body += blob

    # Compute per-tensor offsets within the (yet-to-be-written) data
    # blob. Each tensor starts on a GGUF_DEFAULT_ALIGNMENT boundary;
    # the size of each tensor is its raw byte count (no internal
    # padding required because the next tensor's start is realigned).
    offsets: list[int] = []
    cursor = 0
    for t in tensors:
        cursor = _ggml_pad(cursor, alignment)
        offsets.append(cursor)
        cursor += len(t.data)
    data_blob_size = _ggml_pad(cursor, alignment)

    for t, off in zip(tensors, offsets):
        body += _pack_tensor_info(t, off)

    # Pad from end of tensor info section to start of data blob.
    body_len = len(body)
    data_blob_start = _ggml_pad(body_len, alignment)
    body += b"\x00" * (data_blob_start - body_len)
    if layout is not None:
        layout["data_offset"] = data_blob_start

    # Emit each tensor's bytes at its declared offset within the data
    # blob. The data_blob_start above already aligned us to a 32-byte
    # boundary, so each per-tensor offset (which is also a multiple of
    # 32) lands at the right absolute position relative to data_blob_start.
    data_blob = bytearray(data_blob_size)
    for t, off in zip(tensors, offsets):
        data_blob[off : off + len(t.data)] = t.data
    body += bytes(data_blob)

    return bytes(body)


def _f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _f32_seq(num_elements: int, tensor_index: int) -> bytes:
    """Build deterministic float32 data for a toy tensor.

    The first element of tensor i is exactly float(i). Subsequent
    elements step by 0.0001. This means a C++ test that loads the
    fixture and reads `tensor.data[0]` for a known tensor index can
    assert an exact value, proving the bytes were copied (not zeroed
    or filled with garbage). Different tensors have different first
    elements, so a wrong-index swap shows up as a wrong first element.
    """
    return _f32_bytes(
        [tensor_index + j * 0.0001 for j in range(num_elements)]
    )


# ---------------------------------------------------------------------------
# Toy parakeet hparams + tensor catalog
# ---------------------------------------------------------------------------
#
# The numeric values here are pinned by the parakeet_smoke test (and by
# the loader's read_parakeet_hparams cross-field validation). They are
# small enough that the resulting fixture is ~20 KB but structurally
# complete: every named slot in ParakeetWeights gets a real tensor with
# the right shape, so the C++ ingest code path is exercised end-to-end.

PARAKEET_HP = {
    "enc_n_layers":             2,
    "enc_d_model":              8,
    "enc_n_heads":              2,
    "enc_d_ff":                 16,
    "enc_conv_kernel":          3,
    "enc_subsampling_factor":   2,
    "enc_subsampling_channels": 4,
    "enc_pos_emb_max_len":      32,
    "pred_hidden":              4,
    "pred_n_layers":            1,
    # pred_vocab is the embed table row count, which is (raw vocab + 1)
    # for the prepended "no previous token" / start row. The toy vocab
    # is 16 tokens, so pred_vocab is 17.
    "pred_vocab":               17,
    "joint_hidden":             4,
    "joint_num_extra_outputs":  2,
    # Joint output activation. Real Parakeet 0.6B v2/v3 ship "relu"
    # (verified from config.json on both variants); we mirror that
    # in the toy fixture so the loader exercises the same allow-list
    # branch.
    "joint_activation":         "relu",
    # TDT durations. The loader requires len(durations) ==
    # joint_num_extra_outputs, so a 2-output toy needs a 2-entry
    # durations list. The exact values are not interesting at the
    # loader level — the decoder uses them, not the loader.
    "tdt_durations":            [0, 1],
    # TDT max_symbols stuck-prevention cap. Mirror the real default.
    "tdt_max_symbols":          10,
    # Full stt.frontend.* block. Toy values that satisfy the loader's
    # cross-field invariants (win_length <= n_fft, f_max > f_min, etc.)
    # but are otherwise a miniature of NeMo Parakeet's mel pipeline.
    "fe_type":         "mel",
    "fe_num_mels":     4,
    "fe_sample_rate":  16000,
    "fe_n_fft":        16,
    "fe_win_length":   8,
    "fe_hop_length":   4,
    "fe_window":       "hann",
    "fe_normalize":    "per_feature",
    "fe_dither":       1e-5,
    "fe_pre_emphasis": 0.97,
    "fe_f_min":        0.0,
    "fe_f_max":        8000.0,
}


def _parakeet_hparams_kv() -> list[bytes]:
    """KV blobs for the stt.parakeet.* / stt.frontend.* hparams the
    loader's read_parakeet_hparams() requires."""
    hp = PARAKEET_HP
    return [
        _pack_kv_uint32("stt.parakeet.encoder.n_layers",             hp["enc_n_layers"]),
        _pack_kv_uint32("stt.parakeet.encoder.d_model",              hp["enc_d_model"]),
        _pack_kv_uint32("stt.parakeet.encoder.n_heads",              hp["enc_n_heads"]),
        _pack_kv_uint32("stt.parakeet.encoder.d_ff",                 hp["enc_d_ff"]),
        _pack_kv_uint32("stt.parakeet.encoder.conv_kernel",          hp["enc_conv_kernel"]),
        _pack_kv_uint32("stt.parakeet.encoder.subsampling_factor",   hp["enc_subsampling_factor"]),
        _pack_kv_uint32("stt.parakeet.encoder.subsampling_channels", hp["enc_subsampling_channels"]),
        _pack_kv_uint32("stt.parakeet.encoder.pos_emb_max_len",      hp["enc_pos_emb_max_len"]),
        _pack_kv_uint32("stt.parakeet.predictor.hidden",             hp["pred_hidden"]),
        _pack_kv_uint32("stt.parakeet.predictor.n_layers",           hp["pred_n_layers"]),
        _pack_kv_uint32("stt.parakeet.predictor.vocab",              hp["pred_vocab"]),
        _pack_kv_uint32("stt.parakeet.joint.hidden",                 hp["joint_hidden"]),
        _pack_kv_uint32("stt.parakeet.joint.num_extra_outputs",      hp["joint_num_extra_outputs"]),
        _pack_kv_string("stt.parakeet.joint.activation",             hp["joint_activation"]),
        _pack_kv_array_int32("stt.parakeet.tdt.durations",           hp["tdt_durations"]),
        _pack_kv_uint32("stt.parakeet.tdt.max_symbols",              hp["tdt_max_symbols"]),
        _pack_kv_string ("stt.frontend.type",         hp["fe_type"]),
        _pack_kv_uint32 ("stt.frontend.num_mels",     hp["fe_num_mels"]),
        _pack_kv_uint32 ("stt.frontend.sample_rate",  hp["fe_sample_rate"]),
        _pack_kv_uint32 ("stt.frontend.n_fft",        hp["fe_n_fft"]),
        _pack_kv_uint32 ("stt.frontend.win_length",   hp["fe_win_length"]),
        _pack_kv_uint32 ("stt.frontend.hop_length",   hp["fe_hop_length"]),
        _pack_kv_string ("stt.frontend.window",       hp["fe_window"]),
        _pack_kv_string ("stt.frontend.normalize",    hp["fe_normalize"]),
        _pack_kv_float32("stt.frontend.dither",       hp["fe_dither"]),
        _pack_kv_float32("stt.frontend.pre_emphasis", hp["fe_pre_emphasis"]),
        _pack_kv_float32("stt.frontend.f_min",        hp["fe_f_min"]),
        _pack_kv_float32("stt.frontend.f_max",        hp["fe_f_max"]),
    ]


# Index list of (name, ne) pairs in the canonical order. The C++
# parakeet_smoke test relies on the index of a few specific tensors so
# it can assert exact first-element values via _f32_seq above.
def _parakeet_pre_encode_F_prime(n_mels: int, causal: bool = False) -> int:
    """Mirror of src/arch/parakeet/weights.cpp's pre_encode_F_prime
    lambda. The pre-encode subsampling stack is three stride-2 / k=3
    convs; the loader traces them on the configured padding so the
    flattened (channels × F') feed into the pre_encode.out linear
    matches both offline and cache-aware variants.

    causal=False: offline / ChunkedLimitedWithRc branch. Total per-axis
    pad = (k-1)/2 + (k-1)/2 = 2 for k=3.
    causal=True: ChunkedLimited (cache-aware, nemotron) branch.
    Total per-axis pad = (k-1) + (s-1) = 3 for k=3, s=2.

    For real parakeet sizes (n_mels=128) the offline trace produces
    F' = 16, matching the old `n_mels // subs` shortcut. For toy
    sizes (n_mels=4) the trace produces F' = 1 (offline) / F' = 2
    (causal) while the shortcut gives 2 — that divergence is why
    this function exists.
    """
    k = 3
    s = 2
    total_pad = ((k - 1) + (s - 1)) if causal else ((k - 1) // 2 + (k - 1) // 2)
    dim = n_mels
    for _ in range(3):
        dim = ((dim + total_pad - k) // s) + 1
    return dim


def _parakeet_tensor_descriptors(causal_pre_encode: bool = False) -> list[tuple[str, list[int]]]:
    hp = PARAKEET_HP
    d_model      = hp["enc_d_model"]
    d_ff         = hp["enc_d_ff"]
    n_heads      = hp["enc_n_heads"]
    head_dim     = d_model // n_heads
    k            = hp["enc_conv_kernel"]
    channels     = hp["enc_subsampling_channels"]
    n_mels       = hp["fe_num_mels"]
    subs         = hp["enc_subsampling_factor"]
    pre_in       = channels * _parakeet_pre_encode_F_prime(n_mels, causal_pre_encode)
    n_layers     = hp["enc_n_layers"]
    pred_h       = hp["pred_hidden"]
    pred_v       = hp["pred_vocab"]
    pred_layers  = hp["pred_n_layers"]
    gates        = 4 * pred_h
    joint_h      = hp["joint_hidden"]
    joint_n      = (pred_v - 1) + hp["joint_num_extra_outputs"] + 1

    out: list[tuple[str, list[int]]] = []

    # ----- pre_encode -----
    out += [
        ("enc.pre_encode.conv.0.weight", [3, 3, 1, channels]),
        ("enc.pre_encode.conv.0.bias",   [channels]),
        ("enc.pre_encode.conv.2.weight", [3, 3, 1, channels]),
        ("enc.pre_encode.conv.2.bias",   [channels]),
        ("enc.pre_encode.conv.3.weight", [1, 1, channels, channels]),
        ("enc.pre_encode.conv.3.bias",   [channels]),
        ("enc.pre_encode.conv.5.weight", [3, 3, 1, channels]),
        ("enc.pre_encode.conv.5.bias",   [channels]),
        ("enc.pre_encode.conv.6.weight", [1, 1, channels, channels]),
        ("enc.pre_encode.conv.6.bias",   [channels]),
        ("enc.pre_encode.out.weight",    [pre_in, d_model]),
        ("enc.pre_encode.out.bias",      [d_model]),
    ]

    # ----- encoder blocks -----
    for i in range(n_layers):
        out += [
            (f"enc.blocks.{i}.norm_ff1.weight",        [d_model]),
            (f"enc.blocks.{i}.norm_ff1.bias",          [d_model]),
            (f"enc.blocks.{i}.ff1.linear1.weight",     [d_model, d_ff]),
            (f"enc.blocks.{i}.ff1.linear2.weight",     [d_ff, d_model]),

            (f"enc.blocks.{i}.norm_attn.weight",       [d_model]),
            (f"enc.blocks.{i}.norm_attn.bias",         [d_model]),
            (f"enc.blocks.{i}.attn.linear_q.weight",   [d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_k.weight",   [d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_v.weight",   [d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_out.weight", [d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_pos.weight", [d_model, d_model]),
            (f"enc.blocks.{i}.attn.pos_bias_u",        [head_dim, n_heads]),
            (f"enc.blocks.{i}.attn.pos_bias_v",        [head_dim, n_heads]),

            (f"enc.blocks.{i}.norm_conv.weight",       [d_model]),
            (f"enc.blocks.{i}.norm_conv.bias",         [d_model]),
            (f"enc.blocks.{i}.conv.pointwise1.weight", [1, d_model, 2 * d_model]),
            (f"enc.blocks.{i}.conv.depthwise.weight",  [k, 1, d_model]),
            (f"enc.blocks.{i}.conv.pointwise2.weight", [1, d_model, d_model]),
            (f"enc.blocks.{i}.conv.bn.weight",         [d_model]),
            (f"enc.blocks.{i}.conv.bn.bias",           [d_model]),
            (f"enc.blocks.{i}.conv.bn.running_mean",   [d_model]),
            (f"enc.blocks.{i}.conv.bn.running_var",    [d_model]),

            (f"enc.blocks.{i}.norm_ff2.weight",        [d_model]),
            (f"enc.blocks.{i}.norm_ff2.bias",          [d_model]),
            (f"enc.blocks.{i}.ff2.linear1.weight",     [d_model, d_ff]),
            (f"enc.blocks.{i}.ff2.linear2.weight",     [d_ff, d_model]),

            (f"enc.blocks.{i}.norm_out.weight",        [d_model]),
            (f"enc.blocks.{i}.norm_out.bias",          [d_model]),
        ]

    # ----- predictor -----
    out += [("pred.embed.weight", [pred_h, pred_v])]
    for i in range(pred_layers):
        out += [
            (f"pred.lstm.{i}.Wx",   [pred_h, gates]),
            (f"pred.lstm.{i}.Wh",   [pred_h, gates]),
            (f"pred.lstm.{i}.bias", [gates]),
        ]

    # ----- joint -----
    out += [
        ("joint.enc.weight",  [d_model, joint_h]),
        ("joint.enc.bias",    [joint_h]),
        ("joint.pred.weight", [pred_h,  joint_h]),
        ("joint.pred.bias",   [joint_h]),
        ("joint.out.weight",  [joint_h, joint_n]),
        ("joint.out.bias",    [joint_n]),
    ]

    return out


def _parakeet_tensors(causal_pre_encode: bool = False) -> list[Tensor]:
    descriptors = _parakeet_tensor_descriptors(causal_pre_encode=causal_pre_encode)
    tensors: list[Tensor] = []
    for idx, (name, ne) in enumerate(descriptors):
        n_elem = 1
        for d in ne:
            n_elem *= d
        tensors.append(
            Tensor(name, ne, GGML_TYPE_F32, _f32_seq(n_elem, idx))
        )
    return tensors


# ---------------------------------------------------------------------------
# Toy Granite Speech 5.0 TurboCTC hparams + tensor catalog
# ---------------------------------------------------------------------------

GRANITE5_CTC_HP = {
    "enc_n_layers":         2,
    "enc_hidden":           8,
    "enc_n_heads":          2,
    "enc_head_dim":         4,
    "enc_intermediate":     16,
    "enc_input_dim":        8,
    "enc_output_dim":       16,
    "enc_conv_kernel_size": 3,
    "enc_conv_expansion":   2,
    "enc_context_size":     4,
    "enc_max_pos_emb":      8,
    "enc_self_cond_layer":  1,
    "enc_subsample_layers": [0],
    "blank_id":             15,
    "fe_type":              "mel",
    "fe_sample_rate":       16000,
    "fe_num_mels":          2,
    "fe_n_fft":             16,
    "fe_win_length":        8,
    "fe_hop_length":        4,
    "fe_window":            "hann_periodic",
    "fe_normalize":         "per_utterance",
    "fe_pad_mode":          "reflect",
    "fe_mel_norm":          "htk",
    "fe_dither":            0.0,
    "fe_logmel_floor_db":   8.0,
    "fe_deltas":            True,
    "fe_delta_win_length":  3,
    "fe_stack_factor":      2,
}


def _granite5_ctc_hparams_kv() -> list[bytes]:
    hp = GRANITE5_CTC_HP
    return [
        _pack_kv_uint32("stt.granite5_ctc.encoder.n_layers",         hp["enc_n_layers"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.hidden",           hp["enc_hidden"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.n_heads",          hp["enc_n_heads"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.head_dim",         hp["enc_head_dim"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.intermediate",     hp["enc_intermediate"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.input_dim",        hp["enc_input_dim"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.output_dim",       hp["enc_output_dim"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.conv_kernel_size", hp["enc_conv_kernel_size"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.conv_expansion",   hp["enc_conv_expansion"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.context_size",     hp["enc_context_size"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.max_pos_emb",      hp["enc_max_pos_emb"]),
        _pack_kv_uint32("stt.granite5_ctc.encoder.self_cond_layer",  hp["enc_self_cond_layer"]),
        _pack_kv_array_int32("stt.granite5_ctc.encoder.subsample_layers", hp["enc_subsample_layers"]),
        _pack_kv_uint32("stt.granite5_ctc.blank_id", hp["blank_id"]),
        _pack_kv_string("stt.frontend.type", hp["fe_type"]),
        _pack_kv_uint32("stt.frontend.sample_rate", hp["fe_sample_rate"]),
        _pack_kv_uint32("stt.frontend.num_mels", hp["fe_num_mels"]),
        _pack_kv_uint32("stt.frontend.n_fft", hp["fe_n_fft"]),
        _pack_kv_uint32("stt.frontend.win_length", hp["fe_win_length"]),
        _pack_kv_uint32("stt.frontend.hop_length", hp["fe_hop_length"]),
        _pack_kv_string("stt.frontend.window", hp["fe_window"]),
        _pack_kv_string("stt.frontend.normalize", hp["fe_normalize"]),
        _pack_kv_string("stt.frontend.pad_mode", hp["fe_pad_mode"]),
        _pack_kv_string("stt.frontend.mel_norm", hp["fe_mel_norm"]),
        _pack_kv_float32("stt.frontend.dither", hp["fe_dither"]),
        _pack_kv_float32("stt.frontend.logmel_floor_db", hp["fe_logmel_floor_db"]),
        _pack_kv_bool("stt.frontend.deltas", hp["fe_deltas"]),
        _pack_kv_uint32("stt.frontend.delta_win_length", hp["fe_delta_win_length"]),
        _pack_kv_uint32("stt.frontend.stack_factor", hp["fe_stack_factor"]),
    ]


def _granite5_ctc_tensor_descriptors() -> list[tuple[str, list[int]]]:
    hp = GRANITE5_CTC_HP
    hidden = hp["enc_hidden"]
    enc_in = hp["enc_input_dim"]
    enc_out = hp["enc_output_dim"]
    inner = hp["enc_n_heads"] * hp["enc_head_dim"]
    ffn = hp["enc_intermediate"]
    conv_inner = hidden * hp["enc_conv_expansion"]
    conv_up_out = 2 * conv_inner
    conv_k = hp["enc_conv_kernel_size"]
    rel_pos_len = 2 * hp["enc_max_pos_emb"] + 1

    out: list[tuple[str, list[int]]] = [
        ("enc.input_linear.weight", [enc_in, hidden]),
        ("enc.input_linear.bias", [hidden]),
        ("enc.ctc_proj.weight", [hidden, enc_out]),
        ("enc.ctc_proj.bias", [enc_out]),
        ("enc.ctc_bypass.weight", [enc_out, hidden]),
        ("enc.ctc_bypass.bias", [hidden]),
    ]
    for i in range(hp["enc_n_layers"]):
        p = f"enc.blocks.{i}"
        out += [
            (f"{p}.norm_ff1.weight", [hidden]),
            (f"{p}.norm_ff1.bias", [hidden]),
            (f"{p}.ff1.linear1.weight", [hidden, ffn]),
            (f"{p}.ff1.linear1.bias", [ffn]),
            (f"{p}.ff1.linear2.weight", [ffn, hidden]),
            (f"{p}.ff1.linear2.bias", [hidden]),
            (f"{p}.norm_attn.weight", [hidden]),
            (f"{p}.norm_attn.bias", [hidden]),
            (f"{p}.attn.q.weight", [hidden, inner]),
            (f"{p}.attn.kv.weight", [hidden, 2 * inner]),
            (f"{p}.attn.out.weight", [inner, hidden]),
            (f"{p}.attn.out.bias", [hidden]),
            (f"{p}.attn.rel_pos_emb.weight", [hp["enc_head_dim"], rel_pos_len]),
            (f"{p}.norm_conv.weight", [hidden]),
            (f"{p}.norm_conv.bias", [hidden]),
            (f"{p}.conv.pointwise1.weight", [hidden, conv_up_out]),
            (f"{p}.conv.pointwise1.bias", [conv_up_out]),
            (f"{p}.conv.depthwise.weight", [conv_k, 1, conv_inner]),
            (f"{p}.conv.bn.weight", [conv_inner]),
            (f"{p}.conv.bn.bias", [conv_inner]),
            (f"{p}.conv.bn.running_mean", [conv_inner]),
            (f"{p}.conv.bn.running_var", [conv_inner]),
            (f"{p}.conv.pointwise2.weight", [conv_inner, hidden]),
            (f"{p}.conv.pointwise2.bias", [hidden]),
            (f"{p}.norm_ff2.weight", [hidden]),
            (f"{p}.norm_ff2.bias", [hidden]),
            (f"{p}.ff2.linear1.weight", [hidden, ffn]),
            (f"{p}.ff2.linear1.bias", [ffn]),
            (f"{p}.ff2.linear2.weight", [ffn, hidden]),
            (f"{p}.ff2.linear2.bias", [hidden]),
            (f"{p}.norm_out.weight", [hidden]),
            (f"{p}.norm_out.bias", [hidden]),
        ]
    n_freq = hp["fe_n_fft"] // 2 + 1
    out += [
        ("frontend.mel_filterbank", [n_freq, hp["fe_num_mels"]]),
        ("frontend.window", [hp["fe_win_length"]]),
    ]
    return out


def _granite5_ctc_tensors() -> list[Tensor]:
    tensors: list[Tensor] = []
    for idx, (name, ne) in enumerate(_granite5_ctc_tensor_descriptors()):
        n_elem = 1
        for dim in ne:
            n_elem *= dim
        tensors.append(Tensor(name, ne, GGML_TYPE_F32, _f32_seq(n_elem, idx)))
    return tensors


# ---------------------------------------------------------------------------
# Toy GigaAM-v4 (Zapformer encoder + RNN-T head) hparams + tensor catalog
# ---------------------------------------------------------------------------
#
# Mirrors the KV block and tensor table scripts/convert-gigaam-v4.py writes,
# at toy dims: three stages at downsampling 1, 2, 1 (1 or the largest factor,
# as read_gigaam_hparams requires), one qdim for every stage, conv kernels
# 3, 0 (no conv module) and 3. Pinned by transcribe_gigaam_smoke, which also
# loads one mutant per stage-geometry rejection in read_gigaam_hparams; each
# mutant differs from this dict in one field (see GIGAAM_V4_MUTANTS).

GIGAAM_V4_HP = {
    "d_model":           8,
    "feat_in":           8,
    "causal_frontend":   True,
    "frontend_channels": [2, 4, 4],
    "stage_layers":      [1, 1, 1],
    "stage_dims":        [8, 12, 8],
    "stage_heads":       [2, 2, 2],
    "stage_qdim":        [4, 4, 4],
    "stage_vdim":        [4, 6, 4],
    "stage_ff_mult":     [2, 2, 2],
    "stage_conv_kernel": [3, 0, 3],
    "stage_downsampling": [1, 2, 1],
    "encoder_type":      "zapformer",
    "pred_hidden":       4,
    "pred_n_layers":     1,
    # The converter appends <blank> to the SentencePiece vocab, so
    # num_classes == vocab size and blank == the last id (TOY_VOCAB[15]).
    "vocab":             16,
    "joint_hidden":      4,
    "fe_num_mels":       8,
    "fe_sample_rate":    16000,
    "fe_n_fft":          64,
    "fe_win_length":     64,
    "fe_hop_length":     32,
}


def _gigaam_v4_hparams_kv(hp: dict, short_array: str | None = None) -> list[bytes]:
    """stt.gigaam.* / stt.frontend.* KV block. `short_array`, when given,
    names a stage_* array emitted one entry short."""
    n_stages = len(hp["stage_layers"])

    def arr(key: str) -> list:
        v = list(hp[key])
        return v[:-1] if key == short_array else v

    kvs = [
        _pack_kv_string("stt.gigaam.head_kind", "rnnt"),
        _pack_kv_string("stt.gigaam.encoder.type", hp["encoder_type"]),
        _pack_kv_uint32("stt.gigaam.encoder.n_layers", sum(hp["stage_layers"])),
        _pack_kv_uint32("stt.gigaam.encoder.d_model", hp["d_model"]),
        _pack_kv_uint32("stt.gigaam.encoder.feat_in", hp["feat_in"]),
        _pack_kv_uint32("stt.gigaam.encoder.subsampling_factor", 4),
        _pack_kv_bool("stt.gigaam.encoder.causal_frontend", hp["causal_frontend"]),
        _pack_kv_array_int32("stt.gigaam.encoder.frontend_channels", hp["frontend_channels"]),
    ]
    for key in ("stage_layers", "stage_dims", "stage_heads", "stage_qdim", "stage_vdim",
                "stage_ff_mult", "stage_conv_kernel", "stage_downsampling"):
        kvs.append(_pack_kv_array_int32(f"stt.gigaam.encoder.{key}", arr(key)))
    kvs.append(_pack_kv_array_float32("stt.gigaam.encoder.stage_input_scales", [1.0] * n_stages))
    for s in range(n_stages):
        kvs.append(_pack_kv_array_float32(
            f"stt.gigaam.encoder.stage_{s}.residual_scales",
            [1.0] + [0.5] * hp["stage_layers"][s]))
    kvs += [
        _pack_kv_float32("stt.gigaam.encoder.out_norm.scale", 0.2),
        _pack_kv_float32("stt.gigaam.encoder.out_norm.eps", 0.1),
        _pack_kv_float32("stt.gigaam.encoder.rope_base", 10000.0),
        _pack_kv_uint32("stt.gigaam.predictor.hidden", hp["pred_hidden"]),
        _pack_kv_uint32("stt.gigaam.predictor.n_layers", hp["pred_n_layers"]),
        _pack_kv_uint32("stt.gigaam.predictor.vocab", hp["vocab"]),
        _pack_kv_uint32("stt.gigaam.joint.hidden", hp["joint_hidden"]),
        _pack_kv_uint32("stt.gigaam.joint.num_classes", hp["vocab"]),
        _pack_kv_string("stt.gigaam.joint.activation", "relu"),
        _pack_kv_string("stt.frontend.type", "mel"),
        _pack_kv_uint32("stt.frontend.num_mels", hp["fe_num_mels"]),
        _pack_kv_uint32("stt.frontend.sample_rate", hp["fe_sample_rate"]),
        _pack_kv_uint32("stt.frontend.n_fft", hp["fe_n_fft"]),
        _pack_kv_uint32("stt.frontend.win_length", hp["fe_win_length"]),
        _pack_kv_uint32("stt.frontend.hop_length", hp["fe_hop_length"]),
        _pack_kv_string("stt.frontend.window", "hann_periodic"),
        _pack_kv_string("stt.frontend.normalize", "none"),
        _pack_kv_float32("stt.frontend.dither", 0.0),
        _pack_kv_float32("stt.frontend.pre_emphasis", 0.0),
        _pack_kv_float32("stt.frontend.f_min", 0.0),
        _pack_kv_float32("stt.frontend.f_max", 8000.0),
        _pack_kv_bool("stt.frontend.center", False),
        _pack_kv_string("stt.frontend.mel_norm", "htk"),
        _pack_kv_float32("stt.frontend.log_clamp_min", 1e-9),
        _pack_kv_float32("stt.frontend.log_clamp_max", 1e9),
    ]
    if hp.get("language_codes"):
        kvs.extend([
            _pack_kv_string("stt.gigaam.encoder.activation", "swish"),
            _pack_kv_array_string("stt.gigaam.language.codes", hp["language_codes"]),
            _pack_kv_uint32("stt.gigaam.language.embedding_dim", 4),
            _pack_kv_array_int32("stt.gigaam.language.film_layers", [0]),
            _pack_kv_int32("stt.gigaam.rnnt.max_symbols", 3),
        ])
    return kvs


def _gigaam_v4_tensor_descriptors(hp: dict) -> list[tuple[str, list[int]]]:
    """Tensor table in the converter's order, as ggml ne (reversed numpy
    shape): a linear weight is [in, out], a conv2d weight [kw, kh, in, out]."""
    d = hp["d_model"]
    c0, c1, c2 = hp["frontend_channels"]
    cn_k = 3 if hp["causal_frontend"] else 7
    f_out = (((hp["feat_in"] - 1) // 2) - 1) // 2
    out: list[tuple[str, list[int]]] = [
        ("frontend.mel_filterbank", [hp["fe_n_fft"] // 2 + 1, hp["fe_num_mels"]]),
        ("frontend.window", [hp["fe_win_length"]]),
        ("enc.frontend.conv.0.weight", [3, 3, 1, c0]),
        ("enc.frontend.conv.0.bias", [c0]),
        ("enc.frontend.conv.1.weight", [3, 3, c0, c1]),
        ("enc.frontend.conv.1.bias", [c1]),
        ("enc.frontend.conv.2.weight", [3, 3, c1, c2]),
        ("enc.frontend.conv.2.bias", [c2]),
        ("enc.frontend.convnext.conv.dw.weight", [cn_k, cn_k, 1, c2]),
        ("enc.frontend.convnext.conv.dw.bias", [c2]),
        ("enc.frontend.convnext.conv.pw1.weight", [1, 1, c2, 3 * c2]),
        ("enc.frontend.convnext.conv.pw1.bias", [3 * c2]),
        ("enc.frontend.convnext.conv.pw2.weight", [1, 1, 3 * c2, c2]),
        ("enc.frontend.convnext.conv.pw2.bias", [c2]),
        ("enc.frontend.out.weight", [c2 * f_out, d]),
        ("enc.frontend.out.bias", [d]),
    ]
    for s in range(len(hp["stage_layers"])):
        in_dim = hp["stage_downsampling"][s] * d
        sd = hp["stage_dims"][s]
        dff = sd * hp["stage_ff_mult"][s]
        dq = hp["stage_heads"][s] * hp["stage_qdim"][s]
        dv = hp["stage_heads"][s] * hp["stage_vdim"][s]
        k = hp["stage_conv_kernel"][s]
        p = f"enc.stages.{s}"
        out += [
            (f"{p}.proj.weight", [in_dim, sd]),
            (f"{p}.proj_out.weight", [sd, in_dim]),
        ]
        for l in range(hp["stage_layers"][s]):
            lp = f"{p}.layers.{l}"
            out += [
                (f"{lp}.ff1.in.weight", [sd, dff]),
                (f"{lp}.ff1.in.bias", [dff]),
                (f"{lp}.ff1.out.weight", [dff, sd]),
                (f"{lp}.ff1.out.bias", [sd]),
                (f"{lp}.attn.in_norm.weight", [sd]),
                (f"{lp}.attn.qk_in.weight", [sd, 2 * dq]),
                (f"{lp}.attn.qk_in.bias", [2 * dq]),
                (f"{lp}.attn.vg_in.weight", [sd, 3 * dv]),
                (f"{lp}.attn.vg_in.bias", [3 * dv]),
                (f"{lp}.attn.out.weight", [dv, sd]),
                (f"{lp}.attn.out.bias", [sd]),
            ]
            if k > 0:
                out += [
                    (f"{lp}.conv_in.weight", [sd, 2 * sd]),
                    (f"{lp}.conv_in.bias", [2 * sd]),
                    (f"{lp}.conv.dw.weight", [k, 1, sd]),
                    (f"{lp}.conv.dw.bias", [sd]),
                    (f"{lp}.conv.weighted_mean.weight", [sd]),
                    (f"{lp}.conv_out.weight", [sd, sd]),
                    (f"{lp}.conv_out.bias", [sd]),
                    (f"{lp}.ff2.in.weight", [sd, dff]),
                    (f"{lp}.ff2.in.bias", [dff]),
                    (f"{lp}.ff2.out.weight", [dff, sd]),
                    (f"{lp}.ff2.out.bias", [sd]),
                ]
            out.append((f"{lp}.out_norm.weight", [sd]))
    ph = hp["pred_hidden"]
    jh = hp["joint_hidden"]
    out.append(("pred.embed.weight", [ph, hp["vocab"]]))
    for i in range(hp["pred_n_layers"]):
        out += [
            (f"pred.lstm.{i}.Wx", [ph, 4 * ph]),
            (f"pred.lstm.{i}.Wh", [ph, 4 * ph]),
            (f"pred.lstm.{i}.bias", [4 * ph]),
        ]
    out += [
        ("joint.enc.weight", [d, jh]),
        ("joint.enc.bias", [jh]),
        ("joint.pred.weight", [ph, jh]),
        ("joint.pred.bias", [jh]),
        ("joint.out.weight", [jh, hp["vocab"]]),
        ("joint.out.bias", [hp["vocab"]]),
    ]
    if hp.get("language_codes"):
        out += [
            ("lang.embed.weight", [4, 3]),
            ("lang.film.0.weight", [4, 2 * d]), ("lang.film.0.bias", [2 * d]),
            ("lang.fusion.0.weight", [d, d]), ("lang.fusion.0.emb.weight", [4, d]),
            ("lang.fusion.0.bias", [d]), ("lang.fusion.1.weight", [d, d]), ("lang.fusion.1.bias", [d]),
        ]
    return out


def _gigaam_v4_tensors(hp: dict) -> list[Tensor]:
    # Small values keep the toy graph finite if a test runs it: element j
    # of tensor i is 0.01 * ((i + j) % 7 - 3).
    tensors: list[Tensor] = []
    for idx, (name, ne) in enumerate(_gigaam_v4_tensor_descriptors(hp)):
        n_elem = 1
        for dim in ne:
            n_elem *= dim
        values = [0.01 * ((idx + j) % 7 - 3) for j in range(n_elem)]
        tensors.append(Tensor(name, ne, GGML_TYPE_F32, _f32_bytes(values)))
    return tensors


def _with_stage(hp: dict, key: str, stage: int, value: int) -> dict:
    out = {**hp, key: list(hp[key])}
    out[key][stage] = value
    return out


# One mutant per stage-geometry rejection in read_gigaam_hparams. Each entry
# is (file suffix, hparams, stage array emitted one entry short). The KV check
# fails before tensors are bound; tensors follow the mutated hparams where
# that gives a well-formed table, else the valid ones.
GIGAAM_V4_MUTANTS: list[tuple[str, dict, str | None]] = [
    ("odd_qdim", _with_stage(GIGAAM_V4_HP, "stage_qdim", 1, 3), None),
    ("even_conv_kernel", _with_stage(GIGAAM_V4_HP, "stage_conv_kernel", 2, 4), None),
    ("zero_downsampling", _with_stage(GIGAAM_V4_HP, "stage_downsampling", 1, 0), None),
    # 1, 2, 4: the 2 is neither 1 nor the largest factor.
    ("intermediate_downsampling", _with_stage(GIGAAM_V4_HP, "stage_downsampling", 2, 4), None),
    ("mixed_qdim", _with_stage(GIGAAM_V4_HP, "stage_qdim", 2, 6), None),
    ("symmetric_frontend", {**GIGAAM_V4_HP, "causal_frontend": False}, None),
    ("short_stage_array", GIGAAM_V4_HP, "stage_dims"),
    ("squeezeformer", {**GIGAAM_V4_HP, "encoder_type": "squeezeformer"}, None),
]


def _gigaam_v4_gguf(hp: dict, tokenizer_kv: list[bytes], short_array: str | None = None) -> bytes:
    tensor_hp = hp if min(hp["stage_downsampling"]) > 0 else GIGAAM_V4_HP
    return _build_full_gguf(
        GGUF_MAGIC,
        [
            _pack_kv_string("general.architecture", "gigaam"),
            _pack_kv_string("stt.variant", "gigaam-v4-toy-rnnt"),
            _pack_kv_bool("stt.capability.translate", False),
            _pack_kv_bool("stt.capability.lang_detect", False),
            _pack_kv_bool("stt.capability.streaming", False),
            _pack_kv_array_string("general.languages", hp.get("language_codes", ["ru", "en"])),
            *tokenizer_kv,
            *_gigaam_v4_hparams_kv(hp, short_array),
        ],
        _gigaam_v4_tensors(tensor_hp),
    )


# ---------------------------------------------------------------------------
# Toy cohere hparams + tensor catalog
# ---------------------------------------------------------------------------
#
# Same role as PARAKEET_HP / _parakeet_tensor_descriptors above but for
# the Cohere ASR family (Conformer encoder + autoregressive Transformer
# decoder with cross-attention + tied head). Toy values keep the fixture
# small (~50 KB) but every CohereWeights slot is populated, so
# build_cohere_weights() walks the full tensor catalog end-to-end.
#
# Numeric values are pinned by transcribe_cohere_smoke (the loader's
# read_cohere_hparams cross-field validation also enforces several
# invariants here: enc_d_model % enc_n_heads == 0,
# dec_hidden % dec_n_heads == 0, win_length <= n_fft, n_fft is a power
# of 2, fe_num_mels divisible by enc_subsampling_factor, etc.).

COHERE_HP = {
    # Encoder.
    "enc_n_layers":             2,
    "enc_d_model":              8,
    "enc_n_heads":              2,
    "enc_d_ff":                 16,
    "enc_conv_kernel":          3,
    "enc_subsampling_factor":   2,
    "enc_subsampling_channels": 4,
    "enc_pos_emb_max_len":      32,
    "enc_use_bias":             True,

    # Decoder.
    "dec_n_layers":   2,
    "dec_hidden":     8,
    "dec_n_heads":    2,
    "dec_inner":      16,
    "dec_max_seq":    32,
    "dec_activation": "relu",

    # Decoder start token id (separate from BOS in Cohere — explicit).
    "decoder_start_token_id": 1,

    # Head defaults: log_softmax true, tied_weights true. tied means the
    # loader does NOT load head.weight; head.bias is the only head
    # tensor in the catalog. Both KVs are optional but we set them
    # explicitly so a future default flip in the loader does not
    # silently change what this fixture exercises.
    "head_log_softmax":  True,
    "head_tied_weights": True,

    # Vocab size (matches TOY_VOCAB length below). dec.embed.token.weight
    # has ne[1] = vocab_size, head.bias has ne[0] = vocab_size.
    "vocab_size": 16,

    # Frontend. Same toy mel pipeline as the Parakeet fixture; the
    # loader cross-field invariants are: win_length <= n_fft, n_fft is
    # a power of 2, fe_num_mels % enc_subsampling_factor == 0,
    # f_max > f_min >= 0, type=="mel", window=="hann",
    # normalize=="per_feature", pad_mode in {"reflect","constant"}.
    "fe_type":         "mel",
    "fe_num_mels":     4,
    "fe_sample_rate":  16000,
    "fe_n_fft":        16,
    "fe_win_length":   8,
    "fe_hop_length":   4,
    "fe_window":       "hann",
    "fe_normalize":    "per_feature",
    "fe_dither":       1e-5,
    "fe_pre_emphasis": 0.97,
    "fe_f_min":        0.0,
    "fe_f_max":        8000.0,
    "fe_pad_mode":     "reflect",
}


def _cohere_hparams_kv() -> list[bytes]:
    """KV blobs for the stt.cohere.* / stt.frontend.* hparams the
    loader's read_cohere_hparams() requires (plus the optional ones we
    set explicitly)."""
    hp = COHERE_HP
    return [
        # Encoder.
        _pack_kv_uint32("stt.cohere.encoder.n_layers",             hp["enc_n_layers"]),
        _pack_kv_uint32("stt.cohere.encoder.d_model",              hp["enc_d_model"]),
        _pack_kv_uint32("stt.cohere.encoder.n_heads",              hp["enc_n_heads"]),
        _pack_kv_uint32("stt.cohere.encoder.d_ff",                 hp["enc_d_ff"]),
        _pack_kv_uint32("stt.cohere.encoder.conv_kernel",          hp["enc_conv_kernel"]),
        _pack_kv_uint32("stt.cohere.encoder.subsampling_factor",   hp["enc_subsampling_factor"]),
        _pack_kv_uint32("stt.cohere.encoder.subsampling_channels", hp["enc_subsampling_channels"]),
        _pack_kv_uint32("stt.cohere.encoder.pos_emb_max_len",      hp["enc_pos_emb_max_len"]),
        _pack_kv_bool  ("stt.cohere.encoder.use_bias",             hp["enc_use_bias"]),
        # Decoder.
        _pack_kv_uint32("stt.cohere.decoder.n_layers",   hp["dec_n_layers"]),
        _pack_kv_uint32("stt.cohere.decoder.hidden_size", hp["dec_hidden"]),
        _pack_kv_uint32("stt.cohere.decoder.n_heads",    hp["dec_n_heads"]),
        _pack_kv_uint32("stt.cohere.decoder.inner_size",  hp["dec_inner"]),
        _pack_kv_uint32("stt.cohere.decoder.max_seq_len", hp["dec_max_seq"]),
        _pack_kv_string("stt.cohere.decoder.activation", hp["dec_activation"]),
        _pack_kv_uint32("stt.cohere.decoder_start_token_id", hp["decoder_start_token_id"]),
        # Head.
        _pack_kv_bool("stt.cohere.head.log_softmax",  hp["head_log_softmax"]),
        _pack_kv_bool("stt.cohere.head.tied_weights", hp["head_tied_weights"]),
        # Frontend.
        _pack_kv_string ("stt.frontend.type",         hp["fe_type"]),
        _pack_kv_uint32 ("stt.frontend.num_mels",     hp["fe_num_mels"]),
        _pack_kv_uint32 ("stt.frontend.sample_rate",  hp["fe_sample_rate"]),
        _pack_kv_uint32 ("stt.frontend.n_fft",        hp["fe_n_fft"]),
        _pack_kv_uint32 ("stt.frontend.win_length",   hp["fe_win_length"]),
        _pack_kv_uint32 ("stt.frontend.hop_length",   hp["fe_hop_length"]),
        _pack_kv_string ("stt.frontend.window",       hp["fe_window"]),
        _pack_kv_string ("stt.frontend.normalize",    hp["fe_normalize"]),
        _pack_kv_float32("stt.frontend.dither",       hp["fe_dither"]),
        _pack_kv_float32("stt.frontend.pre_emphasis", hp["fe_pre_emphasis"]),
        _pack_kv_float32("stt.frontend.f_min",        hp["fe_f_min"]),
        _pack_kv_float32("stt.frontend.f_max",        hp["fe_f_max"]),
        _pack_kv_string ("stt.frontend.pad_mode",     hp["fe_pad_mode"]),
    ]


def _cohere_tensor_descriptors() -> list[tuple[str, list[int]]]:
    hp = COHERE_HP
    d_model       = hp["enc_d_model"]
    d_ff          = hp["enc_d_ff"]
    n_heads       = hp["enc_n_heads"]
    head_dim      = d_model // n_heads
    k             = hp["enc_conv_kernel"]
    channels      = hp["enc_subsampling_channels"]
    n_mels        = hp["fe_num_mels"]
    subs          = hp["enc_subsampling_factor"]
    pre_in        = channels * (n_mels // subs)
    enc_layers    = hp["enc_n_layers"]
    dec_h         = hp["dec_hidden"]
    dec_in        = hp["dec_inner"]
    dec_layers    = hp["dec_n_layers"]
    dec_max_seq   = hp["dec_max_seq"]
    vocab         = hp["vocab_size"]

    out: list[tuple[str, list[int]]] = []

    # ----- pre_encode -----
    out += [
        ("enc.pre_encode.conv.0.weight", [3, 3, 1, channels]),
        ("enc.pre_encode.conv.0.bias",   [channels]),
        ("enc.pre_encode.conv.2.weight", [3, 3, 1, channels]),
        ("enc.pre_encode.conv.2.bias",   [channels]),
        ("enc.pre_encode.conv.3.weight", [1, 1, channels, channels]),
        ("enc.pre_encode.conv.3.bias",   [channels]),
        ("enc.pre_encode.conv.5.weight", [3, 3, 1, channels]),
        ("enc.pre_encode.conv.5.bias",   [channels]),
        ("enc.pre_encode.conv.6.weight", [1, 1, channels, channels]),
        ("enc.pre_encode.conv.6.bias",   [channels]),
        ("enc.pre_encode.out.weight",    [pre_in, d_model]),
        ("enc.pre_encode.out.bias",      [d_model]),
    ]

    # ----- encoder blocks (Conformer with FFN bias) -----
    for i in range(enc_layers):
        out += [
            (f"enc.blocks.{i}.norm_ff1.weight",       [d_model]),
            (f"enc.blocks.{i}.norm_ff1.bias",         [d_model]),
            (f"enc.blocks.{i}.ff1.linear1.weight",    [d_model, d_ff]),
            (f"enc.blocks.{i}.ff1.linear1.bias",      [d_ff]),
            (f"enc.blocks.{i}.ff1.linear2.weight",    [d_ff,    d_model]),
            (f"enc.blocks.{i}.ff1.linear2.bias",      [d_model]),

            (f"enc.blocks.{i}.norm_attn.weight",      [d_model]),
            (f"enc.blocks.{i}.norm_attn.bias",        [d_model]),
            (f"enc.blocks.{i}.attn.linear_q.weight",  [d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_q.bias",    [d_model]),
            (f"enc.blocks.{i}.attn.linear_k.weight",  [d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_k.bias",    [d_model]),
            (f"enc.blocks.{i}.attn.linear_v.weight",  [d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_v.bias",    [d_model]),
            (f"enc.blocks.{i}.attn.linear_out.weight",[d_model, d_model]),
            (f"enc.blocks.{i}.attn.linear_out.bias",  [d_model]),
            (f"enc.blocks.{i}.attn.linear_pos.weight",[d_model, d_model]),
            (f"enc.blocks.{i}.attn.pos_bias_u",       [head_dim, n_heads]),
            (f"enc.blocks.{i}.attn.pos_bias_v",       [head_dim, n_heads]),

            (f"enc.blocks.{i}.norm_conv.weight",      [d_model]),
            (f"enc.blocks.{i}.norm_conv.bias",        [d_model]),
            (f"enc.blocks.{i}.conv.pointwise1.weight",[1, d_model, 2 * d_model]),
            (f"enc.blocks.{i}.conv.pointwise1.bias",  [2 * d_model]),
            (f"enc.blocks.{i}.conv.depthwise.weight", [k, 1,        d_model]),
            (f"enc.blocks.{i}.conv.depthwise.bias",   [d_model]),
            (f"enc.blocks.{i}.conv.pointwise2.weight",[1, d_model,  d_model]),
            (f"enc.blocks.{i}.conv.pointwise2.bias",  [d_model]),
            (f"enc.blocks.{i}.conv.bn.weight",        [d_model]),
            (f"enc.blocks.{i}.conv.bn.bias",          [d_model]),
            (f"enc.blocks.{i}.conv.bn.running_mean",  [d_model]),
            (f"enc.blocks.{i}.conv.bn.running_var",   [d_model]),

            (f"enc.blocks.{i}.norm_ff2.weight",       [d_model]),
            (f"enc.blocks.{i}.norm_ff2.bias",         [d_model]),
            (f"enc.blocks.{i}.ff2.linear1.weight",    [d_model, d_ff]),
            (f"enc.blocks.{i}.ff2.linear1.bias",      [d_ff]),
            (f"enc.blocks.{i}.ff2.linear2.weight",    [d_ff,    d_model]),
            (f"enc.blocks.{i}.ff2.linear2.bias",      [d_model]),

            (f"enc.blocks.{i}.norm_out.weight",       [d_model]),
            (f"enc.blocks.{i}.norm_out.bias",         [d_model]),
        ]

    # ----- encoder-decoder projection -----
    out += [
        ("enc_dec_proj.weight", [d_model, dec_h]),
        ("enc_dec_proj.bias",   [dec_h]),
    ]

    # ----- decoder embedding -----
    out += [
        ("dec.embed.token.weight", [dec_h, vocab]),
        ("dec.embed.pos_enc",      [dec_h, dec_max_seq]),
        ("dec.embed.norm.weight",  [dec_h]),
        ("dec.embed.norm.bias",    [dec_h]),
    ]

    # ----- decoder blocks (Transformer: self-attn + cross-attn + FFN) -----
    for i in range(dec_layers):
        out += [
            (f"dec.blocks.{i}.norm_self.weight",       [dec_h]),
            (f"dec.blocks.{i}.norm_self.bias",         [dec_h]),
            (f"dec.blocks.{i}.self_attn.q.weight",     [dec_h, dec_h]),
            (f"dec.blocks.{i}.self_attn.q.bias",       [dec_h]),
            (f"dec.blocks.{i}.self_attn.k.weight",     [dec_h, dec_h]),
            (f"dec.blocks.{i}.self_attn.k.bias",       [dec_h]),
            (f"dec.blocks.{i}.self_attn.v.weight",     [dec_h, dec_h]),
            (f"dec.blocks.{i}.self_attn.v.bias",       [dec_h]),
            (f"dec.blocks.{i}.self_attn.out.weight",   [dec_h, dec_h]),
            (f"dec.blocks.{i}.self_attn.out.bias",     [dec_h]),

            (f"dec.blocks.{i}.norm_cross.weight",      [dec_h]),
            (f"dec.blocks.{i}.norm_cross.bias",        [dec_h]),
            (f"dec.blocks.{i}.cross_attn.q.weight",    [dec_h, dec_h]),
            (f"dec.blocks.{i}.cross_attn.q.bias",      [dec_h]),
            (f"dec.blocks.{i}.cross_attn.k.weight",    [dec_h, dec_h]),
            (f"dec.blocks.{i}.cross_attn.k.bias",      [dec_h]),
            (f"dec.blocks.{i}.cross_attn.v.weight",    [dec_h, dec_h]),
            (f"dec.blocks.{i}.cross_attn.v.bias",      [dec_h]),
            (f"dec.blocks.{i}.cross_attn.out.weight",  [dec_h, dec_h]),
            (f"dec.blocks.{i}.cross_attn.out.bias",    [dec_h]),

            (f"dec.blocks.{i}.norm_ff.weight",         [dec_h]),
            (f"dec.blocks.{i}.norm_ff.bias",           [dec_h]),
            (f"dec.blocks.{i}.ff.dense_in.weight",     [dec_h,  dec_in]),
            (f"dec.blocks.{i}.ff.dense_in.bias",       [dec_in]),
            (f"dec.blocks.{i}.ff.dense_out.weight",    [dec_in, dec_h]),
            (f"dec.blocks.{i}.ff.dense_out.bias",      [dec_h]),
        ]

    # ----- decoder final norm -----
    out += [
        ("dec.final_norm.weight", [dec_h]),
        ("dec.final_norm.bias",   [dec_h]),
    ]

    # ----- head (bias only; weight is tied to dec.embed.token.weight) -----
    out += [("head.bias", [vocab])]

    return out


def _cohere_tensors() -> list[Tensor]:
    descriptors = _cohere_tensor_descriptors()
    tensors: list[Tensor] = []
    for idx, (name, ne) in enumerate(descriptors):
        n_elem = 1
        for d in ne:
            n_elem *= d
        tensors.append(
            Tensor(name, ne, GGML_TYPE_F32, _f32_seq(n_elem, idx))
        )
    return tensors


# Token IDs the cohere fixture pins for transcribe_cohere_smoke. Picked
# to be valid token ids in TOY_VOCAB (the Parakeet vocab is reused).
COHERE_TOKEN_IDS = {
    "decoder_start": 1,  # <s>
    "bos":           1,  # <s>
    "eos":           2,  # </s>
    "pad":           0,  # <unk> (reuse; the fixture only needs a valid id)
    "unk":           0,  # <unk>
}


# ---------------------------------------------------------------------------
# Toy qwen3_asr hparams + tensor catalog
# ---------------------------------------------------------------------------
#
# Audio-LLM pattern: audio encoder (3x Conv2d subsampler + N transformer
# blocks + LN/proj1/proj2 head) and a Qwen3 causal LM decoder with
# GQA + per-head Q/K-RMSNorm + SwiGLU + tied lm_head. All cross-field
# invariants the loader enforces are honored here:
#
#   enc_d_model % enc_n_heads == 0
#   dec_n_heads % dec_n_kv_heads == 0
#   dec_hidden_act in {silu, swish}
#   enc_activation == "gelu"
#   fe_type == "mel"
#   dec_tie_word_embeddings == true  (Phase 1.2 load-time assertion)
#   mrope_section_{t,h,w} sum to dec_head_dim / 2
#   enc_output_dim == dec_hidden     (Phase 4.1 load-time assertion)
#
# Tokenizer carries the chat-template pieces the Phase 1.6 resolver
# requires (<|im_start|>, <|im_end|>, Ċ, system, user, assistant) and
# valid in-range ids for audio_{start,end,pad}_token_id.

QWEN3_ASR_HP = {
    # Audio encoder.
    "enc_n_layers":              2,
    "enc_d_model":               16,
    "enc_n_heads":               2,   # head_dim = 8
    "enc_ffn_dim":               32,
    "enc_num_mel_bins":          8,
    "enc_downsample_hidden":     16,
    "enc_output_dim":            16,  # must equal dec_hidden
    "enc_max_source_positions":  64,
    "enc_n_window":              2,
    "enc_n_window_infer":        4,
    "enc_conv_chunksize":        8,
    "enc_activation":            "gelu",

    # Text LM.
    "dec_n_layers":                2,
    "dec_hidden":                  16,
    "dec_intermediate":            32,
    "dec_n_heads":                 2,   # GQA: 2 / 1
    "dec_n_kv_heads":              1,
    "dec_head_dim":                8,
    "dec_hidden_act":              "silu",
    "dec_rms_norm_eps":            1e-6,
    "dec_rope_theta":              10000.0,
    "dec_rope_mrope_section_t":    2,   # 2 + 1 + 1 == 4 == head_dim/2
    "dec_rope_mrope_section_h":    1,
    "dec_rope_mrope_section_w":    1,
    "dec_rope_mrope_interleaved":  True,
    "dec_max_position_embeddings": 128,
    "dec_tie_word_embeddings":     True,
    "dec_vocab_size":              32,

    # Audio-injection ids (indices into the toy vocab).
    "audio_start_token_id": 16,
    "audio_end_token_id":   17,
    "audio_token_id":       18,

    # Frontend (Whisper-style toy mel; same shape as Qwen3-ASR 0.6B in
    # structure, not in numeric size).
    "fe_type":         "mel",
    "fe_num_mels":     8,
    "fe_sample_rate":  16000,
    "fe_n_fft":        16,
    "fe_win_length":   8,
    "fe_hop_length":   4,
    "fe_window":       "hann_periodic",
    "fe_normalize":    "per_utterance",
    "fe_dither":       0.0,
    "fe_pre_emphasis": 0.0,
    "fe_f_min":        0.0,
    "fe_f_max":        8000.0,
    "fe_pad_mode":     "reflect",
    "fe_mel_norm":     "slaney",
    "fe_center":       True,
    "fe_chunk_length": 30,
    "fe_n_samples":    480000,
    "fe_nb_max_frames": 3000,
}


# 32-token toy vocab. IDs chosen so:
#   id  3 -> "<|im_end|>"     (also used as eos_token_id)
#   id  4 -> "\xc4\x8a"       (Ċ: byte-level encoded newline)
#   id 16 -> "<|audio_start|>"
#   id 17 -> "<|audio_end|>"
#   id 18 -> "<|audio_pad|>"
# These pins line up with QWEN3_ASR_HP["audio_*_token_id"] and the
# chat-template pieces resolve_chat_tokens() looks up at load.
QWEN3_ASR_VOCAB: list[str] = [
    "<|unk|>",         # 0
    "<|pad|>",         # 1
    "<|im_start|>",    # 2
    "<|im_end|>",      # 3  (eos)
    "\u010a",          # 4  (Ċ -- byte-level \n; UTF-8: c4 8a)
    "system",          # 5
    "user",            # 6
    "assistant",       # 7
    "\u2581hello",     # 8
    "\u2581world",     # 9
    "\u2581foo",       # 10
    "\u2581bar",       # 11
    "\u2581baz",       # 12
    "\u2581the",       # 13
    "\u2581a",         # 14
    ".",               # 15
    "<|audio_start|>", # 16
    "<|audio_end|>",   # 17
    "<|audio_pad|>",   # 18
    "<|unused_19|>",   # 19
    "<|unused_20|>",   # 20
    "<|unused_21|>",   # 21
    "<|unused_22|>",   # 22
    "<|unused_23|>",   # 23
    "<|unused_24|>",   # 24
    "<|unused_25|>",   # 25
    "<|unused_26|>",   # 26
    "<|unused_27|>",   # 27
    "<|unused_28|>",   # 28
    "<|unused_29|>",   # 29
    "<|unused_30|>",   # 30
    "<|unused_31|>",   # 31
]

# llama.cpp token_type codes: 1=NORMAL, 3=CONTROL, 4=USER_DEFINED,
# 5=UNUSED. Keep it simple here — the loader only checks that the
# lengths match n_tokens; the smoke test does not introspect types.
QWEN3_ASR_TOKEN_TYPES = [3 if QWEN3_ASR_VOCAB[i].startswith("<|") else 1
                         for i in range(len(QWEN3_ASR_VOCAB))]


def _qwen3_asr_hparams_kv() -> list[bytes]:
    hp = QWEN3_ASR_HP
    return [
        # Audio encoder.
        _pack_kv_uint32("stt.qwen3_asr.encoder.n_layers",             hp["enc_n_layers"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.d_model",              hp["enc_d_model"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.n_heads",              hp["enc_n_heads"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.ffn_dim",              hp["enc_ffn_dim"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.num_mel_bins",         hp["enc_num_mel_bins"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.downsample_hidden",    hp["enc_downsample_hidden"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.output_dim",           hp["enc_output_dim"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.max_source_positions", hp["enc_max_source_positions"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.n_window",             hp["enc_n_window"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.n_window_infer",       hp["enc_n_window_infer"]),
        _pack_kv_uint32("stt.qwen3_asr.encoder.conv_chunksize",       hp["enc_conv_chunksize"]),
        _pack_kv_string("stt.qwen3_asr.encoder.activation",           hp["enc_activation"]),
        # Text LM.
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.n_layers",                hp["dec_n_layers"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.hidden_size",             hp["dec_hidden"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.intermediate_size",       hp["dec_intermediate"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.n_heads",                 hp["dec_n_heads"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.n_kv_heads",              hp["dec_n_kv_heads"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.head_dim",                hp["dec_head_dim"]),
        _pack_kv_string ("stt.qwen3_asr.decoder.hidden_act",              hp["dec_hidden_act"]),
        _pack_kv_float32("stt.qwen3_asr.decoder.rms_norm_eps",            hp["dec_rms_norm_eps"]),
        _pack_kv_float32("stt.qwen3_asr.decoder.rope_theta",              hp["dec_rope_theta"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.rope_mrope_section_t",    hp["dec_rope_mrope_section_t"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.rope_mrope_section_h",    hp["dec_rope_mrope_section_h"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.rope_mrope_section_w",    hp["dec_rope_mrope_section_w"]),
        _pack_kv_bool   ("stt.qwen3_asr.decoder.rope_mrope_interleaved",  hp["dec_rope_mrope_interleaved"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.max_position_embeddings", hp["dec_max_position_embeddings"]),
        _pack_kv_bool   ("stt.qwen3_asr.decoder.tie_word_embeddings",     hp["dec_tie_word_embeddings"]),
        _pack_kv_uint32 ("stt.qwen3_asr.decoder.vocab_size",              hp["dec_vocab_size"]),
        # Audio-injection ids.
        _pack_kv_uint32("stt.qwen3_asr.audio_token_id",       hp["audio_token_id"]),
        _pack_kv_uint32("stt.qwen3_asr.audio_start_token_id", hp["audio_start_token_id"]),
        _pack_kv_uint32("stt.qwen3_asr.audio_end_token_id",   hp["audio_end_token_id"]),
        # Frontend.
        _pack_kv_string ("stt.frontend.type",          hp["fe_type"]),
        _pack_kv_uint32 ("stt.frontend.num_mels",      hp["fe_num_mels"]),
        _pack_kv_uint32 ("stt.frontend.sample_rate",   hp["fe_sample_rate"]),
        _pack_kv_uint32 ("stt.frontend.n_fft",         hp["fe_n_fft"]),
        _pack_kv_uint32 ("stt.frontend.win_length",    hp["fe_win_length"]),
        _pack_kv_uint32 ("stt.frontend.hop_length",    hp["fe_hop_length"]),
        _pack_kv_string ("stt.frontend.window",        hp["fe_window"]),
        _pack_kv_string ("stt.frontend.normalize",     hp["fe_normalize"]),
        _pack_kv_float32("stt.frontend.dither",        hp["fe_dither"]),
        _pack_kv_float32("stt.frontend.pre_emphasis",  hp["fe_pre_emphasis"]),
        _pack_kv_float32("stt.frontend.f_min",         hp["fe_f_min"]),
        _pack_kv_float32("stt.frontend.f_max",         hp["fe_f_max"]),
        _pack_kv_string ("stt.frontend.pad_mode",      hp["fe_pad_mode"]),
        _pack_kv_string ("stt.frontend.mel_norm",      hp["fe_mel_norm"]),
        _pack_kv_bool   ("stt.frontend.center",        hp["fe_center"]),
        _pack_kv_uint32 ("stt.frontend.chunk_length",  hp["fe_chunk_length"]),
        _pack_kv_uint32 ("stt.frontend.n_samples",     hp["fe_n_samples"]),
        _pack_kv_uint32 ("stt.frontend.nb_max_frames", hp["fe_nb_max_frames"]),
    ]


def _qwen3_asr_tensor_descriptors() -> list[tuple[str, list[int]]]:
    hp        = QWEN3_ASR_HP
    d_model   = hp["enc_d_model"]
    ffn_dim   = hp["enc_ffn_dim"]
    ds_h      = hp["enc_downsample_hidden"]
    n_mels    = hp["enc_num_mel_bins"]
    out_dim   = hp["enc_output_dim"]
    mel_ds1   = (n_mels + 1) // 2
    mel_ds2   = (mel_ds1 + 1) // 2
    mel_ds3   = (mel_ds2 + 1) // 2
    conv_out_in = ds_h * mel_ds3
    enc_layers = hp["enc_n_layers"]

    dec_h   = hp["dec_hidden"]
    dec_nh  = hp["dec_n_heads"]
    dec_nkv = hp["dec_n_kv_heads"]
    dec_hd  = hp["dec_head_dim"]
    dec_im  = hp["dec_intermediate"]
    q_out   = dec_nh  * dec_hd
    kv_out  = dec_nkv * dec_hd
    dec_layers = hp["dec_n_layers"]
    vocab      = hp["dec_vocab_size"]

    out: list[tuple[str, list[int]]] = []

    # Encoder subsample.
    out += [
        ("enc.conv.0.weight", [3, 3, 1,    ds_h]),
        ("enc.conv.0.bias",   [ds_h]),
        ("enc.conv.1.weight", [3, 3, ds_h, ds_h]),
        ("enc.conv.1.bias",   [ds_h]),
        ("enc.conv.2.weight", [3, 3, ds_h, ds_h]),
        ("enc.conv.2.bias",   [ds_h]),
        ("enc.conv_out.weight", [conv_out_in, d_model]),
    ]

    # Encoder blocks.
    for i in range(enc_layers):
        out += [
            (f"enc.blocks.{i}.norm_attn.weight",    [d_model]),
            (f"enc.blocks.{i}.norm_attn.bias",      [d_model]),
            (f"enc.blocks.{i}.attn.q.weight",       [d_model, d_model]),
            (f"enc.blocks.{i}.attn.q.bias",         [d_model]),
            (f"enc.blocks.{i}.attn.k.weight",       [d_model, d_model]),
            (f"enc.blocks.{i}.attn.k.bias",         [d_model]),
            (f"enc.blocks.{i}.attn.v.weight",       [d_model, d_model]),
            (f"enc.blocks.{i}.attn.v.bias",         [d_model]),
            (f"enc.blocks.{i}.attn.out.weight",     [d_model, d_model]),
            (f"enc.blocks.{i}.attn.out.bias",       [d_model]),
            (f"enc.blocks.{i}.norm_ffn.weight",     [d_model]),
            (f"enc.blocks.{i}.norm_ffn.bias",       [d_model]),
            (f"enc.blocks.{i}.ffn.fc1.weight",      [d_model, ffn_dim]),
            (f"enc.blocks.{i}.ffn.fc1.bias",        [ffn_dim]),
            (f"enc.blocks.{i}.ffn.fc2.weight",      [ffn_dim, d_model]),
            (f"enc.blocks.{i}.ffn.fc2.bias",        [d_model]),
        ]

    # Encoder head.
    out += [
        ("enc.ln_post.weight", [d_model]),
        ("enc.ln_post.bias",   [d_model]),
        ("enc.proj1.weight",   [d_model, d_model]),
        ("enc.proj1.bias",     [d_model]),
        ("enc.proj2.weight",   [d_model, out_dim]),
        ("enc.proj2.bias",     [out_dim]),
    ]

    # Decoder embed (tied to lm_head).
    out += [("dec.token_embd.weight", [dec_h, vocab])]

    # Decoder blocks.
    for i in range(dec_layers):
        out += [
            (f"dec.blocks.{i}.norm_attn.weight",    [dec_h]),
            (f"dec.blocks.{i}.norm_ffn.weight",     [dec_h]),
            (f"dec.blocks.{i}.attn.q.weight",       [dec_h, q_out]),
            (f"dec.blocks.{i}.attn.k.weight",       [dec_h, kv_out]),
            (f"dec.blocks.{i}.attn.v.weight",       [dec_h, kv_out]),
            (f"dec.blocks.{i}.attn.o.weight",       [q_out, dec_h]),
            (f"dec.blocks.{i}.attn.q_norm.weight",  [dec_hd]),
            (f"dec.blocks.{i}.attn.k_norm.weight",  [dec_hd]),
            (f"dec.blocks.{i}.ffn.gate.weight",     [dec_h, dec_im]),
            (f"dec.blocks.{i}.ffn.up.weight",       [dec_h, dec_im]),
            (f"dec.blocks.{i}.ffn.down.weight",     [dec_im, dec_h]),
        ]

    # Decoder final norm (no tied lm_head tensor; the graph reuses
    # dec.token_embd.weight).
    out += [("dec.output_norm.weight", [dec_h])]

    return out


def _qwen3_asr_tensors() -> list[Tensor]:
    descriptors = _qwen3_asr_tensor_descriptors()
    tensors: list[Tensor] = []
    for idx, (name, ne) in enumerate(descriptors):
        n_elem = 1
        for d in ne:
            n_elem *= d
        tensors.append(
            Tensor(name, ne, GGML_TYPE_F32, _f32_seq(n_elem, idx))
        )
    return tensors


# Minimal non-empty Qwen3-ASR chat-template string. The real template
# is ~80 lines of Jinja; the fixture just needs a non-empty string so
# the optional read succeeds. The smoke test does not render it.
QWEN3_ASR_CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


# ---------------------------------------------------------------------------
# Toy ecapa_tdnn (LANGID) hparams + tensor catalog
# ---------------------------------------------------------------------------
#
# The same metadata and tensor contract scripts/convert-ecapa_tdnn.py writes
# for speechbrain/lang-id-voxlingua107-ecapa, at 1/32 width: channels
# [32]*4 + [96], the real kernel sizes / dilations / res2net scale, a real
# 60 x 201 front end, five labels aa..ee plus the alias xx=aa. Weights are
# small seeded pseudo-random values so a forward pass stays well inside float
# range; tests assert structure and invariants, never specific values.

import random as _random

ECAPA_CHANNELS     = [32, 32, 32, 32, 96]
ECAPA_KERNELS      = [5, 3, 3, 3, 1]
ECAPA_DILATIONS    = [1, 2, 3, 4, 1]
ECAPA_SCALE        = 8
ECAPA_SE           = 8
ECAPA_ATT          = 8
ECAPA_EMB          = 16
ECAPA_HID          = 16
ECAPA_N_MELS       = 60
ECAPA_N_FREQ       = 201
ECAPA_LABEL_CODES  = ["aa", "bb", "cc", "dd", "ee"]
ECAPA_LABEL_NAMES  = ["Alpha", "Bravo", "Charlie", "Delta", "Echo"]


def _ecapa_tdnn_hparams_kv(codes: list[str], names: list[str], aliases: list[str],
                           hop_length: int = 160, win_length: int = 400) -> list[bytes]:
    return [
        _pack_kv_string("stt.frontend.type", "speechbrain_fbank"),
        _pack_kv_uint32("stt.frontend.sample_rate", 16000),
        _pack_kv_uint32("stt.frontend.n_fft", 400),
        _pack_kv_uint32("stt.frontend.hop_length", hop_length),
        _pack_kv_uint32("stt.frontend.win_length", win_length),
        _pack_kv_uint32("stt.frontend.num_mels", ECAPA_N_MELS),
        _pack_kv_string("stt.frontend.window", "hamming_periodic"),
        _pack_kv_string("stt.frontend.pad_mode", "constant"),
        _pack_kv_float32("stt.frontend.log_clamp_min", 1e-10),
        _pack_kv_float32("stt.frontend.top_db", 80.0),
        _pack_kv_string("stt.frontend.normalize", "sentence_mean"),
        _pack_kv_array_int32("stt.ecapa_tdnn.channels", ECAPA_CHANNELS),
        _pack_kv_array_int32("stt.ecapa_tdnn.kernel_sizes", ECAPA_KERNELS),
        _pack_kv_array_int32("stt.ecapa_tdnn.dilations", ECAPA_DILATIONS),
        _pack_kv_uint32("stt.ecapa_tdnn.res2net_scale", ECAPA_SCALE),
        _pack_kv_uint32("stt.ecapa_tdnn.se_channels", ECAPA_SE),
        _pack_kv_uint32("stt.ecapa_tdnn.attention_channels", ECAPA_ATT),
        _pack_kv_float32("stt.ecapa_tdnn.asp_eps", 1e-12),
        _pack_kv_uint32("stt.ecapa_tdnn.embedding_dim", ECAPA_EMB),
        _pack_kv_uint32("stt.ecapa_tdnn.classifier_hidden", ECAPA_HID),
        _pack_kv_float32("stt.ecapa_tdnn.classifier_leaky_slope", 0.01),
        _pack_kv_array_string("stt.langid.labels.codes", codes),
        _pack_kv_array_string("stt.langid.labels.names", names),
        _pack_kv_array_string("stt.langid.labels.aliases", aliases),
    ]


def _ecapa_tdnn_tensors(n_labels: int) -> list[Tensor]:
    rng = _random.Random(0)
    out: list[Tensor] = []

    def add(name: str, ne: list[int], values: list[float]) -> None:
        out.append(Tensor(name, ne, GGML_TYPE_F32, _f32_bytes(values)))

    def weight(name: str, ne: list[int]) -> None:
        n = 1
        for d in ne:
            n *= d
        fan_in = ne[0] * (ne[2] if len(ne) == 3 else 1)
        bound = 1.0 / fan_in ** 0.5
        add(name, ne, [rng.uniform(-bound, bound) for _ in range(n)])

    def vec(name: str, n: int, center: float, spread: float) -> None:
        add(name, [n], [center + rng.uniform(-spread, spread) for _ in range(n)])

    def tdnn(prefix: str, ic: int, oc: int, k: int, conv: bool) -> None:
        stem = f"{prefix}.conv" if conv else prefix
        weight(f"{stem}.weight", [ic, oc, k] if conv else [ic, oc])
        vec(f"{stem}.bias", oc, 0.0, 0.05)
        vec(f"{prefix}.bn.scale", oc, 1.0, 0.1)
        vec(f"{prefix}.bn.shift", oc, 0.0, 0.05)

    # Triangular mel-major filterbank, ne = [n_freq, n_mels].
    fb = [0.0] * (ECAPA_N_MELS * ECAPA_N_FREQ)
    for m in range(ECAPA_N_MELS):
        c = 2 + 3 * m
        for k in range(c - 3, c + 4):
            if 0 <= k < ECAPA_N_FREQ:
                fb[m * ECAPA_N_FREQ + k] = 1.0 - abs(k - c) / 4.0
    add("frontend.mel_filterbank", [ECAPA_N_FREQ, ECAPA_N_MELS], fb)

    c, cm, chunk = ECAPA_CHANNELS[0], ECAPA_CHANNELS[-1], ECAPA_CHANNELS[0] // ECAPA_SCALE
    tdnn("blk.0", ECAPA_N_MELS, c, ECAPA_KERNELS[0], conv=True)
    for i in (1, 2, 3):
        tdnn(f"blk.{i}.tdnn1", c, c, 1, conv=False)
        for j in range(ECAPA_SCALE - 1):
            tdnn(f"blk.{i}.res2.{j}", chunk, chunk, ECAPA_KERNELS[i], conv=True)
        tdnn(f"blk.{i}.tdnn2", c, c, 1, conv=False)
        weight(f"blk.{i}.se.c1.weight", [c, ECAPA_SE])
        vec(f"blk.{i}.se.c1.bias", ECAPA_SE, 0.0, 0.05)
        weight(f"blk.{i}.se.c2.weight", [ECAPA_SE, c])
        vec(f"blk.{i}.se.c2.bias", c, 0.0, 0.05)
    for n in (1, 2, 3):
        weight(f"mfa.w{n}.weight", [c, cm])
    vec("mfa.bias", cm, 0.0, 0.05)
    vec("mfa.bn.scale", cm, 1.0, 0.1)
    vec("mfa.bn.shift", cm, 0.0, 0.05)
    for part in ("x", "mean", "std"):
        weight(f"asp.tdnn.{part}.weight", [cm, ECAPA_ATT])
    vec("asp.tdnn.bias", ECAPA_ATT, 0.0, 0.05)
    vec("asp.tdnn.bn.scale", ECAPA_ATT, 1.0, 0.1)
    vec("asp.tdnn.bn.shift", ECAPA_ATT, 0.0, 0.05)
    weight("asp.attn.weight", [ECAPA_ATT, cm])
    vec("asp.attn.bias", cm, 0.0, 0.05)
    weight("fc.weight", [2 * cm, ECAPA_EMB])
    vec("fc.bias", ECAPA_EMB, 0.0, 0.05)
    weight("cls.l1.weight", [ECAPA_EMB, ECAPA_HID])
    vec("cls.l1.bias", ECAPA_HID, 0.0, 0.05)
    weight("cls.out.weight", [ECAPA_HID, n_labels])
    vec("cls.out.bias", n_labels, 0.0, 0.05)
    return out


def _q8_0_blocks(values: list[float]) -> tuple[bytes, list[float]]:
    """ggml's quantize_row_q8_0_ref, plus the values its dequantize_row_q8_0
    gives back (fp16 scale times int8, exact in float)."""
    data = bytearray()
    deq: list[float] = []
    for b in range(0, len(values), 32):
        x = values[b:b + 32]
        d = max(abs(v) for v in x) / 127.0
        inv = 1.0 / d if d else 0.0
        q = [int(math.copysign(math.floor(abs(v * inv) + 0.5), v)) for v in x]
        d16 = struct.pack("<e", d)
        data += d16 + struct.pack("<32b", *q)
        deq += [struct.unpack("<e", d16)[0] * qi for qi in q]
    return bytes(data), deq


def _ecapa_tdnn_q8_0(tensors: list[Tensor], as_f16: bool) -> list[Tensor]:
    """Every 2-D weight the quantizer would make Q8_0 (ne[0] % 32 == 0), as
    Q8_0, or (as_f16) as F16 holding exactly the dequantized Q8_0 values:
    what the ecapa_tdnn loader must produce when it widens Q8_0 to F16."""
    out = []
    for t in tensors:
        if len(t.ne) != 2 or not t.name.endswith(".weight") or t.ne[0] % 32 != 0 or t.name.startswith("frontend."):
            out.append(t)
            continue
        values = list(struct.unpack(f"<{len(t.data) // 4}f", t.data))
        q8, deq = _q8_0_blocks(values)
        if as_f16:
            out.append(Tensor(t.name, t.ne, GGML_TYPE_F16, struct.pack(f"<{len(deq)}e", *deq)))
        else:
            out.append(Tensor(t.name, t.ne, GGML_TYPE_Q8_0, q8))
    return out


def _ecapa_tdnn_gguf(codes: list[str], names: list[str], aliases: list[str], q8_0: str = "",
                     **frontend: int) -> bytes:
    tensors = _ecapa_tdnn_tensors(len(codes))
    if q8_0:
        tensors = _ecapa_tdnn_q8_0(tensors, as_f16=(q8_0 == "as_f16"))
    return _build_full_gguf(
        GGUF_MAGIC,
        [
            _pack_kv_string("general.architecture", "ecapa_tdnn"),
            _pack_kv_string("stt.variant", "ecapa-tdnn-toy"),
            *_ecapa_tdnn_hparams_kv(codes, names, aliases, **frontend),
        ],
        tensors,
    )


# ---------------------------------------------------------------------------
# Toy silero_vad (VAD) model
# ---------------------------------------------------------------------------
#
# The metadata and tensor contract scripts/convert-silero_vad.py writes, at
# the real geometry (the model is only 309K parameters): a real periodic-Hann
# STFT basis and small seeded pseudo-random weights. Tests assert structure,
# invariants and stream/offline parity, never specific values.

SILERO_N_FFT    = 256
SILERO_BINS     = SILERO_N_FFT // 2 + 1
SILERO_CHANNELS = [SILERO_BINS, 128, 64, 64, 128]
SILERO_STRIDES  = [1, 2, 2, 1]
SILERO_HIDDEN   = 128


def _silero_vad_gguf(
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
    extra_kvs: list[bytes] | None = None,
    layout: dict | None = None,
) -> bytes:
    rng = _random.Random(1)
    tensors: list[Tensor] = []

    def add(name: str, ne: list[int], values: list[float]) -> None:
        tensors.append(Tensor(name, ne, GGML_TYPE_F32, _f32_bytes(values)))

    def uniform(name: str, ne: list[int], fan_in: int) -> None:
        n = 1
        for d in ne:
            n *= d
        bound = 1.0 / fan_in ** 0.5
        add(name, ne, [rng.uniform(-bound, bound) for _ in range(n)])

    basis = []
    for half in (0, 1):
        for k in range(SILERO_BINS):
            for n in range(SILERO_N_FFT):
                w = 0.5 - 0.5 * math.cos(2 * math.pi * n / SILERO_N_FFT)
                a = 2 * math.pi * k * n / SILERO_N_FFT
                basis.append(w * (math.cos(a) if half == 0 else -math.sin(a)))
    add("frontend.stft_basis", [SILERO_N_FFT, 2 * SILERO_BINS], basis)
    for i in range(4):
        ic, oc = SILERO_CHANNELS[i], SILERO_CHANNELS[i + 1]
        uniform(f"enc.{i}.conv.weight", [3, ic, oc], 3 * ic)
        uniform(f"enc.{i}.conv.bias", [oc], 3 * ic)
    h = SILERO_HIDDEN
    uniform("lstm.weight_ih", [SILERO_CHANNELS[-1], 4 * h], h)
    uniform("lstm.weight_hh", [h, 4 * h], h)
    uniform("lstm.bias_ih", [4 * h], h)
    uniform("lstm.bias_hh", [4 * h], h)
    uniform("head.weight", [h], h)
    add("head.bias", [1], [0.5])
    return _build_full_gguf(
        GGUF_MAGIC,
        [
            _pack_kv_string("general.architecture", "silero_vad"),
            _pack_kv_string("stt.variant", "silero-vad-toy"),
            _pack_kv_uint32("stt.frontend.sample_rate", 16000),
            _pack_kv_uint32("stt.frontend.n_fft", SILERO_N_FFT),
            _pack_kv_uint32("stt.frontend.hop_length", 128),
            _pack_kv_uint32("stt.vad.frame_samples", 512),
            _pack_kv_uint32("stt.silero_vad.context_samples", 64),
            _pack_kv_uint32("stt.silero_vad.reflect_pad", 64),
            _pack_kv_array_int32("stt.silero_vad.encoder_channels", SILERO_CHANNELS),
            _pack_kv_array_int32("stt.silero_vad.encoder_strides", SILERO_STRIDES),
            _pack_kv_uint32("stt.silero_vad.lstm_hidden", SILERO_HIDDEN),
        ]
        + (extra_kvs or []),
        tensors,
        alignment,
        layout,
    )


def _silero_vad_misaligned_gguf() -> bytes:
    """The toy silero_vad model as a valid GGUF that cannot be memory-mapped.

    general.alignment = 16 and a padding KV sized so the data section starts
    16 bytes past a 32-byte boundary: every tensor lands misaligned for
    ggml's CPU buffers (32-byte TENSOR_ALIGNMENT, which
    ggml_backend_cpu_buffer_from_ptr asserts). The loader must fall back to
    copying the weights and produce the same probabilities as
    arch_silero_vad.gguf.
    """
    for pad in range(64):
        layout: dict = {}
        data = _silero_vad_gguf(
            alignment=16,
            extra_kvs=[
                _pack_kv_uint32("general.alignment", 16),
                _pack_kv_string("test.pad", "x" * pad),
            ],
            layout=layout,
        )
        if layout["data_offset"] % 32 == 16:
            return data
    raise RuntimeError("no padding gives a 16-mod-32 data offset")


class _ToyWeights:
    """Seeded F32 tensors: uniform(+-1/sqrt(fan_in)) weights, norm gains near 1."""

    def __init__(self, seed: int) -> None:
        self.rng = _random.Random(seed)
        self.tensors: list[Tensor] = []

    def add(self, name: str, ne: list[int], values: list[float]) -> None:
        self.tensors.append(Tensor(name, ne, GGML_TYPE_F32, _f32_bytes(values)))

    def uniform(self, name: str, ne: list[int], fan_in: int, lo: float | None = None) -> None:
        bound = 1.0 / fan_in ** 0.5
        self.add(name, ne, [self.rng.uniform(-bound if lo is None else lo, bound) for _ in range(math.prod(ne))])

    def ones(self, name: str, n: int) -> None:
        self.add(name, [n], [1.0 + self.rng.uniform(-0.1, 0.1) for _ in range(n)])


# ---------------------------------------------------------------------------
# Toy smart_turn (TURN) model
# ---------------------------------------------------------------------------
#
# The contract scripts/convert-smart_turn.py writes, at toy size: 8 mel bins,
# d_model 8, 2 layers, a 3200-sample window = 20 mel frames = 10 positions.

ST_MELS, ST_D, ST_HEADS, ST_FFN, ST_LAYERS, ST_POS = 8, 8, 2, 16, 2, 10
ST_MAX_SAMPLES = 2 * ST_POS * 160


def _smart_turn_gguf(max_audio_samples: int = ST_MAX_SAMPLES) -> bytes:
    w = _ToyWeights(7)
    n_freq = 400 // 2 + 1
    w.uniform("frontend.mel_filterbank", [n_freq, ST_MELS], 1, lo=0.0)
    w.add("frontend.window", [400], [0.5 - 0.5 * math.cos(2 * math.pi * n / 400) for n in range(400)])
    d = ST_D
    w.uniform("enc.conv.0.weight", [3, ST_MELS, d], 3 * ST_MELS)
    w.uniform("enc.conv.0.bias", [d], 3 * ST_MELS)
    w.uniform("enc.conv.1.weight", [3, d, d], 3 * d)
    w.uniform("enc.conv.1.bias", [d], 3 * d)
    w.uniform("enc.pos_emb.weight", [d, ST_POS], 1)
    w.ones("enc.final_norm.weight", d)
    w.uniform("enc.final_norm.bias", [d], d)
    for i in range(ST_LAYERS):
        b = f"enc.blocks.{i}."
        w.ones(b + "norm_attn.weight", d)
        w.uniform(b + "norm_attn.bias", [d], d)
        for proj in ("q", "k", "v", "out"):
            w.uniform(b + f"attn.{proj}.weight", [d, d], d)
            if proj != "k":
                w.uniform(b + f"attn.{proj}.bias", [d], d)
        w.ones(b + "norm_ffn.weight", d)
        w.uniform(b + "norm_ffn.bias", [d], d)
        w.uniform(b + "ffn.fc1.weight", [d, ST_FFN], d)
        w.uniform(b + "ffn.fc1.bias", [ST_FFN], d)
        w.uniform(b + "ffn.fc2.weight", [ST_FFN, d], ST_FFN)
        w.uniform(b + "ffn.fc2.bias", [d], ST_FFN)
    w.uniform("head.pool.0.weight", [d, 4], d)
    w.uniform("head.pool.0.bias", [4], d)
    w.uniform("head.pool.2.weight", [4, 1], 4)
    w.uniform("head.pool.2.bias", [1], 4)
    w.uniform("head.cls.0.weight", [d, 6], d)
    w.uniform("head.cls.0.bias", [6], d)
    w.ones("head.cls.1.weight", 6)
    w.uniform("head.cls.1.bias", [6], 6)
    w.uniform("head.cls.4.weight", [6, 3], 6)
    w.uniform("head.cls.4.bias", [3], 6)
    w.uniform("head.cls.6.weight", [3, 1], 3)
    w.uniform("head.cls.6.bias", [1], 3)
    return _build_full_gguf(
        GGUF_MAGIC,
        [
            _pack_kv_string("general.architecture", "smart_turn"),
            _pack_kv_string("stt.variant", "smart-turn-toy"),
            _pack_kv_uint32("stt.smart_turn.encoder.n_layers", ST_LAYERS),
            _pack_kv_uint32("stt.smart_turn.encoder.d_model", d),
            _pack_kv_uint32("stt.smart_turn.encoder.n_heads", ST_HEADS),
            _pack_kv_uint32("stt.smart_turn.encoder.ffn_dim", ST_FFN),
            _pack_kv_uint32("stt.smart_turn.encoder.num_mel_bins", ST_MELS),
            _pack_kv_uint32("stt.smart_turn.encoder.max_source_positions", ST_POS),
            _pack_kv_string("stt.smart_turn.encoder.activation", "gelu"),
            _pack_kv_uint32("stt.smart_turn.max_audio_samples", max_audio_samples),
            _pack_kv_float32("stt.smart_turn.threshold", 0.5),
            _pack_kv_bool("stt.smart_turn.waveform_normalize", True),
            _pack_kv_float32("stt.smart_turn.waveform_normalize_eps", 1e-7),
            _pack_kv_string("stt.frontend.type", "mel"),
            _pack_kv_uint32("stt.frontend.num_mels", ST_MELS),
            _pack_kv_uint32("stt.frontend.sample_rate", 16000),
            _pack_kv_uint32("stt.frontend.n_fft", 400),
            _pack_kv_uint32("stt.frontend.win_length", 400),
            _pack_kv_uint32("stt.frontend.hop_length", 160),
            _pack_kv_string("stt.frontend.window", "hann_periodic"),
            _pack_kv_string("stt.frontend.normalize", "whisper_logmel"),
        ],
        w.tensors,
    )


# ---------------------------------------------------------------------------
# Toy sava (TURN + VAD) model
# ---------------------------------------------------------------------------
#
# The contract scripts/convert-sava.py writes, at toy size: hidden 16, trunk
# [mamba, attention, mamba, attention], 8-frame trunk and 6-frame head
# attention windows (short clips wrap every KV ring), lookahead 2, the real
# 640-sample frame. d_state is 64: ggml_ssm_scan's CPU kernel rounds a
# remainder past its SIMD step (up to 64) differently for a graph's first
# token, which would break stream == run (the real 128 is a multiple).
# It omits stt.sava.speech_threshold and stt.sava.policy.*: the converter
# writes them, the runtime ignores them.

SAVA_MELS, SAVA_D, SAVA_FFN = 8, 16, 32
SAVA_LAYERS = ["mamba", "attention", "mamba", "attention"]
SAVA_SSM = {"expand": 2, "head_dim": 8, "state": 64, "groups": 1, "conv": 4}
SAVA_ATTN = {"heads": 4, "kv": 2, "hd": 8, "window": 8}
SAVA_BRANCH = {"hidden": 16, "ffn": 24, "heads": 2, "kv": 1, "hd": 8, "window": 6}
SAVA_EMBED, SAVA_HORIZONS, SAVA_LOOKAHEAD = 4, [0, 5], 2


def _sava_gguf() -> bytes:
    w = _ToyWeights(11)
    n_fft, n_bins = 400, 201
    basis = []
    for half in (0, 1):
        for k in range(n_bins):
            for n in range(n_fft):
                win = 0.5 - 0.5 * math.cos(2 * math.pi * n / n_fft)
                a = -2 * math.pi * k * n / n_fft
                basis.append(win * (math.cos(a) if half == 0 else math.sin(a)))
    w.add("frontend.dft_basis", [n_fft, 2 * n_bins], basis)
    w.uniform("frontend.mel_filterbank", [n_bins, SAVA_MELS], 1, lo=0.0)
    hd = SAVA_ATTN["hd"]
    w.add("rope.freqs", [hd // 2], [10000.0 ** (-i / (hd // 2)) for i in range(hd // 2)])

    d, row = SAVA_D, 4 * SAVA_MELS + 1
    w.uniform("mixer.proj.weight", [2 * row, d], 2 * row)
    w.ones("mixer.norm_out.weight", d)

    def attn_block(p: str, width: int, heads: int, kv: int, hdim: int) -> None:
        w.ones(p + ".norm_attn.weight", width)
        w.uniform(p + ".attn.qkv.weight", [width, (heads + 2 * kv) * hdim], width)
        w.ones(p + ".attn.q_norm.weight", hdim)
        w.ones(p + ".attn.k_norm.weight", hdim)
        w.uniform(p + ".attn.out.weight", [heads * hdim, width], heads * hdim)

    def mlp(p: str, width: int, ffn: int) -> None:
        w.ones(p + ".norm_mlp.weight", width)
        w.uniform(p + ".mlp.gate.weight", [width, ffn], width)
        w.uniform(p + ".mlp.up.weight", [width, ffn], width)
        w.uniform(p + ".mlp.down.weight", [ffn, width], ffn)

    inner = SAVA_SSM["expand"] * d
    heads = inner // SAVA_SSM["head_dim"]
    conv_dim = inner + 2 * SAVA_SSM["groups"] * SAVA_SSM["state"]
    for i, kind in enumerate(SAVA_LAYERS):
        p = f"trunk.{i}"
        if kind == "mamba":
            w.ones(p + ".norm_mix.weight", d)
            w.uniform(p + ".ssm.in.weight", [d, inner + conv_dim + heads], d)
            w.uniform(p + ".ssm.conv1d.weight", [SAVA_SSM["conv"], conv_dim], SAVA_SSM["conv"])
            w.uniform(p + ".ssm.conv1d.bias", [conv_dim], SAVA_SSM["conv"])
            dts = [math.exp(w.rng.uniform(math.log(1e-3), math.log(1e-1))) for _ in range(heads)]
            w.add(p + ".ssm.dt.bias", [heads], [t + math.log(-math.expm1(-t)) for t in dts])
            w.add(p + ".ssm.a", [1, heads], [-w.rng.uniform(1.0, 16.0) for _ in range(heads)])
            w.ones(p + ".ssm.d", heads)
            w.ones(p + ".ssm.norm_gated.weight", inner)
            w.uniform(p + ".ssm.out.weight", [inner, d], inner)
        else:
            attn_block(p, d, SAVA_ATTN["heads"], SAVA_ATTN["kv"], hd)
        mlp(p, d, SAVA_FFN)
    w.ones("trunk.norm_out.weight", d)

    b = SAVA_BRANCH
    w.ones("head.vad.norm_in.weight", d)
    w.uniform("head.vad.down.weight", [d, b["hidden"]], d)
    attn_block("head.vad.blk", b["hidden"], b["heads"], b["kv"], b["hd"])
    mlp("head.vad.blk", b["hidden"], b["ffn"])
    w.ones("head.vad.norm_out.weight", b["hidden"])
    w.uniform("head.vad.readout.weight", [b["hidden"], 1], 1)
    w.uniform("head.vad.readout.bias", [1], 1)
    w.uniform("head.vad.readout_la.weight", [b["hidden"], 1], 1)
    w.uniform("head.vad.readout_la.bias", [1], 1)
    w.ones("head.turn.norm_in.weight", d)
    w.uniform("head.turn.speech_embed.weight", [SAVA_EMBED], 1)
    w.uniform("head.turn.speech_embed.bias", [SAVA_EMBED], 1)
    w.uniform("head.turn.down.weight", [d + SAVA_EMBED, b["hidden"]], d + SAVA_EMBED)
    attn_block("head.turn.blk", b["hidden"], b["heads"], b["kv"], b["hd"])
    mlp("head.turn.blk", b["hidden"], b["ffn"])
    w.ones("head.turn.norm_out.weight", b["hidden"])
    w.uniform("head.turn.readout.weight", [b["hidden"], len(SAVA_HORIZONS)], 1)
    w.uniform("head.turn.readout.bias", [len(SAVA_HORIZONS)], 1)

    def attn_kv(prefix: str, heads: int, kv: int, hdim: int, window: int) -> list[bytes]:
        return [
            _pack_kv_uint32(prefix + ".num_heads", heads),
            _pack_kv_uint32(prefix + ".num_kv_heads", kv),
            _pack_kv_uint32(prefix + ".head_dim", hdim),
            _pack_kv_uint32(prefix + ".sliding_window", window),
            _pack_kv_float32(prefix + ".rope_theta", 10000.0),
            _pack_kv_bool(prefix + ".xsa", True),
            _pack_kv_float32(prefix + ".xsa_alpha", 1.0),
        ]

    kvs = [
        _pack_kv_string("general.architecture", "sava"),
        _pack_kv_string("stt.variant", "sava-toy"),
        _pack_kv_uint32("stt.frontend.sample_rate", 16000),
        _pack_kv_uint32("stt.frontend.n_fft", n_fft),
        _pack_kv_uint32("stt.frontend.win_length", n_fft),
        _pack_kv_uint32("stt.frontend.hop_length", 160),
        _pack_kv_uint32("stt.frontend.num_mels", SAVA_MELS),
        _pack_kv_uint32("stt.sava.frame_samples", 640),
        _pack_kv_uint32("stt.sava.context_samples", 240),
        _pack_kv_float32("stt.sava.mel_floor", 1e-10),
        _pack_kv_float32("stt.sava.log_energy_floor", 1e-5),
        _pack_kv_uint32("stt.sava.hidden_size", d),
        _pack_kv_uint32("stt.sava.ffn_size", SAVA_FFN),
        _pack_kv_float32("stt.sava.rms_eps", 1e-6),
        _pack_kv_array_string("stt.sava.layers", SAVA_LAYERS),
        _pack_kv_uint32("stt.sava.mixer_context_frames", 2),
        _pack_kv_uint32("stt.sava.mamba.expand", SAVA_SSM["expand"]),
        _pack_kv_uint32("stt.sava.mamba.head_dim", SAVA_SSM["head_dim"]),
        _pack_kv_uint32("stt.sava.mamba.state_size", SAVA_SSM["state"]),
        _pack_kv_uint32("stt.sava.mamba.num_groups", SAVA_SSM["groups"]),
        _pack_kv_uint32("stt.sava.mamba.conv_kernel", SAVA_SSM["conv"]),
        *attn_kv("stt.sava.attention", SAVA_ATTN["heads"], SAVA_ATTN["kv"], hd, SAVA_ATTN["window"]),
        _pack_kv_uint32("stt.sava.vad_branch.hidden_size", b["hidden"]),
        _pack_kv_uint32("stt.sava.vad_branch.ffn_size", b["ffn"]),
        *attn_kv("stt.sava.vad_branch.attention", b["heads"], b["kv"], b["hd"], b["window"]),
        _pack_kv_uint32("stt.sava.turn_branch.hidden_size", b["hidden"]),
        _pack_kv_uint32("stt.sava.turn_branch.ffn_size", b["ffn"]),
        *attn_kv("stt.sava.turn_branch.attention", b["heads"], b["kv"], b["hd"], b["window"]),
        _pack_kv_array_int32("stt.sava.turn_horizons", SAVA_HORIZONS),
        _pack_kv_uint32("stt.sava.vad_embed_size", SAVA_EMBED),
        _pack_kv_uint32("stt.sava.lookahead_frames", SAVA_LOOKAHEAD),
        _pack_kv_float32("stt.sava.no_speech_logit", -30.0),
        _pack_kv_float64("stt.sava.threshold", 0.9),
    ]
    return _build_full_gguf(GGUF_MAGIC, kvs, w.tensors)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"wrote {path} ({len(data)} bytes)")


# Sixteen-token toy vocabulary. Indices used downstream by the tokenizer
# smoke test, so they are pinned here:
#
#   0  <unk>           special, unk_id
#   1  <s>             special, bos_id
#   2  </s>            special, eos_id
#   3  ▁hello          word "hello" with the SentencePiece word-boundary
#                       marker U+2581
#   4  ▁world          word "world" same
#   5  ▁foo
#   6  ▁bar
#   7  ▁baz
#   8  s               continuation piece (no leading marker)
#   9  ed              continuation piece
#  10  ing             continuation piece
#  11  ▁the
#  12  ▁a
#  13  ▁of
#  14  .               punctuation
#  15  <blank>         CTC / transducer blank id
TOY_VOCAB: list[str] = [
    "<unk>",
    "<s>",
    "</s>",
    "\u2581hello",
    "\u2581world",
    "\u2581foo",
    "\u2581bar",
    "\u2581baz",
    "s",
    "ed",
    "ing",
    "\u2581the",
    "\u2581a",
    "\u2581of",
    ".",
    "<blank>",
]
# Sentinel scores. The values are not interesting; the test only checks
# that read-back round-trips and that length-must-match is enforced.
TOY_SCORES = [-float(i) for i in range(len(TOY_VOCAB))]
# Token types: 1 == NORMAL, 2 == UNKNOWN, 3 == CONTROL (matches the
# llama.cpp / whisper.cpp convention). <unk> is UNKNOWN-typed, matching
# the real parakeet converter output (scripts/convert-parakeet.py marks it
# via sp.is_unknown), so the token-type accessors are exercised against
# realistic metadata.
TOY_TOKEN_TYPES = [
    2, 3, 3,        # <unk> <s> </s>
    1, 1, 1, 1, 1,  # ▁hello ▁world ▁foo ▁bar ▁baz
    1, 1, 1,        # s ed ing
    1, 1, 1,        # ▁the ▁a ▁of
    1,              # .
    3,              # <blank>
]


# ---------------------------------------------------------------------------
# Toy cohere_v2 (Cohere Transcribe 2.0) hparams + tensor catalog
# ---------------------------------------------------------------------------
#
# Every KV read_hparams() / TextProcessor::load() requires, at toy dims that
# pass their cross-field checks, and every tensor build_weights() binds (all
# F32), so a full load walks the whole weights phase on the CPU. Two
# subsampling stages (factor 4) so the depthwise + pointwise stage is bound.

COHERE_V2_HP = {
    "enc_n_layers": 2, "enc_d_model": 8, "enc_n_heads": 2, "enc_head_dim": 4, "enc_d_ff": 16,
    "enc_conv_kernel": 3, "sub_factor": 4, "sub_channels": 2, "sub_kernel": 3, "sub_stride": 2,
    "n_mels": 8,
    "dec_n_layers": 1, "dec_d_model": 8, "dec_n_heads": 2, "dec_n_kv_heads": 1, "dec_head_dim": 4,
    "dec_d_ff": 16,
    "ctc_n_classes": 6, "wbh_hidden": 4, "wbh_kernel": 3, "wbh_dilations": [1, 2], "wbh_mel_kernel": 3,
    "fe_n_fft": 16, "fe_win_length": 8, "fe_hop_length": 4,
}

# (piece, token_type): 1 normal, 2 unknown, 3 control.
COHERE_V2_VOCAB = [
    ("<unk>", 2), ("<|nospeech|>", 3), ("<pad>", 3), ("<|endoftext|>", 3),
    ("<|startoftranscript|>", 3), ("<|pnc|>", 3), ("<|startofcontext|>", 3),
    ("<|en|>", 3), ("<|de|>", 3), ("<|unklang|>", 3), ("<|verbatim|>", 3), ("<|clean|>", 3),
    ("\u2581", 1), ("h", 1), ("e", 1), ("l", 1), ("o", 1), ("w", 1), ("r", 1), ("d", 1),
    ("lo", 1), ("\u2581h", 1),
]
COHERE_V2_MERGES = ["l o", "\u2581 h"]


def _pack_kv_array_uint8(key: str, values: bytes) -> bytes:
    return (
        _pack_string(key)
        + struct.pack("<i", GGUF_TYPE_ARRAY)
        + struct.pack("<i", GGUF_TYPE_UINT8)
        + struct.pack("<Q", len(values))
        + bytes(values)
    )


def _cohere_v2_kv() -> list[bytes]:
    hp = COHERE_V2_HP
    pieces = [p for p, _ in COHERE_V2_VOCAB]
    tid = {p: i for i, p in enumerate(pieces)}
    # CTC labels: specials -2 (no label), <unk> 0, normal pieces 0..n_classes-2.
    to_label = [0 if t == 2 else (-2 if t == 3 else i % (hp["ctc_n_classes"] - 1))
                for i, (_, t) in enumerate(COHERE_V2_VOCAB)]
    E, D, P, T = ("stt.cohere_v2.encoder.", "stt.cohere_v2.decoder.", "stt.cohere_v2.prompt.",
                  "stt.cohere_v2.ts.")
    return [
        _pack_kv_string("general.architecture", "cohere_v2"),
        _pack_kv_string("general.name", "Cohere Transcribe 2.0 toy"),
        _pack_kv_string("stt.variant", "cohere-transcribe-2.0-toy"),
        _pack_kv_array_string("general.languages", ["en", "de"]),
        _pack_kv_bool("stt.capability.translate", False),
        _pack_kv_bool("stt.capability.lang_detect", True),
        _pack_kv_bool("stt.capability.streaming", False),
        _pack_kv_bool("stt.capability.speaker_diarization", False),
        _pack_kv_bool("stt.capability.timestamps", True),
        _pack_kv_bool("stt.capability.word_timestamps", True),
        # Frontend.
        _pack_kv_string("stt.frontend.type", "mel"),
        _pack_kv_uint32("stt.frontend.num_mels", hp["n_mels"]),
        _pack_kv_uint32("stt.frontend.sample_rate", 16000),
        _pack_kv_uint32("stt.frontend.n_fft", hp["fe_n_fft"]),
        _pack_kv_uint32("stt.frontend.win_length", hp["fe_win_length"]),
        _pack_kv_uint32("stt.frontend.hop_length", hp["fe_hop_length"]),
        _pack_kv_string("stt.frontend.window", "hann"),
        _pack_kv_string("stt.frontend.normalize", "per_feature"),
        _pack_kv_float32("stt.frontend.dither", 0.0),
        _pack_kv_float32("stt.frontend.pre_emphasis", 0.97),
        _pack_kv_float32("stt.frontend.f_min", 0.0),
        _pack_kv_float32("stt.frontend.f_max", 8000.0),
        _pack_kv_string("stt.frontend.pad_mode", "constant"),
        # Tokenizer (BPE over a toy vocab; a one-unit charsmap trie that
        # matches nothing).
        _pack_kv_string("tokenizer.ggml.model", "bpe"),
        _pack_kv_array_string("tokenizer.ggml.tokens", pieces),
        _pack_kv_array_int32("tokenizer.ggml.token_type", [t for _, t in COHERE_V2_VOCAB]),
        _pack_kv_array_string("tokenizer.ggml.merges", COHERE_V2_MERGES),
        _pack_kv_array_uint8("tokenizer.ggml.precompiled_charsmap", struct.pack("<II", 4, 0)),
        _pack_kv_uint32("tokenizer.ggml.unknown_token_id", tid["<unk>"]),
        _pack_kv_uint32("tokenizer.ggml.bos_token_id", tid["<|startoftranscript|>"]),
        _pack_kv_uint32("tokenizer.ggml.eos_token_id", tid["<|endoftext|>"]),
        _pack_kv_uint32("tokenizer.ggml.padding_token_id", tid["<pad>"]),
        _pack_kv_array_int32("stt.cohere_v2.ctc.token_to_label", to_label),
        # Encoder.
        _pack_kv_uint32(E + "n_layers", hp["enc_n_layers"]),
        _pack_kv_uint32(E + "d_model", hp["enc_d_model"]),
        _pack_kv_uint32(E + "n_heads", hp["enc_n_heads"]),
        _pack_kv_uint32(E + "head_dim", hp["enc_head_dim"]),
        _pack_kv_uint32(E + "d_ff", hp["enc_d_ff"]),
        _pack_kv_string(E + "ffn_act", "swiglu_silu"),
        _pack_kv_bool(E + "mlp_bias", True),
        _pack_kv_float32(E + "ffn_residual_scale", 0.5),
        _pack_kv_string(E + "norm", "rms_norm"),
        _pack_kv_float32(E + "rms_norm_eps", 1e-6),
        _pack_kv_bool(E + "attention_bias", False),
        _pack_kv_bool(E + "attention_output_bias", True),
        _pack_kv_bool(E + "qk_norm", True),
        _pack_kv_float32(E + "rope_theta", 10000.0),
        _pack_kv_string(E + "rope_style", "neox"),
        _pack_kv_uint32(E + "max_position_embeddings", 64),
        _pack_kv_uint32(E + "conv_kernel", hp["enc_conv_kernel"]),
        _pack_kv_bool(E + "conv_bias", True),
        _pack_kv_string(E + "conv_act", "silu"),
        _pack_kv_float32(E + "conv_bn_eps", 1e-5),
        _pack_kv_uint32(E + "subsampling_factor", hp["sub_factor"]),
        _pack_kv_uint32(E + "subsampling_channels", hp["sub_channels"]),
        _pack_kv_uint32(E + "subsampling_kernel", hp["sub_kernel"]),
        _pack_kv_uint32(E + "subsampling_stride", hp["sub_stride"]),
        _pack_kv_string(E + "subsampling_act", "silu"),
        _pack_kv_uint32(E + "num_mel_bins", hp["n_mels"]),
        # Decoder.
        _pack_kv_uint32(D + "n_layers", hp["dec_n_layers"]),
        _pack_kv_uint32(D + "d_model", hp["dec_d_model"]),
        _pack_kv_uint32(D + "n_heads", hp["dec_n_heads"]),
        _pack_kv_uint32(D + "n_kv_heads", hp["dec_n_kv_heads"]),
        _pack_kv_uint32(D + "head_dim", hp["dec_head_dim"]),
        _pack_kv_uint32(D + "cross_n_heads", hp["dec_n_heads"]),
        _pack_kv_uint32(D + "d_ff", hp["dec_d_ff"]),
        _pack_kv_bool(D + "mlp_bias", False),
        _pack_kv_bool(D + "attention_bias", False),
        _pack_kv_float32(D + "rms_norm_eps", 1e-6),
        _pack_kv_float32(D + "rope_theta", 10000.0),
        _pack_kv_string(D + "rope_style", "neox"),
        _pack_kv_uint32(D + "max_position_embeddings", 64),
        _pack_kv_uint32(D + "encoder_d_model", hp["enc_d_model"]),
        _pack_kv_bool(D + "tied_head", True),
        _pack_kv_uint32(D + "vocab_size", len(COHERE_V2_VOCAB)),
        _pack_kv_uint32("stt.cohere_v2.decoder_start_token_id", tid["\u2581"]),
        _pack_kv_uint32("stt.cohere_v2.generation.max_length", 16),
        # Prompt.
        _pack_kv_array_int32(P + "prefix_token_ids",
                             [tid["\u2581"], tid["<|startofcontext|>"], tid["<|startoftranscript|>"],
                              tid["<|pnc|>"]]),
        _pack_kv_array_string(P + "languages", ["de", "en"]),
        _pack_kv_array_int32(P + "language_token_ids", [tid["<|de|>"], tid["<|en|>"]]),
        _pack_kv_uint32(P + "auto_language_token_id", tid["<|unklang|>"]),
        _pack_kv_array_string(P + "transcript_styles", ["verbatim", "clean"]),
        _pack_kv_array_int32(P + "transcript_style_token_ids", [tid["<|verbatim|>"], tid["<|clean|>"]]),
        _pack_kv_string(P + "default_transcript_style", "verbatim"),
        _pack_kv_array_string("stt.cohere_v2.no_space_languages", ["ja", "zh"]),
        # Long-form chunker.
        _pack_kv_float32("stt.cohere_v2.chunk.max_audio_clip_s", 35.0),
        _pack_kv_float32("stt.cohere_v2.chunk.overlap_s", 5.0),
        _pack_kv_uint32("stt.cohere_v2.chunk.energy_window_samples", 1600),
        # Word-timestamp heads.
        _pack_kv_uint32(T + "ctc.layer", 0),
        _pack_kv_uint32(T + "ctc.n_classes", hp["ctc_n_classes"]),
        _pack_kv_uint32(T + "boundary.layer", 1),
        _pack_kv_uint32(T + "boundary.hidden_size", hp["wbh_hidden"]),
        _pack_kv_uint32(T + "boundary.kernel_size", hp["wbh_kernel"]),
        _pack_kv_array_int32(T + "boundary.dilations", hp["wbh_dilations"]),
        _pack_kv_uint32(T + "boundary.mel_proj_kernel", hp["wbh_mel_kernel"]),
        _pack_kv_uint32(T + "boundary.group_norm_groups", 1),
        _pack_kv_float32(T + "boundary.group_norm_eps", 1e-5),
        _pack_kv_string(T + "boundary.act", "gelu_erf"),
        _pack_kv_uint32(T + "subsampling_factor", hp["sub_factor"]),
        _pack_kv_uint32(T + "window_frames", 48),
        _pack_kv_float32(T + "penalty", 0.05),
        _pack_kv_uint32(T + "min_duration_frames", 6),
        _pack_kv_uint32("stt.cohere_v2.ctc.blank_id", hp["ctc_n_classes"] - 1),
    ]


def _cohere_v2_tensor_descriptors() -> list[tuple[str, list[int]]]:
    hp = COHERE_V2_HP
    C, k, d, ff = hp["sub_channels"], hp["sub_kernel"], hp["enc_d_model"], hp["enc_d_ff"]
    hd, kc, D = hp["enc_head_dim"], hp["enc_conv_kernel"], hp["dec_d_model"]
    qd = hp["dec_n_heads"] * hp["dec_head_dim"]
    kvd = hp["dec_n_kv_heads"] * hp["dec_head_dim"]
    dhd, dff, V, H = hp["dec_head_dim"], hp["dec_d_ff"], len(COHERE_V2_VOCAB), hp["wbh_hidden"]
    n_stages = int(math.log2(hp["sub_factor"]))
    freq = hp["n_mels"]
    for _ in range(n_stages):
        freq = (freq + 2 * ((k - 1) // 2) - k) // hp["sub_stride"] + 1

    out: list[tuple[str, list[int]]] = [
        ("frontend.mel_filterbank", [hp["fe_n_fft"] // 2 + 1, hp["n_mels"]]),
        ("frontend.window", [hp["fe_win_length"]]),
        ("enc.pre_encode.conv.0.weight", [k, k, 1, C]),
        ("enc.pre_encode.conv.0.bias", [C]),
    ]
    for s in range(n_stages - 1):
        idw, ipw = 3 * (s + 1) - 1, 3 * (s + 1)
        out += [
            (f"enc.pre_encode.conv.{idw}.weight", [k, k, 1, C]),
            (f"enc.pre_encode.conv.{idw}.bias", [C]),
            (f"enc.pre_encode.conv.{ipw}.weight", [1, 1, C, C]),
            (f"enc.pre_encode.conv.{ipw}.bias", [C]),
        ]
    out += [("enc.pre_encode.out.weight", [C * freq, d]), ("enc.pre_encode.out.bias", [d])]
    for i in range(hp["enc_n_layers"]):
        b = f"enc.blocks.{i}."
        for f in ("ff1", "ff2"):
            out += [
                (b + f"norm_{f}.weight", [d]),
                (b + f"{f}.gate_proj.weight", [d, ff]), (b + f"{f}.up_proj.weight", [d, ff]),
                (b + f"{f}.gate_proj.bias", [ff]), (b + f"{f}.up_proj.bias", [ff]),
                (b + f"{f}.down_proj.weight", [ff, d]), (b + f"{f}.down_proj.bias", [d]),
            ]
        out += [
            (b + "norm_attn.weight", [d]),
            (b + "attn.linear_q.weight", [d, d]), (b + "attn.linear_k.weight", [d, d]),
            (b + "attn.linear_v.weight", [d, d]), (b + "attn.linear_out.weight", [d, d]),
            (b + "attn.linear_out.bias", [d]),
            (b + "attn.q_norm.weight", [hd]), (b + "attn.k_norm.weight", [hd]),
            (b + "norm_conv.weight", [d]),
            (b + "conv.pointwise1.weight", [d, 2 * d]), (b + "conv.pointwise1.bias", [2 * d]),
            (b + "conv.depthwise.weight", [kc, 1, d]), (b + "conv.depthwise.bias", [d]),
            (b + "conv.bn.weight", [d]), (b + "conv.bn.bias", [d]),
            (b + "conv.bn.running_mean", [d]), (b + "conv.bn.running_var", [d]),
            (b + "conv.pointwise2.weight", [d, d]), (b + "conv.pointwise2.bias", [d]),
        ]
    out += [
        ("enc.final_norm.weight", [d]),
        ("enc_dec_proj.weight", [d, D]),
        ("dec.embed.token.weight", [D, V]),
    ]
    for i in range(hp["dec_n_layers"]):
        b = f"dec.blocks.{i}."
        out += [
            (b + "norm_self.weight", [D]),
            (b + "self_attn.q.weight", [D, qd]), (b + "self_attn.k.weight", [D, kvd]),
            (b + "self_attn.v.weight", [D, kvd]), (b + "self_attn.out.weight", [qd, D]),
            (b + "self_attn.q_norm.weight", [dhd]), (b + "self_attn.k_norm.weight", [dhd]),
            (b + "norm_cross.weight", [D]),
            (b + "cross_attn.q.weight", [D, qd]), (b + "cross_attn.k.weight", [D, qd]),
            (b + "cross_attn.v.weight", [D, qd]), (b + "cross_attn.out.weight", [qd, D]),
            (b + "cross_attn.q_norm.weight", [dhd]), (b + "cross_attn.k_norm.weight", [dhd]),
            (b + "norm_ff.weight", [D]),
            (b + "ffn.gate_proj.weight", [D, dff]), (b + "ffn.up_proj.weight", [D, dff]),
            (b + "ffn.down_proj.weight", [dff, D]),
        ]
    out += [
        ("dec.final_norm.weight", [D]),
        ("ts.ctc.weight", [d, hp["ctc_n_classes"]]), ("ts.ctc.bias", [hp["ctc_n_classes"]]),
        ("ts.boundary.enc_proj.weight", [d, H]), ("ts.boundary.enc_proj.bias", [H]),
        ("ts.boundary.subframe_emb", [H, hp["sub_factor"]]),
        ("ts.boundary.mel_proj.weight", [hp["wbh_mel_kernel"], hp["n_mels"], H]),
        ("ts.boundary.mel_proj.bias", [H]),
    ]
    for j in range(len(hp["wbh_dilations"])):
        b = f"ts.boundary.blocks.{j}."
        out += [
            (b + "norm.weight", [H]), (b + "norm.bias", [H]),
            (b + "conv.weight", [hp["wbh_kernel"], H, H]), (b + "conv.bias", [H]),
            (b + "pw.weight", [H, H]), (b + "pw.bias", [H]),
        ]
    out += [("ts.boundary.classifier.weight", [H, 2]), ("ts.boundary.classifier.bias", [2])]
    return out


def _cohere_v2_gguf() -> bytes:
    tensors: list[Tensor] = []
    for idx, (name, ne) in enumerate(_cohere_v2_tensor_descriptors()):
        tensors.append(Tensor(name, ne, GGML_TYPE_F32, _f32_seq(math.prod(ne), idx)))
    return _build_full_gguf(GGUF_MAGIC, _cohere_v2_kv(), tensors)


# ---------------------------------------------------------------------------
# TinyASR synthetic fixtures (generalized metadata contract).
#
# Tensor names/layout follow the generalized converter contract (see
# scripts/convert-tinyasr.py): training-only simple_* projections are
# absent, and both architectures use the metadata arrays/derived keys
# emitted by the converter. The zipformer slice was adapted from PR #350
# by vitarg (credit), extended to the generalized contract and with a
# Zapformer v10 fixture added here. Files are sparse: apart from the header,
# KV section, tensor directory and a few constants, tensor data is a hole
# that reads as zeros.
# ---------------------------------------------------------------------------

_TINYASR_STACK_KEYS = (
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

_TINYASR_ZIP_HP = {
    "n_stacks": 6,
    "encoder_dim": [192, 256, 384, 512, 384, 256],
    "num_encoder_layers": [2, 2, 3, 3, 3, 2],
    "downsampling_factor": [1, 2, 4, 8, 4, 2],
    "num_heads": [4, 4, 4, 8, 4, 4],
    "query_head_dim": [32, 32, 32, 32, 32, 32],
    "value_head_dim": [12, 12, 12, 12, 12, 12],
    "pos_head_dim": [4, 4, 4, 4, 4, 4],
    "feedforward_dim": [512, 768, 1024, 1536, 1024, 768],
    "cnn_module_kernel": [31, 31, 15, 15, 15, 31],
    "decoder_dim": 512,
    "joiner_dim": 512,
    "pos_dim": 48,
    "context": 2,
    "left_context": 128,
    "chunk": 16,
    "shared": 32,
    "lang_size": 1024,
    "n_langs": 3,
    "vocab": 3104,
    "runtime_vocab": 3104,
    "dead_vocab": 0,
    "active_lang_blocks": 3,
    "blank": 0,
}

_TINYASR_ZAP_HP = {
    "n_stacks": 4,
    "encoder_dim": [256, 384, 512, 384],
    "num_encoder_layers": [3, 4, 12, 4],
    "downsampling_factor": [1, 2, 4, 2],
    "num_heads": [4, 4, 4, 4],
    "query_head_dim": [48, 48, 48, 48],
    "value_head_dim": [64, 64, 64, 64],
    "pos_head_dim": [4, 4, 4, 4],
    "feedforward_dim": [1024, 1536, 1536, 1536],
    "cnn_module_kernel": [31, 31, 0, 31],
    "decoder_dim": 512,
    "joiner_dim": 512,
    "pos_dim": 128,
    "num_freqs": 64,
    "context": 6,
    "dec_conv2_k": 4,
    "output_downsampling_factor": 2,
    "first_block_all": 1,
    "left_context": 128,
    "chunk": 16,
    "shared": 2080,
    "lang_size": 0,
    "n_langs": 1,
    "vocab": 2080,
    "runtime_vocab": 2080,
    "dead_vocab": 0,
    "active_lang_blocks": 0,
    "blank": 0,
    "runtime_arch": 1,
}


def _tinyasr_tokens(vocab: int) -> list[str]:
    tokens = ["<blk>", "<sos/eos>", "<unk>", "\u2581"] + [f"t{i}" for i in range(4, vocab)]
    tokens[12] = '"'
    return tokens


def _tinyasr_kvs(
    arch: str,
    variant: str,
    languages: list[str],
    hp: dict,
    *,
    blank: int | None = None,
    token_types_override: list[int] | None = None,
    own_rows: list[str] | None = None,
) -> list[bytes]:
    vocab = hp["vocab"]
    tokens = _tinyasr_tokens(vocab)
    token_types = (
        token_types_override
        if token_types_override is not None
        else [3, 3, 2] + [1] * (vocab - 3)
    )
    token_types[12] = 3  # EOI/EOU control token
    scalars = {
        k: int(v)
        for k, v in hp.items()
        if k not in _TINYASR_STACK_KEYS
        and k not in ("languages", "flags", "chunk_note")
        and isinstance(v, int)
    }
    if blank is not None:
        scalars["blank"] = blank
    scalars.setdefault("checkpoint_vocab_rows", vocab)
    scalars.setdefault("trimmed_vocab_rows", 0)
    scalars.setdefault("dropped_vocab_blocks", 0)
    scalar_keys = (
        "active_lang_blocks",
        "blank",
        "checkpoint_vocab_rows",
        "chunk",
        "context",
        "dead_vocab",
        "dec_conv2_k",
        "decoder_dim",
        "dropped_vocab_blocks",
        "first_block_all",
        "joiner_dim",
        "lang_size",
        "left_context",
        "n_langs",
        "n_stacks",
        "num_freqs",
        "output_downsampling_factor",
        "pos_dim",
        "runtime_arch",
        "runtime_vocab",
        "shared",
        "trimmed_vocab_rows",
        "vocab",
    )
    flags = {
        "has_lang_dec": arch == "zapformer",
        "has_lstm": arch == "zipformer",
        "has_duration_head": True,
        "tdt": True,
        "has_decoder_conv2": arch == "zapformer",
    }
    kvs = [
        _pack_kv_string("general.architecture", "tinyasr"),
        _pack_kv_string("general.name", f"TinyASR {variant.removeprefix('tinyasr-')}"),
        _pack_kv_string("general.basename", "tinyasr"),
        _pack_kv_string("general.organization", "TelegramMessenger"),
        _pack_kv_string("general.license", "apache-2.0"),
        _pack_kv_string("general.repo_url", "https://huggingface.co/TelegramMessenger/TinyASR"),
        _pack_kv_uint32("general.file_type", 0),
        _pack_kv_array_string("general.languages", languages),
        _pack_kv_string("stt.variant", variant),
        _pack_kv_bool("stt.capability.streaming", True),
        _pack_kv_bool("stt.capability.timestamps", True),
        _pack_kv_bool("stt.capability.word_timestamps", True),
        _pack_kv_bool("stt.capability.translate", False),
        _pack_kv_bool("stt.capability.lang_detect", False),
        _pack_kv_bool("stt.capability.speaker_diarization", False),
        _pack_kv_uint32("stt.frontend.sample_rate", 16000),
        _pack_kv_uint32("stt.frontend.num_mels", 80),
        _pack_kv_uint32("stt.frontend.hop_length", 160),
        _pack_kv_uint32("stt.frontend.n_fft", 512),
        _pack_kv_uint32("stt.frontend.win_length", 400),
        _pack_kv_string("stt.frontend.window", "povey"),
        _pack_kv_string("stt.frontend.normalize", "none"),
        _pack_kv_float32("stt.frontend.pre_emphasis", 0.97),
        _pack_kv_float32("stt.frontend.dither", 0.0),
        _pack_kv_string("stt.tinyasr.arch", arch),
    ]
    for key in scalar_keys:
        if key in scalars:
            kvs.append(_pack_kv_uint32(f"stt.tinyasr.{key}", scalars[key]))
    for key in _TINYASR_STACK_KEYS:
        kvs.append(_pack_kv_array_int32(f"stt.tinyasr.{key}", hp[key]))
    for key in sorted(flags):
        kvs.append(_pack_kv_bool(f"stt.tinyasr.{key}", flags[key]))
    if own_rows is None:
        own_rows = [""] * len(languages)
    if len(own_rows) != len(languages):
        raise ValueError("own_rows length must match languages")
    for i, chars in enumerate(own_rows):
        kvs.append(_pack_kv_string(f"stt.tinyasr.own.{i}", chars))
    kvs += [
        _pack_kv_string("tokenizer.ggml.model", "bpe"),
        _pack_kv_array_string("tokenizer.ggml.tokens", tokens),
        _pack_kv_array_int32("tokenizer.ggml.token_type", token_types),
        _pack_kv_uint32("tokenizer.ggml.blank_token_id", scalars["blank"]),
        _pack_kv_uint32("tokenizer.ggml.bos_token_id", 1),
        _pack_kv_uint32("tokenizer.ggml.eos_token_id", 1),
        _pack_kv_uint32("tokenizer.ggml.unknown_token_id", 2),
    ]
    return kvs


def _tinyasr_zipformer_descriptors() -> list[tuple[str, list[int]]]:
    hp = _TINYASR_ZIP_HP
    out: list[tuple[str, list[int]]] = []

    def add(name: str, pt_shape) -> None:
        if isinstance(pt_shape, int):
            pt_shape = (pt_shape,)
        ne = [1] if not pt_shape else list(reversed(pt_shape))
        if len(name.encode("utf-8")) > 63:
            raise ValueError(f"fixture name too long: {name}")
        out.append((name, ne))

    d0 = hp["encoder_dim"][0]
    ddim = hp["decoder_dim"]
    jdim = hp["joiner_dim"]
    vocab = hp["vocab"]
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
    add("encoder_embed.out_norm.log_scale", ())
    add("lang_embed.weight", (16, d0))

    for s in range(hp["n_stacks"]):
        d = hp["encoder_dim"][s]
        h = hp["num_heads"][s]
        f = hp["feedforward_dim"][s]
        k = hp["cnn_module_kernel"][s]
        qd = hp["query_head_dim"][s]
        vd = hp["value_head_dim"][s]
        pd = hp["pos_head_dim"][s]
        if s > 0:
            add(f"enc.{s}.downsample.bias", (hp["downsampling_factor"][s],))
            add(f"enc.{s}.out_combiner.bypass_scale", (d,))
        for j in range(hp["num_encoder_layers"][s]):
            p = f"enc.{s}.{j}."
            add(p + "bypass.bypass_scale", (d,))
            add(p + "bypass_mid.bypass_scale", (d,))
            add(p + "bypass_scale", (d,))
            add(p + "norm.bias", (d,))
            add(p + "norm.log_scale", ())
            add(p + "attn.in_proj.weight", (h * (2 * qd + pd), d))
            add(p + "attn.in_proj.bias", (h * (2 * qd + pd),))
            add(p + "attn.linear_pos.weight", (h * pd, hp["pos_dim"]))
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
                add(p + f"sa{n}.in_proj.weight", (h * vd, d))
                add(p + f"sa{n}.in_proj.bias", (h * vd,))
                add(p + f"sa{n}.out_proj.weight", (d, h * vd))
                add(p + f"sa{n}.out_proj.bias", (d,))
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
    add("decoder.embedding.weight", (vocab, ddim))
    add("decoder.conv.weight", (ddim, 4, hp["context"]))
    add("decoder.lstm.weight_ih_l0", (4 * ddim, ddim))
    add("decoder.lstm.weight_hh_l0", (4 * ddim, ddim))
    add("decoder.lstm.bias_ih_l0", (4 * ddim,))
    add("decoder.lstm.bias_hh_l0", (4 * ddim,))
    add("decoder.lstm_gate_m.g", ())
    add("decoder.lstm_proj.weight", (ddim, ddim))
    add("joiner.encoder_proj.weight", (jdim, max(hp["encoder_dim"])))
    add("joiner.encoder_proj.bias", (jdim,))
    add("joiner.decoder_proj.weight", (jdim, ddim))
    add("joiner.decoder_proj.bias", (jdim,))
    add("joiner.output_linear.weight", (vocab, jdim))
    add("joiner.output_linear.bias", (vocab,))
    add("joiner.duration_linear.weight", (5, jdim))
    add("joiner.duration_linear.bias", (5,))
    return out


def _tinyasr_zapformer_descriptors() -> list[tuple[str, list[int]]]:
    hp = _TINYASR_ZAP_HP
    out: list[tuple[str, list[int]]] = []

    def add(name: str, pt_shape) -> None:
        if isinstance(pt_shape, int):
            pt_shape = (pt_shape,)
        ne = [1] if not pt_shape else list(reversed(pt_shape))
        if len(name.encode("utf-8")) > 63:
            raise ValueError(f"fixture name too long: {name}")
        out.append((name, ne))

    d0 = hp["encoder_dim"][0]
    ddim = hp["decoder_dim"]
    jdim = hp["joiner_dim"]
    vocab = hp["vocab"]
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
    add("enc.out_norm.eps", ())
    add("enc.out_norm.scale", ())
    add("lang_embed.weight", (16, d0))
    add("lang_dec.weight", (16, ddim))

    for s in range(hp["n_stacks"]):
        d = hp["encoder_dim"][s]
        h = hp["num_heads"][s]
        ff = hp["feedforward_dim"][s]
        k = hp["cnn_module_kernel"][s]
        qd = hp["query_head_dim"][s]
        vd = hp["value_head_dim"][s]
        pd = hp["pos_head_dim"][s]
        add(f"enc.{s}.proj.weight", (d, d0 * hp["downsampling_factor"][s]))
        add(f"enc.{s}.residual_scales", (hp["num_encoder_layers"][s] + 1,))
        add(f"enc.{s}.input_scale", (1,))
        for j in range(hp["num_encoder_layers"][s]):
            p = f"enc.{s}.{j}."
            add(p + "norm.ballast_frames", ())
            add(p + "norm.ballast_rms", ())
            add(p + "norm.offset", ())
            add(p + "norm.scale", ())
            add(p + "ff1.in_proj.weight", (ff, d))
            add(p + "ff1.in_proj.bias", (ff,))
            add(p + "ff1.out_proj.weight", (d, ff))
            add(p + "ff1.out_proj.bias", (d,))
            if k > 0:
                add(p + "ff2.in_proj.weight", (ff, d))
                add(p + "ff2.in_proj.bias", (ff,))
                add(p + "ff2.out_proj.weight", (d, ff))
                add(p + "ff2.out_proj.bias", (d,))
            add(p + "sa.in_norm.eps", ())
            add(p + "sa.in_norm.scale", ())
            add(p + "sa.qkp_in_proj.weight", (h * (2 * qd + pd), d))
            add(p + "sa.qkp_in_proj.bias", (h * (2 * qd + pd),))
            add(p + "sa.vg_in_proj.weight", (3 * h * vd, d))
            add(p + "sa.vg_in_proj.bias", (3 * h * vd,))
            add(p + "sa.out_proj.weight", (d, h * vd))
            add(p + "sa.out_proj.bias", (d,))
            add(p + "sa.rel_pos.weight", (h, pd, 2 * hp["num_freqs"]))
            add(p + "sa.wmean.weights", (h * vd,))
            if k > 0:
                add(p + "conv.in_proj.weight", (2 * d, d))
                add(p + "conv.in_proj.bias", (2 * d,))
                add(p + "conv.out_proj.weight", (d, d))
                add(p + "conv.out_proj.bias", (d,))
                add(p + "conv.dw.weight", (d, 1, k))
                add(p + "conv.wmean.weights", (d,))

    add("decoder.embedding.weight", (vocab, ddim))
    k1 = hp["context"] - hp["dec_conv2_k"] + 1
    add("decoder.conv.weight", (ddim, 4, k1))
    add("decoder.conv2_dw.weight", (ddim, 1, hp["dec_conv2_k"]))
    add("decoder.conv2_dw.bias", (ddim,))
    add("decoder.conv2_in.weight", (ddim, ddim))
    add("decoder.conv2_in.bias", (ddim,))
    add("decoder.conv2_out.weight", (ddim, ddim // 2))
    add("decoder.conv2_gate.g", ())
    add("joiner.encoder_proj.weight", (jdim, max(hp["encoder_dim"])))
    add("joiner.encoder_proj.bias", (jdim,))
    add("joiner.decoder_proj.weight", (jdim, ddim))
    add("joiner.decoder_proj.bias", (jdim,))
    add("joiner.output_linear.weight", (vocab, jdim))
    add("joiner.output_linear.bias", (vocab,))
    add("joiner.duration_linear.weight", (5, jdim))
    add("joiner.duration_linear.bias", (5,))
    return out


def _pack_tensor_info_raw(
    name: str, ne: list[int], dtype: int, data_offset: int
) -> bytes:
    body = _pack_string(name)
    body += struct.pack("<I", len(ne))
    for d in ne:
        body += struct.pack("<q", d)
    body += struct.pack("<i", dtype)
    body += struct.pack("<Q", data_offset)
    return body


def _mark_sparse(out) -> None:
    # NTFS allocates a file's whole extent unless it is flagged sparse first.
    # Elsewhere, seeking past the end already leaves a hole.
    if sys.platform != "win32":
        return
    import ctypes
    import msvcrt

    returned = ctypes.c_ulong()
    ctypes.windll.kernel32.DeviceIoControl(
        ctypes.c_void_p(msvcrt.get_osfhandle(out.fileno())),
        0x000900C4,  # FSCTL_SET_SPARSE
        None, 0, None, 0, ctypes.byref(returned), None,
    )


def _tinyasr_emitting_values(
    descriptors: list[tuple[str, list[int]]]
) -> dict[str, list[float]]:
    # Keeps the otherwise all-zero model finite and makes it emit token 4 with
    # a one-frame duration, so streaming produces text.
    values = {
        "joiner.output_linear.bias": [0.0, 0.0, 0.0, 0.0, 1.0],
        "joiner.duration_linear.bias": [0.0, 1.0],
    }
    for name, ne in descriptors:
        if name.endswith((".eps", ".ballast_rms", ".ballast_frames", "norm.bias")):
            values[name] = [1.0] * math.prod(ne)
    return values


def _write_tinyasr_sparse(
    path: Path,
    kv_blobs: list[bytes],
    descriptors: list[tuple[str, list[int]]],
    values: dict[str, list[float]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    directory = bytearray()
    offsets = {}
    offset = 0
    for name, ne in descriptors:
        directory += _pack_tensor_info_raw(name, ne, GGML_TYPE_F32, offset)
        offsets[name] = offset
        offset += _ggml_pad(4 * math.prod(ne))
    with path.open("wb") as out:
        _mark_sparse(out)
        out.write(struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(descriptors), len(kv_blobs)))
        out.write(b"".join(kv_blobs))
        out.write(directory)
        out.write(b"\x00" * ((-out.tell()) % GGUF_DEFAULT_ALIGNMENT))
        data_start = out.tell()
        # Not truncate(): on Windows it writes the zeros out.
        out.seek(data_start + offset - 1)
        out.write(b"\x00")
        for name, data in (values or {}).items():
            out.seek(data_start + offsets[name])
            out.write(struct.pack(f"<{len(data)}f", *data))


def _emit_tinyasr_fixtures(out_dir: Path) -> None:
    zip_langs = ["en", "ru", "uk"]
    zip_own = ["", "ёЁ", "єЄ"]  # sample per-row own.json values (en absent)
    zip_kvs = _tinyasr_kvs("zipformer", "tinyasr-en-ru-uk", zip_langs, _TINYASR_ZIP_HP, own_rows=zip_own)
    zip_desc = _tinyasr_zipformer_descriptors()
    _write_tinyasr_sparse(
        out_dir / "arch_tinyasr.gguf", zip_kvs, zip_desc, _tinyasr_emitting_values(zip_desc)
    )

    # Variant with a wrong duration-head shape: metadata-only load succeeds,
    # full weight load must reject the shape.
    bad_desc = [
        (name, [512, 4] if name == "joiner.duration_linear.weight" else
               ([4] if name == "joiner.duration_linear.bias" else ne))
        for name, ne in zip_desc
    ]
    _write_tinyasr_sparse(out_dir / "arch_tinyasr_bad_shape.gguf", zip_kvs, bad_desc)

    # Header-only invalid metadata variants (duplicate language tag / blank id).
    # Language row order is metadata-defined for all packs; a duplicate tag is
    # the invalid case the generalized loader rejects.
    _write(
        out_dir / "arch_tinyasr_bad_languages.gguf",
        _build_header(
            GGUF_MAGIC,
            _tinyasr_kvs("zipformer", "tinyasr-en-ru-uk", ["en", "ru", "ru"], _TINYASR_ZIP_HP),
        ),
    )
    _write(
        out_dir / "arch_tinyasr_bad_blank.gguf",
        _build_header(
            GGUF_MAGIC,
            _tinyasr_kvs("zipformer", "tinyasr-en-ru-uk", zip_langs, _TINYASR_ZIP_HP, blank=1,
                         own_rows=zip_own),
        ),
    )

    zap_hp = dict(_TINYASR_ZAP_HP)
    zap_hp["n_langs"] = 1
    zap_kvs = _tinyasr_kvs("zapformer", "tinyasr-am", ["am"], zap_hp, own_rows=["ሀሁ"])
    zap_desc = _tinyasr_zapformer_descriptors()
    _write_tinyasr_sparse(
        out_dir / "arch_tinyasr_zapformer.gguf",
        zap_kvs,
        zap_desc,
        _tinyasr_emitting_values(zap_desc),
    )

    # Header-only Zapformer geometry the runtime cannot run.
    for suffix, overrides in (
        ("context", {"context": 17}),
        ("chunk", {"chunk": 2, "downsampling_factor": [1, 2, 2, 2]}),
        ("downsampling", {"output_downsampling_factor": 3}),
        ("decoder_dim", {"decoder_dim": 1024}),
        ("langs", {"n_langs": 17}),
        ("freqs", {"num_freqs": 32}),
        ("encoder_dim", {"encoder_dim": [128, 384, 512, 384]}),
        ("odd_factor", {"downsampling_factor": [1, 1, 1, 1]}),
        ("uneven_factor", {"downsampling_factor": [1, 4, 6, 2], "chunk": 24, "left_context": 120}),
    ):
        hp = dict(zap_hp, **overrides)
        kvs = _tinyasr_kvs("zapformer", "tinyasr-am", ["am"], hp, own_rows=["ሀሁ"])
        _write(out_dir / f"arch_tinyasr_bad_zap_{suffix}.gguf", _build_header(GGUF_MAGIC, kvs))


def emit_fixtures(out_dir: Path) -> None:
    # Recognized architecture; no tokenizer payload. The Parakeet handler
    # rejects this with TRANSCRIBE_ERR_GGUF in 2B because tokenizer load
    # is now part of the contract.
    _write(
        out_dir / "arch_parakeet.gguf",
        _build_header(
            GGUF_MAGIC,
            _string_kvs(
                [
                    ("general.architecture", "parakeet"),
                    ("stt.variant", "tdt-0.6b-v2"),
                ]
            ),
        ),
    )

    # Recognized SenseVoice arch; no tokenizer / hparam payload. The
    # SenseVoice handler is reached, then rejects with
    # TRANSCRIBE_ERR_GGUF because the rest of the contract is missing.
    _write(
        out_dir / "arch_sensevoice.gguf",
        _build_header(
            GGUF_MAGIC,
            _string_kvs(
                [
                    ("general.architecture", "sensevoice"),
                    ("stt.variant", "sensevoice-small"),
                ]
            ),
        ),
    )

    # Same for FunASR-Nano (audio-llm arch).
    _write(
        out_dir / "arch_funasr_nano.gguf",
        _build_header(
            GGUF_MAGIC,
            _string_kvs(
                [
                    ("general.architecture", "funasr_nano"),
                    ("stt.variant", "fun-asr-nano-2512"),
                ]
            ),
        ),
    )

    # Architecture string the registry has never heard of.
    _write(
        out_dir / "arch_unknown.gguf",
        _build_header(
            GGUF_MAGIC,
            _string_kvs([("general.architecture", "banana")]),
        ),
    )

    # Bad magic. Everything after the magic is a structurally valid
    # header so we are testing magic-rejection specifically, not "the
    # file is short and the loader fails on something else first".
    _write(
        out_dir / "corrupt_magic.gguf",
        _build_header(
            b"NOPE",
            _string_kvs([("general.architecture", "parakeet")]),
        ),
    )

    # Recognized arch + complete minimal Parakeet model. The fixture
    # has tokenizer + capabilities (defaulted) + parakeet hparams +
    # all 78 weight tensors with deterministic toy fp32 data. The
    # loader walks every code path on this file: arch dispatch,
    # tokenizer ingest, capability KV (absent → family defaults),
    # languages KV (absent → information gap), parakeet hparams,
    # second-pass GGUF open with tensor data, build_parakeet_weights.
    assert len(TOY_VOCAB) == 16
    assert len(TOY_SCORES) == len(TOY_VOCAB)
    assert len(TOY_TOKEN_TYPES) == len(TOY_VOCAB)
    tokenizer_kv = [
        _pack_kv_string("tokenizer.ggml.model", "unigram"),
        _pack_kv_array_string("tokenizer.ggml.tokens", TOY_VOCAB),
        _pack_kv_array_float32("tokenizer.ggml.scores", TOY_SCORES),
        _pack_kv_array_int32("tokenizer.ggml.token_type", TOY_TOKEN_TYPES),
        _pack_kv_uint32("tokenizer.ggml.unknown_token_id", 0),
        _pack_kv_uint32("tokenizer.ggml.bos_token_id", 1),
        _pack_kv_uint32("tokenizer.ggml.eos_token_id", 2),
        _pack_kv_uint32("tokenizer.ggml.blank_token_id", 15),
    ]
    parakeet_hparams_kv = _parakeet_hparams_kv()
    parakeet_tensors    = _parakeet_tensors()

    _write(
        out_dir / "tokenizer_minimal.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "tdt-0.6b-v2"),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors,
        ),
    )

    # v3 fixture: same toy vocabulary, same hparams, same tensor
    # catalog — only the descriptive metadata (variant string) and
    # the capability + language KV differ. Pins "v2 vs v3 are the
    # same code path" structurally: build_parakeet_weights walks the
    # same 78 tensors regardless of which fixture it's called on,
    # and only the post-load capability struct differs.
    _write(
        out_dir / "tokenizer_minimal_v3.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "tdt-0.6b-v3"),
                # Capability KV: v3 adds language detect.
                _pack_kv_bool("stt.capability.lang_detect", True),
                # Languages: toy four-language list, not the full 25
                # NeMo emits. The real list arrives in 2C with the
                # converter; the test only needs to assert that the
                # array round-trips and the count matches.
                _pack_kv_array_string(
                    "general.languages",
                    ["en", "de", "fr", "es"],
                ),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors,
        ),
    )

    # Prompt-conditioned variant (nemotron-3.5 / nemotron-labs-unified
    # style). Same toy model plus a 4-slot one-hot language prompt MLP and
    # a dictionary shaped like the real one: aliases sharing a slot with
    # an advertised code (en-US/English -> en's slot 0), a region key on a
    # different slot than its bare code (es-ES slot 1 vs es slot 2), and
    # auto on its own slot. Advertises only "en" and "es", so the
    # source-language gate must accept en-US/English/auto as aliases and
    # reject es-ES (a slot no advertised language selects).
    d_model     = PARAKEET_HP["enc_d_model"]
    n_prompts   = 4
    prompt_h    = 4
    prompt_dict = [("en-US", 0), ("en", 0), ("English", 0), ("es-ES", 1), ("es", 2), ("auto", 3)]
    prompt_descriptors = [
        ("prompt.mlp.0.weight", [d_model + n_prompts, prompt_h]),
        ("prompt.mlp.0.bias",   [prompt_h]),
        ("prompt.mlp.2.weight", [prompt_h, d_model]),
        ("prompt.mlp.2.bias",   [d_model]),
    ]
    prompt_tensors = [
        Tensor(name, ne, GGML_TYPE_F32, _f32_seq(ne[0] * (ne[1] if len(ne) > 1 else 1), i))
        for i, (name, ne) in enumerate(prompt_descriptors)
    ]
    _write(
        out_dir / "tokenizer_minimal_prompt.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "rnnt-prompt-toy"),
                _pack_kv_bool("stt.capability.lang_detect", True),
                _pack_kv_array_string("general.languages", ["en", "es"]),
                _pack_kv_uint32("stt.parakeet.prompt.num_prompts", n_prompts),
                _pack_kv_uint32("stt.parakeet.prompt.hidden", prompt_h),
                _pack_kv_string("stt.parakeet.prompt.field", "target_lang"),
                _pack_kv_string("stt.parakeet.prompt.activation", "relu"),
                _pack_kv_array_string("stt.parakeet.prompt.dictionary.locales", [k for k, _ in prompt_dict]),
                _pack_kv_array_int32("stt.parakeet.prompt.dictionary.indices", [v for _, v in prompt_dict]),
                _pack_kv_uint32("stt.parakeet.prompt.auto_id", 3),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors + prompt_tensors,
        ),
    )

    # Streaming-capability variant. Same toy vocabulary, same hparams,
    # same tensor catalog as v2 — but adds stt.capability.streaming = true
    # to flip caps.supports_streaming on at the model surface. The
    # parakeet family has no streaming hooks wired, so this fixture
    # exists specifically to exercise the dispatcher's "all three
    # required hooks (begin/feed/finalize) must be present" guard:
    # capability KV says yes, transcribe_stream_begin still returns
    # NOT_IMPLEMENTED.
    _write(
        out_dir / "tokenizer_minimal_streaming.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "tdt-0.6b-stream-toy"),
                _pack_kv_bool("stt.capability.streaming", True),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors,
        ),
    )

    # Translation-capability KV override. Same toy parakeet vocabulary,
    # hparams, and tensor catalog — but carries stt.capability.translate
    # = true. The parakeet family default is supports_translate=false, so
    # this fixture pins that the loader reads the canonical capability KV
    # and flips the flag on. It also carries target-language and pair
    # metadata for the shared TRANSLATE validation gates.
    _write(
        out_dir / "tokenizer_minimal_translate.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "tdt-0.6b-translate-toy"),
                _pack_kv_bool("stt.capability.translate", True),
                _pack_kv_array_string(
                    "stt.translation.target_languages",
                    ["en", "de", "fr"],
                ),
                _pack_kv_array_string(
                    "stt.translation.pairs",
                    ["en>de", "de>en"],
                ),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors,
        ),
    )

    # Cache-aware streaming variant (ChunkedLimited, nemotron-style).
    # Adds the att_context_style + flat (left, right) menu so the
    # parakeet stream_begin hook routes into the cache-aware path and
    # reaches the att_context_right validation. Built specifically to
    # exercise the "sentinel value < -1 is INVALID_ARG" reject; the
    # encoder graph never runs because the test asserts rejection
    # before any compute.
    # Cache-aware uses the causal-pre-encode pad in the loader, which
    # changes the expected pre_in dimension of enc.pre_encode.out.weight.
    # Build a separate tensor list for this fixture so the shape check
    # the loader runs at load time passes.
    parakeet_tensors_causal = _parakeet_tensors(causal_pre_encode=True)
    _write(
        out_dir / "tokenizer_minimal_streaming_cache_aware.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "tdt-0.6b-cache-aware-toy"),
                _pack_kv_bool("stt.capability.streaming", True),
                _pack_kv_string("stt.parakeet.encoder.att_context_style",
                                "chunked_limited"),
                # Menu mirrors nemotron-speech-streaming-en-0.6b:
                # right ∈ {13, 6, 1, 0}, left = 70 throughout. Flat
                # (left, right) pairs; choices[0] is the default.
                _pack_kv_array_int32(
                    "stt.parakeet.encoder.att_context_size_choices",
                    [70, 13, 70, 6, 70, 1, 70, 0]),
                _pack_kv_int32("stt.parakeet.encoder.att_context_left",  70),
                _pack_kv_int32("stt.parakeet.encoder.att_context_right", 13),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors_causal,
        ),
    )

    # Chunked-attention buffered streaming variant (ChunkedLimitedWithRc,
    # parakeet-unified-style). Adds the three context menus so the
    # parakeet stream_begin hook routes into the buffered path and
    # reaches the per-field ms validation. Same purpose as above:
    # exercise rejection of sentinel values < -1.
    _write(
        out_dir / "tokenizer_minimal_streaming_buffered.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "tdt-0.6b-buffered-toy"),
                _pack_kv_bool("stt.capability.streaming", True),
                _pack_kv_string("stt.parakeet.encoder.att_context_style",
                                "chunked_limited_with_rc"),
                # Mirrors parakeet-unified-en-0.6b's menu shape.
                _pack_kv_array_int32(
                    "stt.parakeet.encoder.att_chunk_left_choices",  [70]),
                _pack_kv_array_int32(
                    "stt.parakeet.encoder.att_chunk_chunk_choices", [1, 2, 7, 13]),
                _pack_kv_array_int32(
                    "stt.parakeet.encoder.att_chunk_right_choices", [0, 1, 2, 4, 7, 13]),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors,
        ),
    )

    # Prompt-conditioned buffered-streaming variant
    # (nemotron-labs-unified-style): the buffered fixture's
    # chunked_limited_with_rc menus plus the prompt fixture's dictionary and
    # MLP. Exercises stream_begin's language gate and the offline
    # full-attention switch (hparams_longform) on a unified-style model.
    _write(
        out_dir / "tokenizer_minimal_prompt_buffered.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "parakeet"),
                _pack_kv_string("stt.variant", "rnnt-prompt-buffered-toy"),
                _pack_kv_bool("stt.capability.streaming", True),
                _pack_kv_bool("stt.capability.lang_detect", True),
                _pack_kv_array_string("general.languages", ["en", "es"]),
                _pack_kv_string("stt.parakeet.encoder.att_context_style",
                                "chunked_limited_with_rc"),
                _pack_kv_array_int32(
                    "stt.parakeet.encoder.att_chunk_left_choices",  [70]),
                _pack_kv_array_int32(
                    "stt.parakeet.encoder.att_chunk_chunk_choices", [1, 2, 7, 13]),
                _pack_kv_array_int32(
                    "stt.parakeet.encoder.att_chunk_right_choices", [0, 1, 2, 4, 7, 13]),
                _pack_kv_uint32("stt.parakeet.prompt.num_prompts", n_prompts),
                _pack_kv_uint32("stt.parakeet.prompt.hidden", prompt_h),
                _pack_kv_string("stt.parakeet.prompt.field", "target_lang"),
                _pack_kv_string("stt.parakeet.prompt.activation", "relu"),
                _pack_kv_array_string("stt.parakeet.prompt.dictionary.locales", [k for k, _ in prompt_dict]),
                _pack_kv_array_int32("stt.parakeet.prompt.dictionary.indices", [v for _, v in prompt_dict]),
                _pack_kv_uint32("stt.parakeet.prompt.auto_id", 3),
                *tokenizer_kv,
                *parakeet_hparams_kv,
            ],
            parakeet_tensors + prompt_tensors,
        ),
    )

    # Granite Speech 5.0 TurboCTC minimal fixture. The tokenizer is
    # decode-only for this CTC family, so an empty merge table is legal.
    granite5_ctc_tokenizer_kv = [
        _pack_kv_string("tokenizer.ggml.model", "gpt2"),
        _pack_kv_string("tokenizer.ggml.pre", "granite"),
        _pack_kv_array_string("tokenizer.ggml.tokens", TOY_VOCAB),
        _pack_kv_array_int32("tokenizer.ggml.token_type", TOY_TOKEN_TYPES),
        _pack_kv_uint32("tokenizer.ggml.blank_token_id", 15),
        _pack_kv_uint32("tokenizer.ggml.padding_token_id", 15),
    ]
    _write(
        out_dir / "arch_granite5_ctc_minimal.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "granite_speech5_ctc"),
                _pack_kv_string("stt.variant", "granite5-ctc-toy"),
                _pack_kv_bool("stt.capability.timestamps", False),
                _pack_kv_bool("stt.capability.word_timestamps", False),
                _pack_kv_array_string("general.languages", ["en"]),
                *granite5_ctc_tokenizer_kv,
                *_granite5_ctc_hparams_kv(),
            ],
            _granite5_ctc_tensors(),
        ),
    )

    # GigaAM-v4 (Zapformer + RNN-T) minimal fixture plus one mutant per
    # stage-geometry rejection; transcribe_gigaam_smoke loads them all.
    gigaam_v4_tokenizer_kv = [
        _pack_kv_string("tokenizer.ggml.model", "bpe"),
        _pack_kv_array_string("tokenizer.ggml.tokens", TOY_VOCAB),
        _pack_kv_array_float32("tokenizer.ggml.scores", TOY_SCORES),
        _pack_kv_array_int32("tokenizer.ggml.token_type", TOY_TOKEN_TYPES),
        _pack_kv_uint32("tokenizer.ggml.unknown_token_id", 0),
        _pack_kv_uint32("tokenizer.ggml.bos_token_id", 1),
        _pack_kv_uint32("tokenizer.ggml.eos_token_id", 2),
        _pack_kv_uint32("tokenizer.ggml.blank_token_id", 15),
    ]
    _write(out_dir / "arch_gigaam_v4_minimal.gguf",
           _gigaam_v4_gguf(GIGAAM_V4_HP, gigaam_v4_tokenizer_kv))
    for suffix, codes in (("minimal", ["kk", "hy"]), ("duplicate", ["kk", "kk"])):
        _write(out_dir / f"arch_gigaam_multilingual_v2_{suffix}.gguf",
               _gigaam_v4_gguf({**GIGAAM_V4_HP, "language_codes": codes}, gigaam_v4_tokenizer_kv))
    for suffix, hp, short_array in GIGAAM_V4_MUTANTS:
        _write(out_dir / f"arch_gigaam_v4_bad_{suffix}.gguf",
               _gigaam_v4_gguf(hp, gigaam_v4_tokenizer_kv, short_array))

    # Cohere ASR minimal fixture. Uses the Cohere tokenizer model
    # name "bpe" (vs Parakeet's "unigram"); same toy vocabulary
    # otherwise. The tensor catalog is the full Cohere weight set
    # (encoder + enc_dec_proj + decoder + final norm + head bias)
    # at toy dims, so build_cohere_weights walks every code path.
    cohere_tokenizer_kv = [
        _pack_kv_string("tokenizer.ggml.model", "bpe"),
        _pack_kv_array_string("tokenizer.ggml.tokens", TOY_VOCAB),
        _pack_kv_array_float32("tokenizer.ggml.scores", TOY_SCORES),
        _pack_kv_array_int32("tokenizer.ggml.token_type", TOY_TOKEN_TYPES),
        _pack_kv_uint32("tokenizer.ggml.unknown_token_id", COHERE_TOKEN_IDS["unk"]),
        _pack_kv_uint32("tokenizer.ggml.bos_token_id",     COHERE_TOKEN_IDS["bos"]),
        _pack_kv_uint32("tokenizer.ggml.eos_token_id",     COHERE_TOKEN_IDS["eos"]),
    ]
    cohere_hparams_kv = _cohere_hparams_kv()
    cohere_tensors    = _cohere_tensors()

    _write(
        out_dir / "arch_cohere_minimal.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "cohere_asr"),
                _pack_kv_string("stt.variant",          "cohere-asr-toy"),
                *cohere_tokenizer_kv,
                *cohere_hparams_kv,
            ],
            cohere_tensors,
        ),
    )

    # Cohere Transcribe 2.0 (cohere_v2) minimal fixture: every KV and tensor a
    # full load binds, at toy dims (metadata_only_unit compares the two loads).
    _write(out_dir / "arch_cohere_v2_minimal.gguf", _cohere_v2_gguf())

    # Qwen3-ASR minimal fixture. Byte-level BPE tokenizer ("gpt2" model
    # tag), 32-token toy vocab with the chat-template pieces the Phase
    # 1.6 resolver requires, 2 encoder blocks + 2 decoder blocks at toy
    # dims, all cross-field invariants honored. Exercises the full
    # load pipeline: tokenizer, chat_template KV, chat-token resolution,
    # hparams (including the tie_word_embeddings + mrope_section
    # invariants), build_qwen3_asr_weights, backend alloc, ffn_gate_up
    # packing, final capabilities.
    qwen3_asr_tokenizer_kv = [
        _pack_kv_string("tokenizer.ggml.model", "gpt2"),
        _pack_kv_array_string("tokenizer.ggml.tokens", QWEN3_ASR_VOCAB),
        _pack_kv_array_int32("tokenizer.ggml.token_type", QWEN3_ASR_TOKEN_TYPES),
        _pack_kv_uint32("tokenizer.ggml.unknown_token_id", 0),
        # eos = <|im_end|>. No bos for Qwen3 (chat template provides it).
        _pack_kv_uint32("tokenizer.ggml.eos_token_id", 3),
    ]
    qwen3_asr_hparams_kv = _qwen3_asr_hparams_kv()
    qwen3_asr_tensors    = _qwen3_asr_tensors()

    _write(
        out_dir / "arch_qwen3_asr_minimal.gguf",
        _build_full_gguf(
            GGUF_MAGIC,
            [
                _pack_kv_string("general.architecture", "qwen3_asr"),
                _pack_kv_string("stt.variant",          "qwen3-asr-toy"),
                _pack_kv_string("tokenizer.chat_template",
                                QWEN3_ASR_CHAT_TEMPLATE),
                # Capabilities: match the family note.
                _pack_kv_bool("stt.capability.lang_detect", True),
                _pack_kv_array_string(
                    "general.languages",
                    ["en", "zh", "ja", "de"],
                ),
                *qwen3_asr_tokenizer_kv,
                *qwen3_asr_hparams_kv,
            ],
            qwen3_asr_tensors,
        ),
    )


    # ecapa_tdnn (LANGID role): a structurally complete toy model.
    _write(out_dir / "arch_ecapa_tdnn_minimal.gguf",
           _ecapa_tdnn_gguf(ECAPA_LABEL_CODES, ECAPA_LABEL_NAMES, ["xx=aa"]))
    # The toy model with its Q8_0-eligible weights in Q8_0, and the same
    # weights as F16 holding the dequantized values. The loader widens Q8_0
    # to F16, so the two must give bit-identical logits on the CPU.
    _write(out_dir / "arch_ecapa_tdnn_q8_0.gguf",
           _ecapa_tdnn_gguf(ECAPA_LABEL_CODES, ECAPA_LABEL_NAMES, ["xx=aa"], q8_0="q8_0"))
    _write(out_dir / "arch_ecapa_tdnn_q8_0_as_f16.gguf",
           _ecapa_tdnn_gguf(ECAPA_LABEL_CODES, ECAPA_LABEL_NAMES, ["xx=aa"], q8_0="as_f16"))
    # Front ends the loader must reject: a zero hop divides by zero in the
    # frame count, and win_length > n_fft overruns the padded window.
    _write(out_dir / "arch_ecapa_tdnn_bad_hop0.gguf",
           _ecapa_tdnn_gguf(ECAPA_LABEL_CODES, ECAPA_LABEL_NAMES, ["xx=aa"], hop_length=0))
    _write(out_dir / "arch_ecapa_tdnn_bad_win_gt_fft.gguf",
           _ecapa_tdnn_gguf(ECAPA_LABEL_CODES, ECAPA_LABEL_NAMES, ["xx=aa"], win_length=512))

    # silero_vad (VAD role): the real geometry with seeded weights.
    _write(out_dir / "arch_silero_vad.gguf", _silero_vad_gguf())
    # The same model with its tensors misaligned for memory mapping.
    _write(out_dir / "arch_silero_vad_misaligned.gguf", _silero_vad_misaligned_gguf())
    # smart_turn (TURN), and one whose window is not 2 * max_source_positions
    # mel frames (load error).
    _write(out_dir / "arch_smart_turn.gguf", _smart_turn_gguf())
    _write(out_dir / "arch_smart_turn_bad_window.gguf", _smart_turn_gguf(max_audio_samples=3000))
    _write(out_dir / "arch_sava.gguf", _sava_gguf())

    _emit_tinyasr_fixtures(out_dir)


def main(argv: list[str]) -> int:
    if len(argv) > 2:
        print(f"usage: {argv[0]} [output_dir]", file=sys.stderr)
        return 2
    out_dir = Path(argv[1]) if len(argv) == 2 else Path(__file__).resolve().parent
    emit_fixtures(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
