#!/usr/bin/env python3
# Portions adapted from audio.cpp (Copyright 2026 ShugoAI LLC).
# Modified for the pinned Kroko offline graphs and transcribe.cpp GGUF format.
# Apache-2.0. See src/arch/kroko/LICENSE.audio.cpp.txt.
"""Convert the public Kroko XL English offline ONNX transducer package
into a transcribe.cpp GGUF.

The source encoder graph is dynamically quantized (MatMulInteger with
int8 weights plus per-tensor scale/zero-point). This converter recovers
floating-point weights and folded constants from the pinned ONNX graphs
into a verified F32 snapshot, then writes GGUF tensors with semantic
names that src/arch/kroko/ loads.

Conversion algorithm for dequantizing MatMulInteger and recovering
folded constants follows the public audio.cpp kroko_asr converter
(Apache-2.0, https://github.com/0xShug0/audio.cpp); the GGUF layout,
metadata, and tensor naming here are transcribe.cpp's own.

License: the output GGUF is Model Materials under the Kroko Community
Model License 2.1. Do not distribute through an unrestricted public
download, repository, package, or container.

Run:
  uv run --project scripts/envs/kroko scripts/convert-kroko.py \
    models/kroko-asr-xl-en-offline \
    models/kroko-asr-xl-en-offline/kroko-asr-xl-en-offline-F32.gguf \
    --revision ed4e1293ec57ee878b493420f63d92fca5d4d998
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

# scripts/lib is imported by path so this works from any cwd.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "lib"))
from gguf import LlamaFileType  # noqa: E402
from gguf_common import (  # noqa: E402
    add_general_identity,
    gguf_writer,
)

REFERENCE_FILE_TYPE = LlamaFileType.ALL_F32

VARIANT = "kroko-asr-xl-en-offline"
ARCH = "kroko"
HF_REPO = "Banafo/Kroko-ASR-XL-EN-Offline"
LICENSE_NAME = "Kroko Community Model License 2.1"


def tensor_map(model):
    return {t.name: np.asarray(numpy_helper.to_array(t)) for t in model.graph.initializer}


def consumers(model):
    out = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            out[name].append(node)
    return out


def downstream_bias(node, initializers, by_input):
    frontier = list(node.output)
    seen = set()
    for _ in range(5):
        nxt = []
        for value in frontier:
            for consumer in by_input.get(value, ()):
                if id(consumer) in seen:
                    continue
                seen.add(id(consumer))
                if consumer.op_type == "Add":
                    for name in consumer.input:
                        if name in initializers:
                            return name
                nxt.extend(consumer.output)
        frontier = nxt
    return None


def dequantize_matmul_weights(model, linear_pos_prefixes=()):
    initializers = tensor_map(model)
    by_input = consumers(model)
    out = {}
    pos_iter = iter(linear_pos_prefixes)
    for node in model.graph.node:
        if node.op_type != "MatMulInteger" or len(node.input) < 4:
            continue
        wname, zname = node.input[1], node.input[3]
        sname = wname.removesuffix("_quantized") + "_scale"
        if not all(n in initializers for n in (wname, zname, sname)):
            raise ValueError(f"missing quantization tensors for {wname}")
        w = (initializers[wname].astype(np.float32) - initializers[zname].astype(np.float32)) * initializers[sname].astype(np.float32)
        # ONNX MatMul stores [in, out]; linear layers expect [out, in].
        w = np.ascontiguousarray(w.T.copy())
        bias = downstream_bias(node, initializers, by_input)
        if bias is None:
            try:
                prefix = next(pos_iter)
            except StopIteration as exc:
                raise ValueError("cannot name bias-free MatMul weight " + wname) from exc
            out[compact_name(prefix + ".self_attn_weights.linear_pos.weight", "enc")] = w
        else:
            out[bias.removesuffix(".bias") + ".weight"] = w
    try:
        leftover = next(pos_iter)
    except StopIteration:
        leftover = None
    if leftover is not None:
        raise ValueError("not all linear_pos weights recovered; first missing: " + leftover)
    return out


def dequantize_linear_nodes(model):
    initializers = tensor_map(model)
    producers = {o: n for n in model.graph.node for o in n.output}
    out = {}
    for node in model.graph.node:
        if node.op_type != "DequantizeLinear" or len(node.input) < 3:
            continue
        qname, sname, zname = node.input[:3]
        if qname not in initializers:
            producer = producers.get(qname)
            if producer and producer.op_type == "Gather" and producer.input and producer.input[0] in initializers:
                qname = producer.input[0]
        if all(n in initializers for n in (qname, sname, zname)):
            out[qname.removesuffix("_quantized")] = np.ascontiguousarray(
                (initializers[qname].astype(np.float32) - initializers[zname].astype(np.float32)) * initializers[sname].astype(np.float32)
            )
    return out


def recover_constants(model):
    """Recover folded downsampler weights (6 of them) from Mul nodes."""
    initializers = tensor_map(model)
    found = []
    for node in model.graph.node:
        if node.op_type != "Mul" or len(node.input) < 2:
            continue
        if node.input[1] not in initializers:
            continue
        value = initializers[node.input[1]]
        if value.ndim == 3 and value.shape[1:] == (1, 1):
            found.append(np.ascontiguousarray(value.reshape(-1).astype(np.float32)))
    if len(found) != 6:
        raise ValueError(f"expected 6 folded downsamplers, found {len(found)}")
    out = {}
    for stack, value in enumerate(found[:-1], start=1):
        out[f"encoders.{stack}.downsample.weights"] = value
    out["downsample_output.weights"] = found[-1]
    return out


def compact_name(name, namespace):
    """Shorten long ONNX names to fit GGUF's 63-character tensor-name limit."""
    key = name
    if namespace != "enc":
        return f"{namespace}.{key}"
    if key.startswith("encoder."):
        key = key[len("encoder."):]
    import re as _re
    m = _re.match(r"encoders\.(\d+)(?:\.encoder)?\.layers\.(\d+)\.", key)
    if m:
        key = f"s{m.group(1)}l{m.group(2)}." + key[m.end():]
    else:
        m = _re.match(r"encoders\.(\d+)\.", key)
        if m:
            key = f"s{m.group(1)}." + key[m.end():]
    if key.startswith("encoder_embed."):
        key = "embed." + key[len("encoder_embed."):]
    if key.startswith("encoder_proj."):
        key = "proj." + key[len("encoder_proj."):]
    if key.startswith("downsample_output."):
        key = "out_downsample." + key[len("downsample_output."):]
    return "enc." + key


def recover_tensors(model, namespace, layer_prefixes=()):
    initializers = tensor_map(model)
    recovered = dequantize_matmul_weights(model, layer_prefixes)
    recovered.update(dequantize_linear_nodes(model))
    if namespace == "enc":
        recovered.update(recover_constants(model))

    helpers = set()
    producers = {o: n for n in model.graph.node for o in n.output}
    for node in model.graph.node:
        if node.op_type == "MatMulInteger" and len(node.input) >= 4:
            wname = node.input[1]
            helpers.update({wname, node.input[3], wname.removesuffix("_quantized") + "_scale"})
        elif node.op_type == "DequantizeLinear" and len(node.input) >= 3:
            helpers.update(node.input[:3])
            qname = node.input[0]
            producer = producers.get(qname)
            if producer and producer.op_type == "Gather" and producer.input and producer.input[0] in initializers:
                helpers.add(producer.input[0])

    out = {}
    for name, value in initializers.items():
        if name in helpers or name.startswith("onnx::MatMul_"):
            continue
        if value.ndim == 0:
            value = value.reshape(1)
        key = compact_name(name, namespace)
        out[key] = np.ascontiguousarray(value)
    for name, value in recovered.items():
        out[name if name.startswith("enc.") else compact_name(name, namespace)] = np.ascontiguousarray(value)
    return out


def derive_hparams(enc_tensors):
    prefixes = sorted({m.group(0).removesuffix(".norm.bias").removeprefix("enc.") for t in enc_tensors for m in [re.fullmatch(r"enc\.s(\d+)l(\d+)\.norm\.bias", t)] if m})
    stacks = sorted({int(p[1:p.index("l")]) for p in prefixes})
    def size(base, suffix):
        k = "enc." + base + suffix
        return int(enc_tensors[k].size) if k in enc_tensors else 0
    dims, layers, kernels = [], [], []
    for stack in stacks:
        base = next(p for p in prefixes if int(p[1:p.index("l")]) == stack)
        dims.append(size(base, ".norm.bias"))
        layers.append(sum(int(p[1:p.index("l")]) == stack for p in prefixes))
        k = "enc." + base + ".conv_module1.depthwise_conv.weight"
        kernels.append(int(enc_tensors[k].shape[-1]) if k in enc_tensors else 31)
    return {
        "n_stacks": len(stacks),
        "n_layers": len(prefixes),
        "encoder_dims": dims,
        "num_encoder_layers": layers,
        "cnn_module_kernels": kernels,
        "encoder_out_dim": 512,
        "subsampling_factor": 4,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="directory with encoder/decoder/joiner.onnx and tokens.txt")
    ap.add_argument("output", type=Path, help="output GGUF path")
    ap.add_argument("--revision", default="ed4e1293ec57ee878b493420f63d92fca5d4d998")
    ap.add_argument("--author", default=None, help="converter identity for the section 5.2 notice")
    args = ap.parse_args()

    root = args.input.resolve()
    out = args.output.resolve()
    models = {n: onnx.load(str(root / f"{n}.onnx"), load_external_data=False) for n in ("encoder", "decoder", "joiner")}
    for name, m in models.items():
        if any(len(t.external_data) for t in m.graph.initializer):
            raise ValueError(f"{name}.onnx uses external data; not supported")

    tensors = {}
    enc_prefixes = [f"enc.encoders.0.layers.{i}" for i in range(2)] + [f"enc.encoders.{s}.encoder.layers.{i}" for s in range(1, 6) for i in ({2: lambda: range(4), 3: lambda: range(5), 4: lambda: range(4), 5: lambda: range(2)}.get(s, lambda: range(2)))()]
    tensors.update(recover_tensors(models["encoder"], "enc", [
        p[len("enc."):] for p in enc_prefixes
    ]))
    tensors.update(recover_tensors(models["decoder"], "pred"))
    tensors.update(recover_tensors(models["joiner"], "joint"))
    hp = derive_hparams(tensors)
    tokens = {}
    for line in (root / "tokens.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        token, raw_id = line.rsplit(maxsplit=1)
        token_id = int(raw_id)
        if token_id in tokens:
            raise ValueError(f"duplicate token id: {token_id}")
        tokens[token_id] = token
    if set(tokens) != set(range(1000)):
        raise ValueError("expected token ids 0 through 999")
    tokens = [tokens[i] for i in range(1000)]

    if args.author:
        author = args.author
    else:
        try:
            author = subprocess.check_output(["git", "config", "user.name"], text=True).strip() or "transcribe.cpp contributor"
        except Exception:
            author = "transcribe.cpp contributor"

    out.parent.mkdir(parents=True, exist_ok=True)
    license_link = f"https://huggingface.co/{HF_REPO}/blob/{args.revision}/LICENSE-2.1.txt"
    writer = gguf_writer(str(out), ARCH)
    add_general_identity(
        writer,
        name="Kroko ASR XL English Offline",
        basename=VARIANT,
        size_label="148M",
        file_type=REFERENCE_FILE_TYPE,
        languages=["en"],
        author="Banafo EOOD",
        organization="Banafo",
        version="2.1",
        license=LICENSE_NAME,
        license_name=LICENSE_NAME,
        license_link=license_link,
        repo_url=f"https://huggingface.co/{HF_REPO}",
        source_url="https://kroko.ai",
        description="Non-streaming Zipformer2/RNN-T English ASR. Speech recognition by Kroko.ai - https://kroko.ai",
        tags=["asr", "zipformer2", "rnnt", "english", "offline", "kroko"],
    )
    writer.add_string("stt.variant", VARIANT)
    writer.add_bool("stt.capability.translate", False)
    writer.add_bool("stt.capability.lang_detect", False)
    writer.add_bool("stt.capability.streaming", False)
    writer.add_string("stt.capability.timestamps", "none")
    writer.add_string(
        "general.conversion_notice",
        f"Converted from Kroko-ASR-XL-EN-Offline by {author}. Material changes: "
        "recovered dynamic INT8 encoder weights as F32, promoted FP16 decoder/joiner weights to F32, "
        "and renamed/reordered tensors for transcribe.cpp GGUF. Licensed under the Kroko Community "
        "Model License. Not created or endorsed by the Licensor.",
    )
    writer.add_string("general.attribution", "Speech recognition by Kroko.ai - https://kroko.ai")
    writer.add_string("general.source_revision", args.revision)

    # Standard tokenizer KVs.
    writer.add_string("tokenizer.ggml.model", "char")
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("tokenizer.ggml.token_type", [1] * len(tokens))
    writer.add_int32("tokenizer.ggml.bos_token_id", 1)
    writer.add_int32("tokenizer.ggml.eos_token_id", 1)
    writer.add_int32("tokenizer.ggml.unknown_token_id", 2)
    writer.add_int32("tokenizer.ggml.padding_token_id", 0)

    for key, value in {
        "stt.kroko.n_stacks": hp["n_stacks"],
        "stt.kroko.n_layers": hp["n_layers"],
        "stt.kroko.encoder_dims": hp["encoder_dims"],
        "stt.kroko.num_encoder_layers": hp["num_encoder_layers"],
        "stt.kroko.cnn_module_kernels": hp["cnn_module_kernels"],
        "stt.kroko.encoder_out_dim": hp["encoder_out_dim"],
        "stt.kroko.subsampling_factor": hp["subsampling_factor"],
        "stt.kroko.predictor_context": 2,
        "stt.kroko.vocab_size": 1000,
        "stt.kroko.joiner_dim": 512,
    }.items():
        if isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_int32(key, value)
        else:
            writer.add_string(key, str(value))

    def add(name, arr):
        arr = np.asarray(arr, dtype=np.float32)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        writer.add_tensor(name, arr)

    for name in sorted(tensors):
        add(name, tensors[name])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    manifest = {
        "variant": VARIANT,
        "source_repo": HF_REPO,
        "source_revision": args.revision,
        "source_sha256": {n: hashlib.sha256((root / f"{n}").read_bytes()).hexdigest() for n in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt", "LICENSE-2.1.txt")},
        "output": out.name,
        "output_sha256": digest,
        "n_tensors": len(tensors),
        "dtype": "float32",
        "converter": author,
        "license": LICENSE_NAME,
        "hparams": hp,
    }
    (out.parent / f"{out.stem}.conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out} ({len(tensors)} tensors), sha256={digest}")


if __name__ == "__main__":
    main()
