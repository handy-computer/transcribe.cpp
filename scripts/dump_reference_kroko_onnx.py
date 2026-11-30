#!/usr/bin/env python3
"""Kroko instrumented reference: tensor dumps from the original ONNX graphs.

Runs the original graphs and an F32 bridge through ONNX Runtime.
Tensor gates use the F32 bridge. Transcript and WER gates use Sherpa.

Run:
  uv run --project scripts/envs/kroko \
    scripts/dump_reference_kroko_onnx.py \
    --model-dir models/kroko-asr-xl-en-offline --audio samples/jfk.wav \
    --out build/validate/kroko/kroko-asr-xl-en-offline/jfk/ref
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper
import onnxruntime as ort
import soundfile as sf

_REF = Path(__file__).resolve().parent / "lib" / "ref_dump.py"
_spec = importlib.util.spec_from_file_location("transcribe_ref_dump", _REF)
_ref_dump = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref_dump)
write_tensor = _ref_dump.write_tensor

SR = 16000


def compute_fbank(wave: np.ndarray) -> np.ndarray:
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SR
    opts.frame_opts.snip_edges = False
    opts.frame_opts.dither = 0
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(SR, wave.tolist())
    fbank.input_finished()
    return np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])


def outer_inputs(graph: onnx.GraphProto) -> set[str]:
    local = {i.name for i in (*graph.input, *graph.initializer)}
    local.update(out for node in graph.node for out in node.output)
    used = {out.name for out in graph.output}
    for node in graph.node:
        used.update(node_inputs(node))
    return used - local


def node_inputs(node: onnx.NodeProto) -> set[str]:
    inputs = set(node.input)
    for attr in node.attribute:
        if attr.type == AttributeProto.GRAPH:
            inputs.update(outer_inputs(attr.g))
        elif attr.type == AttributeProto.GRAPHS:
            for graph in attr.graphs:
                inputs.update(outer_inputs(graph))
    return inputs


def f32_encoder(model: onnx.ModelProto) -> None:
    # Replace DQL -> MatMulInteger -> Cast -> Mul with ordinary F32 MatMul.
    # The source weight scale and zero point still define the F32 weights.
    graph = model.graph
    producers = {value: node for node in graph.node for value in node.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)
    weights = {init.name: init for init in graph.initializer}
    replacements = {}
    for node in graph.node:
        if node.op_type != "MatMulInteger":
            continue
        quantize = producers[node.input[0]]
        (cast,) = consumers[node.output[0]]
        (rescale,) = consumers[cast.output[0]]
        if (quantize.op_type, cast.op_type, rescale.op_type) != ("DynamicQuantizeLinear", "Cast", "Mul"):
            raise ValueError(f"unsupported quantization chain for {node.name}")
        weight = node.input[1]
        base = weight.removesuffix("_quantized")
        scale = numpy_helper.to_array(weights[base + "_scale"])
        points = numpy_helper.to_array(weights[weight]).astype(np.float32)
        zero = numpy_helper.to_array(weights[node.input[3]]).astype(np.float32)
        name = base + "_f32"
        weights[name] = numpy_helper.from_array((points - zero) * scale, name)
        replacements[rescale.output[0]] = helper.make_node(
            "MatMul", [quantize.input[0], name], list(rescale.output), name=node.name + "_f32"
        )
    if not replacements:
        raise ValueError("no dynamic integer projections found in the encoder")

    needed = {o.name for o in graph.output}
    kept = []
    for node in reversed(graph.node):
        if needed.isdisjoint(node.output):
            continue
        node = replacements.get(node.output[0], node)
        kept.append(node)
        needed.update(node_inputs(node))
    del graph.node[:]
    graph.node.extend(reversed(kept))
    del graph.initializer[:]
    graph.initializer.extend(tensor for name, tensor in weights.items() if name in needed)


def promote_f16(model: onnx.ModelProto) -> None:
    graph = model.graph
    for tensor in graph.initializer:
        if tensor.data_type == TensorProto.FLOAT16:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), tensor.name))
    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
    del graph.value_info[:]


def open_session(path: Path, options: ort.SessionOptions, transform=None) -> ort.InferenceSession:
    if transform is None:
        source = str(path)
    else:
        model = onnx.load(path, load_external_data=False)
        transform(model)
        source = model.SerializeToString()
        del model
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])


def predict(dec: ort.InferenceSession, history: list[int]) -> np.ndarray:
    return dec.run(None, {"y": np.array([history], dtype=np.int64)})[0]


def join(joiner: ort.InferenceSession, enc: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return joiner.run(None, {"encoder_out": enc, "decoder_out": pred})[0]


def greedy(ids: list[str], enc: np.ndarray, dec, joiner) -> str:
    history = [-1, 0]
    pred = predict(dec, history)
    parts = []
    for frame in enc:
        token = int(join(joiner, frame[None, :], pred).argmax())
        if token not in (0, 2):
            parts.append(ids[token])
            history = [history[-1], token]
            pred = predict(dec, history)
    return "".join(parts).replace("\u2581", " ").strip()


def drift(original: np.ndarray, bridge: np.ndarray) -> dict[str, float]:
    delta = np.abs(original - bridge)
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--revision", default="ed4e1293ec57ee878b493420f63d92fca5d4d998")
    args = ap.parse_args()
    root = Path(args.model_dir).resolve()
    out = Path(args.out)
    audio, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"expected 16 kHz, got {sr}")
    wave = audio.mean(axis=1, dtype=np.float32)
    fbank = compute_fbank(wave)

    source = {"framework": "onnxruntime", "revision": args.revision, "notes": "F32 bridge of the original ONNX graphs"}
    write_tensor("frontend.fbank", fbank.astype(np.float32), "frontend", source, out_dir=out)

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    inputs = {"x": fbank[None, ...], "x_lens": np.array([fbank.shape[0]], dtype=np.int64)}
    encoder_path = root / "encoder.onnx"
    original_enc, original_lens = open_session(encoder_path, options).run(None, inputs)
    enc, lens = open_session(encoder_path, options, f32_encoder).run(None, inputs)
    np.testing.assert_array_equal(original_lens, lens)
    write_tensor("enc.out", enc[0], "encoder", source, out_dir=out)
    write_tensor("enc.out_lens", lens.astype(np.float32).reshape(-1), "encoder", source, out_dir=out)

    dec = open_session(root / "decoder.onnx", options, promote_f16)
    joiner = open_session(root / "joiner.onnx", options, promote_f16)
    original_dec = open_session(root / "decoder.onnx", options)
    original_joiner = open_session(root / "joiner.onnx", options)
    pred = predict(dec, [-1, 0])
    logit = join(joiner, enc[:, 0, :], pred)
    write_tensor("pred.out", pred[0], "decoder", source, out_dir=out)
    write_tensor("joiner.logits", logit[0], "decoder", source, out_dir=out)

    original_pred = predict(original_dec, [-1, 0])
    original_logit = join(original_joiner, original_enc[:, 0, :], original_pred)
    token_rows = [line.rsplit(maxsplit=1) for line in (root / "tokens.txt").read_text(encoding="utf-8").splitlines()]
    tokens = [token for token, _ in sorted(token_rows, key=lambda pair: int(pair[1]))]
    original_text = greedy(tokens, original_enc[0, :int(lens[0])], original_dec, original_joiner)
    bridge_text = greedy(tokens, enc[0, :int(lens[0])], dec, joiner)
    bridge_report = {
        "enc.out": drift(original_enc, enc),
        "pred.out": drift(original_pred, pred),
        "joiner.logits": drift(original_logit, logit),
        "joiner.logits_identical_inputs": drift(join(original_joiner, enc[:, 0, :], pred), logit),
        "transcript": {"original": original_text, "f32_bridge": bridge_text},
    }
    (out / "bridge.json").write_text(json.dumps(bridge_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(bridge_report))


if __name__ == "__main__":
    main()
