#!/usr/bin/env python3
"""Build the tiny GigaAM-Multilingual-v2 streaming fixture for
tests/gigaam_ml2_stream_tiny.cpp from pantafive/gigaam-swift-fixtures.

Source (MIT, see tests/fixtures/gigaam_ml2_tiny/README.md):
  GigaAMTests/tiny/tiny-multilingual-rnnt/model/{gigaam.json,model.safetensors}
      a 4-layer Multilingual-v2-shaped Zapformer (stages 1,2,1; ds 1,2,1;
      conv 5,3,5; FiLM every 2nd layer; late fusion; 3 languages) with random
      weights (seed 52), written by gigaam-swift's `gigaam-fixtures tiny`
      from salute-developers/GigaAM 323ca698;
  GigaAMTests/tiny/tiny-multilingual-rnnt/expected.json
      `streaming.{160,320,640}`: GigaAMStreaming on ru-short.wav in 2400-sample
      packets, language None (auto): tokens, frames and the delta text per
      packet (the last packet is flush());
  GigaAMTests/audio/ru-short.wav (public domain LibriVox excerpt).

Writes into --out:
  gigaam-ml2-tiny-e2e-F32.gguf  the e2e head through scripts/convert-gigaam-v4.py
                                (its convert() unchanged; only the tokenizer
                                comes from the fixture's vocabulary list, as
                                the fixture ships no SentencePiece model)
  ru-short.wav                  copied
  stream_expected.tsv           C <ctx> <packet samples> <language> <tokens> <frames> <final text>
                                P <packet index> <e2e text published so far>
                                (\\t, \\n, \\\\ escaped; tokens/frames comma-separated)

    uv run --project scripts/envs/gigaam-v4 scripts/make_gigaam_ml2_tiny_fixture.py \\
        --fixtures <gigaam-swift-fixtures checkout> --out tests/fixtures/gigaam_ml2_tiny
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

HERE = Path(__file__).resolve().parent


def load_converter():
    spec = importlib.util.spec_from_file_location("convert_gigaam_v4", HERE / "convert-gigaam-v4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE))
    spec.loader.exec_module(mod)
    return mod


def esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixtures", required=True, type=Path, help="gigaam-swift-fixtures checkout")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    tiny = args.fixtures / "GigaAMTests" / "tiny" / "tiny-multilingual-rnnt"
    gcfg = json.loads((tiny / "model" / "gigaam.json").read_text(encoding="utf-8"))
    expected = json.loads((tiny / "expected.json").read_text(encoding="utf-8"))
    conv = load_converter()

    head = next(h for h in gcfg["heads"] if h["weights_prefix"] == "heads.e2e.")
    vocab = head["vocabulary"]
    if head["blank_id"] != len(vocab):
        raise SystemExit("expected the blank id right after the vocabulary")

    # The gigaam-swift config is the reference cfg with a few renamed keys;
    # rebuild the HF config.json shape convert() reads.
    enc = {k: v for k, v in gcfg["encoder"].items() if k not in ("type", "flash_attn")}
    pre = {k: v for k, v in gcfg["preprocessor"].items() if k != "type"}
    cfg = {
        "encoder": enc,
        "preprocessor": pre,
        "heads": {"e2e": {"decoder": head["prediction"], "joint": head["joint"]}},
        "decodings": {"e2e": {"max_symbols_per_step": head["max_symbols_per_step"], "model_path": "vocab"}},
        "language_conditioning": gcfg["language_conditioning"],
        "streaming": gcfg["streaming"],
    }

    def tokenizer_from_vocab(_path, blank_piece="<blank>"):
        tokens = list(vocab) + [blank_piece]
        types = [conv.TOKEN_TYPE_UNKNOWN if p == "<unk>" else conv.TOKEN_TYPE_NORMAL for p in vocab]
        types.append(conv.TOKEN_TYPE_CONTROL)
        return {"tokens": tokens, "scores": [0.0] * len(tokens), "types": types,
                "unk_id": vocab.index("<unk>"), "bos_id": None, "eos_id": None, "blank_id": len(vocab)}

    conv.extract_sp_tokenizer = tokenizer_from_vocab
    real_identity = conv.add_general_identity

    def identity(writer, **kw):
        kw.update(name="tiny-multilingual-rnnt (random weights, test fixture)", basename="gigaam-ml2-tiny",
                  author="pantafive/gigaam-swift-fixtures", organization="test",
                  repo_url="https://github.com/pantafive/gigaam-swift-fixtures")
        real_identity(writer, **kw)

    conv.add_general_identity = identity

    args.out.mkdir(parents=True, exist_ok=True)
    gguf_path = args.out / "gigaam-ml2-tiny-e2e-F32.gguf"
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        (tdir / "config.json").write_text(json.dumps({"cfg": cfg}), encoding="utf-8")
        sd = load_file(str(tiny / "model" / "model.safetensors"))
        # The converter reads HF names (prefix "model."); the RoPE tables and
        # the raw head are not converted, so leave them out of the copy.
        sd = {f"model.{k}": v for k, v in sd.items() if "rope_bank" not in k and not k.startswith("heads.raw.")}
        # gigaam-swift stores conv kernels channels last (its layout.py moves
        # axis 1 to the end for every Conv1d / Conv2d weight); move it back to
        # the PyTorch layout. Only conv weights have more than two dims.
        sd = {k: (np.ascontiguousarray(np.moveaxis(v, -1, 1)) if v.ndim >= 3 and k.endswith(".weight") else v)
              for k, v in sd.items()}
        save_file(sd, str(tdir / "model.safetensors"))
        conv.convert(tdir, gguf_path, "e2e", conv.MULTILINGUAL_REPO)

    wav = args.fixtures / "GigaAMTests" / "audio" / "ru-short.wav"
    shutil.copyfile(wav, args.out / "ru-short.wav")

    lines = []
    for ctx in sorted(expected["streaming"], key=int):
        run = expected["streaming"][ctx]
        if run["clip"] != "ru-short":
            raise SystemExit(f"unexpected streaming clip {run['clip']}")
        e2e = run["heads"]["formatted"]
        final = "".join(p["text"] for p in e2e["packets"])
        lines.append("\t".join(["C", ctx, str(run["packet_samples"]), "auto",
                                ",".join(map(str, e2e["tokens"])), ",".join(map(str, e2e["frames"])), esc(final)]))
        published = ""
        for i, packet in enumerate(e2e["packets"]):
            published += packet["text"]
            lines.append(f"P\t{i}\t{esc(published)}")
    (args.out / "stream_expected.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for p in sorted(args.out.iterdir()):
        if p.is_file() and p.suffix != ".md":
            print(f"{sha256(p)}  {p.name}  ({p.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
