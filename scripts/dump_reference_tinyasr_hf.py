#!/usr/bin/env python3
"""Dump the pinned Telegram TinyASR PyTorch reference on CPU.

    uv run --project scripts/envs/tinyasr scripts/dump_reference_tinyasr_hf.py \
        decode --variant tinyasr-en-ru-uk --audio samples/fleurs-ru.wav \
        --language ru --out build/tinyasr-ref

The reference imports code from the pinned HF repo snapshot.  Pass --model
for a trusted local snapshot with both checkpoints/ and train/ present.
"""

import argparse
import os
from pathlib import Path

import soundfile as sf
import torch

from lib.ref_dump import write_tensor, write_transcript
from lib.tinyasr_reference import REPO, REVISION, TinyASRModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encoder", "decode"))
    parser.add_argument("--variant", required=True,
                        help="tinyasr-<pack>, e.g. tinyasr-en-ru-uk")
    parser.add_argument("--model", default=REPO)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--weights-dir", default=os.environ.get("TRANSCRIBE_TINYASR_WEIGHTS_DIR"),
                        help="Optional local directory with <pack>.safetensors weights "
                             "(default $TRANSCRIBE_TINYASR_WEIGHTS_DIR)")
    parser.add_argument("--language", default=None,
                        help="Language hint (exact tag or unambiguous base code); default row 0")
    parser.add_argument("--streaming", action="store_true",
                        help="Run the cached streaming encoder")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()

    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        parser.error("Expected 16 kHz mono audio")

    torch.set_num_threads(args.torch_threads)
    model = TinyASRModel(
        args.variant,
        model=args.model,
        revision=args.revision,
        weights_dir=args.weights_dir,
    )
    source = model.source_info(args.language, args.streaming)
    source["torch_threads"] = args.torch_threads

    def dump(name: str, tensor: torch.Tensor) -> None:
        write_tensor(
            name,
            tensor.detach().to(torch.float32).cpu().contiguous().numpy(),
            args.stage,
            source,
            out_dir=args.out,
        )

    encode = model.encode_streaming if args.streaming else model.encode
    encoded = encode(
        torch.from_numpy(audio),
        args.language,
        dump if args.stage == "encoder" else None,
    )
    if args.stage == "decode":
        text, tokens = model.decode(
            encoded, args.language, dump if args.stage == "decode" else None
        )
        write_transcript(args.out, text, tokens=tokens, source=source)
        print(text)


if __name__ == "__main__":
    main()
