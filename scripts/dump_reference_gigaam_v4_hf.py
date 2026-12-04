#!/usr/bin/env python3
"""
dump_reference_gigaam_v4_hf.py - generate GigaAM-v4 reference tensors with
the `modeling_gigaam.py` that ai-sage/GigaAM-v4 ships, at the commit pinned
in scripts/lib/gigaam_v4_hf.py.

The v3 dumper (dump_reference_gigaam_author.py) goes through the pinned
`gigaam` package, which has no Zapformer encoder; v4 has its own env
(scripts/envs/gigaam-v4) and this dumper.

Usage:

    uv run --project scripts/envs/gigaam-v4 \\
      scripts/dump_reference_gigaam_v4_hf.py decode \\
      --variant v4_e2e_rnnt \\
      --audio samples/ru.wav \\
      --out build/validate/gigaam/gigaam-v4-e2e-rnnt/ru/decode/ref

Dump points (match tests/tolerances/gigaam-v4.json):

    frontend.mel.out      log-mel features after FeatureExtractor, [n_mels, T_mel]
    enc.subsample.out     ZapformerFrontend output (4x conv subsampling), [T, D]
    enc.stage.{s}.out     ZapformerStack s output before frame unstacking,
                          [T_pad / ds, ds * D] (T_pad = T rounded up to the
                          largest downsampling factor)
    enc.out               encoder output after the final RmsNorm, [D, T]
    rnnt.encoded          enc.out transposed as fed to the joint, [T, D]
    transcript.json       greedy RNN-T decode of the selected head
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
from lib.gigaam_v4_hf import MULTILINGUAL_REPO, REPO_ID, SOURCE_PINS, check_revision, load_model, snapshot_dir  # noqa: E402
from lib.ref_dump import write_tensor, write_transcript  # noqa: E402

# variant key -> RNN-T head of the dual checkpoint.
VARIANT_HEADS = {"v4_e2e_rnnt": "e2e", "multilingual_v2_e2e_rnnt": "e2e"}


def configure_torch(threads: int) -> None:
    import torch

    torch.manual_seed(0)
    if threads > 0:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)


def to_np(t) -> np.ndarray:
    import torch

    if isinstance(t, torch.Tensor):
        a = t.detach().to(dtype=torch.float32, device="cpu").numpy()
    else:
        a = np.asarray(t, dtype=np.float32)
    while a.ndim > 1 and a.shape[0] == 1:
        a = a[0]
    return np.ascontiguousarray(a, dtype=np.float32)


class CaptureHook:
    """Record the first output tensor a module emits during forward."""

    def __init__(self) -> None:
        self.value = None

    def __call__(self, module, inputs, output) -> None:
        if self.value is None:
            self.value = output[0] if isinstance(output, tuple) else output


def cmd_decode(args: argparse.Namespace) -> int:
    repo_id = MULTILINGUAL_REPO if args.variant == "multilingual_v2_e2e_rnnt" else REPO_ID
    revision = SOURCE_PINS[repo_id]
    try:
        check_revision(args.revision, repo_id)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    if args.model not in (None, repo_id):
        raise SystemExit(
            f"error: {args.variant} loads from the Hugging Face repo {repo_id} at "
            f"{revision}, got --model {args.model!r}"
        )
    head_name = VARIANT_HEADS[args.variant]

    import soundfile as sf
    import torch

    configure_torch(args.torch_threads)
    model, _ = load_model(snapshot_dir(repo_id=repo_id), args.device)

    audio_path = Path(args.audio).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read the WAV directly (the module's load_audio shells out to ffmpeg);
    # samples/*.wav are 16 kHz mono, which is what the C++ side reads too.
    pcm, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if sr != 16000 or pcm.ndim != 1:
        raise SystemExit(f"error: {audio_path} must be 16 kHz mono (got sr={sr}, shape={pcm.shape})")
    print(f"audio: {audio_path.name} samples={pcm.size} sr={sr}")

    device = torch.device(args.device)
    wav = torch.from_numpy(pcm).to(device).unsqueeze(0)
    length = torch.full([1], wav.shape[-1], dtype=torch.long, device=device)

    source: dict[str, Any] = {
        "kind": "gigaam-zapformer-hf",
        "language": args.language,
        "framework": "author_repo_gigaam",
        "hf_repo": repo_id,
        "hf_revision": revision,
        "variant": args.variant,
        "head": head_name,
        "device": args.device,
        "torch_threads": args.torch_threads,
        "model_dtype": "f32",
        "audio": audio_path.name,
        "n_samples": int(pcm.size),
        "sample_rate": sr,
    }

    def dump(name: str, t, stage: str) -> None:
        a = to_np(t)
        print(f"  {name}: shape={a.shape} min={a.min():.4e} max={a.max():.4e} mean={a.mean():.6e}")
        write_tensor(name, a, stage=stage, source=source, out_dir=out_dir)

    with torch.inference_mode():
        feats, feat_lengths = model.preprocessor(wav, length)
    print(f"frontend: feats.shape={tuple(feats.shape)} feat_lengths={feat_lengths.tolist()}")
    dump("frontend.mel.out", feats, "frontend.mel")

    encoder = model.encoder
    frontend_hook = CaptureHook()
    encoder.encoder_embed.register_forward_hook(frontend_hook)
    stage_hooks = []
    for stack in encoder.encoder.encoders:
        h = CaptureHook()
        stack.register_forward_hook(h)
        stage_hooks.append(h)

    # Run the author's public forward path so FiLM and late fusion are both
    # included when the checkpoint has a language embedding.
    with torch.inference_mode():
        if repo_id == MULTILINGUAL_REPO:
            encoded, encoded_len = model(wav, length, language=args.language)
        else:
            encoded, encoded_len = encoder(feats, feat_lengths)
    print(f"encoder: encoded.shape={tuple(encoded.shape)} encoded_len={encoded_len.tolist()}")

    dump("enc.subsample.out", frontend_hook.value, "encoder.subsample")
    for s, h in enumerate(stage_hooks):
        dump(f"enc.stage.{s}.out", h.value, f"encoder.stage.{s}")
    dump("enc.out", encoded, "encoder.out")
    dump("rnnt.encoded", encoded.transpose(1, 2).contiguous(), "decoder.rnnt.encoded")
    if repo_id == MULTILINGUAL_REPO:
        # The C++ dumper also records both boundaries from the consumer side.
        dump("enc.mel.in", feats, "encoder.mel")
        dump("dec.enc_out", encoded.transpose(1, 2).contiguous(), "decoder.enc_out")

    head = model.heads[head_name]
    decoding = model.decodings[head_name]
    with torch.inference_mode():
        text, token_ids, token_frames = decoding.decode(head, encoded, encoded_len)[0]
    print(f"transcript: {text!r}")
    print(f"tokens: {len(token_ids)} ids, first few = {token_ids[:10]}")
    write_transcript(
        out_dir,
        text,
        source={
            **source,
            "decoder": "RNNTGreedyDecoding",
            "blank_id": int(decoding.blank_id),
            "token_frames": [int(f) for f in token_frames],
        },
        tokens=[int(t) for t in token_ids],
    )
    return 0


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--variant", required=True, choices=sorted(VARIANT_HEADS),
                   help="Zapformer variant key")
    p.add_argument("--audio", required=True, help="16 kHz mono WAV path")
    p.add_argument("--out", required=True, help="Output directory for dumps")
    p.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    p.add_argument("--torch-threads", type=int, default=1,
                   help="torch.set_num_threads (0 = unchanged)")
    # Standard dumper CLI shape (validate.py passes --model, --language and,
    # for gigaam, --revision).
    p.add_argument("--model", default=None,
                   help="Pinned HF repo ID for the selected variant")
    p.add_argument("--language", default=None,
                   help="Multilingual-v2 language code (omit for the default embedding)")
    p.add_argument("--revision", default=None,
                   help="Commit the caller expects, e.g. the golden manifest's "
                        "hf_revision; refused when it differs from the pin.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GigaAM-v4 reference dumper (HF modeling_gigaam.py).")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_text in (("decode", "Full forward pass: frontend + encoder + RNN-T decode"),
                            ("encoder", "Alias for decode (single-pass dumper)")):
        sp = sub.add_parser(name, help=help_text)
        add_common_args(sp)
        sp.set_defaults(func=cmd_decode)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
