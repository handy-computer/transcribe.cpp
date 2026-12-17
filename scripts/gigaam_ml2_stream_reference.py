#!/usr/bin/env python3
"""PyTorch reference oracle for GigaAM-Multilingual-v2 streaming.

Runs the upstream `gigaam.streaming.GigaAMStreaming` (salute-developers/GigaAM @ 323ca698) on CPU in fp32 with the
weights of the Hugging Face snapshot `ai-sage/GigaAM-Multilingual-v2` (revision `rnnt`, c21483b5), and writes:

  * per clip, context (160/320/640 ms) and language (nl/en/ru/auto): the text delta of every 100 ms packet, the final
    text, the tokens and frames of both heads (e2e = formatted, raw);
  * per clip and language: the offline (full-context) transcription, plus the batch streaming-mask transcription
    (`model.forward(..., future_context_ms=ctx)`) as a cross-check of the packet loop;
  * optional per-chunk tensor dumps (.npy) of chunk 0 and chunk 1 for one clip/context/language.

Output (under --out):
  <clip>/stream_<ctx>_<lang>.json   heads.{formatted,raw}.{text,tokens,frames}; packets[] with per packet
                                    {final, position, formatted:{text,token_count}, raw:{...}} (text is the delta;
                                    the last packet is flush())
  <clip>/offline_<lang>.json        offline text, plus batch_streaming_mask[ctx] (model.forward with the mask)
  dumps/<clip>_<ctx>_<lang>/        language_embedding.npy and chunkN/<hook>.npy (encoder_embed.input/output,
                                    layerNN.norm before FiLM, language_film.NN after FiLM, out_norm,
                                    language_fusion), float32
  manifest.json                     model source and sha256, torch version, threads, clip sha256s

Environment: scripts/envs/gigaam-ml2 (gigaam @ 323ca698 on CPU torch). Weights: a snapshot of
ai-sage/GigaAM-Multilingual-v2 at c21483b5 (config.json, model.safetensors, {e2e,raw}_tokenizer.model). No remote
code runs: the upstream classes are built from config.json and the safetensors loaded with strict=True.

    uv run --project scripts/envs/gigaam-ml2 python -I scripts/gigaam_ml2_stream_reference.py \
        --model-dir <snapshot> --audio samples/jfk.wav ... --out <dir>

scripts/gigaam_ml2_stream_cases.py turns the output into the case file of
tests/gigaam_ml2_stream_real_smoke.cpp. Two runs on the same machine are byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

import gigaam
from gigaam.model import GigaAMDualASR
from gigaam.streaming import GigaAMStreaming

HF_REPO = "ai-sage/GigaAM-Multilingual-v2"
HF_REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
SAMPLE_RATE = 16_000
HEAD_STYLES = {"e2e": "formatted", "raw": "raw"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_hf_model(model_dir: Path) -> GigaAMDualASR:
    """Builds the upstream gigaam model class from the HF config and loads the HF safetensors (upcast to fp32)."""
    config = json.loads((model_dir / "config.json").read_text())
    cfg = OmegaConf.create(config["cfg"])
    for decoding in cfg.decodings.values():
        decoding.model_path = str(model_dir / Path(decoding.model_path).name)
    model = GigaAMDualASR(cfg)
    model.default_language = None
    weights = load_file(str(model_dir / "model.safetensors"), device="cpu")
    weights = {key.removeprefix("model."): value.float() for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    model = model.float().eval()
    model.cfg.encoder_autocast_dtype = "float32"
    return model


def load_cdn_model(checkpoint: Path) -> GigaAMDualASR:
    """The pip-package checkpoint (multilingual_v2_rnnt.ckpt), as the gigaam-swift fixtures used."""
    return gigaam.load_model(str(checkpoint), fp16_encoder=False, device="cpu")


def read_wav(path: Path) -> np.ndarray:
    samples, rate = soundfile.read(str(path), dtype="float32")
    if rate != SAMPLE_RATE or samples.ndim != 1:
        raise ValueError(f"{path} is not 16 kHz mono")
    return samples


def word_entry(word) -> dict:
    return {"text": word.text, "start": round(word.start, 6), "end": round(word.end, 6)}


class TensorRecorder:
    """Forward hooks that capture the per-chunk intermediate tensors of the streaming encoder."""

    def __init__(self, model: GigaAMDualASR, chunks: set[int]):
        self.model = model
        self.chunks = chunks
        self.chunk = -1
        self.tensors: dict[int, dict[str, np.ndarray]] = {}
        self.handles = []
        encoder = model.encoder
        self.handles.append(encoder.encoder_embed.register_forward_hook(self._frontend))
        index = 0
        for stack_index, stack in enumerate(encoder.encoder.encoders):
            for layer in stack.layers:
                name = f"layer{index:02d}.norm"
                self.handles.append(layer.norm.register_forward_hook(self._named(name)))
                index += 1
        if encoder.language_film is not None:
            self.handles.append(encoder.language_film.register_forward_hook(self._film))
        self.handles.append(encoder.encoder.out_norm.register_forward_hook(self._named("out_norm")))
        if model.language_fusion is not None:
            self.handles.append(model.language_fusion.register_forward_hook(self._named("language_fusion")))

    def _store(self, name: str, tensor: torch.Tensor) -> None:
        # transcribe_partial runs late fusion even on packets without a ready feed; skip those empty tensors.
        if self.chunk in self.chunks and tensor.numel():
            self.tensors.setdefault(self.chunk, {})[name] = tensor.detach().float().cpu().numpy().copy()

    def _frontend(self, module, args, output):
        self.chunk += 1
        self._store("encoder_embed.input", args[0])  # [1, mel_frames, 64] (features transposed)
        self._store("encoder_embed.output", output[0])  # [1, frames, 1024]

    def _named(self, name):
        def hook(module, args, output):
            self._store(name, output)

        return hook

    def _film(self, module, args, output):
        hidden, index = args[0], args[1]
        if str(index) in module.projections:
            self._store(f"language_film.{int(index):02d}", output)

    def close(self):
        for handle in self.handles:
            handle.remove()


def stream_clip(model, samples, context, language, packet_samples, word_timestamps=False, recorder=None):
    stream = GigaAMStreaming(model, future_context_ms=context, language=language, word_timestamps=word_timestamps)
    tensor = torch.from_numpy(samples)
    packets = []
    timings = []
    for packet in list(tensor.split(packet_samples)) + [None]:
        started = time.perf_counter()
        result = stream.flush() if packet is None else stream.transcribe_partial(packet)
        timings.append(time.perf_counter() - started)
        entry = {"final": packet is None, "position": stream.encoder_state.position}
        for head, style in HEAD_STYLES.items():
            state = stream.decoder_states[head]
            item = {"text": result[head].text, "token_count": len(state.tokens)}
            if word_timestamps:
                item["words"] = [word_entry(word) for word in result[head].words]
            entry[style] = item
        packets.append(entry)
    heads = {}
    for head, style in HEAD_STYLES.items():
        state = stream.decoder_states[head]
        heads[style] = {
            "text": "".join(p[style]["text"] for p in packets),
            "tokens": list(state.tokens),
            "frames": list(state.frames),
        }
    return {
        "context_ms": context,
        "language": language,
        "packet_samples": packet_samples,
        "chunk_frames": stream._chunk_size,
        "left_context": stream._left_context,
        "encoded_frames": stream.encoder_state.position,
        "heads": heads,
        "packets": packets,
    }, timings


@torch.inference_mode()
def offline(model, samples, language, future_context_ms=None):
    wav = torch.from_numpy(samples)[None]
    lengths = torch.tensor([samples.shape[0]])
    encoded, encoded_lengths = model.forward(wav, lengths, language, future_context_ms=future_context_ms)
    decoded = model._decode(encoded, encoded_lengths, lengths, False)
    return {HEAD_STYLES[name]: items[0][0] for name, items in decoded.items()}, encoded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, help="HF snapshot directory (required unless --cdn-checkpoint)")
    parser.add_argument("--cdn-checkpoint", type=Path, help="use the pip-package .ckpt instead of the HF snapshot")
    parser.add_argument("--audio", type=Path, nargs="+", required=True, help="16 kHz mono wav files")
    parser.add_argument("--contexts", type=int, nargs="+", default=[160, 320, 640])
    parser.add_argument("--languages", nargs="+", default=["nl", "en", "ru", "auto"])
    parser.add_argument("--packet-samples", type=int, default=1600)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--no-offline", action="store_true")
    parser.add_argument("--dump-clip", default="nl-fleurs-1")
    parser.add_argument("--dump-context", type=int, default=640)
    parser.add_argument("--dump-language", default="nl")
    parser.add_argument("--dump-chunks", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)

    audio = args.audio
    if not args.cdn_checkpoint and args.model_dir is None:
        parser.error("--model-dir or --cdn-checkpoint is required")
    if args.cdn_checkpoint:
        model = load_cdn_model(args.cdn_checkpoint)
        source = {"kind": "cdn", "checkpoint": str(args.cdn_checkpoint), "sha256": sha256(args.cdn_checkpoint)}
    else:
        model = load_hf_model(args.model_dir)
        source = {
            "kind": "hf",
            "repo": HF_REPO,
            "revision": HF_REVISION,
            "model_safetensors_sha256": sha256(args.model_dir / "model.safetensors"),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "model": source,
        "gigaam_package": str(Path(gigaam.__file__).parent),
        "torch": torch.__version__,
        "threads": args.threads,
        "packet_samples": args.packet_samples,
        "contexts": args.contexts,
        "languages": args.languages,
        "clips": {},
    }

    for path in audio:
        clip = path.stem
        samples = read_wav(path)
        clip_dir = args.out / clip
        clip_dir.mkdir(parents=True, exist_ok=True)
        manifest["clips"][clip] = {
            "file": str(path),
            "sha256": sha256(path),
            "samples": int(samples.shape[0]),
            "runs": [],
        }
        for language in args.languages:
            if not args.no_offline:
                full, _ = offline(model, samples, language)
                batch = {}
                for context in args.contexts:
                    texts, encoded = offline(model, samples, language, future_context_ms=context)
                    batch[str(context)] = texts
                record = {"language": language, "offline": full, "batch_streaming_mask": batch}
                (clip_dir / f"offline_{language}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
            for context in args.contexts:
                dump = clip == args.dump_clip and context == args.dump_context and language == args.dump_language
                recorder = TensorRecorder(model, set(args.dump_chunks)) if dump else None
                started = time.perf_counter()
                result, timings = stream_clip(model, samples, context, language, args.packet_samples)
                elapsed = time.perf_counter() - started
                if recorder is not None:
                    recorder.close()
                    dump_dir = args.out / "dumps" / f"{clip}_{context}_{language}"
                    for chunk, tensors in recorder.tensors.items():
                        chunk_dir = dump_dir / f"chunk{chunk}"
                        chunk_dir.mkdir(parents=True, exist_ok=True)
                        for name, value in tensors.items():
                            np.save(chunk_dir / f"{name}.npy", value)
                    lang = model.encode_language(language, 1)
                    np.save(dump_dir / "language_embedding.npy", lang.float().numpy())
                name = f"stream_{context}_{language}.json"
                (clip_dir / name).write_text(json.dumps(result, ensure_ascii=False, indent=1))
                manifest["clips"][clip]["runs"].append(name)
                print(
                    f"{clip} ctx={context} lang={language} {elapsed:.1f}s "
                    f"rtf={elapsed / (samples.shape[0] / SAMPLE_RATE):.2f} :: {result['heads']['formatted']['text']}",
                    flush=True,
                )

    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
