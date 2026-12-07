#!/usr/bin/env python3
"""
dump_reference_cohere_v2_transformers.py - Cohere Transcribe 2.0 (cohere_v2)
reference tensors, transcripts and word timestamps from Cohere's
Transformers implementation (model_type cohere_asr_v2, pre-release API).

Run through the family reference environment, which installs Transformers (see scripts/envs/cohere_v2/pyproject.toml):

    uv run --project scripts/envs/cohere_v2 \\
      scripts/dump_reference_cohere_v2_transformers.py decode \\
      --model CohereLabs/cohere-transcribe-2.0-nano \\
      --revision f99c59783033a47d6258fc658ed64b6e5be9c2de \\
      --audio samples/jfk.wav --language en --style verbatim \\
      --out build/validate/cohere_v2/cohere-transcribe-2.0-nano/jfk/ref

Subcommands:

  decode    One recording, one encoder pass (<= 30 s, or any length with
            --no-chunk): the README path `apply_transcription_request` ->
            `generate(return_word_timestamp_logits=True)` -> `decode` ->
            `align_word_timestamps`. Forward hooks on that same pass capture
            the encoder, both timestamp heads and the decoder prefill. Writes
            transcript.json (text, tokens, boundary-head word times) and
            alignment.json (every intermediate of the word timestamp path).
  longform  A recording the processor chunks (> 30 s): the reference
            energy-split chunker, chunks decoded as one padded batch exactly
            as the processor does, texts joined and word times offset by
            `decode` / `align_word_timestamps(audio_chunk_index=...)`.
            Records chunk boundaries in samples; per-chunk tensors come from
            a batch-1 rerun of each chunk (what a C++ chunk loop computes).
  encoder   No-op (decode dumps every encoder tensor from the decode pass);
            kept so validate.py's default stage list works.

Owner decisions applied here:
  * dither is forced to 0.0 (the checkpoint config ships 1e-5);
  * the parity reference is fp32 compute (--dtype f32, the default): the
    BF16 checkpoint weights upcast exactly. --dtype bf16 runs the checkpoint
    dtype end to end (BF16 activations too) as a diagnostic;
  * word times use the boundary head (`timestamp_mode="boundary_head"`, the
    reference default). The CTC-only (80 ms) times are recorded in
    alignment.json for debugging only; that mode is not exposed.

Tensor contract (scripts/lib/ref_dump.py): <name>.f32 + <name>.json, the
batch dimension squeezed. Layouts (numpy row-major, slowest dim first):
  enc.mel.in            [n_mels, n_mel_frames] (as cohere v1; all
                        len//160 + 1 STFT frames, the last one is padding
                        and zeroed by the processor). The model consumes it
                        cast to the model dtype (bf16).
  enc.*, enc_dec_proj   [n_enc_frames, C] time-major
  ctc.logits            [n_enc_frames, 14965] raw logits (blank = 14964)
  wbh.*                 [n_valid_mel_frames, 256] time-major; wbh.logits
                        [n_valid_mel_frames, 2] (start, end) raw logits
  dec.*                 [n_prompt_tokens, C] decoder prefill on the prompt
  dec.forced.logits_raw [len(sequence) - 1, vocab] teacher-forced logits
                        over prompt + generated tokens
  dec.logits_raw.gen8   [1, vocab] (--tensors full; only when at least 9
                        tokens are generated, EOS included) mid-generation
                        logits: the output of `model.proj_out` on its 9th
                        call of the generate pass. Call 0 is the prefill
                        over the prompt (= dec.logits_raw, predicts
                        generated token 0); call k >= 1 is the KV-cached
                        single-token step that feeds generated token k-1 at
                        position prompt_len + k - 1 and predicts generated
                        token k. So gen8 feeds generated token 7 at
                        position prompt_len + 7 (n_past = prompt_len + 7)
                        and predicts generated token 8 (=
                        generated_ids[prompt_len + 8]).

`enc.block.<i>.out` is the output of encoder layer i (0-based), i.e.
`encoder_outputs.hidden_states[i + 1]`: the CTC head reads block 8, the
boundary head block 18 (nano) / 24 (2B).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.ref_dump import write_tensor  # noqa: E402

TENSOR_LEVELS = ("full", "light", "decoder", "none")
GEN8 = "dec.logits_raw.gen8"
GEN8_CALL = 8  # 0-based proj_out call of the generate pass (0 = prefill)


def resolve_path(raw: str | os.PathLike[str]) -> Path:
    return Path(raw).expanduser().resolve()


def configure_torch(args: argparse.Namespace) -> None:
    import torch

    torch.manual_seed(0)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
        torch.set_num_interop_threads(1)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def to_np(t) -> np.ndarray:
    import torch

    if isinstance(t, torch.Tensor):
        a = t.detach().to(dtype=torch.float32, device="cpu").numpy()
    else:
        a = np.asarray(t, dtype=np.float32)
    if a.ndim > 1 and a.shape[0] == 1:
        a = a[0]
    return np.ascontiguousarray(a, dtype=np.float32)


def load_audio(audio_path: Path) -> np.ndarray:
    import soundfile as sf

    pcm, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"error: {audio_path} is {sr} Hz, expected 16000")
    return np.ascontiguousarray(pcm, dtype=np.float32)


def fork_source_commit() -> str | None:
    import transformers

    root = Path(transformers.__file__).resolve().parents[2]
    f = root / "SOURCE_COMMIT.txt"
    if not f.exists():
        return None
    for line in f.read_text().splitlines():
        if line.startswith("commit="):
            return line.split("=", 1)[1].strip()
    return None


def load_reference(args: argparse.Namespace):
    import torch
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    local = Path(args.model).expanduser()
    local_only = local.is_dir()
    model_id = str(local.resolve()) if local_only else args.model
    revision = None if local_only else args.revision
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32, "f64": torch.float64}[args.dtype]
    print(f"Loading {model_id}@{revision} (transformers {transformers.__version__}, "
          f"dtype={args.dtype}, device={args.device})...", file=sys.stderr)
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, local_files_only=local_only)
    processor.feature_extractor.dither = 0.0
    if args.no_chunk:
        # Whole recording in one pass: the upstream equivalent of the C++
        # TRANSCRIBE_COHERE_V2_NO_CHUNK=1 switch (since removed).
        processor.feature_extractor.max_audio_clip_s = 1e9
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, revision=revision, local_files_only=local_only, dtype=dtype,
    ).eval().to(args.device)
    if args.dtype == "f64":
        # Tolerance evidence only (Stage 4), never a gate: every module in
        # float64, the timestamp heads included (from_pretrained keeps them in
        # fp32 via _keep_in_fp32_modules[_strict]); BF16 weights upcast
        # exactly. The modeling code pins three computations to float32
        # whatever the dtype (RMSNorm's `.to(torch.float32)`, the rotary
        # tables' `.float()`, eager attention's `softmax(dtype=float32)`);
        # patch_float64() makes them follow float64 so the evaluation has no
        # f32 rounding left in the model (the mel stays the f32 FE output).
        model = model.to(torch.float64)
        patch_float64()
        bad = {str(p.dtype) for p in model.parameters()} - {"torch.float64"}
        if bad:
            raise SystemExit(f"error: --dtype f64 left parameters in {bad}")
    return processor, model


def patch_float64() -> None:
    """Make the modeling code's float32-pinned steps follow a float64 input."""
    import torch
    from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2 as M

    def rms_forward(self, hidden_states):
        if hidden_states.dtype != torch.float64:
            return rms_orig[type(self)](self, hidden_states)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

    rms_orig = {}
    for cls in (M.CohereAsrV2EncoderRMSNorm, M.CohereAsrV2RMSNorm):
        rms_orig[cls] = cls.forward
        cls.forward = rms_forward

    def rope_forward(self, x, position_ids):
        if x.dtype != torch.float64:
            return rope_orig[type(self)](self, x, position_ids)
        cfg = self.config
        base = cfg.rope_parameters["rope_theta"]
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64, device=x.device) / dim))
        freqs = position_ids[..., None].to(torch.float64) * inv
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos() * self.attention_scaling, emb.sin() * self.attention_scaling

    rope_orig = {}
    # Evidence only: COHERE_V2_F64_KEEP_F32_ROPE=1 keeps the reference's float32
    # RoPE tables (cast to float64) so a float64 run isolates the error both the
    # fp32 reference and the C++ (which mirrors torch's f32 formula) share.
    if os.environ.get("COHERE_V2_F64_KEEP_F32_ROPE") != "1":
        for cls in (M.CohereAsrV2EncoderRotaryEmbedding, M.CohereAsrV2RotaryEmbedding):
            rope_orig[cls] = cls.forward
            cls.forward = rope_forward

    eager_orig = M.eager_attention_forward

    def eager64(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if query.dtype != torch.float64:
            return eager_orig(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        key_states = M.repeat_kv(key, module.num_key_value_groups)
        value_states = M.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
        return attn_output, attn_weights

    M.eager_attention_forward = eager64


def module_dtypes(model) -> dict[str, str]:
    def dt(mod) -> str:
        return str(next(mod.parameters()).dtype).removeprefix("torch.")

    return {
        "encoder": dt(model.model.encoder),
        "decoder": dt(model.model.decoder),
        "word_timestamp_head": dt(model.word_timestamp_head),
        "word_boundary_head": dt(model.word_boundary_head),
    }


def make_source(args, model, audio_path: Path, n_samples: int, hook: str | None = None) -> dict[str, Any]:
    import torch
    import transformers

    src: dict[str, Any] = {
        "framework": "transformers",
        "kind": "cohere_asr_v2 transformers (pre-release)",
        "fork_source_commit": fork_source_commit(),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "model": args.model,
        "revision": args.revision,
        "dtype": args.dtype,
        "module_dtypes": module_dtypes(model),
        "device": args.device,
        "torch_threads": args.torch_threads,
        "dither": 0.0,
        "audio": audio_path.name,
        "n_samples": int(n_samples),
        "language": args.language,
        "transcript_style": args.style,
    }
    if hook:
        src["hook"] = hook
    return src


class Recorder:
    """Forward hooks that keep the first output of each watched module.

    The decoder modules run once per generation step; the first call is the
    prefill over the whole prompt, which is what the dump records.
    `nth_output` keeps the output of one later call instead (in `nth`) and
    counts every call (in `calls`).
    """

    def __init__(self):
        self.values: dict[str, Any] = {}
        self.nth: dict[str, Any] = {}
        self.calls: dict[str, int] = {}
        self.handles = []
        self.stats: dict[str, float] = {}

    def output(self, module, name: str, pick=None):
        def hook(_mod, _inp, out):
            if name in self.values:
                return
            v = pick(out) if pick else (out[0] if isinstance(out, tuple) else out)
            self.values[name] = v.detach().clone()

        self.handles.append(module.register_forward_hook(hook))

    def nth_output(self, module, name: str, n: int):
        """Keep the output of call `n` (0-based) of `module`; count every call."""
        self.calls[name] = 0

        def hook(_mod, _inp, out):
            k = self.calls[name]
            self.calls[name] = k + 1
            if k == n:
                v = out[0] if isinstance(out, tuple) else out
                self.nth[name] = v.detach().clone()

        self.handles.append(module.register_forward_hook(hook))

    def input(self, module, name: str):
        def hook(_mod, inp):
            if name in self.values:
                return
            self.values[name] = inp[0].detach().clone()

        self.handles.append(module.register_forward_pre_hook(hook))

    def absmax(self, module, key: str, use_input: bool = False):
        """Record max |x| (first call only) without keeping the tensor."""

        def fwd(_mod, inp, out):
            if key in self.stats:
                return
            t = inp[0] if use_input else (out[0] if isinstance(out, tuple) else out)
            self.stats[key] = float(t.detach().float().abs().max())

        def pre(_mod, inp):
            if key in self.stats:
                return
            self.stats[key] = float(inp[0].detach().float().abs().max())

        if use_input:
            self.handles.append(module.register_forward_pre_hook(pre))
        else:
            self.handles.append(module.register_forward_hook(fwd))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def install_hooks(model, rec: Recorder, level: str, blocks: list[int], detail_blocks: list[int]) -> None:
    enc = model.model.encoder
    dec = model.model.decoder
    n_layers = len(enc.layers)

    if level in ("full", "light"):
        rec.output(enc.subsampler, "enc.pre_encode.out")
        if level == "full":
            rec.output(enc.rotary_emb, "enc.rope.cos", pick=lambda o: o[0])
            rec.output(enc.rotary_emb, "enc.rope.sin", pick=lambda o: o[1])
        for i, layer in enumerate(enc.layers):
            if level == "full" or i in blocks:
                rec.output(layer, f"enc.block.{i}.out")
        for i in detail_blocks if level == "full" else []:
            layer = enc.layers[i]
            p = f"enc.block.{i}"
            rec.output(layer.norm_feed_forward1, f"{p}.ff1.norm")
            rec.input(layer.feed_forward1.down_proj, f"{p}.ff1.swiglu")
            rec.output(layer.feed_forward1, f"{p}.ff1.out")
            rec.output(layer.norm_self_att, f"{p}.attn.norm")
            rec.output(layer.self_attn, f"{p}.attn.out")
            rec.output(layer.norm_conv, f"{p}.conv.norm")
            rec.output(layer.conv, f"{p}.conv.out")
            rec.output(layer.norm_feed_forward2, f"{p}.ff2.norm")
            rec.input(layer.feed_forward2.down_proj, f"{p}.ff2.swiglu")
            rec.output(layer.feed_forward2, f"{p}.ff2.out")
        rec.output(enc.out_norm, "enc.final")
        rec.output(dec.proj, "enc_dec_proj.out")
        rec.output(model.word_timestamp_head[str(model.config.word_timestamp_layer)], "ctc.logits")
        wbh = model.word_boundary_head
        if level == "full":
            rec.output(wbh.encoder_projection, "wbh.enc_proj")
            rec.output(wbh.mel_projection, "wbh.mel_proj", pick=lambda o: o.transpose(1, 2))
            for k, block in enumerate(wbh.blocks):
                rec.output(block, f"wbh.block.{k}.out", pick=lambda o: o.transpose(1, 2))
        rec.output(wbh, "wbh.logits")

    # Precision statistics for every encoder layer (Cohere handover: SwiGLU
    # product peaks near the f16 range on the 2B; RMSNorm eps ~2.4e-10).
    for i in range(n_layers):
        layer = enc.layers[i]
        rec.absmax(layer.feed_forward1.down_proj, f"enc.block.{i}.ff1.swiglu", use_input=True)
        rec.absmax(layer.feed_forward2.down_proj, f"enc.block.{i}.ff2.swiglu", use_input=True)
        rec.absmax(layer, f"enc.block.{i}.out")
    for i, layer in enumerate(dec.layers):
        rec.absmax(layer.mlp.down_proj, f"dec.block.{i}.mlp.swiglu", use_input=True)

    if level in ("full", "light", "decoder"):
        rec.output(dec.embed_tokens, "dec.token_emb")
        for i, layer in enumerate(dec.layers):
            rec.output(layer, f"dec.block.{i}.out")
            if level == "full":
                rec.input(layer.mlp.down_proj, f"dec.block.{i}.mlp.swiglu")
        rec.output(dec.norm, "dec.out_before_head")
        rec.output(model.proj_out, "dec.logits_raw")
        if level == "full":
            # Mid-generation (n_past > 0) coverage: proj_out call 8 of the
            # generate pass (see the module docstring's tensor contract).
            rec.nth_output(model.proj_out, GEN8, GEN8_CALL)


def ctc_alignment_details(processor, text: str, language: str, ctc_logits, boundary_logits, n_mel_valid: int):
    """Replays align_word_timestamps for one row, keeping every intermediate."""
    import torch
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

    vocab = processor._get_word_timestamp_vocab()
    blank_id = len(vocab)
    sub = processor.subsampling_factor
    n_frames = -(-n_mel_valid // sub)
    row_words, error = processor._map_to_ctc_labels(text, language, vocab)
    labels = [lab for _, wl in row_words for lab in wl]
    repeats = sum(a == b for a, b in zip(labels, labels[1:]))
    details: dict[str, Any] = {
        "ctc_vocab_size": blank_id,
        "blank_id": blank_id,
        "n_ctc_frames": n_frames,
        "n_mel_frames_valid": n_mel_valid,
        "language": language,
        "words": [{"text": w, "labels": wl} for w, wl in row_words],
        "labels": labels,
        "adjacent_repeats": repeats,
        "error": error,
    }
    if error is None and n_frames < max(1, len(labels) + repeats):
        details["error"] = "too few frames"
    if details["error"] is not None or not labels:
        return details, None
    log_probs = ctc_logits[:n_frames].detach().float().log_softmax(-1).cpu()
    frame_labels, frame_scores = P.forced_align(log_probs[None], torch.tensor([labels]), blank=blank_id)
    spans = list(P.merge_tokens(frame_labels[0], frame_scores[0], blank=blank_id))
    details["token_spans"] = [{"label": int(s.token), "start": int(s.start), "end": int(s.end),
                               "score": float(s.score)} for s in spans]
    it = iter(spans)
    word_spans = []
    for word, wl in row_words:
        ls = [next(it) for _ in wl]
        if ls:
            word_spans.append((word, ls[0].start, ls[-1].end))
    details["word_spans_ctc_frames"] = [[w, int(s), int(e)] for w, s, e in word_spans]
    anchors = [(s * sub, e * sub) for _, s, e in word_spans]
    details["anchors_mel_frames"] = [[int(a), int(b)] for a, b in anchors]
    scores = torch.nn.functional.logsigmoid(boundary_logits[:n_mel_valid].detach().float())
    scores = scores.cpu().numpy().astype(np.float64)
    scores = np.concatenate([scores, scores[-1:]])
    boundaries = P._place_word_boundaries(
        scores[:, 0], scores[:, 1], anchors,
        window=processor.word_boundary_window_frames,
        penalty=processor.word_boundary_penalty,
        min_duration=processor.word_boundary_min_duration_frames,
    )
    details["boundaries_mel_frames"] = None if boundaries is None else [[int(a), int(b)] for a, b in boundaries]
    details["dp_params"] = {
        "window_frames": processor.word_boundary_window_frames,
        "penalty": processor.word_boundary_penalty,
        "min_duration_frames": processor.word_boundary_min_duration_frames,
    }
    return details, (frame_labels[0].float(), frame_scores[0].float())


def words_list(result: dict) -> list[dict[str, Any]]:
    return [{"text": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in result["chunks"]]


def run_generate(processor, model, pcm, args):
    """The README path on one recording; returns inputs (f32 mel kept) and outputs."""
    import torch

    inputs = processor.apply_transcription_request(pcm, language=args.language, transcript_mode=args.style)
    feats_from = getattr(args, "input_features_from", None)
    if feats_from:
        # Tolerance evidence only (Stage 4), never a gate: replace the
        # processor's features with a given enc.mel.in dump ([n_mels, T], e.g.
        # the C++ frontend's), so the reference can be evaluated on the C++ mel.
        # A `.f64` file (raw little-endian float64, e.g. a float64 frontend's
        # output) is kept in float64 up to the model-dtype cast below.
        f64_in = str(feats_from).endswith(".f64")
        meta = json.loads(Path(feats_from).with_suffix(".json").read_text())
        mel = np.fromfile(feats_from, dtype="<f8" if f64_in else "<f4").reshape(meta["shape"])
        want = tuple(inputs["input_features"].shape[1:])
        if (mel.shape[1], mel.shape[0]) != want or inputs["input_features"].shape[0] != 1:
            raise SystemExit(f"error: --input-features-from {feats_from}: shape {mel.shape} vs features {want}")
        inputs["input_features"] = torch.from_numpy(np.ascontiguousarray(mel.T))[None].to(
            torch.float64 if f64_in else torch.float32)
    mel_f32 = inputs["input_features"].clone()
    inputs = inputs.to(args.device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, return_word_timestamp_logits=True)
    return inputs, mel_f32, out


def transcript_and_words(processor, inputs, out, language: str):
    texts_raw = processor.decode(out.sequences, skip_special_tokens=True)
    texts = processor.decode(out.sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
    common = dict(language=language, audio_chunk_index=inputs["audio_chunk_index"])
    words_bh = processor.align_word_timestamps(
        texts_raw, out.word_timestamp_logits, inputs["attention_mask"],
        word_boundary_logits=out.word_boundary_logits, **common)
    words_ctc = processor.align_word_timestamps(
        texts_raw, out.word_timestamp_logits, inputs["attention_mask"], timestamp_mode="ctc", **common)
    return texts_raw, texts, words_bh, words_ctc


def sequence_tokens(processor, seq: list[int], prompt_len: int) -> list[int]:
    eos = processor.tokenizer.eos_token_id
    pad = processor.tokenizer.pad_token_id
    toks = seq[prompt_len:]
    if eos in toks:
        toks = toks[: toks.index(eos)]
    return [t for t in toks if t != pad]


def cmd_encoder(args: argparse.Namespace) -> int:
    resolve_path(args.out).mkdir(parents=True, exist_ok=True)
    print("encoder: no-op for cohere_v2 (decode dumps the encoder tensors)", file=sys.stderr)
    return 0


def cmd_decode(args: argparse.Namespace) -> int:
    import torch

    configure_torch(args)
    processor, model = load_reference(args)
    audio_path = resolve_path(args.audio)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pcm = load_audio(audio_path)
    print(f"audio: {audio_path.name} samples={pcm.size} ({pcm.size / 16000:.2f} s)", file=sys.stderr)

    rec = Recorder()
    install_hooks(model, rec, args.tensors, args.blocks, args.detail_blocks)
    inputs, mel_f32, out = run_generate(processor, model, pcm, args)
    rec.remove()

    if len(inputs["audio_chunk_index"]) != 1:
        raise SystemExit("error: the processor chunked this recording; use the longform subcommand "
                         "(or --no-chunk for one pass)")
    texts_raw, texts, words_bh, words_ctc = transcript_and_words(processor, inputs, out, args.language)
    text = texts[0]

    seq = out.sequences[0].tolist()
    prompt_ids = inputs["decoder_input_ids"][0].tolist()
    prompt_len = len(prompt_ids)
    token_ids = sequence_tokens(processor, seq, prompt_len)
    n_mel_valid = int(inputs["attention_mask"][0].sum())
    n_enc_valid = -(-n_mel_valid // processor.subsampling_factor)

    src = make_source(args, model, audio_path, pcm.size)

    def dump(name: str, t, hook: str | None = None):
        a = to_np(t)
        write_tensor(name, a, name.split(".")[0], dict(src, hook=hook or name), out_dir=out_dir)

    # Check the hook indexing against the reference's own hidden_states use.
    checks: dict[str, Any] = {}
    if args.tensors in ("full", "light"):
        with torch.inference_mode():
            enc_out = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"],
                                          output_hidden_states=True)
        for i in (model.config.word_timestamp_layer, model.config.word_boundary_layer):
            key = f"enc.block.{i}.out"
            if key in rec.values:
                checks[f"{key}==hidden_states[{i + 1}]"] = bool(
                    torch.equal(rec.values[key], enc_out.hidden_states[i + 1]))
        checks["ctc.logits==generate.word_timestamp_logits"] = bool(
            torch.equal(rec.values["ctc.logits"].float(), out.word_timestamp_logits.float()))
        checks["wbh.logits==generate.word_boundary_logits[:valid]"] = bool(torch.equal(
            rec.values["wbh.logits"][0].float(), out.word_boundary_logits[0, :n_mel_valid].float()))

        dump("enc.mel.in", mel_f32[0].transpose(0, 1), "processor.input_features (f32, before the dtype cast)")
        for name, v in rec.values.items():
            if name.startswith("dec."):
                continue
            if name == "wbh.logits":
                v = v[0]
            dump(name, v)
        # Alignment intermediates.
        details, fa = ctc_alignment_details(processor, texts_raw[0], args.language,
                                            out.word_timestamp_logits[0], out.word_boundary_logits[0], n_mel_valid)
        if fa is not None:
            dump("ctc.align.labels", fa[0], "torchaudio forced_align frame labels (blank = vocab size)")
            dump("ctc.align.scores", fa[1], "torchaudio forced_align frame log-probs")
    else:
        details, _ = ctc_alignment_details(processor, texts_raw[0], args.language,
                                           out.word_timestamp_logits[0], out.word_boundary_logits[0], n_mel_valid)

    if args.tensors in ("full", "light", "decoder"):
        for name, v in rec.values.items():
            if name.startswith("dec."):
                dump(name, v)
        if args.tensors == "full":
            with torch.inference_mode():
                forced = model(input_features=inputs["input_features"], attention_mask=inputs["attention_mask"],
                               decoder_input_ids=out.sequences[:, :-1]).logits
            dump("dec.forced.logits_raw", forced[0], "teacher-forced logits over sequences[:-1]")
            argmax = forced[0].argmax(-1).tolist()
            checks["dec.forced.argmax==generated[1:] (from prompt end)"] = (
                argmax[prompt_len - 1:] == seq[prompt_len:])
            # proj_out call k of generate predicts generated token k: one call
            # per generated token (EOS included), so the call index is the
            # generated-token index.
            n_generated = len(seq) - prompt_len
            checks["proj_out calls in generate == generated tokens"] = rec.calls[GEN8] == n_generated
            if GEN8 in rec.nth:
                gen8 = rec.nth[GEN8]
                pos = prompt_len + GEN8_CALL - 1
                checks[f"{GEN8}.argmax==generated[{GEN8_CALL}]"] = (
                    int(gen8[0, -1].argmax()) == seq[prompt_len + GEN8_CALL])
                tf_diff = float((gen8[0, -1].float() - forced[0, pos].float()).abs().max())
                print(f"  {GEN8}: n_past={pos} max|gen8 - dec.forced.logits_raw[{pos}]| = {tf_diff:.3e} "
                      "(KV-cached step vs teacher-forced pass; informational)", file=sys.stderr)
                write_tensor(GEN8, to_np(gen8), "dec", dict(
                    src,
                    hook=(f"model.proj_out output on call {GEN8_CALL} (0-based; call 0 = prompt prefill) of the "
                          f"generate pass: the KV-cached step feeding generated token {GEN8_CALL - 1} at position "
                          f"prompt_len + {GEN8_CALL - 1} = {pos} (n_past = {pos}), predicting generated token "
                          f"{GEN8_CALL}"),
                    gen_step=GEN8_CALL,
                    prompt_len=prompt_len,
                    n_past=pos,
                    input_token_id=seq[pos],
                    predicted_token_id=seq[prompt_len + GEN8_CALL],
                    teacher_forced_row=pos,
                    max_abs_vs_teacher_forced=tf_diff,
                ), out_dir=out_dir)
            else:
                print(f"  {GEN8}: not dumped ({n_generated} generated tokens < {GEN8_CALL + 1})",
                      file=sys.stderr)

    if args.tensors == "full":
        vocab = processor._get_word_timestamp_vocab()
        (out_dir / "ctc_vocab.json").write_text(json.dumps(
            {"_comment": "Word timestamp head CTC vocabulary derived from the tokenizer "
                         "(processor._get_word_timestamp_vocab); index = CTC class id, blank = len(pieces).",
             "pieces": list(vocab.keys())}, ensure_ascii=False) + "\n")

    for k, v in checks.items():
        print(f"  check {k}: {v}", file=sys.stderr)
        if v is not True:
            raise SystemExit(f"error: reference self-check failed: {k}")

    if words_bh[0]["chunks"] and details.get("boundaries_mel_frames") is not None:
        hop = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
        replay = [[round(a * hop, 2), round(b * hop, 2)] for a, b in details["boundaries_mel_frames"]]
        ref = [list(c["timestamp"]) for c in words_bh[0]["chunks"]]
        if replay != ref:
            raise SystemExit("error: alignment replay does not reproduce align_word_timestamps")

    transcript = {
        "schema": "transcribe-reference-transcript-v1",
        "text": text,
        "normalized_text": " ".join(text.lower().split()),
        "token_ids": token_ids,
        "generated_ids": seq,
        "prompt": "".join(processor.tokenizer.convert_ids_to_tokens(prompt_ids)),
        "prompt_ids": prompt_ids,
        "language": args.language,
        "transcript_style": args.style,
        "no_chunk": bool(args.no_chunk),
        "n_samples": int(pcm.size),
        "n_mel_frames_valid": n_mel_valid,
        "n_enc_frames": int(out.word_timestamp_logits.shape[1]),
        "n_enc_frames_valid": n_enc_valid,
        "words": words_list(words_bh[0]),
        "alignment_error": words_bh[0]["alignment_error"],
        "timestamp_mode": "boundary_head",
        "generation": {"greedy": True, "max_length": int(model.generation_config.max_length)},
        "checks": checks,
        "source": src,
    }
    if args.known_issue:
        transcript["known_issue"] = args.known_issue
    (out_dir / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False, indent=2) + "\n")
    alignment = {
        "schema": "transcribe-cohere_v2-alignment-v1",
        "text_aligned": texts_raw[0],
        "words_boundary_head": words_list(words_bh[0]),
        "alignment_error": words_bh[0]["alignment_error"],
        "words_ctc_80ms_debug_only": words_list(words_ctc[0]),
        "ctc_alignment_error": words_ctc[0]["alignment_error"],
        "details": details,
    }
    (out_dir / "alignment.json").write_text(json.dumps(alignment, ensure_ascii=False, indent=2) + "\n")
    stats = {"schema": "transcribe-cohere_v2-precision-stats-v1",
             "_comment": "max |x| per layer on this recording (first call = encoder pass / decoder prefill)",
             "absmax": rec.stats}
    (out_dir / "precision_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"  transcript: {text!r}", file=sys.stderr)
    print(f"  words: {len(transcript['words'])} alignment_error={transcript['alignment_error']}", file=sys.stderr)
    return 0


def cmd_longform(args: argparse.Namespace) -> int:
    import torch

    configure_torch(args)
    processor, model = load_reference(args)
    fe = processor.feature_extractor
    audio_path = resolve_path(args.audio)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pcm = load_audio(audio_path)
    dur = pcm.size / fe.sampling_rate
    fast = max(0.0, fe.max_audio_clip_s - fe.overlap_chunk_second)
    print(f"audio: {audio_path.name} samples={pcm.size} ({dur:.2f} s)", file=sys.stderr)
    if dur <= fast:
        raise SystemExit(f"error: {dur:.2f} s <= {fast} s takes the single-pass path; use decode")

    # Chunk boundaries: the processor's own splitter; chunks are contiguous.
    pieces = fe._split_audio_chunks_energy(torch.tensor(pcm))
    bounds, start = [], 0
    for p in pieces:
        bounds.append((start, start + int(p.shape[0])))
        start += int(p.shape[0])
    assert start == pcm.size, "chunks do not tile the recording"

    inputs, mel_f32, out = run_generate(processor, model, pcm, args)
    aci = inputs["audio_chunk_index"]
    assert len(aci) == len(bounds), (aci, bounds)
    texts_raw, texts, words_bh, words_ctc = transcript_and_words(processor, inputs, out, args.language)
    prompt_ids = inputs["decoder_input_ids"][0].tolist()
    prompt_len = len(prompt_ids)
    src = make_source(args, model, audio_path, pcm.size)

    chunks = []
    for i, ((s, e), seq) in enumerate(zip(bounds, out.sequences.tolist())):
        chunks.append({
            "index": i,
            "start_sample": s,
            "end_sample": e,
            "n_samples": e - s,
            "start_s": s / fe.sampling_rate,
            "n_mel_frames_valid": int(inputs["attention_mask"][i].sum()),
            "text": texts_raw[i],
            "token_ids": sequence_tokens(processor, seq, prompt_len),
        })

    # Per-chunk tensors and a batch-1 rerun (what a C++ chunk loop computes).
    batch1_match = []
    for c in chunks:
        chunk_pcm = pcm[c["start_sample"]:c["end_sample"]]
        rec = Recorder()
        if args.tensors != "none":
            enc = model.model.encoder
            rec.output(enc.out_norm, "enc.final")
            rec.output(model.word_timestamp_head[str(model.config.word_timestamp_layer)], "ctc.logits")
            rec.output(model.word_boundary_head, "wbh.logits")
            rec.output(model.proj_out, "dec.logits_raw")
        inp1, mel1, out1 = run_generate(processor, model, chunk_pcm, args)
        rec.remove()
        assert len(inp1["audio_chunk_index"]) == 1
        t1 = processor.decode(out1.sequences, skip_special_tokens=True)[0]
        batch1_match.append(t1 == c["text"])
        c["batch1_text"] = t1
        if args.tensors != "none":
            def dump(name, t, hook=None):
                write_tensor(f"chunk.{c['index']}.{name}", to_np(t), "chunk",
                             dict(src, hook=hook or name, chunk=c["index"]), out_dir=out_dir)
            dump("enc.mel.in", mel1[0].transpose(0, 1), "processor.input_features of the chunk alone (f32)")
            for name, v in rec.values.items():
                dump(name, v[0] if name == "wbh.logits" else v)

    text = texts[0]
    transcript = {
        "schema": "transcribe-reference-transcript-v1",
        "text": text,
        "normalized_text": " ".join(text.lower().split()),
        "prompt": "".join(processor.tokenizer.convert_ids_to_tokens(prompt_ids)),
        "prompt_ids": prompt_ids,
        "language": args.language,
        "transcript_style": args.style,
        "n_samples": int(pcm.size),
        "chunker": {
            "max_audio_clip_s": fe.max_audio_clip_s,
            "overlap_chunk_second": fe.overlap_chunk_second,
            "min_energy_window_samples": fe.min_energy_window_samples,
            "fast_path_threshold_s": fast,
            "join": "decode(audio_chunk_index): ' ' or '' for zh/ja (auto: CJK-majority)",
            "decoded_as": "one padded batch of all chunks (processor default)",
        },
        "chunks": chunks,
        "chunk_batch1_text_matches_batched": batch1_match,
        "words": words_list(words_bh[0]),
        "alignment_error": words_bh[0]["alignment_error"],
        "timestamp_mode": "boundary_head",
        "source": src,
    }
    (out_dir / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False, indent=2) + "\n")
    alignment = {
        "schema": "transcribe-cohere_v2-alignment-v1",
        "words_boundary_head": words_list(words_bh[0]),
        "alignment_error": words_bh[0]["alignment_error"],
        "words_ctc_80ms_debug_only": words_list(words_ctc[0]),
        "ctc_alignment_error": words_ctc[0]["alignment_error"],
    }
    (out_dir / "alignment.json").write_text(json.dumps(alignment, ensure_ascii=False, indent=2) + "\n")
    print(f"  chunks: {[(c['start_sample'], c['end_sample']) for c in chunks]}", file=sys.stderr)
    print(f"  batch-1 chunk texts match batched: {batch1_match}", file=sys.stderr)
    print(f"  transcript: {text!r}", file=sys.stderr)
    return 0


def cmd_parity_check(args: argparse.Namespace) -> int:
    """Reproduce the checkpoint's parity/samples.json with ITS settings (fp32,
    dither 1e-5, greedy, batch 1): proves the reference env is the one Cohere
    used. Not an oracle (the oracle runs dither 0.0)."""
    import torch

    configure_torch(args)
    args.no_chunk = False
    processor, model = load_reference(args)
    processor.feature_extractor.dither = args.dither
    from huggingface_hub import snapshot_download

    local = Path(args.model).expanduser()
    snap = local if local.is_dir() else Path(snapshot_download(args.model, revision=args.revision))
    par = json.loads((snap / "parity" / "samples.json").read_text())
    results, n_bad = [], 0
    for s in par["samples"]:
        pcm = load_audio(snap / "parity" / s["audio"])
        for mode, exp in s["outputs"].items():
            inputs = processor.apply_transcription_request(pcm, language=s["language"], transcript_mode=mode)
            inputs = inputs.to(args.device, dtype=model.dtype)
            with torch.inference_mode():
                out = model.generate(**inputs, return_word_timestamp_logits=True)
            texts_raw, texts, wbh, wctc = transcript_and_words(processor, inputs, out, s["language"])
            got_words = [[c["text"], *c["timestamp"]] for c in wbh[0]["chunks"]]
            got_ctc = [[c["text"], *c["timestamp"]] for c in wctc[0]["chunks"]]
            r = {
                "sample_id": s["sample_id"], "mode": mode,
                "prompt_ids_match": inputs["decoder_input_ids"][0].tolist() == exp["decoder_prompt_ids"],
                "transcript_match": texts[0] == exp["transcript"],
                "words_match": got_words == [list(w) for w in exp["words"]],
                "ctc_words_match": got_ctc == [list(w) for w in exp["ctc_words"]],
            }
            ok = all(r[k] for k in r if k.endswith("_match"))
            if not ok:
                n_bad += 1
                r["got"] = {"transcript": texts[0], "words": got_words}
                r["expected"] = {"transcript": exp["transcript"], "words": exp["words"]}
            results.append(r)
            print(f"  {s['sample_id']} {mode}: {'ok' if ok else 'MISMATCH'}", file=sys.stderr)
    report = {"schema": "transcribe-cohere_v2-parity-check-v1", "dither": args.dither, "dtype": args.dtype,
              "parity_decoding": par.get("decoding"), "n": len(results), "n_mismatch": n_bad,
              "source": make_source(args, model, Path("parity/samples.json"), 0), "results": results}
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"parity check: {len(results) - n_bad}/{len(results)} exact -> {out}", file=sys.stderr)
    return 0 if n_bad == 0 else 1


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="HF repo id or local checkpoint directory")
    p.add_argument("--revision", default=None, help="HF revision (ignored for local paths)")
    p.add_argument("--audio", required=True, help="16 kHz mono wav")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--language", default="auto",
                   help="ar de el en es fr it ja ko nl pl pt vi zh, or auto (default: auto, <|unklang|>)")
    p.add_argument("--style", default="verbatim", choices=["verbatim", "clean"],
                   help="transcript_mode prompt slot (default: verbatim)")
    p.add_argument("--dtype", default="f32", choices=["bf16", "f32", "f64"],
                   help="f32 (default, the parity reference) = BF16 weights upcast, f32 compute; "
                        "bf16 = checkpoint dtype end to end (diagnostic)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--tensors", default="light", choices=TENSOR_LEVELS,
                   help="full: every block + FFN/RMSNorm intermediates + head internals + teacher-forced "
                        "logits + mid-generation logits (dec.logits_raw.gen8); light: heads' input blocks, "
                        "final, heads, decoder prefill; decoder: only the decoder prefill; none: transcript "
                        "and alignment only")
    p.add_argument("--blocks", type=int, nargs="*", default=[0, 8, 18, 23],
                   help="encoder blocks dumped at --tensors light (default: 0 8 18 23)")
    p.add_argument("--detail-blocks", type=int, nargs="*", default=[0, 8, 18, 23],
                   help="encoder blocks with norm/FFN/attn/conv intermediates at --tensors full")
    p.add_argument("--no-chunk", action="store_true",
                   help="one pass over the whole recording (max_audio_clip_s raised)")
    p.add_argument("--known-issue", default=None, help="label recorded in transcript.json")
    p.add_argument("--input-features-from", default=None,
                   help="evidence only: an enc.mel.in .f32 dump ([n_mels, T]) used instead of the processor's "
                        "features (single-piece decode); e.g. the C++ frontend's mel. A .f64 file (raw float64, "
                        "same .json sidecar) stays float64 until the model-dtype cast (float64 frontend)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, hlp in (("decode", cmd_decode, "one-pass recording: tensors, transcript, word times"),
                          ("longform", cmd_longform, "chunked recording (> 30 s)"),
                          ("encoder", cmd_encoder, "no-op (decode dumps the encoder)")):
        sp = sub.add_parser(name, help=hlp)
        add_common_args(sp)
        sp.set_defaults(func=fn)
    pc = sub.add_parser("parity-check", help="reproduce the checkpoint's parity/samples.json (fp32, dither 1e-5)")
    pc.add_argument("--model", required=True)
    pc.add_argument("--revision", default=None)
    pc.add_argument("--out", required=True, help="report JSON path")
    pc.add_argument("--dtype", default="f32", choices=["bf16", "f32"])
    pc.add_argument("--dither", type=float, default=1e-5)
    pc.add_argument("--device", default="cpu")
    pc.add_argument("--torch-threads", type=int, default=0)
    pc.set_defaults(func=cmd_parity_check, language="auto", style="verbatim")
    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
