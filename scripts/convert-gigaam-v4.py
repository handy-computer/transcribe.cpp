#!/usr/bin/env python3
"""Convert a pinned GigaAM-v4 or GigaAM-Multilingual-v2 checkpoint directory
(model.safetensors + config.json + {e2e,raw}_tokenizer.model) into a GGUF
for transcribe.cpp's Zapformer GigaAM backend.

Output is an F32 reference GGUF; use tools/transcribe-quantize to produce
F16, Q8_0, Q6_K, Q5_K_M, or Q4_K_M deployment files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
from gguf import GGMLQuantizationType, LlamaFileType
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.gguf_common import (  # noqa: E402
    TOKEN_TYPE_BYTE,
    TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_UNKNOWN,
    TOKEN_TYPE_UNUSED,
    add_general_identity,
    gguf_writer,
    safe_id,
)
from lib.gigaam_v4_hf import HEADS, MULTILINGUAL_REPO, REPO_ID, SOURCE_PINS, snapshot_dir  # noqa: E402


def parse_int_list(value) -> list[int]:
    if isinstance(value, str):
        return [int(x.strip()) for x in value.split(",")]
    if isinstance(value, int):
        return [value]
    return [int(x) for x in value]


def extract_sp_tokenizer(sp_path: Path, blank_piece: str = "<blank>") -> dict:
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    vocab_size = sp.vocab_size()
    tokens: list[str] = []
    scores: list[float] = []
    types: list[int] = []
    for i in range(vocab_size):
        tokens.append(sp.id_to_piece(i))
        scores.append(float(sp.get_score(i)))
        if sp.is_unknown(i):
            ttype = TOKEN_TYPE_UNKNOWN
        elif sp.is_control(i):
            ttype = TOKEN_TYPE_CONTROL
        elif sp.is_unused(i):
            ttype = TOKEN_TYPE_UNUSED
        elif sp.is_byte(i):
            ttype = TOKEN_TYPE_BYTE
        else:
            ttype = TOKEN_TYPE_NORMAL
        types.append(ttype)

    tokens.append(blank_piece)
    scores.append(0.0)
    types.append(TOKEN_TYPE_CONTROL)
    return {
        "tokens": tokens,
        "scores": scores,
        "types": types,
        "unk_id": safe_id(sp.unk_id),
        "bos_id": safe_id(sp.bos_id),
        "eos_id": safe_id(sp.eos_id),
        "blank_id": vocab_size,
    }


# Every argument ZapformerEncoder.__init__ in modeling_gigaam.py takes, with
# its default there. A config key outside this set is one the reference
# would reject or that a newer module reads, so the converter refuses it.
ZAPFORMER_DEFAULTS = {
    "in_channels": 64,
    "frontend_channels": "8,32,128",
    "downsampling_factor": "1,2,4,2",
    "embed_dim": None,
    "encoder_dim": "320,512,768,512",
    "num_encoder_layers": "6,8,14,8",
    "query_head_dim": None,
    "value_head_dim": "96,96,96,96",
    "num_heads": "4,4,4,4",
    "feedforward_multiple": "4,4,3,4",
    "conv_params": "31,31,15,31",
    "causal": False,
    "causal_frontend": False,
    "chunk_size": -1,
    "window_size": (-1, -1),
    "chunk_window": (-1, -1),
    "max_seq_len": 10000,
    "dropout": 0.1,
    "dual_mode": False,
    "activation": "swish",
}


def check_supported_config(cfg: dict, repo_id: str = REPO_ID) -> None:
    """Refuse a config the offline Zapformer graph does not implement.

    Both variants use a full-context Zapformer with the causal frontend,
    d_model equal to the first stage dim, each stage
    at downsampling 1 or the largest factor, and one query head dim. Each
    value is the effective one: the config's, or ZapformerEncoder's default
    when the config leaves it out. Raises ValueError naming the key.
    """
    enc = cfg["encoder"]
    unknown = sorted(k for k in enc if k != "_target_" and k not in ZAPFORMER_DEFAULTS)
    if unknown:
        raise ValueError(f"cfg.encoder has keys ZapformerEncoder does not take: {', '.join(unknown)}")

    def eff(key):
        return enc.get(key, ZAPFORMER_DEFAULTS[key])

    def refuse(key, value, why):
        raise ValueError(f"cfg.encoder.{key} is {value!r}; {why}")

    multilingual = repo_id == MULTILINGUAL_REPO
    activation = "swish" if multilingual else "silu"
    if str(eff("activation")).lower() != activation:
        refuse("activation", eff("activation"), f"{repo_id} requires {activation}")
    if eff("causal_frontend") is not True:
        refuse("causal_frontend", eff("causal_frontend"),
               "only the causal frontend is validated (the reference default is false)")
    # Offline inference is full-context when dual_mode resets chunking, or
    # when the encoder is not causal; a causal single-mode encoder attends
    # within chunks.
    if not eff("dual_mode") and eff("causal"):
        refuse("causal", eff("causal"), "a causal encoder without dual_mode attends within chunks, which the "
               "offline graph does not implement")
    dims = parse_int_list(eff("encoder_dim"))
    if eff("embed_dim") not in (None, dims[0]):
        refuse("embed_dim", eff("embed_dim"), f"the graph needs d_model equal to the first encoder_dim ({dims[0]})")
    if dims[-1] != dims[0]:
        refuse("encoder_dim", eff("encoder_dim"),
               f"the converter needs the last stage dim ({dims[-1]}) to equal the first ({dims[0]}, d_model)")
    ds = parse_int_list(eff("downsampling_factor"))
    if any(d not in (1, max(ds)) for d in ds):
        refuse("downsampling_factor", eff("downsampling_factor"),
               f"each stage must use 1 or the largest factor ({max(ds)}); the graph masks the padded tail only "
               "at those rates")
    heads = parse_int_list(eff("num_heads"))
    qdims = (parse_int_list(eff("query_head_dim")) if eff("query_head_dim") is not None
             else [d // h for d, h in zip(dims, heads)])
    if len(set(qdims)) != 1:
        refuse("query_head_dim", eff("query_head_dim"), "the graph uses one RoPE table, so every stage needs "
               "the same query head dim")
    if multilingual:
        lang = cfg.get("language_conditioning") or {}
        codes = lang.get("languages", [])
        film = lang.get("film", {})
        fusion = lang.get("late_fusion", {})
        if (not codes or not all(isinstance(x, str) and x and x != "auto" for x in codes)
                or len(codes) != len(set(codes)) or lang.get("num_slots", 0) < len(codes) + 1
                or lang.get("embedding_dim", 0) <= 0 or lang.get("default_tag") is not None
                or lang.get("unknown_policy") != "raise"
                or not film.get("enabled") or film.get("placement") != "every_n"
                or film.get("every_n", 0) <= 0 or film.get("layers") is not None
                or not fusion.get("enabled") or fusion.get("fusion") != "mlp" or fusion.get("activation") != "relu"):
            raise ValueError("unsupported cfg.language_conditioning for Multilingual-v2")
    elif cfg.get("language_conditioning"):
        raise ValueError("cfg.language_conditioning is unexpected for GigaAM-v4")


# Mirrors kMaxStreamChunkFrames / kMaxStreamLeftFrames in
# src/arch/gigaam/weights.cpp: a config the loader would refuse must not
# convert.
MAX_CHUNK_FRAMES = 256
MAX_LEFT_FRAMES = 256


def streaming_contexts(cfg: dict, enc_cfg: dict, pre_cfg: dict) -> tuple[int, list[int], list[int]]:
    """Validate cfg.streaming.contexts against the encoder's chunk geometry.

    Returns (frame_ms, future_context_ms, left_context), or (0, [], []) when
    the checkpoint carries no streaming config. The streaming graph attends
    with a fixed band: query frame q sees keys in [q - left_context, q + chunk).
    The Zapformer config spells the same band twice, as chunk_size and
    window_size, so refuse a config where the two disagree instead of porting
    one and silently ignoring the other.
    """
    streaming = cfg.get("streaming")
    if streaming is None:
        streaming = {}
    if not isinstance(streaming, dict):
        raise ValueError("cfg.streaming must be a mapping")
    contexts = streaming.get("contexts")
    if contexts is None:
        return 0, [], []
    if not isinstance(contexts, list) or not all(isinstance(c, dict) for c in contexts):
        raise ValueError("cfg.streaming.contexts must be a list of {future_context_ms, left_context}")

    try:
        sample_rate = int(pre_cfg["sample_rate"])
        hop_length = int(pre_cfg["hop_length"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"cfg.preprocessor sample_rate/hop_length is missing or not an integer: {e}") from e
    if sample_rate <= 0:
        raise ValueError(f"cfg.preprocessor.sample_rate is {sample_rate}; it must be positive")
    # Subsampling is fixed at 4 by the Zapformer frontend; the converter writes
    # that value as stt.gigaam.encoder.subsampling_factor.
    frame_ms = hop_length * 4 * 1000 // sample_rate
    if frame_ms <= 0:
        raise ValueError(f"preprocessor gives a non-positive frame_ms ({frame_ms})")

    windows = enc_cfg.get("window_size", (-1, -1))
    if not isinstance(windows, (list, tuple)):
        raise ValueError(f"cfg.encoder.window_size is {windows!r}; expected a list of pairs")
    if windows and not isinstance(windows[0], (list, tuple)):
        windows = [windows]
    if not all(isinstance(w, (list, tuple)) and len(w) == 2 for w in windows):
        raise ValueError(f"cfg.encoder.window_size is {windows!r}; expected a list of [left, right] pairs")
    streaming_windows = [list(w) for w in windows if list(w) != [-1, -1]]
    if len(streaming_windows) != len(contexts):
        raise ValueError(
            f"cfg.streaming.contexts has {len(contexts)} entries but cfg.encoder.window_size "
            f"describes {len(streaming_windows)} streaming bands")
    chunk_size_raw = enc_cfg.get("chunk_size", -1)
    if chunk_size_raw is None:
        raise ValueError("cfg.encoder.chunk_size is null; expected an int or a list of ints")
    chunk_sizes = parse_int_list(chunk_size_raw)

    futures: list[int] = []
    lefts: list[int] = []
    for i, context in enumerate(contexts):
        try:
            future = int(context["future_context_ms"])
            left = int(context["left_context"])
        except KeyError as e:
            raise ValueError(f"cfg.streaming.contexts[{i}] has no {e.args[0]}") from e
        except (TypeError, ValueError) as e:
            raise ValueError(f"cfg.streaming.contexts[{i}] is not a pair of integers: {e}") from e
        if future <= 0 or future % frame_ms:
            raise ValueError(
                f"cfg.streaming.contexts[{i}].future_context_ms is {future}; it must be a positive "
                f"multiple of the {frame_ms} ms encoder frame")
        if left < 0:
            raise ValueError(f"cfg.streaming.contexts[{i}].left_context is {left}; it must be >= 0")
        window = streaming_windows[i]
        if window != [left, 0]:
            raise ValueError(
                f"cfg.streaming.contexts[{i}] says left_context={left}, but cfg.encoder.window_size "
                f"is {window}; the graph implements [left, 0] only")
        if future // frame_ms > MAX_CHUNK_FRAMES:
            raise ValueError(
                f"cfg.streaming.contexts[{i}] is {future // frame_ms} frames at {frame_ms} ms; "
                f"the loader accepts at most {MAX_CHUNK_FRAMES}")
        if left > MAX_LEFT_FRAMES:
            raise ValueError(
                f"cfg.streaming.contexts[{i}].left_context is {left} frames; "
                f"the loader accepts at most {MAX_LEFT_FRAMES}")
        futures.append(future)
        lefts.append(left)
    if chunk_sizes != [-1] + [f // frame_ms for f in futures]:
        raise ValueError(
            f"cfg.encoder.chunk_size is {chunk_sizes}, but the streaming contexts imply "
            f"{[f // frame_ms for f in futures]}")
    return frame_ms, futures, lefts


# Multilingual-v2 streams through the same chunked Zapformer graph as v4 plus
# swish activations, FiLM and late language fusion. The runtime implements
# that graph in versions (kMl2StreamGraphVersion in
# src/arch/gigaam/stream_caps.h); a file names the version it needs and the
# runtime reports streaming only when it has it. Bump this when the graph
# changes in a way older runtimes would run wrongly.
ML2_STREAM_GRAPH_VERSION = 1
# Default streaming preset for Multilingual-v2 when
# TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS is unset: the most accurate one
# (multilingual streaming WER 7.00 / 6.21 / 5.58 at 160 / 320 / 640 ms).
ML2_STREAM_DEFAULT_CONTEXT_MS = 640


def streaming_metadata(lang_cfg: dict | None, stream_frame_ms: int, stream_futures: list[int],
                       stream_lefts: list[int]) -> tuple[bool, list[tuple[str, str, object]]]:
    """Return (stt.capability.streaming, [(key, kind, value), ...]) for the
    stt.gigaam.streaming.* KVs. kind is "u32" or "i32[]".

    GigaAM-v4: the capability follows the streaming config, as before.
    Multilingual-v2 (language-conditioned): the streaming config is written
    together with the graph version the file needs and a default preset, but
    stt.capability.streaming stays false. A runtime that knows the version
    KV turns streaming on when its graph supports it; a runtime that does not
    (whose streaming graph has no swish, FiLM or fusion) keeps the file
    offline instead of returning wrong text.
    """
    if not stream_futures:
        return False, []
    kvs: list[tuple[str, str, object]] = [
        ("stt.gigaam.streaming.frame_ms", "u32", stream_frame_ms),
        ("stt.gigaam.streaming.future_context_ms", "i32[]", list(stream_futures)),
        ("stt.gigaam.streaming.left_context", "i32[]", list(stream_lefts)),
    ]
    if not lang_cfg:
        return True, kvs
    if ML2_STREAM_DEFAULT_CONTEXT_MS not in stream_futures:
        raise ValueError(
            f"the Multilingual-v2 default streaming context {ML2_STREAM_DEFAULT_CONTEXT_MS} ms is not one of "
            f"the checkpoint's presets {stream_futures}")
    kvs += [
        ("stt.gigaam.streaming.default_context_ms", "u32", ML2_STREAM_DEFAULT_CONTEXT_MS),
        ("stt.gigaam.streaming.ml2_graph_version", "u32", ML2_STREAM_GRAPH_VERSION),
    ]
    return False, kvs


def convert(model_dir: Path, out_path: Path, head: str, repo_id: str) -> None:
    cfg_path = model_dir / "config.json"
    st_path = model_dir / "model.safetensors"
    with open(cfg_path, encoding="utf-8") as f:
        root_cfg = json.load(f)
    cfg = root_cfg["cfg"]
    enc_cfg = cfg["encoder"]
    pre_cfg = cfg["preprocessor"]
    head_cfg = cfg["heads"][head]
    dec_cfg = cfg["decodings"][head]

    check_supported_config(cfg, repo_id)
    lang_cfg = cfg.get("language_conditioning")
    if lang_cfg and head != "e2e":
        raise ValueError("only the Multilingual-v2 e2e head is supported")
    stream_frame_ms, stream_futures, stream_lefts = streaming_contexts(cfg, enc_cfg, pre_cfg)
    stream_capability, stream_kvs = streaming_metadata(lang_cfg, stream_frame_ms, stream_futures, stream_lefts)

    tok_path = model_dir / dec_cfg["model_path"]
    tok = extract_sp_tokenizer(tok_path)

    sd = load_file(str(st_path))
    sd_keys = set(sd.keys())
    consumed: set[str] = set()

    def get_f32(key: str) -> np.ndarray:
        if key not in sd:
            raise KeyError(f"missing tensor {key!r}")
        consumed.add(key)
        return np.ascontiguousarray(sd[key].astype(np.float32))

    # Encoder structure
    frontend_channels = parse_int_list(enc_cfg["frontend_channels"])
    stage_layers = parse_int_list(enc_cfg["num_encoder_layers"])
    stage_dims = parse_int_list(enc_cfg["encoder_dim"])
    stage_heads = parse_int_list(enc_cfg["num_heads"])
    stage_qdim = (parse_int_list(enc_cfg["query_head_dim"]) if enc_cfg.get("query_head_dim") is not None
                  else [d // h for d, h in zip(parse_int_list(enc_cfg["encoder_dim"]), stage_heads)])
    stage_vdim = parse_int_list(enc_cfg["value_head_dim"])
    stage_ff_mult = parse_int_list(enc_cfg["feedforward_multiple"])
    stage_conv_kernel = parse_int_list(enc_cfg["conv_params"])
    stage_downsampling = parse_int_list(enc_cfg["downsampling_factor"])
    causal_frontend = True  # check_supported_config refuses anything else

    feat_in = int(enc_cfg.get("in_channels", ZAPFORMER_DEFAULTS["in_channels"]))
    d_model = stage_dims[0]

    # RNN-T head hparams
    pred_cfg = head_cfg["decoder"]
    joint_cfg = head_cfg["joint"]
    pred_hidden = int(pred_cfg["pred_hidden"])
    pred_n_layers = int(pred_cfg["pred_rnn_layers"])
    pred_vocab = int(pred_cfg["num_classes"])
    joint_hidden = int(joint_cfg["joint_hidden"])
    joint_n_classes = int(joint_cfg["num_classes"])
    if len(tok["tokens"]) != pred_vocab or tok["blank_id"] != pred_vocab - 1:
        raise ValueError(
            f"{tok_path.name} gives {len(tok['tokens'])} tokens (blank id {tok['blank_id']}), but "
            f"cfg.heads.{head}.decoder.num_classes is {pred_vocab}; the tokenizer and the RNN-T head must agree"
        )

    # Preprocessor hparams
    sample_rate = int(pre_cfg["sample_rate"])
    n_fft = int(pre_cfg["n_fft"])
    win_length = int(pre_cfg["win_length"])
    hop_length = int(pre_cfg["hop_length"])
    n_mels = int(pre_cfg["features"])
    center = bool(pre_cfg.get("center", False))
    mel_scale = str(pre_cfg["mel_scale"])
    mel_norm_raw = pre_cfg.get("mel_norm")
    fe_mel_norm = mel_scale if mel_norm_raw is None else f"{mel_scale}+{mel_norm_raw}"

    # Stage scales and the output RmsNorm scale and eps go to KVs, which quantization never rounds
    n_stages = len(stage_layers)
    stage_input_scales: list[float] = []
    stage_residual_scales: list[list[float]] = []
    for s in range(n_stages):
        inp_s = get_f32(f"model.encoder.encoder.encoders.{s}.input_scale")
        res_s = get_f32(f"model.encoder.encoder.encoders.{s}.residual_scales")
        stage_input_scales.append(float(inp_s.reshape(-1)[0]))
        stage_residual_scales.append([float(v) for v in res_s.reshape(-1)])
    out_norm_scale = float(get_f32("model.encoder.encoder.out_norm.scale").reshape(-1)[0])
    out_norm_eps = float(get_f32("model.encoder.encoder.out_norm.eps").reshape(-1)[0])

    # Frontend buffers (mel filterbank transposed [161, 64] -> [64, 161])
    fb = np.ascontiguousarray(get_f32("model.preprocessor.featurizer.0.mel_scale.fb").T)
    window = get_f32("model.preprocessor.featurizer.0.spectrogram.window")

    slug = repo_id.split("/")[-1].lower()
    variant = f"{slug}-{head}-rnnt"
    display_name = f"{repo_id.split('/')[-1].replace('-', ' ')} {'E2E' if head == 'e2e' else 'Raw'}-RNN-T"

    # Compute parameter count for size_label (encoder + selected head)
    total_params = sum(
        int(np.prod(sd[k].shape))
        for k in sd_keys
        if (k.startswith("model.encoder.") and "rope_bank" not in k)
        or k.startswith(f"model.heads.{head}.") or k.startswith("model.language_")
    )
    size_label = f"{total_params / 1_000_000:.0f}M"
    print(f"Converting {variant} ({total_params:,} params -> {size_label}) -> {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf_writer(str(out_path), "gigaam")

    add_general_identity(
        writer,
        name=display_name,
        basename=slug,
        size_label=size_label,
        version=slug.rsplit("-", 1)[-1],
        file_type=LlamaFileType.ALL_F32,
        languages=list(lang_cfg["languages"]) if lang_cfg else ["ru", "en"],
        author="Salute Developers",
        organization="ai-sage",
        license="mit",
        license_name="MIT License",
        license_link="https://opensource.org/license/mit",
        repo_url=f"https://huggingface.co/{repo_id}",
    )

    writer.add_string("stt.variant", variant)
    writer.add_bool("stt.capability.translate", False)
    writer.add_bool("stt.capability.lang_detect", False)
    writer.add_bool("stt.capability.streaming", stream_capability)
    writer.add_string("stt.gigaam.head_kind", "rnnt")

    # Tokenizer
    writer.add_string("tokenizer.ggml.model", "bpe")
    writer.add_array("tokenizer.ggml.tokens", tok["tokens"])
    writer.add_array("tokenizer.ggml.scores", tok["scores"])
    writer.add_array("tokenizer.ggml.token_type", tok["types"])
    if tok["unk_id"] is not None:
        writer.add_uint32("tokenizer.ggml.unknown_token_id", tok["unk_id"])
    if tok["bos_id"] is not None:
        writer.add_uint32("tokenizer.ggml.bos_token_id", tok["bos_id"])
    if tok["eos_id"] is not None:
        writer.add_uint32("tokenizer.ggml.eos_token_id", tok["eos_id"])
    writer.add_uint32("tokenizer.ggml.blank_token_id", tok["blank_id"])

    # Zapformer encoder metadata
    writer.add_string("stt.gigaam.encoder.type", "zapformer")
    if lang_cfg:
        writer.add_string("stt.gigaam.encoder.activation", "swish")
    writer.add_uint32("stt.gigaam.encoder.n_layers", sum(stage_layers))
    writer.add_uint32("stt.gigaam.encoder.d_model", d_model)
    writer.add_uint32("stt.gigaam.encoder.feat_in", feat_in)
    writer.add_uint32("stt.gigaam.encoder.subsampling_factor", 4)
    writer.add_bool("stt.gigaam.encoder.causal_frontend", causal_frontend)
    writer.add_array("stt.gigaam.encoder.frontend_channels", frontend_channels)
    writer.add_array("stt.gigaam.encoder.stage_layers", stage_layers)
    writer.add_array("stt.gigaam.encoder.stage_dims", stage_dims)
    writer.add_array("stt.gigaam.encoder.stage_heads", stage_heads)
    writer.add_array("stt.gigaam.encoder.stage_qdim", stage_qdim)
    writer.add_array("stt.gigaam.encoder.stage_vdim", stage_vdim)
    writer.add_array("stt.gigaam.encoder.stage_ff_mult", stage_ff_mult)
    writer.add_array("stt.gigaam.encoder.stage_conv_kernel", stage_conv_kernel)
    writer.add_array("stt.gigaam.encoder.stage_downsampling", stage_downsampling)
    writer.add_array("stt.gigaam.encoder.stage_input_scales", stage_input_scales)
    for s in range(n_stages):
        writer.add_array(
            f"stt.gigaam.encoder.stage_{s}.residual_scales",
            stage_residual_scales[s],
        )
    writer.add_float32("stt.gigaam.encoder.out_norm.scale", out_norm_scale)
    writer.add_float32("stt.gigaam.encoder.out_norm.eps", out_norm_eps)
    writer.add_float32("stt.gigaam.encoder.rope_base", 10000.0)
    # The streaming graph reads these; see streaming_metadata for the
    # capability flag above.
    for key, kind, value in stream_kvs:
        if kind == "u32":
            writer.add_uint32(key, value)
        else:
            writer.add_array(key, value)

    # RNN-T predictor + joint
    writer.add_uint32("stt.gigaam.predictor.hidden", pred_hidden)
    writer.add_uint32("stt.gigaam.predictor.n_layers", pred_n_layers)
    writer.add_uint32("stt.gigaam.predictor.vocab", pred_vocab)
    writer.add_uint32("stt.gigaam.joint.hidden", joint_hidden)
    writer.add_uint32("stt.gigaam.joint.num_classes", joint_n_classes)
    writer.add_string("stt.gigaam.joint.activation", "relu")
    # Greedy emissions per encoder frame: 10 for GigaAM-v4, 3 for
    # Multilingual-v2. GGUFs without the KV load with 10.
    writer.add_int32("stt.gigaam.rnnt.max_symbols", int(dec_cfg["max_symbols_per_step"]))

    # Frontend metadata (same contract as GigaAM v3)
    writer.add_string("stt.frontend.type", "mel")
    writer.add_uint32("stt.frontend.num_mels", n_mels)
    writer.add_uint32("stt.frontend.sample_rate", sample_rate)
    writer.add_uint32("stt.frontend.n_fft", n_fft)
    writer.add_uint32("stt.frontend.win_length", win_length)
    writer.add_uint32("stt.frontend.hop_length", hop_length)
    writer.add_string("stt.frontend.window", "hann_periodic")
    writer.add_string("stt.frontend.normalize", "none")
    writer.add_float32("stt.frontend.dither", 0.0)
    writer.add_float32("stt.frontend.pre_emphasis", 0.0)
    writer.add_float32("stt.frontend.f_min", float(pre_cfg.get("lowfreq", 0.0)))
    writer.add_float32("stt.frontend.f_max", float(pre_cfg.get("highfreq", sample_rate / 2.0)))
    writer.add_bool("stt.frontend.center", center)
    writer.add_string("stt.frontend.mel_norm", fe_mel_norm)
    writer.add_float32("stt.frontend.log_clamp_min", 1e-9)
    writer.add_float32("stt.frontend.log_clamp_max", 1e9)

    # Tensors
    n_added = 0
    bytes_out = 0

    def add_arr(dst_name: str, arr: np.ndarray) -> None:
        nonlocal n_added, bytes_out
        arr = np.ascontiguousarray(arr.astype(np.float32))
        writer.add_tensor(dst_name, arr, raw_dtype=GGMLQuantizationType.F32)
        n_added += 1
        bytes_out += int(arr.nbytes)

    def add(src_name: str, dst_name: str) -> None:
        add_arr(dst_name, get_f32(src_name))

    # 1. Mel frontend buffers
    add_arr("frontend.mel_filterbank", fb)
    add_arr("frontend.window", window)

    # 2. Zapformer frontend
    fe_pfx = "model.encoder.encoder_embed"
    add(f"{fe_pfx}.conv1.weight", "enc.frontend.conv.0.weight")
    add(f"{fe_pfx}.conv1.bias", "enc.frontend.conv.0.bias")
    add(f"{fe_pfx}.conv2.weight", "enc.frontend.conv.1.weight")
    add(f"{fe_pfx}.conv2.bias", "enc.frontend.conv.1.bias")
    add(f"{fe_pfx}.conv3.weight", "enc.frontend.conv.2.weight")
    add(f"{fe_pfx}.conv3.bias", "enc.frontend.conv.2.bias")
    add(f"{fe_pfx}.convnext.depthwise_conv.weight", "enc.frontend.convnext.conv.dw.weight")
    add(f"{fe_pfx}.convnext.depthwise_conv.bias", "enc.frontend.convnext.conv.dw.bias")
    add(f"{fe_pfx}.convnext.pointwise_conv1.weight", "enc.frontend.convnext.conv.pw1.weight")
    add(f"{fe_pfx}.convnext.pointwise_conv1.bias", "enc.frontend.convnext.conv.pw1.bias")
    add(f"{fe_pfx}.convnext.pointwise_conv2.weight", "enc.frontend.convnext.conv.pw2.weight")
    add(f"{fe_pfx}.convnext.pointwise_conv2.bias", "enc.frontend.convnext.conv.pw2.bias")
    add(f"{fe_pfx}.out.weight", "enc.frontend.out.weight")
    add(f"{fe_pfx}.out.bias", "enc.frontend.out.bias")

    # 3. Zapformer stages
    for s in range(n_stages):
        st_pfx = f"model.encoder.encoder.encoders.{s}"
        dst_st = f"enc.stages.{s}"

        # OrthogonalLinear: bake weight_scale = in_channels^(-0.5) / 0.3
        # and store pre-transposed proj_out.weight so both directions support quantization.
        in_channels = stage_downsampling[s] * d_model
        weight_scale = (in_channels ** -0.5) / 0.3
        proj_w = get_f32(f"{st_pfx}.proj.weight") * np.float32(weight_scale)
        add_arr(f"{dst_st}.proj.weight", proj_w)
        add_arr(f"{dst_st}.proj_out.weight", proj_w.T)

        for l in range(stage_layers[s]):
            lp = f"{st_pfx}.layers.{l}"
            dp = f"{dst_st}.layers.{l}"

            add(f"{lp}.feed_forward1.in_proj.weight", f"{dp}.ff1.in.weight")
            add(f"{lp}.feed_forward1.in_proj.bias", f"{dp}.ff1.in.bias")
            add(f"{lp}.feed_forward1.out_proj.weight", f"{dp}.ff1.out.weight")
            add(f"{lp}.feed_forward1.out_proj.bias", f"{dp}.ff1.out.bias")

            add(f"{lp}.self_attn.in_norm.weight", f"{dp}.attn.in_norm.weight")
            add(f"{lp}.self_attn.qk_in_proj.weight", f"{dp}.attn.qk_in.weight")
            add(f"{lp}.self_attn.qk_in_proj.bias", f"{dp}.attn.qk_in.bias")
            add(f"{lp}.self_attn.vg_in_proj.weight", f"{dp}.attn.vg_in.weight")
            add(f"{lp}.self_attn.vg_in_proj.bias", f"{dp}.attn.vg_in.bias")
            add(f"{lp}.self_attn.out_proj.weight", f"{dp}.attn.out.weight")
            add(f"{lp}.self_attn.out_proj.bias", f"{dp}.attn.out.bias")

            if stage_conv_kernel[s] > 0:
                add(f"{lp}.conv_module.in_proj.weight", f"{dp}.conv_in.weight")
                add(f"{lp}.conv_module.in_proj.bias", f"{dp}.conv_in.bias")
                add(f"{lp}.conv_module.depthwise_conv.weight", f"{dp}.conv.dw.weight")
                add(f"{lp}.conv_module.depthwise_conv.bias", f"{dp}.conv.dw.bias")
                add(f"{lp}.conv_module.weighted_mean.weights", f"{dp}.conv.weighted_mean.weight")
                add(f"{lp}.conv_module.out_proj.weight", f"{dp}.conv_out.weight")
                add(f"{lp}.conv_module.out_proj.bias", f"{dp}.conv_out.bias")

                add(f"{lp}.feed_forward2.in_proj.weight", f"{dp}.ff2.in.weight")
                add(f"{lp}.feed_forward2.in_proj.bias", f"{dp}.ff2.in.bias")
                add(f"{lp}.feed_forward2.out_proj.weight", f"{dp}.ff2.out.weight")
                add(f"{lp}.feed_forward2.out_proj.bias", f"{dp}.ff2.out.bias")

            add(f"{lp}.norm.weight", f"{dp}.out_norm.weight")

    # 4. RNN-T head (exact same tensor names as GigaAM v3)
    hpfx = f"model.heads.{head}"
    add(f"{hpfx}.decoder.embed.weight", "pred.embed.weight")
    for i in range(pred_n_layers):
        add(f"{hpfx}.decoder.lstm.weight_ih_l{i}", f"pred.lstm.{i}.Wx")
        add(f"{hpfx}.decoder.lstm.weight_hh_l{i}", f"pred.lstm.{i}.Wh")
        b_ih = get_f32(f"{hpfx}.decoder.lstm.bias_ih_l{i}")
        b_hh = get_f32(f"{hpfx}.decoder.lstm.bias_hh_l{i}")
        add_arr(f"pred.lstm.{i}.bias", b_ih + b_hh)

    add(f"{hpfx}.joint.enc.weight", "joint.enc.weight")
    add(f"{hpfx}.joint.enc.bias", "joint.enc.bias")
    add(f"{hpfx}.joint.pred.weight", "joint.pred.weight")
    add(f"{hpfx}.joint.pred.bias", "joint.pred.bias")
    add(f"{hpfx}.joint.joint_net.1.weight", "joint.out.weight")
    add(f"{hpfx}.joint.joint_net.1.bias", "joint.out.bias")

    # Every checkpoint tensor is either written above or known to be unused:
    # the RoPE tables (rebuilt at load, see fill_zapformer_rope_tables) and
    # the head not selected. Anything else is a module the graph would drop.
    if lang_cfg:
        writer.add_array("stt.gigaam.language.codes", list(lang_cfg["languages"]))
        writer.add_uint32("stt.gigaam.language.embedding_dim", int(lang_cfg["embedding_dim"]))
        film_layers = sorted(int(k.split(".")[-2]) for k in sd_keys if k.startswith("model.encoder.language_film.projections.") and k.endswith(".weight"))
        every = lang_cfg["film"]["every_n"]
        if film_layers != list(range(every - 1, sum(stage_layers), every)):
            raise ValueError(f"FiLM projection layers {film_layers} disagree with the configured interval {every}")
        writer.add_array("stt.gigaam.language.film_layers", film_layers)
        add("model.language_embedding.weight", "lang.embed.weight")
        for i in film_layers:
            add(f"model.encoder.language_film.projections.{i}.weight", f"lang.film.{i}.weight")
            add(f"model.encoder.language_film.projections.{i}.bias", f"lang.film.{i}.bias")
        # Split the first fusion projection so the graph adds the selected
        # language contribution once for all frames of an utterance.
        w0 = get_f32("model.language_fusion.kernel.0.weight")
        e = int(lang_cfg["embedding_dim"])
        add_arr("lang.fusion.0.weight", w0[:, :-e])
        add_arr("lang.fusion.0.emb.weight", w0[:, -e:])
        add("model.language_fusion.kernel.0.bias", "lang.fusion.0.bias")
        add("model.language_fusion.kernel.3.weight", "lang.fusion.1.weight")
        add("model.language_fusion.kernel.3.bias", "lang.fusion.1.bias")

    left = sorted(
        k for k in sd_keys - consumed
        if "rope_bank" not in k and not (k.startswith("model.heads.") and not k.startswith(f"model.heads.{head}."))
    )
    if left:
        raise ValueError(
            f"{len(left)} checkpoint tensors are not converted, e.g. {', '.join(left[:5])}; the checkpoint has "
            "modules the Zapformer graph does not implement"
        )

    print(f"Added {n_added} tensors ({bytes_out / (1024 * 1024):.1f} MB)")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Done. Wrote {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Convert GigaAM-v4 or GigaAM-Multilingual-v2 to GGUF.")
    p.add_argument(
        "model",
        help="Pinned HF repo ID or a local checkpoint directory",
    )
    p.add_argument("out_path", type=Path, nargs="?",
                   help="Output .gguf path (default: models/<variant>/<variant>-F32.gguf)")
    p.add_argument("--head", choices=HEADS, default="e2e", help="RNN-T head to export (default: e2e)")
    args = p.parse_args(argv[1:])

    local = Path(args.model).expanduser()
    if local.is_dir():
        model_dir = local.resolve()
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["cfg"]
        repo_id = MULTILINGUAL_REPO if cfg.get("language_conditioning") else REPO_ID
        print(f"Converting local directory {model_dir}; expected {repo_id}@{SOURCE_PINS[repo_id]}")
    elif args.model in SOURCE_PINS:
        repo_id = args.model
        model_dir = snapshot_dir(repo_id=repo_id)
    else:
        print(f"error: expected {REPO_ID}, {MULTILINGUAL_REPO} or a local directory, got {args.model!r}", file=sys.stderr)
        return 2

    out_path = args.out_path
    if out_path is None:
        slug = f"{repo_id.split('/')[-1].lower()}-{args.head}-rnnt"
        out_path = Path(__file__).resolve().parent.parent / "models" / slug / f"{slug}-F32.gguf"
    convert(model_dir, out_path, args.head, repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
