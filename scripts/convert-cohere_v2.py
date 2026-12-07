#!/usr/bin/env python3
"""
convert-cohere_v2.py - convert a Cohere Transcribe 2.0 (HF model_type
`cohere_asr_v2`) checkpoint to a GGUF that transcribe.cpp's loader can
ingest. The converter preserves the source/reference dtype (BF16); use
tools/transcribe-quantize for deployment quantization.

Handles both sizes (the converter reads every dimension from config.json):

  HF repo                                shipped variant name          size
  CohereLabs/cohere-transcribe-2.0-nano  cohere-transcribe-2.0-nano  enc 768x24,  dec 1024x4
  CohereLabs/cohere-transcribe-2.0       cohere-transcribe-2.0       enc 1280x48, dec 1024x8

The output lands in models/<variant>/<variant>-BF16.gguf, named after the
shipped variant (VARIANT_BY_REPO_SLUG; `--variant` overrides).

Source format: one model.safetensors with NeMo-style names (encoder.*,
transf_decoder._decoder.*, aux_ctc.*), all floating tensors BF16, plus
config.json, generation_config.json, processor_config.json (feature
extractor nested under "feature_extractor"; prompt template and word
timestamp parameters) and tokenizer.json (HF tokenizers BPE with
byte_fallback and a Precompiled SentencePiece normalizer; no tokenizer.model).
The reference (Transformers, src/transformers/models/
cohere_asr_v2) only renames these tensors at load (conversion_mapping.py);
no weight is transformed, so the GGUF stores them as they are.

Tensor layout (GGUF names; ggml ne order is the reverse of the torch shape):

  enc.pre_encode.conv.{0,2,3,5,6}.{weight,bias}   subsampling (as cohere v1)
  enc.pre_encode.out.{weight,bias}                [d_model, 256*16]
  enc.blocks.N.norm_{ff1,attn,conv,ff2}.weight    RMSNorm gains (no bias)
  enc.blocks.N.ff{1,2}.{gate,up,down}_proj.{weight,bias}   SwiGLU, biased
  enc.blocks.N.attn.linear_{q,k,v}.weight         no bias
  enc.blocks.N.attn.linear_out.{weight,bias}      biased output projection
  enc.blocks.N.attn.{q,k}_norm.weight             per-head RMSNorm [head_dim]
  enc.blocks.N.conv.pointwise1.{weight,bias}      2-D [2*d, d] (kernel axis dropped)
  enc.blocks.N.conv.depthwise.{weight,bias}       [d, 1, k] (as cohere v1)
  enc.blocks.N.conv.bn.{weight,bias,running_mean,running_var}   raw BatchNorm1d
  enc.blocks.N.conv.pointwise2.{weight,bias}      2-D [d, d]
  enc.final_norm.weight                           encoder output RMSNorm
  enc_dec_proj.weight                             encoder bridge d_enc -> d_dec, no bias
  dec.embed.token.weight                          tied with the LM head (no head bias)
  dec.blocks.N.norm_{self,cross,ff}.weight
  dec.blocks.N.self_attn.{q,k,v,out}.weight       GQA, no bias
  dec.blocks.N.self_attn.{q,k}_norm.weight
  dec.blocks.N.cross_attn.{q,k,v,out}.weight      full MHA, no bias, no RoPE
  dec.blocks.N.cross_attn.{q,k}_norm.weight
  dec.blocks.N.ffn.{gate,up,down}_proj.weight     SwiGLU, no bias
  dec.final_norm.weight
  ts.ctc.{weight,bias}                            CTC word-timestamp head, 2-D [classes, d]
  ts.boundary.enc_proj.{weight,bias}              word boundary head ...
  ts.boundary.subframe_emb                        [subsampling_factor, hidden]
  ts.boundary.mel_proj.{weight,bias}              Conv1d [hidden, n_mels, 5]
  ts.boundary.blocks.N.norm.{weight,bias}         GroupNorm(1, hidden)
  ts.boundary.blocks.N.conv.{weight,bias}         dilated Conv1d [hidden, hidden, k]
  ts.boundary.blocks.N.pw.{weight,bias}           2-D [hidden, hidden]
  ts.boundary.classifier.{weight,bias}            2-D [2, hidden]
  frontend.mel_filterbank                         [n_mels, n_fft/2+1] f32, computed as the
                                                  feature extractor does (slaney); the
                                                  checkpoint's preprocessor.featurizer.fb
                                                  is ignored, as the reference ignores it
  frontend.window                                 symmetric Hann(win_length) f32

Per-tensor dtype (storage_type): reference_dtype_for (lib.gguf_common) for
norms, biases, BN stats and the frontend buffers (F32) and the timestamp
heads ts.* (F32; Cohere: bf16 moves word boundaries, the CTC logits reach
~1000); conv kernels F32 instead of reference_dtype_for's F16, which would
round this checkpoint's subnormal-range weights, and the 2-D pointwise convs
BF16 (policy.cpp's Linear bucket for that shape); everything else BF16. The
written file is read back and every tensor checked bit-exact against the
source BF16 values.

Dropped: encoder.layers.N.conv.batch_norm.num_batches_tracked (training
counter) and preprocessor.featurizer.{fb,window} (unused by the reference).

KV (beyond general.* / tokenizer.ggml.* / stt.frontend.* / stt.capability.*)
live under stt.cohere_v2.*; see write_family_kvs(). The word-timestamp CTC
vocabulary is derived from the tokenizer by the reference processor; the
converter stores it (stt.cohere_v2.ctc.vocab) and the per-token label map the
alignment uses (stt.cohere_v2.ctc.token_to_label), so the C++ does not
rebuild it.

CLI:
    uv run --project scripts/envs/cohere_v2 scripts/convert-cohere_v2.py \\
        CohereLabs/cohere-transcribe-2.0-nano \\
        --revision f99c59783033a47d6258fc658ed64b6e5be9c2de

    # local snapshot directory
    uv run --project scripts/envs/cohere_v2 scripts/convert-cohere_v2.py \\
        <snapshot-dir> --repo-id CohereLabs/cohere-transcribe-2.0
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, LlamaFileType
from gguf.quants import dequantize
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.hf_source import looks_like_repo_id, resolve_model_dir  # noqa: E402
from lib.gguf_common import (  # noqa: E402
    TOKEN_TYPE_BYTE,
    TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_UNKNOWN,
    add_general_identity,
    encode_for_gguf,
    gguf_name,
    gguf_writer,
    reference_dtype_for,
    slug_from_repo_id,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

ARCH = "cohere_v2"
KV = "stt.cohere_v2"

REFERENCE_DTYPE_LABEL = "BF16"
REFERENCE_FILE_TYPE = LlamaFileType.MOSTLY_BF16
REFERENCE_GGML_TYPE = GGMLQuantizationType.BF16

# HF repo slug -> shipped variant name and display name.
VARIANT_BY_REPO_SLUG = {
    "cohere-transcribe-2.0-nano": ("cohere-transcribe-2.0-nano", "Cohere Transcribe 2.0 nano"),
    "cohere-transcribe-2.0": ("cohere-transcribe-2.0", "Cohere Transcribe 2.0"),
}

# Language order of the model card / intake (general.languages).
CARD_LANGUAGES = ["en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "zh", "ja", "ko", "vi", "ar"]
# Languages written without spaces: chunk texts are joined with "" and words
# are timed one token each (processing_cohere_asr_v2._NO_SPACE_LANGS).
NO_SPACE_LANGUAGES = ["ja", "zh"]

# Defaults of the reference classes for values the checkpoint configs omit.
ENCODER_MAX_POSITION_EMBEDDINGS_DEFAULT = 5000  # CohereAsrV2EncoderConfig
BATCH_NORM_EPS = 1e-5  # nn.BatchNorm1d default (conv module)
GROUP_NORM_EPS = 1e-5  # nn.GroupNorm default (boundary head)
MIN_ENERGY_WINDOW_SAMPLES_DEFAULT = 1600  # CohereAsrFeatureExtractor
LOG_ZERO_GUARD = 2.0**-24  # feature_extraction_cohere_asr.LOG_ZERO_GUARD_VALUE
NORMALIZE_EPS = 1e-5  # feature_extraction_cohere_asr.EPSILON (std + eps, n-1)
BOUNDARY_MEL_PROJ_KERNEL = 5  # CohereAsrV2WordBoundaryHead.mel_projection

# CTC label-map sentinels (stt.cohere_v2.ctc.token_to_label).
CTC_LABEL_NONE = -1  # piece normalizes to "": contributes no label
CTC_LABEL_MISSING = -2  # piece normalizes to a string outside the CTC vocab


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def read_hparams(model_dir: Path) -> dict:
    config = json.loads((model_dir / "config.json").read_text())
    gen = json.loads((model_dir / "generation_config.json").read_text())
    proc = json.loads((model_dir / "processor_config.json").read_text())
    enc = config["encoder_config"]
    dec = config["decoder_config"]
    fe = proc["feature_extractor"]

    if config.get("model_type") != "cohere_asr_v2":
        raise ValueError(f"model_type {config.get('model_type')!r} is not cohere_asr_v2")
    for name, sub in (("encoder", enc), ("decoder", dec)):
        rope = sub["rope_parameters"]
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"{name}: rope_type {rope['rope_type']!r} is not supported (default only)")
        if sub["hidden_act"] != "silu":
            raise ValueError(f"{name}: hidden_act {sub['hidden_act']!r} (SwiGLU with silu expected)")
    if enc.get("subsampling_act", "silu") != "silu":
        raise ValueError(f"encoder subsampling_act {enc['subsampling_act']!r} (silu expected)")
    if dec["encoder_hidden_size"] != enc["hidden_size"]:
        raise ValueError("decoder encoder_hidden_size != encoder hidden_size")
    if dec["vocab_size"] != config["vocab_size"]:
        raise ValueError("decoder vocab_size != vocab_size")
    if not config.get("tie_word_embeddings", True):
        raise ValueError("untied LM head is not supported (the checkpoint stores no proj_out)")
    if fe.get("feature_extractor_type") != "CohereAsrFeatureExtractor":
        raise ValueError(f"feature extractor {fe.get('feature_extractor_type')!r} is not CohereAsrFeatureExtractor")

    enc_d = int(enc["hidden_size"])
    enc_heads = int(enc["num_attention_heads"])
    if enc_d % enc_heads:
        raise ValueError("encoder hidden_size is not a multiple of num_attention_heads")
    if int(fe["n_fft"]) // 2 * 2 != int(fe["n_fft"]):
        raise ValueError("odd n_fft")

    return {
        "config": config,
        "gen": gen,
        "proc": proc,
        "enc": enc,
        "dec": dec,
        "fe": fe,
        "enc_d": enc_d,
        "enc_heads": enc_heads,
        "enc_head_dim": enc_d // enc_heads,
        "enc_layers": int(enc["num_hidden_layers"]),
        "enc_ff": int(enc["intermediate_size"]),
        "dec_d": int(dec["hidden_size"]),
        "dec_layers": int(dec["num_hidden_layers"]),
        "dec_heads": int(dec["num_attention_heads"]),
        "dec_kv_heads": int(dec["num_key_value_heads"]),
        "dec_head_dim": int(dec["head_dim"]),
        "dec_ff": int(dec["intermediate_size"]),
        "vocab_size": int(config["vocab_size"]),
        "n_mels": int(enc["num_mel_bins"]),
        "sub_factor": int(enc["subsampling_factor"]),
        "sub_channels": int(enc["subsampling_conv_channels"]),
        **alignment_hparams(config),
    }


def alignment_hparams(config: dict) -> dict:
    """The timestamp heads' settings: top-level word_timestamp_*/word_boundary_* keys (pre-release layout) or the
    nested alignment_head_config (the released layout)."""
    ah = config.get("alignment_head_config")
    if ah is None:
        ah = {
            "word_timestamp_layer": config["word_timestamp_layer"],
            "vocab_size": config["word_timestamp_vocab_size"],
            "word_boundary_layer": config["word_boundary_layer"],
            "hidden_size": config["word_boundary_hidden_size"],
            "kernel_size": config["word_boundary_kernel_size"],
            "word_boundary_dilations": config["word_boundary_dilations"],
        }
    return {
        "ts_layer": int(ah["word_timestamp_layer"]),
        "ts_classes": int(ah["vocab_size"]),
        "wb_layer": int(ah["word_boundary_layer"]),
        "wb_hidden": int(ah["hidden_size"]),
        "wb_kernel": int(ah["kernel_size"]),
        "wb_dilations": [int(d) for d in ah["word_boundary_dilations"]],
    }


# ---------------------------------------------------------------------------
# Tokenizer, prompt, CTC vocabulary
# ---------------------------------------------------------------------------


P_SPM_WORD_START = "\u2581"


def prompt_ids(proc, lang: str, style: str) -> list[int]:
    """The processor's decoder prompt; the released chat template asks for None instead of "auto" to detect the language."""
    audio = [np.zeros(16000, dtype=np.float32)]
    try:
        return proc.apply_transcription_request(audio, language=lang, transcript_mode=style)[
            "decoder_input_ids"][0].tolist()
    except Exception:  # the released template rejects "auto"
        if lang != "auto":
            raise
    # An older processor with the released template: render the template itself (None detects the language) and
    # tokenize the prompt as the processor does.
    import jinja2

    def fail(msg):
        raise ValueError(msg)

    env = jinja2.Environment()
    env.globals["raise_exception"] = fail
    text = env.from_string(proc.chat_template).render(
        messages=[{"role": "user", "content": [{"type": "text", "language": None, "transcript_mode": style}]}])
    ids = proc.tokenizer(text, add_special_tokens=False)["input_ids"]
    return [proc.tokenizer.convert_tokens_to_ids(P_SPM_WORD_START)] + ids  # the processor prepends the decoder start


def ctc_vocabulary(tok, P) -> dict[str, int]:
    """The word timestamp head's CTC vocabulary as the reference builds it (_get_word_timestamp_vocab): <unk>, then
    each normalized tokenizer piece once, in id order, without the special tokens; the blank comes after it."""
    special = set(tok.all_special_tokens)
    vocab = {P.CTC_UNKNOWN_PIECE: 0}
    for piece in tok.convert_ids_to_tokens(list(range(len(tok)))):
        if piece in special:
            continue
        piece = P._normalize_ctc_piece(piece)
        if piece and piece not in vocab:
            vocab[piece] = len(vocab)
    return vocab


def check_alignment_tokenizer(model_dir: Path, ctc_vocab: dict[str, int]) -> None:
    """The released repos ship alignment_tokenizer/: every piece of it must have the same label here. It omits pieces a
    normalized word never tokenizes to and adds a bare word start at the blank's index (no label in the reference)."""
    path = model_dir / "alignment_tokenizer" / "tokenizer.json"
    if not path.exists():
        return
    vocab = json.loads(path.read_text())["model"]["vocab"]
    blank = len(ctc_vocab)
    for piece, i in vocab.items():
        if piece == "\u2581" and i == blank:
            continue
        if ctc_vocab.get(piece) != i:
            raise ValueError(f"alignment tokenizer piece {piece!r} -> {i}, CTC vocabulary -> {ctc_vocab.get(piece)}")


def read_tokenizer(model_dir: Path, hp: dict) -> dict:
    """tokenizer.json -> the GGUF tokenizer payload, cross-checked against the
    reference processor's tokenizer; plus prompt ids and the CTC vocabulary,
    built by the reference processor itself."""
    tj = json.loads((model_dir / "tokenizer.json").read_text())
    model = tj["model"]
    if model["type"] != "BPE" or not model.get("byte_fallback"):
        raise ValueError("tokenizer.json: expected a BPE model with byte_fallback")
    if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix") or model.get("dropout"):
        raise ValueError("tokenizer.json: unexpected BPE options")
    if tj.get("pre_tokenizer") is not None:
        raise ValueError("tokenizer.json: a pre_tokenizer is present; the C++ contract assumes none")
    norm = tj["normalizer"]
    steps = norm["normalizers"] if norm["type"] == "Sequence" else [norm]
    kinds = [s["type"] for s in steps]
    if kinds != ["Precompiled", "Prepend", "Replace"]:
        raise ValueError(f"tokenizer.json: normalizer sequence {kinds} (expected Precompiled, Prepend, Replace)")
    if steps[1]["prepend"] != "\u2581" or steps[2]["pattern"] != {"String": " "} or steps[2]["content"] != "\u2581":
        raise ValueError("tokenizer.json: unexpected Prepend/Replace normalizer arguments")
    charsmap = base64.b64decode(steps[0]["precompiled_charsmap"])
    dec_kinds = [d["type"] for d in tj["decoder"]["decoders"]]
    if dec_kinds != ["Replace", "ByteFallback", "Fuse", "Strip"]:
        raise ValueError(f"tokenizer.json: decoder sequence {dec_kinds}")

    vocab = model["vocab"]
    n = hp["vocab_size"]
    if len(vocab) != n:
        raise ValueError(f"tokenizer vocab {len(vocab)} != config vocab_size {n}")
    tokens = [None] * n
    for piece, i in vocab.items():
        tokens[i] = piece
    if any(t is None for t in tokens):
        raise ValueError("tokenizer vocab ids are not contiguous")
    special = {}
    for at in tj["added_tokens"]:
        if tokens[at["id"]] != at["content"]:
            raise ValueError(f"added token {at['content']!r} does not match vocab id {at['id']}")
        if not at["special"] or at["normalized"]:
            raise ValueError(f"added token {at['content']!r}: expected special, not normalized")
        special[at["id"]] = at["content"]
    unk_piece = model["unk_token"]
    types = []
    for i, piece in enumerate(tokens):
        if piece == unk_piece:
            types.append(TOKEN_TYPE_UNKNOWN)
        elif i in special:
            types.append(TOKEN_TYPE_CONTROL)
        elif len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            types.append(TOKEN_TYPE_BYTE)
        else:
            types.append(TOKEN_TYPE_NORMAL)
    if types.count(TOKEN_TYPE_BYTE) != 256:
        raise ValueError("expected 256 byte-fallback pieces")

    merges = []
    for m in model["merges"]:
        left, right = (m if isinstance(m, list) else m.split(" ", 1))
        if " " in left or " " in right:
            raise ValueError(f"merge {m!r} contains a space; the 'left right' GGUF form would be ambiguous")
        if left + right not in vocab:
            raise ValueError(f"merge {m!r} produces a piece outside the vocab")
        merges.append(f"{left} {right}")
    merged_ids = [vocab[m.replace(" ", "", 1)] for m in merges]
    merge_rank_is_id_order = all(a < b for a, b in zip(merged_ids, merged_ids[1:]))

    # The reference processor: tokenizer identity, prompt ids, CTC vocabulary.
    from transformers import AutoProcessor
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

    proc = AutoProcessor.from_pretrained(str(model_dir))
    tok = proc.tokenizer
    if len(tok) != n or tok.convert_ids_to_tokens(list(range(n))) != tokens:
        raise ValueError("tokenizer.json and the reference tokenizer disagree on the vocabulary")

    def tid(piece: str) -> int:
        i = tok.convert_tokens_to_ids(piece)
        if i is None or (i == tok.unk_token_id and piece != tok.unk_token):
            raise ValueError(f"prompt piece {piece!r} is not in the vocabulary")
        return int(i)

    pc = hp["proc"]
    template = list(pc["prompt_template"])
    slots = pc["prompt_slots"]
    style_slot = "<|{transcript_mode}|>"
    lang_slot = "<|{language}|>"
    if template[-2:] != [style_slot, lang_slot]:
        raise ValueError(f"prompt_template {template}: expected the style then the language slot last")
    prefix_ids = [tid(p) for p in template[:-2]]
    decoder_start = int(hp["config"]["decoder_start_token_id"])
    if prefix_ids[0] != decoder_start or template[0] != P.SPM_WORD_START:
        raise ValueError("prompt does not start with the decoder start token")
    languages = list(slots["language"]["values"])
    if set(languages) != P.LANGUAGES or set(languages) != set(CARD_LANGUAGES):
        raise ValueError(f"prompt languages {languages} differ from the reference / model card")
    language_ids = [tid(f"<|{lang}|>") for lang in languages]
    auto_piece = f"<|{slots['language']['auto']}|>"
    styles = list(slots["transcript_mode"]["values"])
    if tuple(styles) != P.TRANSCRIPT_MODES:
        raise ValueError(f"transcript modes {styles} differ from the reference")
    style_ids = [tid(f"<|{s}|>") for s in styles]

    # Cross-check against the processor's own prompt rendering.
    for lang, style in (("en", "verbatim"), ("auto", "clean")):
        ids = prompt_ids(proc, lang, style)
        lang_id = tid(auto_piece) if lang == "auto" else language_ids[languages.index(lang)]
        if ids != prefix_ids + [style_ids[styles.index(style)], lang_id]:
            raise ValueError(f"prompt ids {ids} for ({lang}, {style}) differ from the stored template")

    ctc_vocab = ctc_vocabulary(tok, P)
    check_alignment_tokenizer(model_dir, ctc_vocab)
    ctc_pieces = [None] * len(ctc_vocab)
    for piece, i in ctc_vocab.items():
        ctc_pieces[i] = piece
    blank_id = len(ctc_pieces)
    if blank_id + 1 != hp["ts_classes"]:
        raise ValueError(f"CTC vocab {blank_id} + blank != word_timestamp_vocab_size {hp['ts_classes']}")
    # Per tokenizer id, the label _map_to_ctc_labels gives that piece when it
    # appears in the tokenization of a normalized word.
    token_to_label = []
    for i, piece in enumerate(tokens):
        p = P.CTC_UNKNOWN_PIECE if piece == tok.unk_token else P._normalize_ctc_piece(piece)
        if p in ctc_vocab:
            token_to_label.append(ctc_vocab[p])
        elif p:
            token_to_label.append(CTC_LABEL_MISSING)
        else:
            token_to_label.append(CTC_LABEL_NONE)

    return {
        "tokens": tokens,
        "types": types,
        "merges": merges,
        "merge_rank_is_id_order": merge_rank_is_id_order,
        "charsmap": charsmap,
        "unk_id": int(vocab[unk_piece]),
        "template": template,
        "prefix_ids": prefix_ids,
        "languages": languages,
        "language_ids": language_ids,
        "auto_language_id": tid(auto_piece),
        "styles": styles,
        "style_ids": style_ids,
        "default_style": slots["transcript_mode"]["default"],
        "ctc_pieces": ctc_pieces,
        "ctc_blank_id": blank_id,
        "token_to_label": token_to_label,
        "special_ids": sorted(special),
    }


# ---------------------------------------------------------------------------
# Tensor map
# ---------------------------------------------------------------------------


def squeeze_k1(arr: np.ndarray) -> np.ndarray:
    """Conv1d kernel [out, in, 1] -> 2-D [out, in]: a matmul operand."""
    if arr.ndim != 3 or arr.shape[2] != 1:
        raise ValueError(f"expected a kernel-1 Conv1d weight, got {arr.shape}")
    return arr[:, :, 0]


def tensor_map(hp: dict) -> list[tuple[str, str, object, tuple]]:
    """(source name, GGUF name, transform or None, expected source shape)."""
    d, ff, hd = hp["enc_d"], hp["enc_ff"], hp["enc_head_dim"]
    ch, k = hp["sub_channels"], int(hp["enc"]["conv_kernel_size"])
    n_sub = hp["n_mels"] // hp["sub_factor"]
    out: list[tuple[str, str, object, tuple]] = []

    def add(src, dst, shape, fn=None):
        out.append((src, dst, fn, tuple(shape)))

    for i, shape in ((0, (ch, 1, 3, 3)), (2, (ch, 1, 3, 3)), (3, (ch, ch, 1, 1)), (5, (ch, 1, 3, 3)),
                     (6, (ch, ch, 1, 1))):
        add(f"encoder.pre_encode.conv.{i}.weight", f"enc.pre_encode.conv.{i}.weight", shape)
        add(f"encoder.pre_encode.conv.{i}.bias", f"enc.pre_encode.conv.{i}.bias", (ch,))
    add("encoder.pre_encode.out.weight", "enc.pre_encode.out.weight", (d, ch * n_sub))
    add("encoder.pre_encode.out.bias", "enc.pre_encode.out.bias", (d,))

    for i in range(hp["enc_layers"]):
        s, g = f"encoder.layers.{i}.", f"enc.blocks.{i}."
        for ffn in ("1", "2"):
            add(f"{s}norm_feed_forward{ffn}.weight", f"{g}norm_ff{ffn}.weight", (d,))
            # gate || up weights, then gate || up biases, back to back: the
            # runtime packs each pair into one matmul by aliasing (no copy).
            for proj in ("gate_proj", "up_proj"):
                add(f"{s}feed_forward{ffn}.{proj}.weight", f"{g}ff{ffn}.{proj}.weight", (ff, d))
            for proj in ("gate_proj", "up_proj"):
                add(f"{s}feed_forward{ffn}.{proj}.bias", f"{g}ff{ffn}.{proj}.bias", (ff,))
            add(f"{s}feed_forward{ffn}.down_proj.weight", f"{g}ff{ffn}.down_proj.weight", (d, ff))
            add(f"{s}feed_forward{ffn}.down_proj.bias", f"{g}ff{ffn}.down_proj.bias", (d,))
        add(f"{s}norm_self_att.weight", f"{g}norm_attn.weight", (d,))
        for p in ("q", "k", "v"):
            add(f"{s}self_attn.linear_{p}.weight", f"{g}attn.linear_{p}.weight", (d, d))
        add(f"{s}self_attn.linear_out.weight", f"{g}attn.linear_out.weight", (d, d))
        add(f"{s}self_attn.linear_out.bias", f"{g}attn.linear_out.bias", (d,))
        add(f"{s}self_attn.q_norm.weight", f"{g}attn.q_norm.weight", (hd,))
        add(f"{s}self_attn.k_norm.weight", f"{g}attn.k_norm.weight", (hd,))
        add(f"{s}norm_conv.weight", f"{g}norm_conv.weight", (d,))
        add(f"{s}conv.pointwise_conv1.weight", f"{g}conv.pointwise1.weight", (2 * d, d, 1), squeeze_k1)
        add(f"{s}conv.pointwise_conv1.bias", f"{g}conv.pointwise1.bias", (2 * d,))
        add(f"{s}conv.depthwise_conv.weight", f"{g}conv.depthwise.weight", (d, 1, k))
        add(f"{s}conv.depthwise_conv.bias", f"{g}conv.depthwise.bias", (d,))
        for p in ("weight", "bias", "running_mean", "running_var"):
            add(f"{s}conv.batch_norm.{p}", f"{g}conv.bn.{p}", (d,))
        add(f"{s}conv.pointwise_conv2.weight", f"{g}conv.pointwise2.weight", (d, d, 1), squeeze_k1)
        add(f"{s}conv.pointwise_conv2.bias", f"{g}conv.pointwise2.bias", (d,))
    add("encoder.final_norm.weight", "enc.final_norm.weight", (d,))

    D, dff = hp["dec_d"], hp["dec_ff"]
    q_dim = hp["dec_heads"] * hp["dec_head_dim"]
    kv_dim = hp["dec_kv_heads"] * hp["dec_head_dim"]
    add("transf_decoder._decoder.encoder_bridge.weight", "enc_dec_proj.weight", (D, d))
    add("transf_decoder._decoder.embedding.token_embedding.weight", "dec.embed.token.weight",
        (hp["vocab_size"], D))
    for i in range(hp["dec_layers"]):
        s, g = f"transf_decoder._decoder.layers.{i}.", f"dec.blocks.{i}."
        add(f"{s}self_norm.weight", f"{g}norm_self.weight", (D,))
        add(f"{s}self_attention.q_proj.weight", f"{g}self_attn.q.weight", (q_dim, D))
        add(f"{s}self_attention.k_proj.weight", f"{g}self_attn.k.weight", (kv_dim, D))
        add(f"{s}self_attention.v_proj.weight", f"{g}self_attn.v.weight", (kv_dim, D))
        add(f"{s}self_attention.o_proj.weight", f"{g}self_attn.out.weight", (D, q_dim))
        add(f"{s}self_attention.q_norm.weight", f"{g}self_attn.q_norm.weight", (hp["dec_head_dim"],))
        add(f"{s}self_attention.k_norm.weight", f"{g}self_attn.k_norm.weight", (hp["dec_head_dim"],))
        add(f"{s}cross_norm.weight", f"{g}norm_cross.weight", (D,))
        for p in ("q", "k", "v"):
            add(f"{s}cross_attention.{p}_proj.weight", f"{g}cross_attn.{p}.weight", (q_dim, D))
        add(f"{s}cross_attention.o_proj.weight", f"{g}cross_attn.out.weight", (D, q_dim))
        add(f"{s}cross_attention.q_norm.weight", f"{g}cross_attn.q_norm.weight", (hp["dec_head_dim"],))
        add(f"{s}cross_attention.k_norm.weight", f"{g}cross_attn.k_norm.weight", (hp["dec_head_dim"],))
        add(f"{s}ffn_norm.weight", f"{g}norm_ff.weight", (D,))
        add(f"{s}ffn.gate_proj.weight", f"{g}ffn.gate_proj.weight", (dff, D))
        add(f"{s}ffn.up_proj.weight", f"{g}ffn.up_proj.weight", (dff, D))
        add(f"{s}ffn.down_proj.weight", f"{g}ffn.down_proj.weight", (D, dff))
    add("transf_decoder._decoder.final_norm.weight", "dec.final_norm.weight", (D,))

    L, C = hp["ts_layer"], hp["ts_classes"]
    add(f"aux_ctc.heads.{L}.net.1.weight", "ts.ctc.weight", (C, d, 1), squeeze_k1)
    add(f"aux_ctc.heads.{L}.net.1.bias", "ts.ctc.bias", (C,))
    H, kb = hp["wb_hidden"], hp["wb_kernel"]
    b = "aux_ctc.boundary_head."
    add(f"{b}enc_proj.weight", "ts.boundary.enc_proj.weight", (H, d))
    add(f"{b}enc_proj.bias", "ts.boundary.enc_proj.bias", (H,))
    add(f"{b}sub", "ts.boundary.subframe_emb", (hp["sub_factor"], H))
    add(f"{b}mel_proj.weight", "ts.boundary.mel_proj.weight", (H, hp["n_mels"], BOUNDARY_MEL_PROJ_KERNEL))
    add(f"{b}mel_proj.bias", "ts.boundary.mel_proj.bias", (H,))
    for j in range(len(hp["wb_dilations"])):
        add(f"{b}blocks.{j}.norm.weight", f"ts.boundary.blocks.{j}.norm.weight", (H,))
        add(f"{b}blocks.{j}.norm.bias", f"ts.boundary.blocks.{j}.norm.bias", (H,))
        add(f"{b}blocks.{j}.conv.weight", f"ts.boundary.blocks.{j}.conv.weight", (H, H, kb))
        add(f"{b}blocks.{j}.conv.bias", f"ts.boundary.blocks.{j}.conv.bias", (H,))
        add(f"{b}blocks.{j}.pw.weight", f"ts.boundary.blocks.{j}.pw.weight", (H, H, 1), squeeze_k1)
        add(f"{b}blocks.{j}.pw.bias", f"ts.boundary.blocks.{j}.pw.bias", (H,))
    add(f"{b}out.weight", "ts.boundary.classifier.weight", (2, H, 1), squeeze_k1)
    add(f"{b}out.bias", "ts.boundary.classifier.bias", (2,))
    return out


SKIP_SUFFIXES = (".num_batches_tracked",)
SKIP_EXACT = {"preprocessor.featurizer.fb", "preprocessor.featurizer.window"}


def frontend_buffers(hp: dict) -> tuple[np.ndarray, np.ndarray]:
    """The f32 filterbank and window CohereAsrFeatureExtractor computes."""
    from transformers.audio_utils import mel_filter_bank

    fe = hp["fe"]
    sr, n_fft = int(fe["sampling_rate"]), int(fe["n_fft"])
    fb = mel_filter_bank(
        num_frequency_bins=n_fft // 2 + 1,
        num_mel_filters=int(fe["feature_size"]),
        min_frequency=0.0,
        max_frequency=sr / 2,
        sampling_rate=sr,
        norm="slaney",
        mel_scale="slaney",
        dtype=np.float32,
    )
    fb = np.ascontiguousarray(fb.T, dtype=np.float32)  # [n_mels, n_fft/2+1]
    win = torch.hann_window(int(fe["win_length"]), periodic=False).float().numpy()
    # Same arrays as the reference feature extractor instance.
    from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

    ref = CohereAsrFeatureExtractor(**{k: v for k, v in fe.items() if k != "feature_extractor_type"})
    if not np.array_equal(ref.mel_filters.numpy(), fb):
        raise ValueError("computed filterbank differs from the reference feature extractor's")
    return fb, win


def storage_type(name: str, arr: np.ndarray) -> GGMLQuantizationType:
    """reference_dtype_for, minus its F16 answer, which is not exact here.

    reference_dtype_for stores conv kernels F16 at a BF16 reference (the
    loader has no BF16 conv kernel). This checkpoint has BF16 conv weights
    below the f16 normal range (|x| < 6.1e-5; e.g. ~900 per pointwise_conv2),
    which F16 rounds (by up to 3e-8). To keep every source value:
      - 2-D kernels (the kernel-1 pointwise convs, stored as matmul operands)
        keep the reference dtype, the bucket policy.cpp::classify_tensor gives
        a 2-D pointwise (Linear; reference_dtype_for only sees the name);
      - the other conv kernels (subsampling, depthwise) go F32, which the
        loader's conv allowlist accepts (~1 MB in all).
    """
    target = reference_dtype_for(name, REFERENCE_GGML_TYPE)
    if target == GGMLQuantizationType.F16:
        return REFERENCE_GGML_TYPE if arr.ndim == 2 else GGMLQuantizationType.F32
    return target


def size_label(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f}M"
    return f"{n / 1e3:.0f}K"


# ---------------------------------------------------------------------------
# KV
# ---------------------------------------------------------------------------


def add_i32_array(writer, key: str, values: list[int]) -> None:
    writer.add_key_value(key, [int(v) for v in values], GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)


def add_f32_exact(writer, key: str, value: float) -> None:
    if float(np.float32(value)) != float(value):
        raise ValueError(f"{key}={value!r} is not exactly representable in f32")
    writer.add_float32(key, float(value))


def add_eps(writer, key: str, value: float) -> None:
    """An epsilon as the f32 the reference computes with (torch adds the Python
    float to an f32 tensor, i.e. rounds it to f32), plus the exact config value
    as f64 under <key>_f64. 2.44140625e-10 (= 2^-12 * 1e-6) is not a power of
    two and has no exact f32 form."""
    writer.add_float32(key, float(np.float32(value)))
    writer.add_float64(key + "_f64", float(value))


def write_family_kvs(writer, hp: dict, tk: dict) -> None:
    enc, dec, fe, pc = hp["enc"], hp["dec"], hp["fe"], hp["proc"]

    # Encoder (Conformer variant).
    e = f"{KV}.encoder."
    writer.add_uint32(e + "n_layers", hp["enc_layers"])
    writer.add_uint32(e + "d_model", hp["enc_d"])
    writer.add_uint32(e + "n_heads", hp["enc_heads"])
    writer.add_uint32(e + "head_dim", hp["enc_head_dim"])
    writer.add_uint32(e + "d_ff", hp["enc_ff"])
    writer.add_string(e + "ffn_act", "swiglu_silu")
    writer.add_bool(e + "mlp_bias", bool(enc["mlp_bias"]))
    add_f32_exact(writer, e + "ffn_residual_scale", float(enc["feed_forward_residual_scale"]))
    writer.add_string(e + "norm", "rms_norm")
    add_eps(writer, e + "rms_norm_eps", float(enc["rms_norm_eps"]))
    writer.add_bool(e + "attention_bias", bool(enc["attention_bias"]))
    writer.add_bool(e + "attention_output_bias", bool(enc["attention_output_bias"]))
    writer.add_bool(e + "qk_norm", bool(enc["qk_norm"]))
    add_f32_exact(writer, e + "rope_theta", float(enc["rope_parameters"]["rope_theta"]))
    writer.add_string(e + "rope_style", "neox")  # rotate_half over the full head_dim
    writer.add_uint32(e + "max_position_embeddings",
                      int(enc.get("max_position_embeddings", ENCODER_MAX_POSITION_EMBEDDINGS_DEFAULT)))
    writer.add_uint32(e + "conv_kernel", int(enc["conv_kernel_size"]))
    writer.add_bool(e + "conv_bias", bool(enc["convolution_bias"]))
    writer.add_string(e + "conv_act", "silu")
    add_eps(writer, e + "conv_bn_eps", BATCH_NORM_EPS)
    writer.add_uint32(e + "subsampling_factor", hp["sub_factor"])
    writer.add_uint32(e + "subsampling_channels", hp["sub_channels"])
    writer.add_uint32(e + "subsampling_kernel", int(enc["subsampling_conv_kernel_size"]))
    writer.add_uint32(e + "subsampling_stride", int(enc["subsampling_conv_stride"]))
    writer.add_string(e + "subsampling_act", str(enc.get("subsampling_act", "silu")))
    writer.add_uint32(e + "num_mel_bins", hp["n_mels"])

    # Decoder.
    p = f"{KV}.decoder."
    writer.add_uint32(p + "n_layers", hp["dec_layers"])
    writer.add_uint32(p + "d_model", hp["dec_d"])
    writer.add_uint32(p + "n_heads", hp["dec_heads"])
    writer.add_uint32(p + "n_kv_heads", hp["dec_kv_heads"])
    writer.add_uint32(p + "head_dim", hp["dec_head_dim"])
    writer.add_uint32(p + "cross_n_heads", hp["dec_heads"])
    writer.add_uint32(p + "d_ff", hp["dec_ff"])
    writer.add_string(p + "ffn_act", "swiglu_silu")
    writer.add_bool(p + "mlp_bias", bool(dec["mlp_bias"]))
    writer.add_bool(p + "attention_bias", bool(dec["attention_bias"]))
    writer.add_bool(p + "qk_norm", True)
    add_eps(writer, p + "rms_norm_eps", float(dec["rms_norm_eps"]))
    add_f32_exact(writer, p + "rope_theta", float(dec["rope_parameters"]["rope_theta"]))
    writer.add_string(p + "rope_style", "neox")
    writer.add_uint32(p + "max_position_embeddings", int(dec["max_position_embeddings"]))
    writer.add_uint32(p + "encoder_d_model", int(dec["encoder_hidden_size"]))
    writer.add_bool(p + "tied_head", True)
    writer.add_uint32(p + "vocab_size", hp["vocab_size"])

    # Decoding.
    writer.add_uint32(f"{KV}.decoder_start_token_id", int(hp["config"]["decoder_start_token_id"]))
    writer.add_uint32(f"{KV}.generation.max_length", int(hp["gen"]["max_length"]))
    writer.add_string(f"{KV}.generation.strategy", "greedy")

    # Prompt: prefix_token_ids + [transcript style id] + [language id].
    writer.add_array(f"{KV}.prompt.template", tk["template"])
    add_i32_array(writer, f"{KV}.prompt.prefix_token_ids", tk["prefix_ids"])
    writer.add_array(f"{KV}.prompt.languages", tk["languages"])
    add_i32_array(writer, f"{KV}.prompt.language_token_ids", tk["language_ids"])
    writer.add_uint32(f"{KV}.prompt.auto_language_token_id", tk["auto_language_id"])
    writer.add_array(f"{KV}.prompt.transcript_styles", tk["styles"])
    add_i32_array(writer, f"{KV}.prompt.transcript_style_token_ids", tk["style_ids"])
    writer.add_string(f"{KV}.prompt.default_transcript_style", tk["default_style"])
    writer.add_array(f"{KV}.no_space_languages", NO_SPACE_LANGUAGES)

    # Long-form chunker (CohereAsrFeatureExtractor._split_audio_chunks_energy).
    c = f"{KV}.chunk."
    add_f32_exact(writer, c + "max_audio_clip_s", float(fe["max_audio_clip_s"]))
    add_f32_exact(writer, c + "overlap_s", float(fe["overlap_chunk_second"]))
    writer.add_uint32(c + "energy_window_samples",
                      int(fe.get("min_energy_window_samples", MIN_ENERGY_WINDOW_SAMPLES_DEFAULT)))

    # Word timestamps: CTC head + word boundary head + alignment DP.
    t = f"{KV}.ts."
    writer.add_uint32(t + "ctc.layer", hp["ts_layer"])
    writer.add_uint32(t + "ctc.n_classes", hp["ts_classes"])
    writer.add_uint32(t + "boundary.layer", hp["wb_layer"])
    writer.add_uint32(t + "boundary.hidden_size", hp["wb_hidden"])
    writer.add_uint32(t + "boundary.kernel_size", hp["wb_kernel"])
    add_i32_array(writer, t + "boundary.dilations", hp["wb_dilations"])
    writer.add_uint32(t + "boundary.mel_proj_kernel", BOUNDARY_MEL_PROJ_KERNEL)
    writer.add_uint32(t + "boundary.group_norm_groups", 1)
    add_eps(writer, t + "boundary.group_norm_eps", GROUP_NORM_EPS)
    writer.add_string(t + "boundary.act", "gelu_erf")
    writer.add_uint32(t + "subsampling_factor", int(pc["subsampling_factor"]))
    writer.add_uint32(t + "window_frames", int(pc["word_boundary_window_frames"]))
    writer.add_float32(t + "penalty", float(pc["word_boundary_penalty"]))  # 0.05: nearest f32
    writer.add_uint32(t + "min_duration_frames", int(pc["word_boundary_min_duration_frames"]))
    writer.add_uint32(f"{KV}.ctc.blank_id", tk["ctc_blank_id"])
    writer.add_uint32(f"{KV}.ctc.vocab_size", len(tk["ctc_pieces"]))

    # Frontend constants the shared stt.frontend.* block does not carry.
    f = f"{KV}.frontend."
    add_f32_exact(writer, f + "log_zero_guard", LOG_ZERO_GUARD)
    add_eps(writer, f + "normalize_eps", NORMALIZE_EPS)
    writer.add_string(f + "mel_scale", "slaney")
    writer.add_string(f + "mel_norm", "slaney")
    writer.add_float32(f + "reference_dither", float(fe["dither"]))

    # Tokenizer behaviour beyond tokenizer.ggml.* (HF tokenizers pipeline).
    writer.add_string(f"{KV}.tokenizer.pipeline",
                      "normalizer=precompiled_charsmap,prepend_u2581,replace_space_u2581; "
                      "pre_tokenizer=none; model=bpe(merges,byte_fallback); "
                      "decoder=replace_u2581_space,byte_fallback,fuse,strip_1_leading_space")


def write_bulk_kvs(writer, tk: dict) -> None:
    """Large arrays, written after every scalar KV (the tokenizer.ggml bulk
    arrays are moved behind these by gguf_writer())."""
    writer.add_array("tokenizer.ggml.precompiled_charsmap", tk["charsmap"])
    writer.add_array(f"{KV}.ctc.vocab", tk["ctc_pieces"])
    add_i32_array(writer, f"{KV}.ctc.token_to_label", tk["token_to_label"])


# ---------------------------------------------------------------------------
# Convert
# ---------------------------------------------------------------------------


def convert(model_dir: Path, out_path: Path, variant: str, display_name: str) -> dict:
    hp = read_hparams(model_dir)
    print(f"Variant {variant}: encoder {hp['enc_d']}x{hp['enc_layers']} (ffn {hp['enc_ff']}), "
          f"decoder {hp['dec_d']}x{hp['dec_layers']}, boundary head on block {hp['wb_layer']}")
    tk = read_tokenizer(model_dir, hp)
    fb, win = frontend_buffers(hp)
    tmap = tensor_map(hp)

    st = safe_open(str(model_dir / "model.safetensors"), framework="pt")
    st_keys = set(st.keys())
    consumed = {src for src, _, _, _ in tmap}
    missing = sorted(consumed - st_keys)
    if missing:
        raise KeyError(f"safetensors is missing {len(missing)} tensors, e.g. {missing[:5]}")
    unused = sorted(k for k in st_keys - consumed
                    if k not in SKIP_EXACT and not k.endswith(SKIP_SUFFIXES))
    if unused:
        raise KeyError(f"{len(unused)} safetensors tensors are not mapped: {unused[:10]}")

    n_params = sum(int(np.prod(st.get_slice(k).get_shape())) for k in consumed)
    label = size_label(n_params)
    print(f"Parameters (mapped tensors): {n_params:,} -> size_label={label}")

    writer = gguf_writer(str(out_path), ARCH)
    add_general_identity(
        writer,
        name=display_name,
        basename="cohere-transcribe",
        version="2.0",
        size_label=label,
        file_type=REFERENCE_FILE_TYPE,
        languages=CARD_LANGUAGES,
        author="Cohere",
        license="apache-2.0",
        license_name="Apache License 2.0",
        license_link="https://www.apache.org/licenses/LICENSE-2.0",
    )
    writer.add_string("stt.variant", variant)
    writer.add_bool("stt.capability.translate", False)
    writer.add_bool("stt.capability.lang_detect", True)  # auto (<|unklang|>) without a hint
    writer.add_bool("stt.capability.streaming", False)
    writer.add_bool("stt.capability.speaker_diarization", False)
    writer.add_bool("stt.capability.timestamps", True)
    writer.add_bool("stt.capability.word_timestamps", True)

    fe = hp["fe"]
    sr = int(fe["sampling_rate"])
    writer.add_string("stt.frontend.type", "mel")
    writer.add_uint32("stt.frontend.num_mels", int(fe["feature_size"]))
    writer.add_uint32("stt.frontend.sample_rate", sr)
    writer.add_uint32("stt.frontend.n_fft", int(fe["n_fft"]))
    writer.add_uint32("stt.frontend.win_length", int(fe["win_length"]))
    writer.add_uint32("stt.frontend.hop_length", int(fe["hop_length"]))
    writer.add_string("stt.frontend.window", "hann")
    writer.add_string("stt.frontend.normalize", "per_feature")
    writer.add_float32("stt.frontend.dither", 0.0)  # owner: dither off at inference
    writer.add_float32("stt.frontend.pre_emphasis", float(fe["preemphasis"]))
    writer.add_float32("stt.frontend.f_min", 0.0)
    writer.add_float32("stt.frontend.f_max", sr / 2.0)
    writer.add_string("stt.frontend.pad_mode", "constant")

    writer.add_string("tokenizer.ggml.model", "bpe")
    writer.add_uint32("tokenizer.ggml.unknown_token_id", tk["unk_id"])
    writer.add_uint32("tokenizer.ggml.bos_token_id", int(hp["config"]["bos_token_id"]))
    writer.add_uint32("tokenizer.ggml.eos_token_id", int(hp["config"]["eos_token_id"]))
    writer.add_uint32("tokenizer.ggml.padding_token_id", int(hp["config"]["pad_token_id"]))
    writer.add_bool("tokenizer.ggml.add_space_prefix", True)
    writer.add_bool("tokenizer.ggml.remove_extra_whitespaces", False)
    write_family_kvs(writer, hp, tk)
    writer.add_array("tokenizer.ggml.tokens", tk["tokens"])
    add_i32_array(writer, "tokenizer.ggml.token_type", tk["types"])
    writer.add_array("tokenizer.ggml.merges", tk["merges"])
    write_bulk_kvs(writer, tk)

    # Tensors. Every value must survive the storage dtype exactly.
    dtype_counts: dict[str, int] = {}
    expected: dict[str, tuple[np.ndarray, GGMLQuantizationType]] = {}
    for src, dst, fn, shape in tmap:
        t = st.get_tensor(src)
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{src}: source dtype {t.dtype}, expected bfloat16")
        if tuple(t.shape) != shape:
            raise ValueError(f"{src}: shape {tuple(t.shape)}, expected {shape}")
        arr = t.float().numpy()
        if fn is not None:
            arr = fn(arr)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        target = storage_type(dst, arr)
        encoded, raw_type = encode_for_gguf(arr, target)
        writer.add_tensor(dst, encoded, raw_dtype=raw_type)
        expected[dst] = (arr, raw_type)
        dtype_counts[raw_type.name] = dtype_counts.get(raw_type.name, 0) + 1
    for dst, arr in (("frontend.mel_filterbank", fb), ("frontend.window", win)):
        if reference_dtype_for(dst, REFERENCE_GGML_TYPE) != GGMLQuantizationType.F32:
            raise RuntimeError(f"{dst} must be F32")
        writer.add_tensor(dst, arr)
        expected[dst] = (arr, GGMLQuantizationType.F32)
        dtype_counts["F32"] = dtype_counts.get("F32", 0) + 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {out_path} ({out_path.stat().st_size / 2**20:.1f} MiB), {len(expected)} tensors {dtype_counts}")

    verify(out_path, expected, hp, tk)
    return {"n_tensors": len(expected), "dtype_counts": dtype_counts, "n_params": n_params,
            "merge_rank_is_id_order": tk["merge_rank_is_id_order"],
            "ctc_label_missing": tk["token_to_label"].count(CTC_LABEL_MISSING),
            "ctc_label_none": tk["token_to_label"].count(CTC_LABEL_NONE)}


def verify(path: Path, expected: dict, hp: dict, tk: dict) -> None:
    """Read the file back: every tensor bit-exact, the key KVs intact."""
    r = GGUFReader(str(path))
    seen = 0
    for t in r.tensors:
        arr, raw_type = expected[t.name]
        if t.tensor_type != raw_type:
            raise RuntimeError(f"{t.name}: stored {t.tensor_type.name}, expected {raw_type.name}")
        got = dequantize(t.data, t.tensor_type).reshape(arr.shape)
        if not np.array_equal(got.astype(np.float32), arr):
            raise RuntimeError(f"{t.name}: stored values differ from the source")
        seen += 1
    if seen != len(expected):
        raise RuntimeError(f"read back {seen} tensors, wrote {len(expected)}")

    def kv(key):
        f = r.fields[key]
        return f.contents()

    for key, want in ((f"{KV}.encoder.rms_norm_eps_f64", float(hp["enc"]["rms_norm_eps"])),
                      (f"{KV}.decoder.rms_norm_eps_f64", float(hp["dec"]["rms_norm_eps"])),
                      (f"{KV}.encoder.rms_norm_eps", float(np.float32(hp["enc"]["rms_norm_eps"]))),
                      (f"{KV}.decoder.rms_norm_eps", float(np.float32(hp["dec"]["rms_norm_eps"])))):
        if float(kv(key)) != want:
            raise RuntimeError(f"{key} = {kv(key)!r}, expected {want!r}")
    if kv(f"{KV}.ctc.vocab") != tk["ctc_pieces"] or kv(f"{KV}.ctc.token_to_label") != tk["token_to_label"]:
        raise RuntimeError("CTC vocabulary did not round-trip")
    if bytes(kv("tokenizer.ggml.precompiled_charsmap")) != tk["charsmap"]:
        raise RuntimeError("precompiled charsmap did not round-trip")
    if kv("tokenizer.ggml.tokens") != tk["tokens"]:
        raise RuntimeError("tokens did not round-trip")
    print(f"Verified: {seen} tensors bit-exact vs the BF16 source; KVs round-trip")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Convert a Cohere Transcribe 2.0 (cohere_asr_v2) checkpoint to GGUF.")
    ap.add_argument("model", help="HF repo id or local snapshot directory")
    ap.add_argument("out_path", type=Path, nargs="?", help="output .gguf (default models/<variant>/<variant>-BF16.gguf)")
    ap.add_argument("--repo-id", default=None, help="HF repo id of a local snapshot (names the variant)")
    ap.add_argument("--revision", default=None, help="HF revision (commit) to resolve")
    ap.add_argument("--variant", default=None, help="override the shipped variant name")
    args = ap.parse_args(argv[1:])

    repo_id = args.repo_id or (args.model if looks_like_repo_id(args.model) else None)
    model_dir = resolve_model_dir(args.model, args.revision)
    slug = slug_from_repo_id(repo_id) if repo_id else None
    if args.variant:
        variant, display = args.variant, VARIANT_BY_REPO_SLUG.get(slug, (None, args.variant))[1]
    elif slug in VARIANT_BY_REPO_SLUG:
        variant, display = VARIANT_BY_REPO_SLUG[slug]
    else:
        print(f"error: unknown repo {repo_id!r}; pass --variant", file=sys.stderr)
        return 2
    out_path = args.out_path or REPO_ROOT / "models" / variant / gguf_name(variant, REFERENCE_DTYPE_LABEL)
    print(f"Source: {model_dir}")
    summary = convert(model_dir, out_path, variant, display)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
