#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "gguf>=0.10",
# ]
# ///
"""Pin the converter-side quant bucketing against the canonical policy.

There are three hand-maintained copies of "what bucket does tensor X belong
to" in this repo:

  1. tools/transcribe-quantize/policy.cpp::classify_tensor  — CANONICAL.
     The C++ quantizer's per-tensor bucket table (Norm / Conv / ConvPw /
     Linear / Embed). It is the source of truth and mirrors the loader's
     dtype allowlist (src/transcribe-weights-util.h).
  2. scripts/lib/gguf_common.py::reference_dtype_for         — this test.
     The Python helper every converter uses to pick a per-tensor dtype when
     emitting a reference-tier (F32/F16/BF16) GGUF. It re-implements a SUBSET
     of (1): it only needs the Norm (-> F32) and Conv (-> F16 when the
     reference dtype is BF16, which the loader has no conv kernel for) rules,
     because at the reference dtype every other tensor just keeps that dtype.
  3. scripts/convert-funasr_nano.py::per_tensor_target_dtype — a family-local
     fork of (2). Not exercised here (importing it pulls torch); documented in
     that file. If it ever folds back into the shared helper, delete it.

Copies (1) and (2) carry "keep in sync" comments but nothing enforced them.
This module is that enforcement, for the Python copy: it locks the dtype
`reference_dtype_for` assigns to a representative tensor from every bucket and
every family-specific override, so the helper cannot silently regress or drift
further from policy.cpp. The name lists below are a transcription of
policy.cpp::classify_tensor — keep them in sync with that file (now there is a
single, *tested* transcription instead of a silent second implementation).

It is intentionally NOT a cross-process check against the C++ binary: that
would need a built transcribe-quantize and the multi-GB reference GGUFs, which
do not belong in a fast unit test. The canonical buckets are transcribed here
as data and reviewed against policy.cpp.

Run standalone (exit-code driven):  uv run scripts/lib/test_quant_policy_sync.py
Or under pytest:                    pytest scripts/lib/test_quant_policy_sync.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from gguf import GGMLQuantizationType as T

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo scripts/
from lib.gguf_common import reference_dtype_for  # noqa: E402


# ---------------------------------------------------------------------------
# Contract corpus — transcribed from policy.cpp::classify_tensor.
#
# Each list groups tensor names by the bucket reference_dtype_for IMPLEMENTS
# today. The asserts below check the helper actually routes them that way at
# both reference dtypes the converters use.
# ---------------------------------------------------------------------------

# Norm bucket: biases, LayerNorm/RMSNorm scales, positional tables, frontend
# buffers. Loader requires F32 in these slots -> F32 at every reference dtype.
NORM = [
    "dec.layers.0.attn.linear_q.bias",      # .bias
    "vad.ctx.bias",                         # parakeet-ultra VAD head bias
    "enc.blocks.3.norm_ff1.weight",         # norm_ prefix
    "enc.blocks.3.conv.bn.weight",          # .bn. batchnorm
    "dec.final_norm.weight",                # cohere final norm (dot separator)
    "dec.embed.norm.weight",                # cohere embed norm (dot separator)
    "dec.layers.0.attn.q_norm.weight",      # qwen3 per-head q_norm
    "dec.layers.0.attn.k_norm.weight",      # qwen3 per-head k_norm
    "dec.output_norm.weight",               # qwen3 final RMSNorm
    "enc.layers.0.ln_post.weight",          # qwen3 encoder ln_post
    "enc.layers.0.ln_pre.weight",           # qwen3 encoder ln_pre
    "enc.blocks.0.self_attn.pos_bias_u",    # conformer rel-pos bias u
    "enc.blocks.0.self_attn.pos_bias_v",    # conformer rel-pos bias v
    "enc.blocks.3.conv.bn.running_mean",    # granite5_ctc BN running stat
    "enc.blocks.3.conv.bn.running_var",     # granite5_ctc BN running stat
    "tf.blocks.0.norm_1.weight",            # sortformer transformer post-LN (norm_ prefix)
    "tf.blocks.0.attn.q.bias",              # sortformer transformer attn bias (.bias)
    "diar.spk_head.bias",                   # sortformer diarization head bias (.bias)
    "dec.pos_enc",                          # cohere sinusoidal pos table
    "enc.pos_emb.weight",                   # whisper encoder pos_emb
    "dec.pos_emb.weight",                   # whisper decoder pos_emb
    "frontend.mel_filterbank",              # mel frontend buffer
    "frontend.window",                      # window frontend buffer
    "blk.1.tdnn1.bn.scale",                 # ecapa_tdnn folded BN affine (.bn.)
    "blk.1.res2.0.conv.bias",               # ecapa_tdnn conv bias (.bias)
    "frontend.dft_basis",                   # sava windowed DFT basis
    "rope.freqs",                           # sava RoPE frequency table
    "trunk.0.ssm.a",                        # sava Mamba-2 A (F32-only ggml_ssm_scan)
    "trunk.0.ssm.d",                        # sava Mamba-2 D skip
    "trunk.0.ssm.conv1d.weight",            # sava Mamba-2 conv (F32-only ggml_ssm_conv)
    "head.turn.speech_embed.weight",        # sava speech-probability embedding
    "trunk.0.norm_mix.weight",              # sava block norm (norm_ prefix)
    "head.cls.1.weight",                    # smart_turn classifier LayerNorm scale
    "head.cls.1.bias",                      # smart_turn classifier LayerNorm bias (.bias)
    "head.pool.2.weight",                   # smart_turn one-row pooling-score projection
    "head.cls.6.weight",                    # smart_turn one-row logit projection
    "diar.sil_emb",                         # nemotron3_diar AOSC silence embedding
    "enc.embed.norm.weight",                # nemotron3_diar pre-block LN (dot separator)
    "enc.blocks.0.norm_1.weight",           # nemotron3_diar pre-LN block norm (norm_ prefix)
    "ts.ctc.weight",                        # cohere_v2 CTC word-timestamp head (2-D)
    "ts.boundary.enc_proj.weight",          # cohere_v2 boundary head projection
    "ts.boundary.subframe_emb",             # cohere_v2 boundary head sub-frame table
    "ts.boundary.mel_proj.weight",          # cohere_v2 boundary head k=5 conv
    "ts.boundary.blocks.0.conv.weight",     # cohere_v2 boundary head dilated conv (not Conv)
    "ts.boundary.blocks.0.pw.weight",       # cohere_v2 boundary head pointwise
    "ts.boundary.blocks.0.norm.weight",     # cohere_v2 boundary head GroupNorm
    "ts.boundary.classifier.weight",        # cohere_v2 boundary head classifier
    "enc.blocks.3.attn.q_norm.weight",      # cohere_v2 encoder per-head q_norm
    "dec.blocks.0.self_attn.k_norm.weight", # cohere_v2 decoder per-head k_norm
    "enc.final_norm.weight",                # cohere_v2 encoder output RMSNorm
    # TinyASR (Zipformer v9a / Zapformer v10) F32-only tables/tables/scales;
    # mirrors policy.cpp resolve_target_type arch == "tinyasr" (adapted from
    # PR #350, extended to Zapformer). Names are tinyasr-unique.
    "lang_embed.weight",                    # tinyasr encoder language-slot table
    "lang_dec.weight",                      # tinyasr decoder language-slot table (TZF4+)
    "enc.0.0.sa.rel_pos.weight",            # zapformer relative-position table
    "enc.2.proj.weight",                    # zapformer raw-scaled stack projection
    "enc.0.0.bypass.bypass_scale",          # zipformer residual bypass scale
    "enc.0.0.bypass_mid.bypass_scale",      # zipformer mid bypass scale
    "enc.0.0.norm.log_scale",               # zipformer layer norm log scale
    "enc.0.0.conv1.dw.chunkwise_conv_scale",# zipformer chunkwise conv scale (3-D)
    "enc.2.0.conv.wmean.weights",           # zapformer conv weighted-mean vector
    "enc.0.0.sa.wmean.weights",             # zapformer attention weighted-mean vector
    "enc.0.0.sa.in_norm.eps",               # zapformer attention pre-norm eps
    "enc.0.0.norm.ballast_frames",          # zapformer causal sequence-norm ballast
    "enc.0.0.norm.ballast_rms",             # zapformer causal sequence-norm ballast
    "enc.0.0.norm.offset",                  # zapformer causal sequence-norm offset
    "enc.0.0.norm.scale",                   # zapformer causal sequence-norm scale
    "enc.0.residual_scales",                # zapformer stack residual scales
    "enc.0.input_scale",                    # zapformer stack input scale
    "enc.out_norm.eps",                     # zapformer output RMSNorm eps
    "enc.out_norm.scale",                   # zapformer output RMSNorm scale
    "encoder_embed.out_norm.log_scale",     # tinyasr stem out-norm log scale
    "decoder.conv.weight",                  # tinyasr predictor conv kernel
    "decoder.conv2_dw.weight",              # zapformer predictor depthwise conv kernel
    "decoder.lstm_gate_m.g",                # zipformer LSTM gate scalar
    "decoder.conv2_gate.g",                 # zapformer conv2 gate scalar
]

# Conv bucket: 2D / depthwise / 1x1 pointwise conv kernels. The loader has no
# BF16 conv kernel, so at BF16 reference these downcast to F16; at F32/F16
# reference they keep the reference dtype.
#
# NOTE on pointwise: policy.cpp::classify_tensor decides the pointwise bucket
# from the stored shape, not the name — [1, in, out] (ne0 == 1) is ConvPw/F16
# because no block quant has a 1-element row, while a 2-D [in, out] pointwise
# is an ordinary mul_mat operand and lands in Linear. reference_dtype_for has
# no shape argument, so it keeps the name-based Conv answer for BOTH layouts.
# That stays correct for the reference tiers: F16 is a legal storage dtype for
# a Linear too, and the loader's linear allowlist accepts it. The split only
# matters to the Stage-5 quantizer, which does see the shape.
CONV = [
    "enc.blocks.3.conv.pointwise1.weight",  # conformer 1x1 pointwise
    "enc.blocks.3.conv.pointwise2.weight",  # conformer 1x1 pointwise
    "enc.pre_encode.conv.0.weight",         # pre-encode subsampling conv
    "enc.blocks.3.conv.depthwise.weight",   # conformer depthwise conv
    "blk.1.res2.0.conv.weight",             # ecapa_tdnn tap-major k>1 kernel
    "vad.proj.weight",                      # parakeet-ultra VAD head 1x1 conv
    "vad.ctx.weight",                       # parakeet-ultra VAD head k=5 conv
    "diar.upsample.conv.weight",            # nemotron3_diar subpixel Conv1d (k=3)
]
# TinyASR conv kernels are pinned F32 by the arch-scoped policy.cpp rule
# (preset.conv is F32 in every preset), so reference_dtype_for has a
# tinyasr-specific F32 rule for them too (it must not downcast to F16 at
# BF16). Keep these out of CONV above; see test_tinyasr_conv_is_f32.
TINYASR_CONV = [
    "encoder_embed.conv.4.weight",                   # zipformer stem conv
    "encoder_embed.convnext.depthwise_conv.weight",  # stem depthwise conv
    "encoder_embed.convnext.pointwise_conv1.weight", # stem pointwise conv
    "enc.0.0.conv1.dw.causal_conv.weight",           # zipformer causal dw conv
    "enc.0.0.conv2.dw.chunkwise_conv.weight",        # zipformer chunkwise dw conv
    "enc.2.0.conv.dw.weight",                        # zapformer conv-module dw conv
]

# Linear / Embed: ggml_mul_mat operands and the decoder token embedding.
# Keep the reference dtype unchanged (block quantization is a Stage-5 concern).
LINEAR = [
    "enc.blocks.3.attn.linear_q.weight",    # attention projection
    "dec.layers.0.ffn.up.weight",           # FFN matrix
    "enc.blocks.3.attn.linear_out.weight",  # attention output projection
    "dec.embed.token.weight",               # cohere tied embedding (Embed)
    "dec.token_embd.weight",                # llama-style embedding (Embed)
    "tf.blocks.0.attn.q.weight",            # sortformer transformer attn projection
    "tf.blocks.0.ff.in.weight",             # sortformer transformer FFN matrix
    "diar.encoder_proj.weight",             # sortformer 512->192 projection
    "diar.spk_head.weight",                 # sortformer diarization head (4 sigmoid outputs)
    # granite/granite5_ctc Shaw relative-position table, [head_dim, 2*max+1].
    # NOT a near-miss for the ".pos_emb.weight" Norm rule above: the separator
    # before "pos_emb" is an underscore ("rel_pos_emb"), not a dot, so both
    # policy.cpp and reference_dtype_for leave it in Linear. The loader reads
    # it with GET_LIN and it is a mul_mat operand, so that is correct — pinned
    # here so a future broadening of the pos_emb rule to a bare "pos_emb"
    # substring trips this test instead of silently changing two families.
    "enc.blocks.3.attn.rel_pos_emb.weight",
    "enc.blocks.3.attn.kv.weight",          # granite5_ctc fused K|V projection
    "enc.ctc_proj.weight",                  # granite5_ctc tied CTC head
    "blk.1.tdnn1.weight",                   # ecapa_tdnn 1x1 TDNN (a matmul operand)
    "asp.attn.weight",                      # ecapa_tdnn ASP attention 1x1 (NOT .conv.)
    "cls.out.weight",                       # ecapa_tdnn classifier head
    "trunk.0.ssm.in.weight",                # sava Mamba-2 fused in_proj
    "head.vad.readout.weight",              # sava VAD readout (NOT the parakeet vad. conv rule)
    "head.pool.0.weight",                   # smart_turn attention-pooling Linear
    "head.cls.0.weight",                    # smart_turn classifier Linear (NOT the cls.1 LayerNorm)
    "enc.blocks.0.attn.qkv.weight",         # nemotron3_diar fused q|k|v projection
    "enc.pre_encode.proj.weight",           # nemotron3_diar feature-stacking projection
    "enc.blocks.3.ff1.down_proj.weight",    # cohere_v2 SwiGLU down_proj (Linear; the _M one-step bump is a
                                            # preset rule in resolve_target_type, scoped by general.architecture)
    "dec.blocks.0.ffn.down_proj.weight",    # cohere_v2 decoder SwiGLU down_proj (same bump)
    "enc.blocks.3.ff2.gate_proj.weight",    # cohere_v2 SwiGLU gate
    "dec.blocks.0.ffn.up_proj.weight",      # cohere_v2 decoder SwiGLU up
    "dec.blocks.0.cross_attn.out.weight",   # cohere_v2 cross-attention output
    "enc_dec_proj.weight",                  # cohere_v2 encoder bridge
    # TinyASR Linear operands (including Zapformer dense conv-module
    # in/out projections and PyTorch's "_l0" LSTM matrices).
    "encoder_embed.out.weight",             # tinyasr stem projection
    "enc.0.0.attn.in_proj.weight",          # zipformer attention weights projection
    "enc.0.0.attn.linear_pos.weight",       # zipformer positional linear (both arch / linear bucket)
    "enc.0.0.conv1.in_proj.weight",         # zipformer conv-module dense projection
    "enc.2.0.conv.in_proj.weight",          # zapformer dense conv-module projection
    "enc.2.0.conv.out_proj.weight",         # zapformer dense conv-module projection
    "enc.0.0.sa.qkp_in_proj.weight",        # zapformer attention q/k/p projection
    "enc.0.0.sa.vg_in_proj.weight",         # zapformer attention v/g projection
    "enc.0.0.sa.out_proj.weight",           # zapformer attention output projection
    "enc.0.0.ff1.in_proj.weight",           # zapformer/zipformer FFN projection
    "decoder.embedding.weight",             # tinyasr tied decoder embedding
    "decoder.lstm.weight_ih_l0",            # zipformer LSTM input matrix (not ".weight")
    "decoder.lstm.weight_hh_l0",            # zipformer LSTM recurrent matrix
    "decoder.lstm_proj.weight",             # zipformer LSTM projection
    "decoder.conv2_in.weight",              # zapformer conv2 input projection
    "decoder.conv2_out.weight",             # zapformer conv2 output projection
    "joiner.output_linear.weight",          # tinyasr joiner output projection
    "joiner.duration_linear.weight",        # tinyasr TDT duration projection
]

# KNOWN DRIFT — policy.cpp::classify_tensor places these in the Norm (F32) or
# Conv (F16) bucket, but reference_dtype_for does NOT implement the matching
# rule, so it currently returns the reference dtype unchanged.
#
# This is SAFE today only because every family that emits one of these names
# either:
#   (a) converts at F32 reference, where reference_dtype_for is a no-op
#       (sensevoice: cmvn/after_norm/tp_norm/enc.embed; canary: norm{1,2,3}/
#       dec.norm; moonshine-streaming as shipped: enc.embedder.comp.log_k),
#   (b) special-cases the tensor to F32 in its own converter, bypassing this
#       helper (voxtral-realtime: dec.time_embed.inv_freq, emitted F32), or
#   (c) uses a family-local converter that does not call this helper at all
#       (granite_nar: conv_bn.*, prj.*, conv_pointwise/conv_depthwise).
#
# Pinned here so the gap is visible and locked. If a BF16/F16-reference family
# ever emits one of these names through reference_dtype_for, the helper will
# silently mis-store the tensor (e.g. a norm at BF16 where the loader wants
# F32). The fix is to add the rule to reference_dtype_for and MOVE the name
# into NORM / CONV above — this test will fail (the name no longer returns the
# reference dtype) until you do, which is the intended tripwire.
#
# Comment on each = the canonical policy.cpp bucket it *should* map to.
KNOWN_DRIFT = [
    "enc.blocks.3.conv_bn.weight",          # Norm (granite_nar conv_bn)
    "enc.blocks.3.conv_bn.running_mean",    # Norm (granite_nar BN running stat)
    "enc.blocks.3.conv_bn.running_var",     # Norm (granite_nar BN running stat)
    "prj.out_norm.weight",                  # Norm (granite_nar projector LN)
    "prj.layer_norms.2.weight",             # Norm (granite_nar per-layer LN)
    "dec.layer.5.norm1.weight",             # Norm (canary decoder LN)
    "dec.layer.5.norm2.weight",             # Norm (canary decoder LN)
    "dec.layer.5.norm3.weight",             # Norm (canary decoder LN)
    "dec.norm.weight",                      # Norm (canary final decoder LN)
    "prj.query",                            # Norm (granite_nar projector query)
    "prj.window_positions",                 # Norm (granite_nar window bias)
    "frontend.cmvn.shift",                  # Norm (sensevoice CMVN)
    "frontend.cmvn.scale",                  # Norm (sensevoice CMVN)
    "enc.embed.weight",                     # Norm (sensevoice prefix-token table)
    "lang.embed.weight",                    # Norm (gigaam multilingual language-slot table)
    "enc.after_norm.weight",                # Norm (sensevoice trailing LN)
    "tp_encoders.tp_norm.weight",           # Norm (sensevoice tp LN)
    "enc.embedder.comp.log_k",              # Norm (moonshine-streaming asinh scalar)
    "dec.time_embed.inv_freq",              # Norm (voxtral-realtime time-embed table)
    "enc.blocks.3.conv_pointwise1.weight",  # ConvPw/Linear by shape (granite_nar underscore form)
    "enc.blocks.3.conv_depthwise.weight",   # Conv (granite_nar underscore form)
    "enc.blocks.3.attn.fsmn.weight",        # Conv (sensevoice FSMN depthwise)
]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_f32_reference_is_all_f32() -> None:
    """The safety net the F32-reference families rely on: at F32 reference,
    every tensor — whatever its bucket — is stored F32. This is what makes the
    KNOWN_DRIFT names safe for sensevoice / canary / moonshine-streaming."""
    for name in NORM + CONV + TINYASR_CONV + LINEAR + KNOWN_DRIFT:
        got = reference_dtype_for(name, T.F32)
        assert got == T.F32, f"{name}: F32 reference must stay F32, got {got.name}"


def test_tinyasr_conv_is_f32_at_bf16() -> None:
    """TinyASR arch-scoped policy keeps conv kernels F32 (preset.conv is F32
    in every preset); the converter helper mirrors that instead of the generic
    BF16 reference F16 conv downcast."""
    for name in TINYASR_CONV:
        assert reference_dtype_for(name, T.BF16) == T.F32, f"{name}: tinyasr conv must be F32"
        assert reference_dtype_for(name, T.F16) == T.F32, f"{name}: tinyasr conv must be F32"


def test_norm_bucket_is_f32_at_bf16() -> None:
    """Implemented Norm rules: F32 regardless of reference dtype."""
    for name in NORM:
        got = reference_dtype_for(name, T.BF16)
        assert got == T.F32, f"{name}: Norm bucket must be F32, got {got.name}"


def test_conv_bucket_downcasts_to_f16_at_bf16() -> None:
    """Implemented Conv rules: BF16 reference -> F16 (no BF16 conv kernel);
    F16 reference keeps F16."""
    for name in CONV:
        got_bf16 = reference_dtype_for(name, T.BF16)
        assert got_bf16 == T.F16, f"{name}: Conv at BF16 ref must be F16, got {got_bf16.name}"
        got_f16 = reference_dtype_for(name, T.F16)
        assert got_f16 == T.F16, f"{name}: Conv at F16 ref must be F16, got {got_f16.name}"


def test_linear_keeps_reference_dtype() -> None:
    """Linear / Embed operands keep the reference dtype (no quant at convert)."""
    for name in LINEAR:
        assert reference_dtype_for(name, T.BF16) == T.BF16, f"{name}: must keep BF16"
        assert reference_dtype_for(name, T.F16) == T.F16, f"{name}: must keep F16"


def test_known_drift_is_pinned() -> None:
    """Lock the documented gaps: these C++ Norm/Conv tensors currently fall
    through reference_dtype_for to the reference dtype. If you implement the
    missing rule, this assert flips — move the name into NORM / CONV."""
    for name in KNOWN_DRIFT:
        got = reference_dtype_for(name, T.BF16)
        assert got == T.BF16, (
            f"{name}: KNOWN_DRIFT no longer returns the reference dtype "
            f"(got {got.name}) — reference_dtype_for grew a rule for it; "
            f"move it from KNOWN_DRIFT into NORM or CONV."
        )


_TESTS = [
    test_f32_reference_is_all_f32,
    test_norm_bucket_is_f32_at_bf16,
    test_conv_bucket_downcasts_to_f16_at_bf16,
    test_tinyasr_conv_is_f32_at_bf16,
    test_linear_keeps_reference_dtype,
    test_known_drift_is_pinned,
]


def main() -> int:
    failures = 0
    for t in _TESTS:
        try:
            t()
        except AssertionError as e:
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
        else:
            print(f"ok   {t.__name__}")
    n_names = len(NORM) + len(CONV) + len(LINEAR) + len(KNOWN_DRIFT)
    print(f"\n{len(_TESTS) - failures}/{len(_TESTS)} checks passed "
          f"over {n_names} tensor names "
          f"({len(KNOWN_DRIFT)} pinned as known drift).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
