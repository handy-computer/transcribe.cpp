# Forward map - cohere_v2

Reference: Cohere's Transformers implementation (pre-release version @ 213897d6)
(`src/transformers/models/cohere_asr_v2/{modeling,processing}_cohere_asr_v2.py`,
`../cohere_asr/feature_extraction_cohere_asr.py`); `M` = modeling,
`P` = processing, `FE` = feature extraction.
Closest in-tree analog: `src/arch/cohere/` (encoder-decoder; frontend, dw-striding
subsampling, conv module, KV-cache decoder, batched decoder).

Precision regime: activations f32 everywhere;
the BF16 matmul weights are promoted to F32 at load (exact upcast; ggml CPU's BF16
mul_mat would round activations to BF16, Metal's bf16 mul_mm loads src1 as bfloat);
RMSNorm reductions f32 with the GGUF f32 eps (2.441406243836042e-10); conv im2col
in F32 (never the F16 default of ggml_conv_1d); timestamp heads and the CTC
log-softmax f32; manual attention (mul_mat + soft_max_ext, f32) in the parity regime.

## Frontend

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| preemphasis 0.97 (valid samples), STFT n_fft 512 / win 400 symmetric Hann / hop 160, center constant pad, power, slaney mel 128, log(x + 2^-24) | FE `__call__`, `_torch_extract_fbank_features` | [128, len//160 + 1] | `enc.mel.in` | `transcribe::MelFrontend` (pad_mode constant, per_feature) with the GGUF `frontend.mel_filterbank` / `frontend.window`; no dither | `src/arch/cohere/model.cpp` mel |
| per-feature mean/std over the len//160 valid frames (n-1, +1e-5), last frame zeroed | FE `__call__` | same | `enc.mel.in` | MelFrontend per_feature with mask_last | cohere v1 |
| long-form split (> 30 s): `_split_audio_chunks_energy` (<= 35 s pieces, lowest-RMS 1600-sample window in the last 5 s) | FE `_split_audio_chunks_energy`, `_find_split_point_energy` | chunk sample bounds | transcript.json `chunks` | `longform.cpp` host code | none (new) |

## Encoder

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| mask mel frames >= valid (len//160) | M `CohereAsrV2EncoderSubsamplingConv2D.forward` | [128, T_mel] | `enc.mel.in` | already zero from the frontend | cohere v1 |
| conv2d 1->256 k3 s2 p1 + mask(time) + SiLU; [dw k3 s2 + mask, pw 1x1 + mask, SiLU] x2; flatten (C, F) ; Linear 4096->768 | M subsampler | [T, 768] | `enc.pre_encode.out` | im2col F32 conv2d / ggml_conv_2d_dw + mul_mat, time masks = per-stage valid lengths `(L + 2 - 3)//2 + 1` | cohere v1 pre_encode (ReLU -> SiLU) |
| RoPE cos/sin, theta 1e4, head_dim 96, positions 0..T-1 | M `CohereAsrV2EncoderRotaryEmbedding` | [T, 96] | `enc.rope.cos/sin` | host table (torch f32 semantics) + manual rotate_half (NEOX) | qwen3_asr rope |
| block: x += 0.5 * FFN1(RMSNorm(x)) | M `CohereAsrV2EncoderBlock.forward`, `...FeedForward` | [T, 768] | `enc.block.{0,8,18,23}.ff1.{norm,swiglu,out}` | rms_norm(eps f32) * w; mul_mat + bias; swiglu_split; mul_mat + bias; scale 0.5 | cohere v1 FFN (ReLU -> SwiGLU) |
| x += attn(RMSNorm(x)): q/k/v no bias, per-head q_norm/k_norm (RMSNorm over 96), RoPE, bidirectional softmax (key mask on the padded frame), o_proj + bias | M `CohereAsrV2EncoderAttention` | [T, 768] | `.attn.{norm,out}` | per-head rms_norm on [96, H, T]; mul_mat KQ, scale 96^-0.5, soft_max_ext(mask), mul_mat V | qwen3_asr attn |
| x += conv(RMSNorm(x)): pw1 768->1536 + GLU, zero padded frames, depthwise k9 + bias, BatchNorm (eval: x*alpha + beta, alpha = w/sqrt(var+eps)), SiLU, pw2 + bias | M `CohereAsrV2EncoderConvolutionModule` | [T, 768] | `.conv.{norm,out}` | mul_mat; sigmoid GLU; mul by frame mask; depthwise conv; mul/add BN; silu; mul_mat | cohere v1 conv module |
| x += 0.5 * FFN2(RMSNorm(x)) | M block | [T, 768] | `.ff2.*`, `enc.block.N.out` | as FFN1 | |
| final RMSNorm | M `out_norm` | [T, 768] | `enc.final` | rms_norm | |
| enc->dec projection 768->1024 (no bias), applied by the decoder | M `CohereAsrV2Decoder.proj` | [T, 1024] | `enc_dec_proj.out` | mul_mat | cohere v1 |
| CTC head on block-8 output (Conv1d k1 768->14965) | M `_word_timestamp_logits` | [T, 14965] | `ctc.logits` | mul_mat + bias (F32 weights) | none |
| boundary head on block-18 output[:T_valid] + mel[:L]: Linear 768->256 + subframe emb [8,256] -> flatten -> pad/trim to L; + mel_proj Conv1d(128->256,k5,p2); 4 x (GroupNorm(1) -> Conv1d k5 dil d -> GELU(erf) -> pw 1x1, residual); classifier 256->2 | M `CohereAsrV2WordBoundaryHead`, `_word_boundary_logits` (per recording, unpadded) | [L, 2] | `wbh.{enc_proj,mel_proj,block.k.out,logits}` | mul_mat; im2col F32 conv1d (dilation); ggml_group_norm (1 group over all C*T; double accumulation - not ggml_norm, whose Apple/Accelerate build reduces in f32) + per-channel affine; gelu_erf | none |

## Decoder

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| token embedding (no scale) | M `CohereAsrV2Decoder.embed_tokens` | [n, 1024] | `dec.token_emb` | get_rows | cohere v1 |
| self-attn: RMSNorm, q (8x128) / k,v (4x128), q_norm/k_norm per head, RoPE (theta 1e4, positions = past + i), causal, GQA (q head h uses kv head h/2), o_proj (no bias) | M `CohereAsrV2SelfAttention`, `CohereAsrV2DecoderLayer` | [n, 1024] | `dec.block.i.out` | host RoPE table + rotate_half; mul_mat broadcast over kv heads; causal mask; F32 KV cache | cohere v1 decoder |
| cross-attn: RMSNorm, q 8x128 + q_norm; k/v from proj(enc) (k_norm on k), full MHA, key mask beyond T_valid, o_proj | M `CohereAsrV2CrossAttention` | [n, 1024] | `dec.block.i.out` | cross K/V computed once (cache) on T_valid frames | cohere v1 cross KV |
| SwiGLU MLP 1024->3072->1024 (no bias) | M `CohereAsrV2DecoderMLP` | [n, 1024] | `dec.block.i.mlp.swiglu` | mul_mat, swiglu_split, mul_mat | |
| final RMSNorm, tied head (embed^T) | M `CohereAsrV2Decoder.norm`, `proj_out` | [n, 16384] | `dec.out_before_head`, `dec.logits_raw` | rms_norm; mul_mat with the embedding | cohere v1 |

## Generation / KV Path

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| prompt `[13764, 7, 4, 5, 221 verbatim / 222 clean, lang or 21 auto]` | P `apply_transcription_request`, chat template | 6 ids | transcript.json `prompt_ids` | from GGUF `stt.cohere_v2.prompt.*` | cohere v1 prompt |
| prefill + greedy KV-cache steps, eos 3, max_length 512 (prompt included) | GenerationMixin greedy | tokens | `dec.logits_raw.gen8`, transcript | prompt pass + per-step graph, F32 self-KV | cohere v1 |
| teacher-forced logits over prompt + generated (debug) | dumper `dec.forced.logits_raw` | [n-1, 16384] | `dec.forced.logits_raw` | one prefill pass over the sequence (dump only) | |
| text: decode(skip_special_tokens) + strip; chunks joined " " / "" (zh, ja; auto: CJK majority) | P `decode`, `_reassemble_chunk_texts` | text | transcript `text` | `TextProcessor::decode`, join in model.cpp | |
| word timestamps: map to CTC labels, forced_align + merge_tokens, boundary DP, chunk offsets | P `align_word_timestamps`, `_map_to_ctc_labels`, `_place_word_boundaries` | words | transcript `words`, `ctc.align.{labels,scores}` | `align.cpp`, `text.cpp` | none |
| batch: encoder (+ heads) per utterance, decoder batched (row-independent matmuls batched, attention per stream) | n/a (C++ throughput path) | | batch parity | run_batch | cohere v1 run_batch |

## Capabilities And Language Controls

| Capability | Reference behavior | C++ API behavior | Family-doc Capability Validation row |
|------------|--------------------|------------------|--------------------------------------|
| language hint (14) | `<|lang|>` slot | `run_params.language` | Transcribe / explicit, all 14 |
| auto | `<|unklang|>` (21), no detected language | `language == NULL` | Transcribe / auto |
| transcript style | `<|verbatim|>` 221 / `<|clean|>` 222, default verbatim | `run_params.transcript_style` (generic, new), FEATURE_TRANSCRIPT_STYLE | Transcript style |
| word timestamps | boundary-head mode (10 ms) | `TRANSCRIBE_TIMESTAMPS_WORD` (max kind WORD) | Word timestamps / boundary head |
| long form | 35 s energy chunker, independent chunks | FEATURE_LONG_FORM (the former `TRANSCRIBE_COHERE_V2_NO_CHUNK` off switch was removed) | Long-form |
| batch | n/a | `run_batch` | Batch (offline) |

## Deviations From Closest Analog

- RMSNorm (no bias) instead of LayerNorm; SwiGLU FFNs; RoPE + per-head qk norm
  instead of rel-pos MHSA; BatchNorm applied as eval scale/shift (not folded into
  the depthwise weights, to keep the reference's rounding); SiLU in subsampling.
- The encoder keeps the reference's masked padding frame: the processor passes
  len//160 + 1 mel frames with the last zeroed; when the subsampled length of the
  full frame count exceeds that of the valid count (L % 8 == 0), the encoder
  carries one extra frame, masked as an attention key and zeroed before the
  depthwise conv, exactly as the reference (its rows appear in the dumps).
- Decoder GQA (8q / 4kv) and q/k norms; cross-attention keys get k_norm.
- Two timestamp heads (new). Word times are host-side.
- Weights promoted BF16 -> F32 at load (parity regime).

## Variant Notes

- `cohere-transcribe-2.0-nano`: family baseline (enc 768 x 24, head_dim 96,
  boundary head on block 18).
- `cohere-transcribe-2.0` (2B): enc 1280 x 48, head_dim 160, ffn 3840, decoder 8
  layers, boundary head on block 24; dumps detail blocks 0 8 24 47. All read from
  the GGUF; confirmed at Stage 4 (2B): no 2B-specific code. Numerically the 2B is
  far more sensitive than nano (encoder layer 45 FFN channel 3395, products
  ~17-29k, amplifies input perturbations into residual channel 756; deeper
  stack amplifies ill-conditioned frames); its tolerances live in
  `tests/tolerances/cohere-transcribe-2.0.json` with float64 "exact" evidence.
