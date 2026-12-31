# TinyASR Zipformer v9a forward map

Scope: the 12 `zipformer` ASR packs (TZF3–TZF7 checkpoints, 6 stacks) in the
pinned Apache-2.0 `TelegramMessenger/TinyASR` snapshot
(pinned HF snapshot, revision
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`). Canonical semantics are
`train/zipformer_v9a/{model.py,zipformer.py,subsampling.py,scaling.py,decoder.py,joiner.py,asr_datamodule.py}`
and `train/support/v5tok.py`; the inference-only probe adapter is
`scripts/lib/tinyasr_reference.py`; the ggml runtime is
`src/arch/tinyasr/{frontend,encoder,decoder,weights,stream,model}.cpp`.
The Zipformer assembly, greedy search and probe names extend
[transcribe.cpp PR #350](https://github.com/handy-computer/transcribe.cpp/pull/350)
by `vitarg` with credit; no `dkaraush/tinyasr` code was used. For the
26 Zapformer packs see [`forward-map-zapformer.md`](forward-map-zapformer.md).

Notation: PyTorch tensors are `[T, B, C]` in the encoder and `[B, T]` in the
subsampler; ggml uses `[C, T]`. `F` is the mel frame count, `S = (F - 7) // 2`
the subsampled frame count at 50 Hz, `D_s` the stack downsampling factor, and
`T_s = ceil(S / D_s)` the per-layer frame count inside stack `s`. All six
stack outputs are upsampled back to `S` frames. Dropout, feature masks,
Balancers (`BalancerFunction.forward`), Whitening (`Whiten.forward`) and
training-only `ScaleGrad` are eval no-ops and are omitted from the runtime
graph.

## Variant notes (all 12 packs)

> Weight source (int4-weights branch): all packs are dequantized from the released
> INT4 runtime model `models/<pack>.tzf.gz` (runtime_sha256 verified) expanded to
> training-layout float32; `eou_head.*` tensors are dropped for en-ru-uk/en-es-it-pt.
> The checkpoint-origin column below describes the pinned float32 checkpoints and is
> not the GGUF source any more.

Shared encoder geometry:

| Field | Value |
|---|---|
| `encoder_dim` | `(192, 256, 384, 512, 384, 256)` |
| `num_encoder_layers` | `(2, 2, 3, 3, 3, 2)` (15 layers) |
| `downsampling_factor` | `(1, 2, 4, 8, 4, 2)` |
| `num_heads` | `(4, 4, 4, 8, 4, 4)` |
| `query_head_dim` / `value_head_dim` / `pos_head_dim` | `32` / `12` / `4` per stack |
| `feedforward_dim` | `(512, 768, 1024, 1536, 1024, 768)` (FF1 3/4, FF2 1x, FF3 5/4) |
| `cnn_module_kernel` | `(31, 31, 15, 15, 15, 31)` |
| decoder / joiner | `decoder_dim=512`, `joiner_dim=512`, `context=2`, `blank=0` |
| streaming | `left_context=128` top-rate frames, `pos_dim=48`, output downsample 2 |
| frontend | Lhotse `Fbank(80 mels, 16 kHz, win 400 Povey, hop 160, FFT 512, preemph 0.97, dither 0, reflect)` |

Per-pack differences:

| Variant | Checkpoint | `chunk` | `lang_size` / `n_langs` | active / runtime vocab | `lang_dec` | Head |
|---|---|---:|---|---|---|---|
| `tinyasr-ar` | dequantized | 32 | 1024 / 12 | 1056 / 12320 (`active_lang_blocks=1`) | yes | TDT + LSTM |
| `tinyasr-en-es-it-pt` | original | 16 | 1024 / 4 | 4128 / 4128 | no | RNN-T (no LSTM/duration) |
| `tinyasr-en-fa` | original | 16 | 1024 / 2 | 2080 / 2080 | no | RNN-T (no LSTM/duration) |
| `tinyasr-en-km` | original | 16 | 1024 / 2 | 2080 / 2080 | no | RNN-T (no LSTM/duration) |
| `tinyasr-en-ru-uk` | original | 16 | 1024 / 3 | 3104 / 3104 | no | TDT + LSTM |
| `tinyasr-fr-de` | dequantized | 32 | 1024 / 2 | 2080 / 2080 | no | TDT + LSTM |
| `tinyasr-hi-mr-ur` | dequantized | 32 | 1536 / 5 | 1568 / 7712 (`active_lang_blocks=1`) | yes | TDT + LSTM |
| `tinyasr-id-ms` | original | 32 | 1024 / 2 | 1056 / 2080 (`active_lang_blocks=1`) | yes | TDT + LSTM |
| `tinyasr-pl-cs-sk` | original | 32 | 1536 / 3 | 1568 / 4640 (`active_lang_blocks=1`) | yes | TDT + LSTM |
| `tinyasr-tr-az` | dequantized | 32 | 1024 / 2 | 1056 / 2080 (`active_lang_blocks=1`) | yes | TDT + LSTM |
| `tinyasr-uz` | original | 16 | 1024 / 4 | 4128 / 4128 (raw weights 5152 rows; block 1 `ru` dropped/remapped) | no | TDT + LSTM |
| `tinyasr-zh` | dequantized | 32 | 7168 / 2 | 7200 / 14368 (`active_lang_blocks=1`) | yes | TDT + LSTM |

`tokens.json` is the merged full vocab. Shared ids `[0:32)` contain
`0 <blk>`, `1 <sos/eos>`, `2 <unk>`, `3 ▁`, punctuation and symbols; id 12 is
the EOU marker (fed to the predictor, hidden from text). For normal packs row
`k` allows `[0,32)` plus its own block `[32+k*lang_size, 32+(k+1)*lang_size)`,
plus the English block when present. Alias packs have one populated block
(`active_lang_blocks=1`), so every active token is allowed and all language
rows share the block while `lang_embed`/`lang_dec` still select row `k`.
Dead `<unused>` blocks are trimmed from the tokenizer/weights; the `uz`
checkpoint's extra low-energy `ru` block is dropped before conversion and its
`lang_embed` rows are shifted (`[0,2,3,4] -> 0..3`). `own.json` characters are
emitted as `stt.tinyasr.own.<i>` metadata but not applied to Zipformer.

## 1. Features, subsampling and language embedding

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern |
|---|---|---|---|---|
| Filterbank | `asr_datamodule.py`, Lhotse `Fbank(FbankConfig(num_mel_bins=80))` | `[F, 80]` | `enc.mel.in` | 16 kHz mono; reflected (`snip_edges=false`) edges; 400-sample Povey window; hop 160; FFT 512; preemphasis 0.97; dither 0; 20–7600 Hz; no normalization (`KaldiFbankParams::lhotse`) |
| Conv2d stem | `subsampling.py:Conv2dSubsampling`, `scaling.py:SwooshR` | `[S, 128]` then `[S, 192]` | `enc.pre_encode.out` | `encoder_embed.conv.0` 3x3 pad (0,1) 1→8 + SwooshR; `conv.4` 3x3 stride 2 8→32 + SwooshR; `conv.7` 3x3 stride (1,2) 32→128 + SwooshR; time length `S=(F-7)//2`, frequency width 19 |
| ConvNeXt | `subsampling.py:ConvNeXt.forward_internal` | same `[S, 128, 19]` | — | Depthwise 7x7 symmetric pad 3 (`convnext.depthwise_conv`, bias), 1x1 `pointwise_conv1` 128→384 + SwooshL, 1x1 `pointwise_conv2` 384→128, residual add; `out_balancer`/`out_whiten` are training-only |
| Output projection | `subsampling.py:Conv2dSubsampling.forward` | `[S, 192]` | `enc.pre_encode.out` | Flatten channels/frequency with frequency varying fastest (`128*19=2432`), linear `encoder_embed.out` 2432→192 + bias, BiasNorm (`encoder_embed.out_norm.{bias,log_scale}`) |
| Language | `model.py:AsrModel.forward_encoder`, `train.py` (`lang_embed`) | `[S, 192]` | first stack gate | Add `lang_embed.weight[row]` (`[16,192]`) to every frame; row from hint or 0 |

BiasNorm computes `x * exp(log_scale) / sqrt(mean_c((x - bias)^2))` over
channels per frame. The stem omits the training-only `out_whiten` and
dropout. S = `(F-7)//2` requires `F >= 9`.

## 2. Encoder (`zipformer.py`)

Each stack `s` is `DownsampledZipformer2Encoder` with `SimpleDownsample`,
`Zipformer2Encoder` (layers) and `SimpleUpsample` + `BypassModule`.

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern |
|---|---|---|---|---|
| Adjust channels and downsample | `scaling.py:convert_num_channels`, `zipformer.py:SimpleDownsample` | `[T_s, C_s]` | stack gates below | Crop or zero-extend channels to `encoder_dim[s]`. For `D_s>1`, right-repeat the last frame to a multiple of `D_s`, reshape into groups, weight by `softmax(enc.s.downsample.bias)` over the `D_s` frames, sum |
| Compact relative positions | `zipformer.py:CompactRelPositionalEncoding` | `[2T_s-1, 48]` offline / `[left_s+2T_s-1, 48]` streaming | stack gates | Host float: `t=arange(-(T-1),T)`, `x_compressed=sqrt(d)*sign(t)*(log(|t|+sqrt(d))-log(sqrt(d)))`, `angle=atan(x_compressed / (d/(2π)))` with `d=pos_dim=48`; interleaved `(cos(angle*j), sin(angle*j))` for `j=1..24`; last channel 1 |
| Attention weights | `zipformer.py:RelPositionMultiheadAttentionWeights` | `[H, T_s, T_s]` offline / `[H, T_s, left_s+T_s]` streaming | stack gates | `attn.in_proj` `[H*(2*qdim+pdim), C]` split into q/k/p; unscaled `q·k` plus `p·linear_pos(pos_emb)` with `attn.linear_pos.weight` `[H*pdim, 48]`; diagonal strided view over relative positions; softmax over keys |
| Layer residuals | `zipformer.py:Zipformer2EncoderLayer.forward` | `[T_s, C]` | stack gates | `attn_weights` from layer input; `x + FF1(x)`; `x + NonlinAttention(x, attn_weights[0:1])`; `x + SA1(x, attn_weights)`; `x + Conv1(x)`; `x + FF2(x)`; `bypass_mid(original, x)`; `x + SA2(x, attn_weights)`; `x + Conv2(x)`; `x + FF3(x)`; `BiasNorm(x)`; `bypass(original, x)` |
| Feed-forward | `zipformer.py:FeedforwardModule` | `[T_s, C]` | | `linear` to `ff*(3/4, 1, 5/4)` for FF1/FF2/FF3, SwooshL, `linear` back with bias; residual added by layer |
| Nonlinear attention | `zipformer.py:NonlinAttention` | `[T_s, C]` | | `nlin.in_proj` `[9C/4, C]` → split `(s, x, y)` each `3C/4`; `tanh(s) * x`; per-head (`head 0` attention weights) weighted sum over keys; multiply `y`; `nlin.out_proj` `[C, 3C/4]` |
| Self attention | `zipformer.py:SelfAttention` | `[T_s, C]` | | `sa{1,2}.in_proj` `[H*value_head_dim, C]` → reshape heads (`value_head_dim=12`); weighted sum with shared attention weights; concat; `sa{1,2}.out_proj` `[C, H*12]` |
| Convolution | `zipformer.py:ConvolutionModule`, `scaling.py:ChunkCausalDepthwiseConv1d` | `[T_s, C]` | | `conv{1,2}.in_proj` `[2C, C]` → split `x,s`, `sigmoid(s)` gate; `ChunkCausalDepthwiseConv1d`: causal depthwise kernel `C x 1 x (K//2+1)` with `K//2` left pad plus chunkwise centered depthwise kernel `C x 1 x K` (per-chunk edge scales `dw.chunkwise_conv_scale [2,C,K]`), sum; SwooshR; `conv{1,2}.out_proj` |
| Stack output | `zipformer.py:DownsampledZipformer2Encoder.forward`, `Zipformer2Encoder` | `[S, C_s]` | `enc.block.{0,3,5}.out` | For `D_s>1`, repeat each frame `D_s` times and trim to `S`; `out_combiner(original, upsampled)` uses `enc.s.out_combiner.bypass_scale`; all stack outputs are `[S, C_s]` |
| Final output | `zipformer.py:Zipformer2.forward`, `_get_full_dim_output` | `[ceil(S/2), 512]` | `enc.final` | Concatenate latest available channels: stack 5 (`256`) + stack 4 channels `256:384` + stack 3 channels `384:512` = 512; learned downsample by 2 with `enc.downsample_output.bias` softmax over pairs; output length `(S+1)//2` |

Details:

- `BypassModule` is `src_orig + (src - src_orig) * bypass_scale`. Both
  `bypass_mid.bypass_scale` and `bypass.bypass_scale` are per-channel vectors.
  The checkpoint's top-level `bypass_scale` parameter is bound for shape
  compatibility but is not used in the eval forward.
- `SwooshR(x) = log(1+exp(x-1)) - 0.08*x - 0.313261687`,
  `SwooshL(x) = log(1+exp(x-4)) - 0.08*x - 0.035`.
- Offline (`causal=True, chunk_size=-1`): no attention mask; causal
  convolution/attention weights still use their causal/chunkwise definitions
  with one full-length chunk. Streaming: per stack `left_s=left_context/D_s`,
  `T_s=chunk/D_s`; per-layer caches are described in §4.
- Attention score scaling: `q·k` is not divided by `sqrt(qdim)` in the
  reference; position scores are added directly. Key padding mask uses `-1000`
  in the upstream reference (`-inf` equivalent in the C++ graph; softmax over
  keys).

## 3. Greedy transducer (`decoder.py`, `joiner.py`, `model.py`)

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern |
|---|---|---|---|---|
| History / predictor | `decoder.py:Decoder.forward`, `lstm_last` | `[1, 512]` | `dec.token_emb`, `dec.out_before_head` | Context window `context=2` over token embeddings (initial `[blank, blank]` for the convolution, blank consumed once by the LSTM when present). Grouped Conv1d `decoder.conv.weight` `[512,4,2]` (groups 128, group size 4, no bias), ReLU. If LSTM present: `lstm.weight_ih_l0`/`weight_hh_l0` `[2048,512]`, biases, `lstm_gate_m.g`, `lstm_proj.weight`; add `gate * proj(hidden)` (PyTorch gate order i,f,g,o). If `lang_dec.weight` present, add row `lang_dec.weight[row]`. |
| Joint logits | `joiner.py:Joiner.forward_tdt` / `forward` | `[1, vocab]`, `[1,5]` | `dec.logits_raw`, `dec.duration` | `encoder_proj` (`[512,512]`, bias) on encoder frame + `decoder_proj` (`[512,512]`, bias) on predictor output → `tanh`; `output_linear` (`[vocab,512]`, bias) gives unmasked token logits; if `duration_linear` exists (`[5,512]`, bias) gives 5 duration logits. No duration tensor for RNN-T packs. |
| Search | `model.py` / `train.py`, `support/v5tok.py` | UTF-8 transcript | transcript.json | Mask disallowed tokens with `-inf` after dumping raw logits. TDT (9 packs): blank advance `1 + argmax(durations[1:])` (1..4); nonblank emit token, append to history and recompute predictor, advance `argmax(durations[0:])` (0..4); force advance 1 after 5 consecutive zero-duration emissions. RNN-T (3 packs): blank advances 1 frame; nonblank emits and stays on the frame, forced frame advance after 20 consecutive nonblank emissions. EOU id 12 is emitted/consumed by the predictor but hidden from rendered text. Render pieces `id>=3 && id!=12`, map `▁` to space, strip. |

Probe capture is on the first decode step: `dec.token_emb` is the blank
embedding `[1,512]`; `dec.out_before_head` is the predictor output after
`lang_dec` and before `joiner.decoder_proj` `[1,512]`; `dec.logits_raw` is
the full unmasked vocab logit vector `[1,vocab]`; `dec.duration` is `[1,5]`
(TDT only). `decoder.embedding.weight` `[vocab,512]` is also the tied
embedding table. `simple_am_proj.*`, `simple_lm_proj.*`, `ctc_output.*` and
`attention_decoder.*` are training-only and skipped by the converter.

## 4. Streaming (`Zipformer2.streaming_forward`, `Subsampling.streaming_forward`)

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern |
|---|---|---|---|---|
| Stem overlap | `subsampling.py:Conv2dSubsampling.streaming_forward`, `ConvNeXt.streaming_forward` | cache `[128, 3, 19]` | `stream.{0,1}.embed_cache` | Consume a `2*chunk+13` mel-frame window (`chunk_mels(chunk)=2*(chunk+3)+7`) with stride `2*chunk` mel frames. Stem convs produce `chunk+3` 50-Hz frames; ConvNeXt left-pads with 3 cached stem frames and returns `chunk` frames; cache keeps the last 3 frames before the lookahead. Zero-initialized. |
| Attention history | `zipformer.py:RelPositionMultiheadAttentionWeights.streaming_forward`, `Zipformer2Encoder.streaming_forward` | `[left_s, 1, H_s*qdim_s]` | `stream.{0,1}.key` | Per layer cache `cached_key` (`[left_s,1,H*qdim]`; for stack 0 layer 0 `[128,128]`), `cached_nonlin_attn` (`[1,1,left_s,3C/4]`), `cached_val1`/`cached_val2` (`[left_s,1,H*vdim]`), `cached_conv1`/`cached_conv2` (`[1,C,K//2]`). 15 layers × 6 = 90 state tensors. Key/value/conv/weighted-mean histories are concatenated with current chunk and trimmed to left; unseen left slots masked (`slots < left - i*chunk`, equivalently `left_s - i*chunk_s` per stack) with `-1000`/`-inf`; mask resets at stream start. |
| Convolution history | `scaling.py:ChunkCausalDepthwiseConv1d.streaming_forward` | `[chunk_s, C_s]` | stack gates | `cached_conv` stores the last `K//2` gated input frames (15 for `K=31`, 7 for `K=15`); causal branch uses cached+current; centered chunkwise branch runs only on the current chunk with per-chunk edge scale. |
| Output probes | reference adapter `_encode_streaming_zipformer`; `src/arch/tinyasr/stream.cpp` | `[chunk/2, 512]` | `stream.{0,1}.final` | The full encoder output per chunk after the 2x output downsample: `[8,512]` for `chunk=16` packs, `[16,512]` for `chunk=32` packs. |
| Prediction | `decoder.py`, `joiner.py`; `stream.cpp:decode_chunk` | variable | transcript | Carry predictor/LSTM/conv history and any remaining duration across chunks; finalization appends 1 s (16000 samples) of silence and drains chunks while the stem window is available. Manifest streaming cases declare `dump_args: ["--streaming"]`; `scripts/validate.py cpp` injects `--stream-chunk-ms 80` (runtime uses the pack's metadata `chunk`). |

Probe shapes and layouts (validation contract): `enc.mel.in [F,80]`,
`enc.pre_encode.out [S,192]`, `enc.block.{0,3,5}.out [S,{192,512,256}]`,
`enc.final [ceil(S/2),512]`, `dec.token_emb [1,512]`,
`dec.out_before_head [1,512]`, `dec.logits_raw [1,vocab]`,
`dec.duration [1,5]` (TDT only), `stream.{0,1}.embed_cache [128,3,19]`,
`stream.{0,1}.key [128,128]`, `stream.{0,1}.final [chunk/2,512]`. All are
single-utterance float32; `validate.py compare` uses `tests/tolerances/tinyasr.json`.

## 5. GGUF metadata / tensor naming contract

The converter (`scripts/convert-tinyasr.py`) preserves upstream weights
without folding or training-only tensors and emits:

- Identity: `general.architecture="tinyasr"`,
  `general.languages=[text_config["lang.0"], ...]`,
  `stt.variant="tinyasr-<pack>"`, `stt.tinyasr.arch="zipformer"`.
- Scalars: `stt.tinyasr.{n_stacks,shared,lang_size,n_langs,vocab,runtime_vocab,
  dead_vocab,active_lang_blocks,checkpoint_vocab_rows,trimmed_vocab_rows,
  dropped_vocab_blocks,decoder_dim,joiner_dim,pos_dim,context,left_context,
  chunk,blank}`.
- Int32 arrays of length `n_stacks`: `encoder_dim`, `num_encoder_layers`,
  `downsampling_factor`, `num_heads`, `query_head_dim`, `value_head_dim`,
  `pos_head_dim`, `feedforward_dim`, `cnn_module_kernel`.
- Bool flags: `has_lang_dec`, `has_lstm`, `has_duration_head`, `tdt`
  (`has_decoder_conv2=false`); tensor presence remains authoritative at load.
- `stt.tinyasr.own.<i>` strings for each language row (present on all packs;
  not used by Zipformer masking).
- Frontend: `stt.frontend.{sample_rate=16000,num_mels=80,hop_length=160,
  n_fft=512,win_length=400,window="povey",normalize="none",
  pre_emphasis=0.97,dither=0.0}`. Tokenizer: `tokenizer.ggml.model="bpe"`,
  active `tokens`/`token_type` arrays, blank 0, bos/eos 1, unk 2, EOU 12.

Tensor names (≤63 bytes; PyTorch shapes in parentheses): `encoder_embed.*` as
in §1; `lang_embed.weight (16,192)`; optional `lang_dec.weight (16,512)`;
`enc.<s>.downsample.bias (D)` and `enc.<s>.out_combiner.bypass_scale (C_s)`
for `s>0`; `enc.<s>.<l>.bypass.bypass_scale`,
`enc.<s>.<l>.bypass_mid.bypass_scale`, `enc.<s>.<l>.bypass_scale`,
`enc.<s>.<l>.norm.{bias,log_scale}` (BiasNorm),
`enc.<s>.<l>.attn.{in_proj,linear_pos}`,
`enc.<s>.<l>.nlin.{in_proj,out_proj}`,
`enc.<s>.<l>.ff{1,2,3}.{in_proj,out_proj}`,
`enc.<s>.<l>.sa{1,2}.{in_proj,out_proj}`,
`enc.<s>.<l>.conv{1,2}.{in_proj,out_proj,dw.causal_conv,dw.chunkwise_conv,
dw.chunkwise_conv_scale}`; `enc.downsample_output.bias (2)`;
`decoder.embedding.weight (vocab,512)`, `decoder.conv.weight (512,4,2)`;
optional `decoder.lstm.weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`,
`bias_hh_l0`, `decoder.lstm_gate_m.g`, `decoder.lstm_proj.weight`;
`joiner.{encoder_proj,decoder_proj,output_linear}.{weight,bias}`; optional
`joiner.duration_linear.{weight,bias}`. Converter skips `simple_am_proj.*`,
`simple_lm_proj.*`, `ctc_output.*`, `attention_decoder.*`.

## 6. ggml / C++ implementation notes

- Frontend uses `transcribe-kaldi-fbank` with the `lhotse` flag
  (`snip_edges=false`, Povey window, HTK/Lhotse mel/freq range) and
  `ggml_conv_2d_direct` for the three stem convs; ConvNeXt streams a 3-frame
  cache. C++ streaming stem uses `chunk_mels(chunk)=2*(chunk+3)+7`, stride
  `2*chunk*160` samples, and one extra hop prefix after the first chunk.
- Encoder graph uses ggml `[C,T]` tensors, host-computed compact positions,
  strided `ggml_view_3d` relative-position diagonal (PR #350 pattern),
  `ggml_conv_2d_dw_direct_f32` for depthwise convs, explicit downsample/
  upsample and BypassModule interpolation; debug tensor marks are placed on
  stack 0, `n_stacks/2=3`, and `n_stacks-1=5` so probes generalize to all
  packs.
- Predictor/joiner runs on host F32 weights (`Weights::prepare_decoder`
  upcasts non-F32 decoder/joiner/lang_dec tensors once); therefore the loader
  requires a CPU primary backend and rejects GPU primaries with
  `TRANSCRIBE_ERR_BACKEND`. Offline full-context is bounded at 35 s
  (`max_audio_ms=35000`, 1750 subsampled frames) to bound quadratic attention
  scratch. Capabilities: streaming=true, token/word/segment timestamps from the
  emission frames, cancellation supported.
- Quant policy (`tools/transcribe-quantize/policy.cpp`,
  `scripts/lib/gguf_common.py::reference_dtype_for`,
  `scripts/lib/test_quant_policy_sync.py`): actual conv kernels
  (`encoder_embed.conv*`, `decoder.conv.weight`, `decoder.conv2_dw.weight`,
  and `enc.*.dw.*.weight`) use the conv bucket; dense `conv*.{in,out}_proj`
  projections use the linear bucket; `lang_embed.weight`, `lang_dec.weight`,
  scalars/biases/norm quantities, `bypass_scale`s, `*.wmean.weights` and the
  Zapformer `enc.*.proj.weight` / `.sa.rel_pos.weight` stay F32; Zipformer
  LSTM matrices named `decoder.lstm.weight_*` are treated as Linear (the
  non-`.weight` F32 rule exempts them). The F32 GGUF is the only validated
  artifact; no quantized parity is claimed in this stage.

## 7. Validation probes / evidence

All 12 Zipformer packs pass the manifest suites (98 explicit language-row
full-context cases total across the family, 1 no-hint `en-ru-uk/jfk` case, and
one streaming case per Zipformer variant) with exact reference transcripts and
tensors within `tests/tolerances/tinyasr.json`. Reference adapter:
`scripts/lib/tinyasr_reference.py`; dumper:
`scripts/dump_reference_tinyasr_hf.py`; reproducible via `validate.py all --family tinyasr`.
