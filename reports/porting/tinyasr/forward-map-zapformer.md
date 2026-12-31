# TinyASR Zapformer v10 (c6) forward map

Scope: the 26 `zapformer` ASR packs (TZF7 checkpoints, 4 stacks, 23 layers)
in the pinned Apache-2.0 `TelegramMessenger/TinyASR` snapshot
(pinned HF snapshot, revision
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`). Canonical semantics are
`train/zapformer_v10/{model.py,zapformer.py,zapformer_modules.py,zap_subsampling.py,decoder.py,joiner.py,scaling.py,export_tzf_zapformer.py}`.
Structural ggml patterns come from the in-tree GigaAM Zapformer encoder and
PR #350 by `vitarg`; no `dkaraush/tinyasr` runtime code was used.

Notation: PyTorch tensors are `[T, B, C]` in the encoder, `[B, T]` in the
subsampler; `T` is frames, `C` channels. `ds = downsampling_factor[stack]`.
All 26 packs share the encoder geometry below; only vocabulary/language fields
and weight values differ.

## Variant notes (all 26 packs)

> Weight source (int4-weights branch): all packs are dequantized from the released
> INT4 runtime model `models/<pack>.tzf.gz` (runtime_sha256 verified) expanded to
> training-layout float32; `eou_head.*` tensors are dropped for en-ru-uk/en-es-it-pt.
> The checkpoint-origin column below describes the pinned float32 checkpoints and is
> not the GGUF source any more.

| Field | Value |
|---|---|
| `input_dim` / subsampler out | `256` (`encoder_dim.0`) |
| stacks | 4: `encoder_dim=(256,384,512,384)`, `ds=(1,2,4,2)`, `layers=(3,4,12,4)` |
| attention | `heads=4`, `query_head_dim=48`, `value_head_dim=64`, `pos_head_dim=4` |
| FFN | `feedforward_multiple=(4,4,3,4)` -> hidden `(1024,1536,1536,1536)` |
| conv module | kernel `(31,31,0,31)`; stack 2 has no conv module/FF2 |
| subsampler | Conv 16/64/128 + one 7x7 ConvNeXt, Swash activations, output `*0.15` |
| output | `downsample_by(x,2)`, truncate `ceil(T/2)`, `RmsNorm(scale,eps)`, `C=512` |
| decoder | `context=6`, `dec_conv2_k=4`, `decoder_dim=512`, no LSTM (`lstm_hidden=0`) |
| streaming | `chunk=16` top-rate frames (320 ms at 50 Hz), `left_context=128` top-rate frames |

`tokens.json` is the merged full vocab. Two schemes exist:
- `lang_size == 0` (`first_block_all == 1`, e.g. am, be, bn, he, ja,
  bg-sr-..., gu-bn-..., nl-sv-..., th-lo, yue): `vocab = shared`; allowed
  decoder tokens are all `[0, vocab)` for every language row.
- `lang_size == 1024` (`first_block_all == 0`, e.g. el, fa, ka-hy, hu-fi-et,
  ...): `shared=32`, `vocab = 32 + n_langs*1024`. Row `k` (0-based in
  `general.languages`) allows ids `[0,32)` plus its own block
  `[32+k*1024, 32+(k+1)*1024)`. `lang_embed` and `lang_dec` always use row
  `k`; no hint defaults to row 0. (None of the zapformer packs contains `en`,
  so upstream's `v5_mask_table` adds no extra English block.)
Special ids: 0 `<blk>`, 1 `<sos/eos>`, 2 `<unk>`, 3 `▁`, 12 `"`/EOU (fed to
the predictor, hidden from display), 13/14 quotes, 15.. symbols.

## 1. Frontend: `ZapConv2dSubsampling` (`zap_subsampling.py`)

Input: log-mel `[B=1, T_mel, 80]` (16 kHz, hop 160, win 400 Povey, 80 mels,
preemph 0.97, no dither/normalization; Kaldi/Lhotse fbank).

View as `[B, C=1, H=T_mel, W=80]` (H=time, W=freq). Conv weights are PyTorch
`[OC, IC, KH, KW]`; dump with ggml `conv_2d` `[KW, KH, IC, OC]` or direct op.

| Layer | Op | Weight | Padding (H,W) | Stride (H,W) | Output |
|---|---|---|---|---|---|
| `conv.0` | Conv2d 1→16, k3 | `encoder_embed.conv.0.{weight,bias}` | (0,1) | (1,1) | `[16, T-2, 80]` |
| act | Swash | — | — | — | same |
| `conv.3` | Conv2d 16→64, k3 | `encoder_embed.conv.3.*` | (0,0) | (2,2) | `[64, floor((T-5)/2)+1, 39]` |
| act | Swash | — | — | — | same |
| `conv.5` | Conv2d 64→128, k3 | `encoder_embed.conv.5.*` | (0,0) | (1,2) | `[128, (T-7)//2, 19]` |
| act | Swash | — | — | — | same |
| `convnext.depthwise_conv` | depthwise Conv2d 128, k7 | `encoder_embed.convnext.depthwise_conv.*` | causal: (6,0); train ctor default non-causal: (3,3) | (1,1) | same |
| `convnext.pointwise_conv1` | 1x1 128→384 | `...pointwise_conv1.*` | 0 | 1 | `[384,T',19]` |
| act | Swash | — | — | — | |
| `convnext.pointwise_conv2` | 1x1 384→128 | `...pointwise_conv2.*` | 0 | 1 | `[128,T',19]` |
| residual | `x = x + y` | — | — | — | |

`T' = (T_mel - 7)//2`. Note `Conv2dSubsampling.__init__` defaults
`causal=False` and `train.py::get_encoder_embed` omits the `causal` argument,
so canonical inference uses **non-causal symmetric ConvNeXt padding (3,3)**;
the encoder layers/checkpoint (`norm.ballast_*`) are causal. Streaming
reproduces the canonical reference adapter (`tinyasr_reference.py`) by running
this non-causal frontend on a sliding mel window of `2*chunk+19 = 51` frames
per chunk and selecting frames `[0:chunk]` for chunk 0 and
`[3:3+chunk]` afterwards (see §4).

Swash: `swash(x) = 0.25*log1p(exp(4x-1)) - 0.08*x - 0.07831542175`
(`0.25*softplus(4x-1) - 0.08*x - 0.07831542175`). Use F32.

Flatten: transpose to `[B,T',C=128,F=19]`, reshape `[B,T',2432]` with
F varying fastest (index = c*19+f). Output linear
`encoder_embed.out.{weight,bias}` (`[256,2432]`), then multiply by **0.15**.
Length returned by reference: `sub_lens=(T_mel-7)//2`.

Language embedding: add `lang_embed.weight[lang_row]` (`[16,256]`, rows ≥
`n_langs` unused) to every frame of the 50 Hz output.

Streaming subsampler: `Conv2dSubsampling.get_init_cache()` holds ConvNeXt left
padding `[B,128,left_pad=6,19]` for causal mode; the 3 time convs need future
mel overlap (7 extra mel frames per output chunk of 2*chunk_y+7 input frames
in upstream test). `streaming_forward` returns `0.15*x, x_lens, cache`.

## 2. Encoder stacks (`zapformer.py`)

`Zapformer.forward` receives `[T0,1,256]` at the 50 Hz rate (after 0.15 scale
and lang embed), pads T0 up to a multiple of 4 by repeating the LAST frame,
then for each stack `s`:

1. `x = downsample_by(x, ds_s)`: split time into groups of `ds_s`; group
   frames concatenated channel-wise with time-offset major:
   `row = [x[t*ds+0,:], x[t*ds+1,:], ...]`, `C *= ds`, `T /= ds`.
2. Stack (`ZapformerEncoder`), input `D_full = ds_s * 256`:
   - `src = src @ W_proj^T` (`W_proj` effective `[encoder_dim_s, D_full]`,
     no bias). `W_proj_eff = checkpoints raw proj.weight * ((D_full**-0.5)/0.3)`
     for `OrthogonalLinear.get_weight()`. Upstream `export_tzf_zapformer.py`
     pre-multiplies the stored tensor by that factor.
   - `input_scale = input_scale[0]` (parameter `[1]`, identity gated in eval).
   - `bypass = residual_scales[0] * src` (`residual_scales` shape `[n_layers+1]`,
     index 0 is negative, limit_param_value is identity in eval).
   - `src = input_scale * src`.
   - for each layer `l`: `src = layer(src)`; `bypass += residual_scales[l+1]
     * src`.
   - `src_out = src_orig_fulldim + bypass @ W_proj` (transpose=True reuses
     effective `W_proj`: `[T, encoder_dim] @ [encoder_dim, D_full]`).
     Output dimension returns to `D_full`, not `encoder_dim_s`.
3. `x = upsample_by(x, ds_s)`: inverse of downsample (channel split into
   `ds_s` slices, interleaved in time); output `[T0,B,256]`.

Per layer (causal/eval; `src_orig` saved):

1. `src_pre_ff1 = src`.
2. `src = src + FF1(src)`; FF1: `linear(SiLU(linear(x)))`, both linear layers
   have bias (`feed_forward1.in_proj/out_proj`).
3. `src = src + Attention(x_qkp=src_pre_ff1, x_vg=src)`.
4. If `conv_module` exists (`cnn_module_kernel>0`):
   `src = src + ConvModule(src)`;
   `src = src + FF2(src)` (same FF shape, `feed_forward2.*`).
5. `src = src_orig + 0.25*(src - src_orig)` (ScaleLimiter is no-op in eval).
6. `src = CausalSequenceNorm(src)`; `src = clamp(src, -5, 5)`.

### 2.1 Attention `MultiheadRelPosGatedSelfAttention`

Parameters per layer: `self_attn.{qkp_in_proj,vg_in_proj,out_proj}.{weight,bias}`,
`self_attn.in_norm.{scale,eps}`, `self_attn.rel_pos.weight [H,4,128]`,
`self_attn.weighted_mean.weights [256]`.

- `xn = RmsNorm(x_qkp)`: `x * scale / sqrt(mean_c(x^2) + eps^2)` (eps scalar
  parameter squared). `mean` over channels C per frame.
- `qkp = linear(400, xn)`; split channel rows `[0:192]`=q,
  `[192:384]`=k (scaled by `48**-0.5`), `[384:400]`=p.
- Reshape head-major `[H=4, qdim=48]` / `[H=4, pos=4]`.
- Raw scores `S[h,tq,tk] = (q[h,tq] · (k[h,tk]*48^-0.5))` (no other scale).
- Pos scores `R[b,h,tq,tk] = p[b,h,tq,:] · (Wrel[h] @ basis[t_rel,:])`
  where `basis` (`[Trows,128]`) is AngularFreqBasis with `num_freqs=64`:
  - `freqs`: float32 `linspace(log(0.001), log(1.001), 64)` -> float32
    `pi*(exp(x)-0.001)`, `freqs[0]=0`; then cast to float64.
  - `W = diff(freqs)`, `W_l = [W[0], W]`, `W_r = [W, W[-1]]`,
    `scale = 0.5*(W_r+W_l)`.
  - `t = arange(-(S+L-1), S, float64)`, `Trows=2S+L-1`.
  - `re = (cos(C t)-cos((C-W_r)t))/(W_r t^2) +
     (cos(C t)-cos((C+W_l)t))/(W_l t^2)` (and im with sin); at t=0
    `(re,im)=(scale,0)`. Divide both by `scale` (scale=False). Cast F32.
  - Layout: `[re_0..re_63, im_0..im_63]` per row (reshape of
    `[Trows,64,2]` permuted to `[Trows,2,64]`).
  - `x = Wrel @ basis^T` per head -> `[H,4,Trows]`; `R = p @ x` ->
    `[B,H,S,Trows]`; select `R[b,h,q, (S-1)-q+tk]` for
    `tk in 0..(L+S-1)`. Full-context: `L=0,S=T_stack`. Streaming:
    `S=chunk/ds`, `L=128/ds` (128 top-rate frames / ds).
- `scores = S + R`; in the canonical full-context inference reference the
  Zapformer is constructed with `causal=True, chunk_size=(-1),
  left_context_frames=(128,)`, so `_get_attn_mask` returns `None`: full-context
  attention has **no chunk/causal mask** (while convolution/weighted-mean/norm
  blocks are causal). If a training graph uses a positive `chunk_size`, the
  upstream mask is `src_c > tgt_c` or `src_c < tgt_c - 128//chunk` on top-rate
  `t=frame//chunk` then sliced `[::ds,::ds]`; masked keys become `-1000`.
  Streaming applies only the key-padding mask (`-1000` on unseen early cache
  slots), then softmax over keys (dim=-1).
- Value/gate: `vg = linear(768, x_vg)`. Split `v=vg[0:256]`,
  `g=vg[256:768]`; `g_in=g[0:256]`, `g_out=g[256:512]`;
  `v = v * sigmoid(g_in)`.
- Causal weighted mean on `v` (`[T,B,256]`, channel order head-major
  `h*vdim+d`): full eval `cumsum_t(v)/arange(1,T+1) * weights`; streaming
  `cumsum_t(v)+cached_sum`, divide by `cached_n + arange(1,T+1)`, multiply
  `weights`; update cache sum/`n`.
- Reshape `v` `[T,B,H=4,vdim=64]`; `o = softmax_weights @ v` per head
  (`[T,B,256]`); `o = o + wm`; `o = o * sigmoid(g_out)`; `out = linear(256,
  o)` (`out_proj [256,256]`).
- Streaming caches: `cached_key [L,1,H*qdim=192]` (already scaled by
  `48^-0.5`), `cached_value [L,1,H*vdim=256]` (gated v). Current chunk is
  concatenated along time: `kv_len = L + S_chunk`. New cache = last `L`
  rows of concat. `cached_attn_wm_sum [1,1,256]`,
  `cached_attn_wm_num_frames int64 [1]`.

### 2.2 ConvolutionModule (`conv_module`)

- `x = linear(in_proj [2D,512], 3*x)` -> split `x` (first D) and `y` (last D);
  `y = sigmoid(y)`.
- Optional key-padding mask zeros `x` on padded frames (single utterance none).
- `wm = WeightedMean_causal(x)` (same cumulative formula with
  `conv_module.weighted_mean.weights [D]`).
- Causal depthwise Conv1d: left-pad `kernel-1` zeros (full-context) or
  prepend `cached_conv [1,D,kernel-1]` (streaming; initial zeros), conv
  `depthwise_conv.weight [D,1,k]`, no bias, output length = input length.
- `x = x + wm`; `x = x * y`;
  `out = ActivationAndLinear(x) = linear(SiLU(x), out_proj.weight [D,D],
  out_proj.bias)`.
- Streaming also caches `cached_conv [1,D,k-1]` (last `k-1` gated x frames
  after concat) and conv weighted-mean sum/`n`.

### 2.3 CausalSequenceNorm (`zapformer_modules.py`)

Parameters per layer: `norm.{scale,offset,ballast_rms,ballast_frames}`
(scalars; eval uses raw values). `ballast_frames_eff = 100*abs(ballast_frames)`;
`ballast = ballast_frames_eff * ballast_rms^2`.
- Full: `stats_t = cumsum_t(mean_c(x^2)) + ballast`;
  `len_t = ballast_frames_eff + t` (t=1..T);
  `y = x * (scale*sqrt(len_t/stats_t) + offset)`.
- Streaming: initialize `cached_stats_sum = ballast`,
  `cached_len = ballast_frames_eff`; per chunk use
  `stats = cumsum_t(mean_c(x^2)) + cached_stats_sum` (broadcast add),
  `len = cached_len + arange(1,T+1)`, same affine, update cache to final
  `stats` and `cached_len + T`. Cache shapes: `cached_norm_stats [1]`,
  `cached_norm_len [1]` (int64 semantically, float in host math).

## 3. Output head

After all stacks: `x = downsample_by(x, 2)` (concat consecutive frames ->
1024 channels, T/2 frames); truncate to `ceil(T0/2)` frames; `out_norm` =
RmsNorm `x*scale/sqrt(mean_c(x^2)+eps^2)` with `encoder.out_norm.{scale,eps}`
-> `[T_out,1,512]`. Model transposes to `[1,T_out,512]`. `encoder_out_lens =
ceil(T0/2)` (upstream passes `x_lens` through separate formula: `(sub_lens+1)//2`).
Streaming produces chunked output frames at 25 Hz (chunk_top=16 -> 8 frames per
chunk at top rate before stack downsample/upsample, then od=2 -> 8 frames per
chunk? In streaming, Zapformer.streaming_forward receives chunk_top frames at
50Hz, stacks preserve T0 after downsample/upsample, then downsample_by 2 and
truncate ceil(orig_seq_len/2) => 8 frames per 16-frame chunk).

## 4. Streaming cache/state layout (`Zapformer.get_init_caches`)

Subsampler: ConvNeXt cache `[1,128,6,19]` (causal) or lookahead window if
non-causal; plus mel overlap buffer in the caller.
Per encoder layer (9 tensors, in stack/layer order; global layer count 23):
1. `cached_key [L_s,1,H*qdim=192]`
2. `cached_value [L_s,1,H*vdim=256]`
3. `cached_conv [1,D_s,kernel_s-1]` (zero-width when kernel_s=0)
4. `cached_norm_stats [1]`
5. `cached_norm_len int64 [1]`
6. `cached_attn_wm_sum [1,1,256]`
7. `cached_attn_wm_num_frames int64 [1]`
8. `cached_conv_wm_sum [1,1,D_s]`
9. `cached_conv_wm_num_frames int64 [1]`
`L_s = 128//ds_s` (stacks: 128,64,32,64). Streaming chunk `S_s = 16//ds_s`
(16,8,4,8). Attention cache K/V target shape `[L_s,S_s]` etc as above.
Caller-side streaming loop (reference adapter): each chunk i covers mel frames
`i*32 .. i*32+31` (32 mel frames = 16 50 Hz frames); feed the frontend a
51-frame mel window starting at `ws=0` (i=0) or `ws=i*32-6` (i>0), take 16
frames as above, and run `Zapformer.streaming_forward` with `c[0].key/value`
etc updated per layer. Finalize appends 1 s of zero silence (16000 samples) and
drains chunks while `i*32 + 45 <= T_feat(mel)`. Streaming caches are initialized
to zero except norm stats = `100*abs(ballast_frames)*ballast_rms^2`; unseen
left slots are masked `-1000` via `seen=min(i*chunk,128)`.

## 5. Decoder, Joiner, greedy TDT (`decoder.py`, `joiner.py`, `model.py`)

Decoder (stateless TDT predictor, dim=512, no LSTM in any zapformer pack):
- `embedding.weight [vocab,512]`; negative ids act as zero vectors via
  `(y>=0)` mask.
- Inference window is exactly `context=6` tokens with `need_pad=False`.
  `decoder.py` treats negative ids as zero embedding vectors (used by the
  training/loss path), while the shipped reference greedy search initializes
  `history=[blank]*context` and shifts/append emitted tokens, so at start the
  window is six `<blk>` (id 0) embeddings. Use that window for parity with the
  reference transcripts/probes.
- `conv.weight [512,4,k1=3]`: grouped Conv1d (groups=128, group size 4,
  no bias), causal over 6-token window, then ReLU (`h1` length
  `6-3+1=4`).
- `dec_conv2_k=4` branch:
  - `h1_aligned = h1[:,:,3:4]` (last time step, `[512]`);
  - `c2 = conv2_dw(h1)` depthwise Conv1d groups=512, kernel 4, bias
    `decoder.conv2_dw.{weight,bias}`, over 4 time steps -> 1 vector;
  - `[v,g] = linear(conv2_in [512,512]+bias)(c2)` split 2×256;
  - `out = h1_aligned + conv2_gate.g * linear(conv2_out [512,256] no bias)
    (v * SiLU(g))`.
- Add `lang_dec.weight[lang_row]` (`[16,512]`) to predictor output.
- Joiner: `enc_p = encoder_proj([512,512],bias)(encoder_out)` (25 Hz);
  `dec_p = decoder_proj([512,512],bias)(decoder_out)`;
  `h = tanh(enc_p + dec_p)`; `token_logits = output_linear([vocab,512],bias)
  (h)`; `duration_logits = duration_linear([5,512],bias)(h)`.
- Greedy TDT (canonical reference adapter): frame starts at 0, predictor window
  initialized to `[0,0,0,0,0,0]`. At each frame compute unmasked logits over
  vocabulary and duration logits (5 entries); mask token argmax to allowed
  tokens (shared-only: all ids; shared+lang_size: `[0,shared)` plus block
  `language_block` — block 0 for every row when `active_lang_blocks==1`,
  otherwise row index; own.json removes tokens containing another language's
  exclusive chars; reference skips this own-char mask only if data absent).
  blank=0. If token != 0: emit id (including EOU 12), shift window append id,
  recompute predictor. Duration rule: blank `advance = 1 + argmax(durations[1:])`
  (range 1..4); non-blank `advance=argmax(durations[0:])` (0..4), and if
  `repeats>=5 && advance==0` force `advance=1`; any `advance>0` resets repeats
  and `frame += advance`. Probe dumps are captured on the first decode step:
  `dec.token_emb` = embedding of blank (not current token),
  `dec.out_before_head` = decoder output after `lang_dec` (before
  `joiner.decoder_proj`), `dec.logits_raw` = full unmasked vocab logits,
  `dec.duration` = 5 duration logits. Render concatenates pieces with
  `id>=3 && id!=12`, replaces `▁` with space, and strips whitespace.
- All logits/duration tensors are raw pre-softmax (`dec.logits_raw` repo
  naming). `simple_am_proj/simple_lm_proj` are training-only (absent from
  runtime relevance; exporter drops them).

## 6. Checkpoint tensor inventory (per pack; names as in safetensors)

Shared/frontend:
- `encoder_embed.conv.{0,3,5}.{weight,bias}` (`[16,1,3,3]`, `[64,16,3,3]`,
  `[128,64,3,3]`), `encoder_embed.convnext.depthwise_conv.weight
  [128,1,7,7]`/bias `[128]`,
  `encoder_embed.convnext.pointwise_conv{1,2}.{weight,bias}`
  (`[384,128,1,1]`, `[128,384,1,1]`), `encoder_embed.out.{weight [256,2432],
  bias [256]}`.
- `lang_embed.weight [16,256]`, `lang_dec.weight [16,512]`,
  `encoder.out_norm.{scale,eps}`.
Stacks `s=0..3`:
- `encoder.encoders.{s}.proj.weight [enc_dim_s, ds_s*256]` (raw
  OrthogonalLinear; effective scale `(ds_s*256)**-0.5/0.3`),
  `residual_scales [n_layers_s+1]`, `input_scale [1]`.
- `encoder.encoders.{s}.layers.{l}`:
  `norm.{scale,offset,ballast_rms,ballast_frames}` scalars;
  `self_attn.in_norm.{scale,eps}`;
  `self_attn.qkp_in_proj.weight [400,enc_dim]_s`/bias `[400]`;
  `self_attn.vg_in_proj.weight [768,enc_dim]`/bias `[768]`;
  `self_attn.out_proj.weight [enc_dim,256]`/bias `[256]`;
  `self_attn.rel_pos.weight [4,4,128]`;
  `self_attn.weighted_mean.weights [256]`;
  `feed_forward1.in_proj.weight [ff_s,enc_dim]`/bias `[ff_s]`,
  `out_proj.weight [enc_dim,ff_s]`/bias `[enc_dim]`;
  when `cnn_module_kernel_s>0`:
  `conv_module.in_proj.weight [2*enc_dim,enc_dim]`/bias `[2*enc_dim]`,
  `conv_module.depthwise_conv.weight [enc_dim,1,k_s]` (no bias),
  `conv_module.weighted_mean.weights [enc_dim]`,
  `conv_module.out_proj.weight [enc_dim,enc_dim]`/bias `[enc_dim]`;
  `feed_forward2.*` same as `feed_forward1`.
Decoder/joiner:
- `decoder.embedding.weight [vocab,512]`
- `decoder.conv.weight [512,4,3]`
- `decoder.conv2_dw.weight [512,1,4]`, `.bias [512]`
- `decoder.conv2_in.{weight [512,512],bias [512]}`
- `decoder.conv2_out.weight [512,256]` (no bias)
- `decoder.conv2_gate.g [1]`
- `joiner.encoder_proj.{weight [512,512],bias [512]}`
- `joiner.decoder_proj.{weight [512,512],bias [512]}`
- `joiner.output_linear.{weight [vocab,512],bias [vocab]}`
- `joiner.duration_linear.{weight [5,512],bias [5]}`
Unused training-only: `simple_am_proj.*`, `simple_lm_proj.*`.

## 7. GGUF metadata/tensor naming contract

`stt.tinyasr.arch="zapformer"`, scalar uint32 keys `n_stacks, n_langs,
shared, lang_size, vocab, active_lang_blocks, decoder_dim, joiner_dim,
pos_dim, num_freqs, context, left_context, chunk, blank,
output_downsampling_factor, dec_conv2_k, first_block_all`; int32 arrays
`{encoder_dim,num_encoder_layers,downsampling_factor,num_heads,
query_head_dim,value_head_dim,pos_head_dim,feedforward_dim,
cnn_module_kernel}`; bool flags `has_lang_dec, has_lstm, has_duration_head,
has_decoder_conv2`. Tokenizer KVs are trimmed to active vocab (trailing
`<unused>` removed; e.g. zh/ar alias packs). Tensor names are compact:
`encoder_embed.*`, `lang_embed.weight`, `lang_dec.weight`,
`enc.out_norm.{scale,eps}`, per stack `enc.s.{proj.weight,residual_scales,
input_scale}`, per layer `enc.s.l.{norm.*,sa.in_norm.*,sa.qkp_in_proj.*,
sa.vg_in_proj.*,sa.out_proj.*,sa.rel_pos.weight,sa.wmean.weights,
ff1.*,ff2.*,conv.in_proj.*,conv.dw.weight,conv.wmean.weights,conv.out_proj.*}`
(stack 2 kernel==0 has no `ff2.*`/`conv.*`), and unchanged `decoder.*` /
`joiner.*`. The converter preserves upstream tensor data and does **not**
fold the OrthogonalLinear factor, so the runtime scales `enc.s.proj.weight`
by `(ds_s*256)^-0.5 / 0.3` (raw F32 weight; `proj_raw` default is on).

## 8. ggml implementation notes / special ops

- Swash: `0.25*softplus(4x-1) - 0.08x - 0.07831542175`; use `ggml_softplus`
  or stable manual softplus.
- Angular frequency basis: computed on host in float64 -> float32 once per
  graph (depends only on S,L); feed as F32 input `[128,Trows]`. `Wrel @ basis`
  via `ggml_mul_mat(weight[128,4,H], basis[128,Trows])` -> `[4,Trows,H]`;
  `p @ x` via `ggml_mul_mat` -> `[Trows,S,H]`; diagonal window via
  `ggml_view_3d(Trows? -> KV,S,H, nb1 = rel->nb[1]-rel->nb[0], nb2=rel->nb[2],
  offset=(S-1)*rel->nb[0])` exactly as upstream as_strided (PR #350
  attention pattern).
- Causal depthwise Conv1d: full context use left pad `[D, k-1]` zero concat;
  streaming input concat cache `[D,k-1]` before current, output read last
  `k-1` frames for next cache. Use existing conformer depthwise conv helper
  or im2col/dw direct.
- Conv2d frontend: reuse GigaAM Zapformer frontend ops (Swash, 4 convs,
  convnext) with shapes above; direct conv2d on CPU is F32.
- Chunk mask for full context is additive F32 `0/-1000` `[T_stack,T_stack]`
  (or `[T,T]` per stack) built host-side; streaming uses key cache padding
  mask `0/-1000` for unfilled slots; softmax after mask.
- CausalSequenceNorm / WeightedMean streaming caches hold host floats and
  are fed as graph inputs / read back after compute; counters can be kept
  host-side (fixed chunk sizes) or passed as scalar inputs.
- Quantization policy: conv/linear weights can be quantized; norms,
  `rel_pos.weight`, scalars, cached buffers and basis must stay F32.
- C++ integration: `src/arch/tinyasr/zap_*.{h,cpp}` owns Zapformer metadata,
  weights, encoder graph (full + streaming), decoder/joiner math and token
  masking. `model.cpp` dispatches on `stt.tinyasr.arch=="zapformer"` to the
  zap paths; Zipformer encoder files remain separate.
