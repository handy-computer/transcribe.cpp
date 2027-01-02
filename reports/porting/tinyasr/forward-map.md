# Forward map - TinyASR

Reference: `TelegramMessenger/TinyASR` @ `72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e`,
`train/zipformer_v9a/`. Closest in-tree analog: `src/arch/parakeet/`.
Shapes below use time-major reference order without the singleton batch axis.

## Features and subsampling

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| Filterbank | `asr_datamodule.py:408`, Lhotse Fbank | [F,80] | `enc.mel.in` | Reflected edges, 400-sample Povey window, 160-sample shift, power FFT, 20-7600 Hz | Kaldi fbank |
| Conv2d | `subsampling.py:219-323`, `scaling.py:483-489,1401-1487` | [S,192] | `enc.pre_encode.out` | SwooshR after each stride (1,1), (2,2), (1,2). Depthwise 7x7 ConvNeXt residual, projection, BiasNorm. S = floor((F-7)/2). | GigaAM conv2d |
| Language | `model.py:145` | [S,192] | first stack gate | Add one row of lang_embed to every frame | SenseVoice embedding |

## Encoder

`S` is the frame count after subsampling, `D` the stack's downsampling
factor, `T = ceil(S/D)`, `C` its channel count, and `H` its head count.
The offline pass uses causal weights with a single full-length chunk
(`scaling_converter.py:48`, `zipformer.py:273-303`).

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| Adjust channels and downsample | `scaling.py:1661`, `zipformer.py:1341` | [T,C] | stack gates below | Crop or zero-extend channels. Repeat last frame to fill a group, weight by softmax of learned bias and sum. | New |
| Compact relative positions | `zipformer.py:1453-1518` | [2T-1,48] | stack gates | Host log and atan compression, interleaved cosine/sine pairs, last channel set to 1. | Conformer positional input |
| Shared attention | `zipformer.py:1606-1758` | [H,T,T] | stack gates | Split projected input into Q, K, P. Softmax unscaled QK plus projected position score at key minus query, using a strided view. | Conformer relative attention |
| Layer residuals | `zipformer.py:749-880,1926,2056,2121` | [T,C] | stack gates | FF1, nonlinear attention using head 0, SA1, Conv1, FF2, mid bypass, SA2, Conv2, FF3, BiasNorm, final bypass. FF uses SwooshL. Both bypasses interpolate from the layer input. | Parakeet projections |
| Convolution branches | `zipformer.py:2328`, `scaling.py:636-702` | [T,C] | stack gates | Sigmoid gate, left-padded depthwise plus centered depthwise with learned edge scales, SwooshR and projection. | Conformer depthwise convolution |
| Stack output | `zipformer.py:1245,1391,1213` | [S,C] | `enc.block.{0,3,5}.out` | For D > 1, repeat each frame D times, trim to S and interpolate with the stack input. | New |
| Output | `zipformer.py:419-430,1341` | [ceil(S/2),512] | `enc.final` | Concatenate the latest available channels from stacks 5, 4 and 3, then learned downsample by 2. | New |

## Greedy transducer

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| History | `decoder.py:145-182` | [1,512] | `dec.token_emb` | Initialize both convolution positions to blank, consume it once in the LSTM | Parakeet predictor |
| Predictor | `decoder.py:145-182` | [1,512] | `dec.out_before_head` | Grouped convolution, ReLU, add gated projection of recurrent state | GigaAM decoder |
| Joint logits | `joiner.py:71-80` | [1,3104], [1,5] | `dec.logits_raw`, `dec.duration` | Sum projected encoder and predictor states, tanh, token and duration heads | Parakeet TDT |
| Search | `train.py:504,1475-1487`, `../support/v5tok.py:6-21` | UTF-8 | transcript | Permit shared, English and requested language pieces. Blank must advance. Cap repeated zero-duration emissions at five. Hide end-of-utterance ID 12. | Parakeet TDT |

## Streaming

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| Overlap | `subsampling.py:147-181,334-390` | [128,3,19] | `stream.{0,1}.embed_cache` | Consume 32 out of 45 mel frames. Keep three inputs to the ConvNeXt depthwise kernel. | New |
| Attention history | `zipformer.py:432-546,934-1003,1793-1877` | [128,128] for layer zero | `stream.{0,1}.key` | Cache 128/D projected keys and values per layer. Mask unused history at stream start. | Parakeet cached attention |
| Convolution history | `scaling.py:705-739` | [8,512] after all stacks | `stream.{0,1}.final` | Keep half a kernel of gated inputs. Use only the current chunk for the centered branch. | Parakeet convolution cache |
| Prediction | `decoder.py:145-182`, `joiner.py:71-80` | variable | transcript | Carry LSTM, predictor context and remaining duration. Drain with one second of silence. | Parakeet TDT |

## Variant Notes

- `en-ru-uk`: stack widths 192/256/384/512/384/256, factors 1/2/4/8/4/2
  and layer counts 2/2/3/3/3/2. All layers share the same operation order.
