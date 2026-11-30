# Forward map for Kroko

Reference: Banafo/Kroko-ASR-XL-EN-Offline at ed4e1293ec57ee878b493420f63d92fca5d4d998.
Closest in-tree analog: src/arch/parakeet/ for encoder-transducer structure.

| Stage | Reference location | C++ behavior | Gate |
| --- | --- | --- | --- |
| Filterbank | Sherpa Kaldi frontend | 80 mel bands, reflected Povey window, 16 kHz | frontend.fbank |
| Subsampling | /encoder_embed | Three strided convolutions, ConvNeXt, projection and BiasNorm | enc.out |
| Encoder | /encoder/0 through /encoder/5 | 19 Zipformer2 blocks across six stacks. Stacks with factor >1 downsample, run their layers, upsample and blend with their input. Relative attention weights are shared across each block's attention branches. | enc.out |
| Channel assembly | /encoder/Concat_6 | Stack 5 channels 0–255, stack 4 channels 256–511, stack 3 channels 512–767 | enc.out |
| Encoder output | /encoder/downsample_output, /encoder_proj | Factor 2 weighted pooling with replicated tail, projection to 512, valid length | enc.out, enc.out_lens |
| Predictor | decoder.onnx | Two-token embedding and grouped convolution, ReLU, projection to 512 | pred.out |
| Joiner | joiner.onnx | Tanh of encoder frame plus predictor, projected to 1,000 logits | joiner.logits |
| Decode | Sherpa offline transducer greedy search | Start with [-1, blank], take one argmax per valid frame, advance history on a non-blank and non-unknown token | Transcript and WER |

The CPU path uses GGML matrix multiplication and host operators with the
layout of the pinned graphs. Tensor validation uses the F32 bridge and
measures drift against the original dynamic INT8 encoder and FP16
predictor and joiner. The transcript and WER reference is Sherpa on the
original graph.
