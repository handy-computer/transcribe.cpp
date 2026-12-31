# Forward map - tinyasr

Reference: dkaraush/tinyasr @ c2e03f26442ab2e4b9e14c3919a85eede2f86d84
(`src/fbank.rs`, `src/model.rs`, `src/text.rs`)
Closest in-tree analog: `src/arch/parakeet/` (encoder-transducer; TinyASR uses
its own `src/arch/tinyasr/` implementation)

A compact map from the reference forward pass to the C++ port. Variant notes
at the end cover the Zipformer/Zapformer split.

## Frontend

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| Kaldi log-mel | `src/fbank.rs` `Fbank::{new,frame,frames}` (Povey `hann^0.85`, snip_edges=false, 20..7600 Hz, log(FLT_EPSILON)) | `[T_mel, 80]` | `enc.mel.in` | Host `KaldiFbankFrontend` with `lhotse=true` (author-exact f32 FFT path; mel drift 0.0); uploaded as `[80, T_mel]` input | `sensevoice` / `funasr_nano` shared Kaldi fbank |

## Encoder

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| Conv2d subsampling + ConvNeXt | `src/model.rs` `Embed::{convs,convnext,finish}` | `[T_enc, d0]` (`T_enc = 546`, `d0 = 192`) | `enc.subsample.out` | `ggml_conv_2d_direct` x3 + depthwise ConvNeXt + `pointwise_conv` + `BiasNorm` | `parakeet` subsampling pattern, family graph |
| Language embedding add | `src/model.rs` `encode_full` (`e + lang_vec[lang]`) | `[T_enc, d0]` | covered by `enc.stage.0.out` | F32 constant add before stack 0 | n/a |
| Zipformer stack s (0..5) | `src/model.rs` `encode`, `Stack::forward`, `run`, `Layer::forward`; `AttnWeights`, `Conv`, `BiasNorm`, `FeedForward` | `[T_enc, dim_s]` (`1,2,4,8,4,2` downsampling with bypass back to 50 Hz) | `enc.stage.{0..5}.out` | `SimpleDownsample` weighted sum + per-layer relative attention, nonlin attention, SA1/SA2, causal+chunkwise depthwise conv, FF1/2/3, BiasNorm, bypass; per-stage graphs in `encoder.cpp` | Transducer encoder pattern from `parakeet`; family-specific layers |
| Output channel combination + final downsample | `src/model.rs` `encode` (`full` concat + `downsample(..., out_down)`) | `[T_enc/2, 512]` (`[273, 512]`) | `enc.out` | Channel concat of wider earlier stacks + `SimpleDownsample` factor 2 | n/a |
| Joiner encoder projection | `src/model.rs` `encode_full` / `joiner.enc` | `[273, 512]` | `enc.projected` | `ggml_mul_mat` + bias | `parakeet` encoder projection |

## Decoder

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| Stateless predictor conv | `src/model.rs` `Model::{decoder_y,decoder_out}` + `decoder.embedding.weight`, `decoder.conv.weight` | `[1, decoder_dim]` per token | Transcript gate (`transcript.json`, exact on jfk) | Host grouped convolution over blank/token history, LSTM/conv2/language-dec optional branches in `decoder.cpp` | `parakeet` transducer predictor (host TDT/RNNT loop) |
| Joiner + beam/greedy | `src/model.rs` `Model::{beam_rnnt,greedy,search}` | token ids + frames | Transcript gate | Host `tanh(enc_proj + dec_proj)` + output projection over allowed language IDs, beam=4: `beam_tdt` with a duration head, several tokens per frame without one (see family note) | `parakeet` TDT/RNNT decoding loop |
| Text cleanup | `src/model.rs` `search` -> `src/text.rs` (`words`, `balance_quotes`) | UTF-8 text | `transcript.json` | `decode_tinyasr_text` follows `words` + position-aware `balance_quotes`; drops EOU token 12, keeps duplicate quote pieces | family-specific |

## Generation / KV Path

| Stage | Reference location | Output shape | Gate tensor | ggml / C++ pattern | In-tree analog |
|-------|--------------------|--------------|-------------|--------------------|----------------|
| Offline full-context pass | `Model::{encode_audio,full,search}` | one transcript per clip | `transcript.json` | `run()` fbank -> encoder -> host decoder; 30 s input cap; no KV cache | `parakeet` offline batch `run()` |
| Streaming / second pass | `src/session.rs`, `src/file.rs` (VAD + sentence pieces) | live events / per-piece words | n/a | cached chunkwise encoder (Zipformer2: `Stream::chunk`; Zapformer: `train/zapformer_v10` `streaming_forward`) + incremental greedy; finalize full-context beam-4 up to 30 s; `capabilities.streaming=true` | `moonshine_streaming` |

## Capabilities And Language Controls

| Capability | Reference behavior | C++ API behavior | Family-doc Capability Validation row |
|------------|--------------------|------------------|--------------------------------------|
| Languages | `file_langs` from TZF3 text settings (`lang.K`), per-language token blocks | `read_tinyasr_header` parses embedded `config.json`; `resolve_language` maps base tags | Transcribe explicit/auto |
| Language detection | separate `tinylid` model | not implemented (`supports_language_detect=false`) | Language detection |
| Word/token timestamps | predicted token frames converted at 40 ms | 40 ms token/word spans in `populate_result`; `max_timestamp_kind=TOKEN` | Word and token timestamps |
| Streaming | live `Session` and chunked `Transcription` | Cached chunkwise feed/finalize for both encoders (`supports_streaming=true`) | Streaming |
| Translate / EOU / VAD / diarization | translate false; optional EOU head, Silero VAD, tinypar separate | not implemented; family invariants false | Translate / End-of-turn / Silero VAD |
| Batch | `Model::search` per clip | `run_batch` runs a pool of independent CPU workers; other backends use the serial loop | Batch (offline) |

## Deviations From Closest Analog

- TinyASR embeds `config.json` and `tokens.json` inside the GGUF instead of
  using `tokenizer.ggml.*`/`stt.*` hparams; `weights.cpp` parses the embedded
  JSON directly.
- Architecture string is `audiocpp` while the family key is `tinyasr`
  (documented in the family note and accepted by Gate B).
- The encoder is a chain of six Zipformer stacks with a non-standard
  channel-concat output bridge; it does not use Parakeet's Conformer blocks.
- The predictor is a host grouped convolution (`decoder.cpp`), not a ggml
  decoder graph; the encoder gate is the numerical gate, the transcript is the
  behavioral gate.
- The reference oracle runs the author Rust runtime with the original FP32
  checkpoint tensors in a TZF3 container. The C++ lhotse fbank now matches the
  author Fbank bit-for-bit (`enc.mel.in` drift 0.0); the remaining numerical
  drift is ggml accumulation order through the encoder stacks.

## Variant Notes

- `tinyasr-en-es-it-pt`: Zipformer2 (`architecture=zipformer`), 4 languages
  (`en`, `es`, `it`, `pt`), 6 stacks, 15 encoder layers, 512-wide joiner;
  current manifest/oracle/converter target. `dec_conv2_k=0`, no duration/EOU
  head in the ASR pack.
- Future Zapformer packs: share family key and GGUF `audiocpp` architecture but
  use `zapformer.cpp` (`ZapEncoder`); need their own manifest/tolerances and
  converter path (not part of this variant's validation).
