# TinyASR / tinyasr-en-ru-uk porting log

- The checkpoint and vocabulary are nested under
  `checkpoints/float32/en-ru-uk/`. Preflight A cannot infer the dtype
  from a root config or the frontend from a preprocessor file. The
  safetensors header has 798 F32 tensors. The Lhotse constructor in
  `train/zipformer_v9a/asr_datamodule.py` supplies the frontend.
  Preflight B checks all five groups against the converted GGUF.
- This language pack uses Zipformer v9a. The Zapformer layout in newer
  packs has different blocks. The converter keeps 794 tensors, excluding
  four training-loss projections. The loader checks the fixed stack
  geometry and vocabulary before executing a graph.
- A Kaldi-style filterbank alone did not specify the recipe. Lhotse
  uses reflected edges, a 400-sample Povey window, and a 20–7600 Hz
  filterbank on unscaled PCM. These choices are opt-in. The largest
  frontend difference is near the log floor on JFK. The first projection
  reduces it by almost two orders of magnitude.
- The model uses a learned language row and language-specific token
  ranges. ID 12 is an end-of-utterance control in `train/support/v5tok.py`.
  It remains in token IDs and is suppressed in the rendered transcript.
- Full context and cached inference require distinct references.
  Streaming consumes 32 mel frames from each 45-frame window, preserving
  one extra hop at the left edge. Carry duration skips across chunks.
  Compare cache probes on the first two chunks to expose history errors
  before comparing the final transcript. A large feed can contain many
  steps, so an abort must retain results from completed steps in that call.
- Variable lengths change convolution boundaries. Running independent
  graphs avoids introducing artificial padded frames. Two CPU workers
  bound the number of simultaneous full-context attention buffers.
- The predictor reads dense F32 weights on the host. For compressed files,
  expand its matrices once at load time. Keep learned scales, language
  rows and gates in F32. On-disk size alone understates resident memory.
- The F32 oracle is the author's forward code with a greedy search loop.
  The separately packaged INT4 engine has a different search policy.
  Keep their measurements separate. Publication still needs a full
  per-preset accuracy and performance review on the release hardware.
