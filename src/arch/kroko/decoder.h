// arch/kroko/decoder.h - Kroko RNN-T predictor/joiner and decode drivers.
//
// Execution model: the predictor (two-token context convolution + projection)
// and the joiner (tanh on encoder + predictor, then output projection) run
// host-side as F32 matmuls over weights mirrored from the GGUF at load. The
// encoder may run on any backend; its output is copied to a host F32 buffer
// before decode. One frame at a time, the joiner produces logits from the
// encoder vector and the current predictor state.
//
// Three decode drivers are exposed, one per mode. Each fills an out-param,
// returns transcribe_status, and is nothrow by construction. Phrase boosting
// uses the shared transcribe::PhraseBoost automaton, the same helper the
// parakeet decoder uses for its vocabulary terms.

#pragma once

#include "kroko.h"
#include "transcribe-phrase-boost.h"

#include <vector>

namespace transcribe::kroko {

// Result of a decode call. `tokens` are the emitted vocabulary IDs (blank
// and unknown are excluded). `confidences[i]` is the log posterior of
// tokens[i]. `nbest` holds the retained alternative token sequences, best
// first; greedy yields a single entry.
struct DecodeResult {
    std::vector<int>              tokens;
    std::vector<std::vector<int>> nbest;
    std::vector<float>            confidences;
};

// Run RNN-T greedy decode end-to-end.
//
// Inputs:
//   m       - loaded model (predictor and joiner weight mirrors)
//   enc_out - host pointer to T_enc * d_enc F32 floats, frame t at
//             enc_out + t * d_enc (the layout of encoder output)
//   T_enc   - number of encoder frames
//   d_enc   - encoder output width (must equal m.hp.encoder_out_dim)
//   session - used to observe decode aborts
//   boost   - optional phrase-boost automaton; when non-null and non-empty
//             it biases the token argmax toward the caller's phrases. Token
//             confidences remain the model's own.
//   dump    - write frame-0 predictor/joiner tensors under TRANSCRIBE_DUMP_DIR
//
// Outputs:
//   out     - filled with the emitted tokens, their confidences, and a
//             single n-best entry
//
// Returns TRANSCRIBE_OK on success, TRANSCRIBE_ERR_INVALID_ARG on bad args,
// or TRANSCRIBE_ERR_ABORTED if the session was aborted mid-decode.
transcribe_status decode_rnnt_greedy(const Model &                   m,
                                     const float *                   enc_out,
                                     int                             T_enc,
                                     int                             d_enc,
                                     Session &                       session,
                                     DecodeResult &                  out,
                                     const transcribe::PhraseBoost * boost = nullptr,
                                     bool                            dump  = false);

// Run RNN-T modified-beam decode end-to-end. Paths accumulate additive log
// probabilities, paths with the same token sequence are merged with
// log-sum-exp, and the beam is ranked by score divided by hypothesis length
// (including the two initial context slots). Pruning happens before merging.
//
// `beam` caps the retained paths per frame; `nbest` caps the alternatives in
// out. Other parameters and the return contract match decode_rnnt_greedy.
transcribe_status decode_rnnt_modified_beam(const Model &                   m,
                                            const float *                   enc_out,
                                            int                             T_enc,
                                            int                             d_enc,
                                            int                             beam,
                                            int                             nbest,
                                            Session &                       session,
                                            DecodeResult &                  out,
                                            const transcribe::PhraseBoost * boost = nullptr,
                                            bool                            dump  = false);

// Run RNN-T prefix-beam decode end-to-end. Identical scoring and ranking to
// modified beam, but paths with the same token sequence are merged before
// pruning instead of after. Parameters and the return contract match
// decode_rnnt_modified_beam.
transcribe_status decode_rnnt_prefix_beam(const Model &                   m,
                                          const float *                   enc_out,
                                          int                             T_enc,
                                          int                             d_enc,
                                          int                             beam,
                                          int                             nbest,
                                          Session &                       session,
                                          DecodeResult &                  out,
                                          const transcribe::PhraseBoost * boost = nullptr,
                                          bool                            dump  = false);

}  // namespace transcribe::kroko
