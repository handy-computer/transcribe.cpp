// arch/gigaam/encoder.h - GigaAM Conformer encoder graph builder.

#pragma once

#include "ggml.h"
#include "stream.h"

#include <string>
#include <utility>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;

namespace transcribe::gigaam {

struct GigaamHParams;
struct GigaamWeights;

struct EncoderDumps {
    ggml_tensor *              pre_encode_out = nullptr;
    ggml_tensor *              pos_emb        = nullptr;
    ggml_tensor *              block0_out     = nullptr;
    ggml_tensor *              mid_block_out  = nullptr;
    ggml_tensor *              last_block_out = nullptr;
    ggml_tensor *              final_out      = nullptr;
    // Pre-final-transpose tensor, ne=[d_model, T_enc, 1]. PyTorch
    // equivalent shape (1, T_enc, d_model). This is what the RNN-T /
    // CTC head consumes for decode and what the reference dumps as
    // `rnnt.encoded`. final_out (post-transpose) is what gets compared
    // against the reference `enc.out` dump; it is built only when debug
    // dumps are enabled (null otherwise).
    ggml_tensor *              rnnt_encoded   = nullptr;
    int                        mid_block_idx  = -1;
    int                        last_block_idx = -1;
    std::vector<ggml_tensor *> all_block_outs;
    // Block-0 sub-step taps (batch-drift localization).
    ggml_tensor *              block0_after_attn = nullptr;
    ggml_tensor *              block0_after_conv = nullptr;
    // Zapformer stage outputs before the frame unstacking, ne=[ds * d_model,
    // T_pad / ds, 1] = PyTorch ZapformerStack output (1, T_pad / ds, ds * D).
    // Dumped as `enc.stage.<s>.out`; empty for the Conformer encoder.
    std::vector<ggml_tensor *> zap_stage_outs;
};

struct EncoderBuild {
    ggml_tensor * mel_in = nullptr;
    // Graph root: `enc.out` when debug dumps are enabled, else `rnnt.encoded`.
    ggml_tensor * out    = nullptr;

    // Variable-length offline batch masks. All null for single-shot and
    // same-length batches; allocated only when build_encoder_graph is
    // called with batch_var_len && n_batch > 1, and filled host-side by
    // the driver after the compute buffer is allocated.
    //
    //   attn_pad_mask_in   ne=[T_enc, 1, 1, B] f32, 0 on real keys / -INF
    //                      on padded keys. Added onto the attention score
    //                      matrix (forces the manual SDPA path) so a real
    //                      query never attends another utterance's tail.
    //   conv_pad_mask_in   ne=[T_enc, 1, B, 1] f32, 1 on real frames / 0 on
    //                      padded. Zeros padded frames before each block's
    //                      depthwise conv (conf::conv_module's conv_pad_mask).
    //   pre_encode_mask_s{1,2}_in  ne=[T_stage, 1, B] f32 (masked
    //                      subsampling) — one per conv-relu stage, zeroing
    //                      the padded time region so the next stride-2 conv
    //                      cannot leak padding into a real boundary frame.
    ggml_tensor * attn_pad_mask_in      = nullptr;
    ggml_tensor * conv_pad_mask_in      = nullptr;
    ggml_tensor * pre_encode_mask_s1_in = nullptr;  // after conv0 relu
    ggml_tensor * pre_encode_mask_s2_in = nullptr;  // after conv2 relu

    // Zapformer odd-length tail masks (non-null only when T_orig is not
    // divisible by max downsampling factor).
    ggml_tensor * zap_valid_mask_in = nullptr;  // [1, T_pad, 1] f32: 1 real / 0 pad
    ggml_tensor * zap_attn_mask_in  = nullptr;  // [T_pad, 1, 1, 1] f32: 0 real / -INF pad
    // [language_dim] f32: the language embedding (a row of lang.embed, or a
    // normalized mix of rows; see language_vector in model.cpp). Null when
    // the model is not language-conditioned.
    ggml_tensor * zap_language_in   = nullptr;
    int           zap_T_orig        = 0;
    // Zapformer RoPE as one block-diagonal rotation per position, ne=[qdim,
    // qdim, T_pad] f32 (a ggml_mul_mat src0); filled host-side by
    // fill_zapformer_rope_tables after the compute buffer is allocated.
    ggml_tensor * zap_rope_in       = nullptr;

    EncoderDumps  dumps{};
    ggml_cgraph * graph = nullptr;
};

// Build a fresh encoder forward graph.
//
// n_batch: utterances packed along the encoder batch axis (B at the
// activation's ne[2]). 1 is the single-shot path and is byte-identical to
// the pre-batch graph. > 1 (offline transcribe_run_batch) makes mel_in
// ne=[n_mel_frames, n_mels, n_batch] and `out` ne=[d_model, T_enc, n_batch].
// batch_var_len: when true and n_batch > 1, allocate the variable-length
// masks above and wire them into the pre-encode + every block. The driver
// fills them from per-utterance lengths. Same-length batches leave it false
// and stay mask-free (bit-identical to single-shot per utterance).
EncoderBuild build_encoder_graph(ggml_context *        compute_ctx,
                                 const GigaamWeights & weights,
                                 const GigaamHParams & hp,
                                 int                   n_mel_frames,
                                 ggml_type             kv_type       = GGML_TYPE_COUNT,
                                 const char *          backend_name  = "",
                                 int                   n_batch       = 1,
                                 bool                  batch_var_len = false);

// Fill eb's Zapformer RoPE rotations (no-op for Conformer graphs): rotation t
// turns the adjacent lanes (2i, 2i + 1) by the cos/sin of the reference's
// angle, rounded through F16 as the GigaAM-v4 checkpoint stores them.
void fill_zapformer_rope_tables(const EncoderBuild & eb, const GigaamHParams & hp);

// Streaming frontend: one feed of 4 * chunk mel frames plus the four conv
// input caches. `cache_in` tensors are graph inputs to fill before compute;
// `cache_out` are outputs with the same shapes to copy back for the next feed.
struct ZapStreamFrontend {
    ggml_tensor * mel_in        = nullptr;  // [4 * chunk, n_mels, 1]
    ggml_tensor * cache_in[4]   = {};
    ggml_tensor * cache_out[4]  = {};
    int64_t       cache_rows[4] = { 2, 1, 1, 2 };
    // Per-stage valid masks [1, T_stage, 1, 1] (1 real / 0 pad), applied
    // after each conv output so the final padded feed matches the reference.
    ggml_tensor * valid_in[4]   = {};
    ggml_tensor * out           = nullptr;  // [d_model, chunk, 1]
};

struct ZapformerFrontendWeights;

// `swish` selects the Multilingual-v2 activations (SwishR after the three
// convs, SwishL in the ConvNeXt block) instead of SiLU.
ZapStreamFrontend build_zapformer_stream_frontend(ggml_context *                   ctx,
                                                  const ZapformerFrontendWeights & fe,
                                                  int64_t                          n_mels,
                                                  int64_t                          chunk,
                                                  bool                             direct_conv,
                                                  bool                             swish = false);

// Per-layer streaming caches. `query`/`value` hold the last left/ds frames of
// the attention history, `mean` the same slice of the conv input, `conv` the
// depthwise conv's past taps. Inputs are filled before compute; outputs carry
// the same shapes and feed the next call. `conv_*` are null for a layer
// without a conv module or with a context-free kernel (kernel 1).
struct ZapStreamLayerIO {
    ggml_tensor * query_in  = nullptr;
    ggml_tensor * value_in  = nullptr;
    ggml_tensor * mean_in   = nullptr;
    ggml_tensor * conv_in   = nullptr;
    ggml_tensor * query_out = nullptr;
    ggml_tensor * value_out = nullptr;
    ggml_tensor * mean_out  = nullptr;
    ggml_tensor * conv_out  = nullptr;
};

// Per-stage streaming inputs: the band mask [n_keys, T_s], the RoPE rotations
// for the history positions [qdim, qdim, n_keys], and the valid-frame mask
// [1, T_s].
struct ZapStreamStageIO {
    int64_t       T_s       = 0;
    int64_t       n_keys    = 0;
    ggml_tensor * attn_mask = nullptr;
    ggml_tensor * rope      = nullptr;
    ggml_tensor * valid     = nullptr;
};

// Streaming encoder over one feed of `chunk` frontend frames: the frontend
// plus every stage, wired with per-layer caches. `valid_in` is [1, chunk]
// (1 real / 0 padding), shared by the stages; frames past the valid count must
// be zero in the mel input too, because the conv mean would spread a NaN.
// Caches must be zeroed before the first feed: the band mask's all-masked
// fallback keeps a padded query finite, which assumes finite cached values.
//
// Multilingual-v2 graphs (hp.zap_swish, language conditioning) use the same
// activations as the offline graph (SwishR / SwishL instead of SiLU), apply
// FiLM after every layer that carries film weights (before the stage bypass)
// and the late language fusion after the final RmsNorm. `language_in` is the
// [language_dim] embedding, constant for the whole stream; null for models
// without language conditioning.
struct ZapStreamEncoder {
    ZapStreamFrontend             frontend;
    ggml_tensor *                 valid_in    = nullptr;
    ggml_tensor *                 language_in = nullptr;
    std::vector<ZapStreamStageIO> stages;
    std::vector<ZapStreamLayerIO> layers;         // in encoder layer order
    ggml_tensor *                 out = nullptr;  // [d_model, chunk, 1]
    // Debug taps (not graph outputs unless the caller marks them): each
    // layer's RmsNorm output before FiLM ([dim, T_s]), the FiLM output of
    // conditioned layers (null otherwise) and the out_norm output before the
    // late fusion. Mirror the reference hooks layer.norm, language_film and
    // encoder.out_norm.
    std::vector<ggml_tensor *>    layer_norm_taps;
    std::vector<ggml_tensor *>    film_taps;
    ggml_tensor *                 out_norm_tap = nullptr;
};

ZapStreamEncoder build_zapformer_stream_encoder(ggml_context *        ctx,
                                                const GigaamWeights & w,
                                                const GigaamHParams & hp,
                                                int64_t               chunk,
                                                StreamContext         geom,
                                                bool                  direct_conv);

// Fill `rope` (ne=[qdim, qdim, count]) with the rotations for positions
// first, first + step, ... in *stage* frames, clamped at 0 as the reference
// does. The offline table and the streaming history both use step=1; a stage
// with downsampling d asks for first = position/d - cache_len.
void fill_zapformer_stream_rope(ggml_tensor * rope, const GigaamHParams & hp, int64_t first, int64_t step);

}  // namespace transcribe::gigaam
