// arch/tinyasr/tinyasr.h - TinyASR (audio.cpp GGUF) internal types.
//
// TinyASR packs a 63M-parameter Zipformer2 TDT encoder, a two-token
// stateless predictor, and a joiner into a GGUF whose general.architecture
// is "audiocpp". Config and vocabulary are embedded JSON files rather than
// GGUF KVs; this family reads them directly.
//
// Ported from audio.cpp's TinyASR implementation
// (https://github.com/0xShug0/audio.cpp, Copyright 2026 ShugoAI LLC,
// Apache-2.0). The upstream TinyASR sources were also consulted while
// porting; this is not a clean-room implementation.

#pragma once

#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-kaldi-fbank.h"
#include "transcribe-load-common.h"
#include "transcribe-model.h"
#include "transcribe-session.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_backend_sched;
typedef struct ggml_backend_sched * ggml_backend_sched_t;

namespace transcribe::tinyasr {

constexpr int32_t kSampleRate               = 16000;
constexpr int32_t kMels                     = 80;
// The encoder's attention cost grows quadratically with length. One 30 s
// window keeps long recordings bounded; callers split longer audio at a
// quiet point.
constexpr int32_t kMaxAudioMs               = 30000;
constexpr int32_t kMaxAudioSamples          = kMaxAudioMs * kSampleRate / 1000;
// Streaming geometry from the TinyASR runtime config (50 Hz encoder frames).
constexpr int32_t kDefaultChunkFrames       = 16;
constexpr int32_t kDefaultLeftContextFrames = 128;

struct TinyAsrHParams {
    std::vector<std::string> languages;
    std::vector<std::string> language_own;
    int32_t                  vocab_size                 = 0;
    int32_t                  shared_tokens              = 0;
    int32_t                  tokens_per_language        = 0;
    int32_t                  blank_id                   = 0;
    int32_t                  context_size               = 2;
    int32_t                  decoder_dim                = 0;
    int32_t                  joiner_dim                 = 0;
    int32_t                  pos_dim                    = 0;
    bool                     zapformer                  = false;
    int32_t                  chunk                      = kDefaultChunkFrames;
    int32_t                  left_context               = kDefaultLeftContextFrames;
    int32_t                  output_downsampling_factor = 2;
    int32_t                  dec_conv2_k                = 0;
    bool                     first_block_all            = true;
    std::vector<int32_t>     num_encoder_layers;
    std::vector<int32_t>     downsampling_factors;
    std::vector<int32_t>     encoder_dims;
    std::vector<int32_t>     num_heads;
    std::vector<int32_t>     query_head_dims;
    std::vector<int32_t>     value_head_dims;
    std::vector<int32_t>     pos_head_dims;
    std::vector<int32_t>     cnn_module_kernels;

    int32_t encoder_dim() const {
        int32_t result = 0;
        for (const int32_t value : encoder_dims) {
            if (value > result) {
                result = value;
            }
        }
        return result;
    }
};

struct TinyAsrHostDecoder {
    std::vector<float> embedding;       // [vocab, decoder_dim]
    std::vector<float> context_kernel;  // [decoder_dim, width, 2]
    std::vector<float> decoder_proj_w;  // [joiner_dim, decoder_dim]
    std::vector<float> decoder_proj_b;  // [joiner_dim]
    std::vector<float> joiner_w;        // [vocab, joiner_dim]
    std::vector<float> joiner_b;        // [vocab]
    // Optional branches present in the larger packs.
    bool               has_lstm = false;
    std::vector<float> lstm_w_ih;  // [4*decoder_dim, decoder_dim]
    std::vector<float> lstm_w_hh;  // [4*decoder_dim, decoder_dim]
    std::vector<float> lstm_b_ih;  // [4*decoder_dim]
    std::vector<float> lstm_b_hh;  // [4*decoder_dim]
    std::vector<float> lstm_proj;  // [decoder_dim, decoder_dim]
    float              lstm_gate_m  = 0.0f;
    bool               has_duration = false;
    std::vector<float> duration_w;  // [5, joiner_dim]
    std::vector<float> duration_b;  // [5]
    bool               has_lang_dec = false;
    std::vector<float> lang_dec;    // [languages, decoder_dim]
    // Zapformer's two-stage recurrent predictor convolution.
    bool               has_conv2 = false;
    int32_t            conv2_k   = 0;
    std::vector<float> conv2_dw_w;   // [decoder_dim, conv2_k]
    std::vector<float> conv2_dw_b;   // [decoder_dim]
    std::vector<float> conv2_in_w;   // [decoder_dim, decoder_dim]
    std::vector<float> conv2_in_b;   // [decoder_dim]
    std::vector<float> conv2_out_w;  // [decoder_dim, decoder_dim/2]
    float              conv2_gate = 0.0f;
};

struct TinyAsrSession;
struct TinyAsrStreamDecoder;
struct TinyAsrStreamEncoder;

struct TinyAsrBatchWorker {
    transcribe_model * model   = nullptr;
    TinyAsrSession *   session = nullptr;
};

struct TinyAsrModel final : public transcribe_model {
    TinyAsrHParams                         hp;
    ggml_context *                         ctx_meta = nullptr;
    transcribe::BackendPlan                plan;
    transcribe::load_common::WeightStorage weight_storage;
    std::string                            source_path;

    // Small constants kept on the host because the graph builder needs them
    // (or the decoder is simpler on the host): linear_pos weights, log_scale,
    // chunkwise_conv_scale, downsample logits, language embeddings.
    std::map<std::string, std::vector<float>> host;

    std::vector<std::string> token_piece;          // per id, "<...>" stripped
    std::vector<std::string> token_raw;            // original token strings
    std::vector<uint8_t>     banned;               // end-of-utterance token (id 12), not text
    std::vector<float>       language_embeddings;  // [language, encoder_dim]

    TinyAsrHostDecoder decoder;

    // 80-bin Lhotse/Povey log-mel fbank.
    std::unique_ptr<transcribe::KaldiFbankFrontend> frontend;

    TinyAsrModel() = default;
    ~TinyAsrModel() override;

    // Accept every code find_tinyasr_language() resolves.
    bool accepts_language(const char * lang) const override;
};

struct TinyAsrConstant {
    ggml_tensor *      tensor = nullptr;
    std::vector<float> values;
};

struct TinyAsrStreamState {
    std::vector<float>        pcm;               // recent audio; full stream until the offline cap
    int64_t                   pcm_base = 0;      // global sample index of pcm[0]
    std::vector<float>        feats;             // ready fbank frames, time-major [frames, 80]
    int64_t                   feat_base    = 0;  // global index of feats[0]
    int32_t                   n_feat_ready = 0;
    int64_t                   chunks       = 0;
    int64_t                   received     = 0;
    std::vector<int32_t>      ids;
    std::vector<int32_t>      token_frames;
    TinyAsrStreamDecoder *    decoder    = nullptr;
    TinyAsrStreamEncoder *    encoder    = nullptr;
    int32_t                   language   = 0;
    transcribe_timestamp_kind timestamps = TRANSCRIBE_TIMESTAMPS_AUTO;
};

struct TinyAsrSession final : public transcribe_session {
    TinyAsrStreamState *            stream = nullptr;
    std::vector<float>              mel;            // [frames, kMels] time-major
    std::vector<TinyAsrConstant>    constants;
    std::vector<float>              enc_projected;  // [frames, joiner_dim]
    int32_t                         enc_frames = 0;
    ggml_tensor *                   lang_in    = nullptr;
    std::vector<TinyAsrBatchWorker> batch_workers;
    uint64_t                        batch_source_size  = 0;
    int64_t                         batch_source_mtime = 0;
    bool                            batch_source_stale = false;

    TinyAsrSession() = default;
    ~TinyAsrSession() override;
};

// Loader helpers (weights.cpp).
transcribe_status read_tinyasr_header(const gguf_context *       gguf,
                                      TinyAsrHParams &           hp,
                                      std::vector<std::string> & token_raw,
                                      std::vector<std::string> & token_piece,
                                      std::vector<uint8_t> &     banned,
                                      std::string &              variant);
transcribe_status fill_tinyasr_host(TinyAsrModel & model);
void              apply_tinyasr_invariants(transcribe_model & model);

// Index of the pack language for a requested code, or -1. Case and '-' / '_'
// do not matter. An unlisted region falls back to the plain language (es-AR ->
// es), and a plain code picks the first listed variant (uz -> uz-Latn).
int32_t find_tinyasr_language(const std::vector<std::string> & languages, const char * wanted);

// Encoder (encoder.cpp / zapformer.cpp).
transcribe_status run_tinyasr_encoder(TinyAsrSession & session,
                                      TinyAsrModel &   model,
                                      const float *    mel,
                                      int              n_frames,
                                      int32_t          language);
transcribe_status run_tinyasr_zapformer_encoder(TinyAsrSession & session,
                                                TinyAsrModel &   model,
                                                const float *    mel,
                                                int              n_frames,
                                                int32_t          language);

// Fbank frames one streaming chunk reads: 2 * chunk new frames plus the
// subsampling and ConvNeXt lookahead.
inline int tinyasr_stream_window(const TinyAsrHParams & hp) {
    return 2 * hp.chunk + 13;
}

// One layer input carried from chunk to chunk. The graph reads `previous`,
// produces `next`, the rows the following chunk needs, and finally copies them
// over `previous`, which lives on the backend.
struct TinyAsrStreamCache {
    ggml_tensor * previous = nullptr;
    ggml_tensor * next     = nullptr;
};

// Per-stack input whose content depends on how much audio came before.
struct TinyAsrStreamPosition {
    enum class Kind {
        Mask,      // [left + frames], -inf on history from before the audio started
        Count,     // [frames], 1-based index of each frame since the start
        InvCount,  // reciprocal of Count
    };

    Kind          kind   = Kind::Mask;
    ggml_tensor * tensor = nullptr;
    int64_t       factor = 1;  // downsampling factor of the stack
};

// Chunkwise encoder graph: every layer sees hp.left_context past frames, and
// Zapformer's running sums, through caches instead of the whole clip.
struct TinyAsrStreamGraph {
    std::vector<TinyAsrStreamCache>    caches;
    std::vector<TinyAsrStreamPosition> positions;
    ggml_tensor *                      lang_in   = nullptr;
    ggml_tensor *                      projected = nullptr;

    ggml_tensor * position(ggml_context * ctx, TinyAsrStreamPosition::Kind kind, int64_t size, int64_t factor);
    // Register `previous` -> `next`; both start as zeros.
    void          carry(ggml_context * ctx, ggml_tensor * previous, ggml_tensor * next);
    // [channels, frames] -> [channels, rows + frames] with the last `rows`
    // frames of the previous chunks in front.
    ggml_tensor * prepend(ggml_context * ctx, ggml_tensor * x, int64_t rows);
    // ConvNeXt time context for a [width, frames + 3, channels] image: three
    // cached rows on the left, three lookahead rows on the right. Replaces
    // `residual` with the rows the unpadded convolution produces.
    ggml_tensor * convnext_context(ggml_context * ctx, ggml_tensor * x, ggml_tensor ** residual);
};

void build_zapformer_stream_graph(TinyAsrModel &                 model,
                                  std::vector<TinyAsrConstant> & constants,
                                  ggml_context *                 ctx,
                                  TinyAsrStreamGraph &           stream);

// Chunkwise encoder with cached history (encoder.cpp). `mel` holds
// tinyasr_stream_window() frames; the chunk's projected frames land in
// session.enc_projected.
transcribe_status tinyasr_stream_encoder_new(TinyAsrModel & model, int32_t language, TinyAsrStreamEncoder ** out);
transcribe_status tinyasr_stream_encoder_run(TinyAsrStreamEncoder & encoder,
                                             TinyAsrSession &       session,
                                             const TinyAsrModel &   model,
                                             const float *          mel);
void              tinyasr_stream_encoder_free(TinyAsrStreamEncoder * encoder);

// Decoder (decoder.cpp).
std::string token_text(const std::string & token);

struct DecodedResult {
    std::vector<int32_t> tokens;
    std::vector<int32_t> frames;
};

bool        decode_tinyasr(const TinyAsrModel &       model,
                           const std::vector<float> & projected,
                           int                        frames,
                           int32_t                    language,
                           int                        beams,
                           DecodedResult &            out,
                           std::string &              err);
std::string decode_tinyasr_text(const TinyAsrModel & model, const std::vector<int32_t> & tokens);

// Incremental greedy decoder state for streaming (decoder.cpp).
TinyAsrStreamDecoder * tinyasr_stream_decoder_new(const TinyAsrModel & model, int32_t language);
void                   tinyasr_stream_decoder_free(TinyAsrStreamDecoder * decoder);
bool                   tinyasr_stream_decoder_feed(TinyAsrStreamDecoder * decoder,
                                                   const float *          projected,
                                                   int                    frames,
                                                   int64_t                frame_offset,
                                                   std::vector<int32_t> & tokens,
                                                   std::vector<int32_t> & token_frames);

}  // namespace transcribe::tinyasr
