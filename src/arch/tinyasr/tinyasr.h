#pragma once

#include "decoder.h"
#include "encoder.h"
#include "frontend.h"
#include "transcribe-backend.h"
#include "transcribe-load-common.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"
#include "weights.h"
#include "zap_decoder.h"
#include "zap_encoder.h"
#include "zap_meta.h"

#include <memory>

struct ggml_cgraph;

namespace transcribe::tinyasr {

// Offline inputs up to this length (35 s, 1750 subsampled frames) use the
// full-context graph directly; longer inputs are cut at pauses into pieces of
// at most 30 s and decoded with that same full-context graph.
constexpr int k_full_context_max_ms      = 35000;
constexpr int k_long_form_max_segment_ms = 30000;
// Streaming keeps one encoder/decoder state per segment. Once the current
// segment is at least k_stream_min_segment_ms long, the next pause ends it;
// without a pause it is cut at k_stream_max_segment_ms. Sessions shorter than
// the minimum never reset and match the unsegmented streaming path exactly.
constexpr int k_stream_min_segment_ms    = 20000;
constexpr int k_stream_max_segment_ms    = 30000;

void apply_family_invariants(transcribe_model & model);

struct TinyASRModel final : transcribe_model {
    Config                     config;
    Tokenizer                  tok;
    Weights                    weights;
    ggml_context *             ctx_meta = nullptr;
    BackendPlan                plan;
    load_common::WeightStorage storage;
    bool                       is_zap = false;
    ZapConfig                  zap_cfg;
    ZapHostWeights             zap_host;

    ~TinyASRModel() override;

    const Tokenizer * tokenizer() const override { return &tok; }
};

struct EncoderGraph {
    ggml_cgraph *  graph    = nullptr;
    ggml_tensor *  input    = nullptr;
    ggml_tensor *  features = nullptr;
    ggml_tensor *  output   = nullptr;
    EncoderInputs  inputs;
    SubsampleCache stem;
    ZapFullGraph   zap;
    ZapStreamGraph zap_stream;
    bool           is_zap = false;
};

// Energy-based pause detector for long-form streaming segmentation. A
// 200 ms window is quiet when its mean energy is at most k_pause_ratio of the
// loudest 200 ms window in the preceding 2 s AND at most k_pause_floor_mult
// times the quietest window of the preceding 10 s. The relative test is
// level-independent; the floor test rejects quiet syllables for which the
// "loud" reference had itself decayed. A pause fires once the quiet condition
// has held for k_det_run_blocks, while the recording is still silent, so both
// segments get silence at the boundary. Block energies live in a ring of the
// last 16 s.
struct SegmentDetector {
    float   blk_sum      = 0.0f;
    int     blk_fill     = 0;
    float   blocks[1600] = {};
    int64_t n_blocks     = 0;
    int     quiet_blocks = 0;
};

struct StreamState {
    EncoderGraph              graph;
    EncoderState              encoder;
    DecoderState              decoder;
    ZapStreamState            zap;
    ZapDecodeState            zap_decoder;
    float                     stem[k_subsample_cache] = {};
    std::vector<float>        pcm;
    std::vector<float>        mel;
    std::vector<float>        encoded;
    std::vector<int32_t>      ids;
    std::vector<TokenTime>    times;  // parallel to ids
    transcribe_timestamp_kind timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
    int                       language   = 0;
    int64_t                   chunks     = 0;
    int64_t                   received   = 0;
    bool                      zap_final  = false;

    // Absolute sample offset of the start of the current streaming segment
    // and the detector block index at that point.
    int64_t         committed_base = 0;
    int64_t         seg_received   = 0;
    int64_t         seg_block      = 0;
    SegmentDetector detector;
};

struct TinyASRSession final : transcribe_session {
    std::unique_ptr<StreamState> stream;

    void on_scratch_released() noexcept override { stream.reset(); }
};

int                       language_index(const transcribe_model & model, const char * language);
// Encoder output on the host: in place for host buffers, else copied into `copy`.
const float *             read_output(const ggml_tensor * output, std::vector<float> & copy);
transcribe_status         compute_graph(transcribe_session & s, const EncoderGraph & g);
// Offline long-form decode: split at pauses into <=30 s pieces, decode each
// with the full-context graph, concatenate token ids and render once.
transcribe_status         run_long_offline(transcribe_session &      s,
                                           const float *             pcm,
                                           int                       n_samples,
                                           const char *              language,
                                           transcribe_timestamp_kind kind);
transcribe_status         build_graph(transcribe_session &          s,
                                      EncoderGraph &                g,
                                      int                           frames,
                                      int                           language,
                                      std::vector<ggml_backend_t> & backends,
                                      bool                          streaming);
// Rebuild the result rows from all ids decoded so far; times is parallel to ids
// and n_samples is the audio the result covers. Words are built for WORD and
// TOKEN, token times set for TOKEN only. NONE has no times but the segment end.
void                      populate(transcribe_session &           s,
                                   const Tokenizer &              tok,
                                   const std::vector<int32_t> &   ids,
                                   const std::vector<TokenTime> & times,
                                   int64_t                        n_samples,
                                   transcribe_timestamp_kind      kind);
// The granularity a request resolves to (AUTO is the finest: TOKEN).
transcribe_timestamp_kind resolve_timestamps(const transcribe_run_params * params);
// Offline long-form cut points (sample offsets, excluding 0 and n_samples).
std::vector<int>          long_form_cut_points(const float * pcm, int n_samples);
transcribe_status stream_begin(transcribe_session *, const transcribe_run_params *, const transcribe_stream_params *);
transcribe_status stream_feed(transcribe_session *, const float *, int, transcribe_stream_update *);
transcribe_status stream_finalize(transcribe_session *, transcribe_stream_update *);
void              stream_reset(transcribe_session *);

}  // namespace transcribe::tinyasr
