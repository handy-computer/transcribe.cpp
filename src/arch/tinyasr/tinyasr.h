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

#include <memory>

struct ggml_cgraph;

namespace transcribe::tinyasr {

void apply_family_invariants(transcribe_model & model);

struct TinyASRModel final : transcribe_model {
    Tokenizer                  tok;
    Weights                    weights;
    ggml_context *             ctx_meta = nullptr;
    BackendPlan                plan;
    load_common::WeightStorage storage;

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
};

struct StreamState {
    EncoderGraph         graph;
    EncoderState         encoder;
    DecoderState         decoder;
    float                stem[k_subsample_cache] = {};
    std::vector<float>   pcm;
    std::vector<float>   mel;
    std::vector<int32_t> ids;
    int                  language = 0;
    int64_t              chunks   = 0;
    int64_t              received = 0;
};

struct TinyASRSession final : transcribe_session {
    std::unique_ptr<StreamState> stream;

    void on_scratch_released() noexcept override { stream.reset(); }
};

int               language_index(const char * language);
transcribe_status compute_graph(transcribe_session & s, const EncoderGraph & g);
transcribe_status build_graph(transcribe_session &          s,
                              EncoderGraph &                g,
                              int                           frames,
                              int                           language,
                              std::vector<ggml_backend_t> & backends,
                              bool                          streaming);
void populate(transcribe_session & s, const Tokenizer & tok, const std::vector<int32_t> & ids, int64_t n_samples);
transcribe_status stream_begin(transcribe_session *, const transcribe_run_params *, const transcribe_stream_params *);
transcribe_status stream_feed(transcribe_session *, const float *, int, transcribe_stream_update *);
transcribe_status stream_finalize(transcribe_session *, transcribe_stream_update *);
void              stream_reset(transcribe_session *);

}  // namespace transcribe::tinyasr
