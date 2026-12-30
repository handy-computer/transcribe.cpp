#pragma once

#include "weights.h"

#include <vector>

struct ggml_cgraph;
struct ggml_tensor;

namespace transcribe::tinyasr {

constexpr int k_zap_max_stacks = 16;

struct ZapStackInputs {
    ggml_tensor * basis = nullptr;  // [128, Trows] F32 input
    ggml_tensor * mask  = nullptr;  // [KV, T_q] F32 input, additive 0/-1000
    ggml_tensor * pos   = nullptr;  // [1, T_q] F32 input, frame counters
};

struct ZapEncoderInputs {
    ggml_tensor *  mel      = nullptr;  // [80, T_mel] F32
    ggml_tensor *  lang_ids = nullptr;  // [1] I32
    ZapStackInputs stacks[k_zap_max_stacks];
};

struct ZapEncoderDumps {
    ggml_tensor * subsample               = nullptr;
    ggml_tensor * stack[k_zap_max_stacks] = {};
    ggml_tensor * final                   = nullptr;
};

struct ZapFullGraph {
    ggml_cgraph *    graph = nullptr;
    ZapEncoderInputs inputs;
    ZapEncoderDumps  dumps;
    int              T_mel                     = 0;
    int              T_embed                   = 0;
    int              T_pad                     = 0;
    int              T_out                     = 0;
    int              T_stack[k_zap_max_stacks] = {};
    int              n_stacks                  = 0;
    int              lang                      = 0;
};

transcribe_status zap_build_full_graph(ggml_context *    ctx,
                                       const Weights &   w,
                                       const ZapConfig & cfg,
                                       int               T_mel,
                                       int               lang,
                                       ZapFullGraph &    g);

// Fill F32/I32 graph inputs (basis/mask/pos/lang) after scheduler allocation.
void zap_fill_full_inputs(const ZapFullGraph & g, const ZapConfig & cfg);

// Host helper: angular-frequency basis rows [Trows, 128] (row-major).
void zap_make_angular_basis(int seq_len, int left_context, std::vector<float> & out);

// ---------------------------------------------------------------------------
// Streaming graph (chunk = cfg.chunk at 50 Hz; non-causal frontend run on a
// sliding mel window of 2*chunk+19 frames per scripts/lib/tinyasr_reference.py)
// ---------------------------------------------------------------------------

struct ZapLayerStreamCache {
    std::vector<float> key;       // [qdim, L, heads]
    std::vector<float> value;     // [L, vdim, heads]
    std::vector<float> conv;      // [dim, kernel-1]
    float              norm_stats = 0.0f;
    std::vector<float> attn_sum;  // [heads*vdim]
    std::vector<float> conv_sum;  // [dim]
};

struct ZapStreamState {
    std::vector<int>                 layer_base;
    std::vector<int>                 layer_count;
    std::vector<ZapLayerStreamCache> layers;
    int                              chunk_index = 0;
};

struct ZapLayerCacheTensors {
    ggml_tensor * key_in       = nullptr;
    ggml_tensor * key_out      = nullptr;
    ggml_tensor * val_in       = nullptr;
    ggml_tensor * val_out      = nullptr;
    ggml_tensor * conv_in      = nullptr;
    ggml_tensor * conv_out     = nullptr;
    ggml_tensor * norm_in      = nullptr;
    ggml_tensor * norm_out     = nullptr;
    ggml_tensor * attn_sum_in  = nullptr;
    ggml_tensor * attn_sum_out = nullptr;
    ggml_tensor * conv_sum_in  = nullptr;
    ggml_tensor * conv_sum_out = nullptr;
};

struct ZapStreamStackInputs {
    ggml_tensor *                     basis = nullptr;
    ggml_tensor *                     mask  = nullptr;
    ggml_tensor *                     pos   = nullptr;
    std::vector<ZapLayerCacheTensors> layers;
};

struct ZapStreamGraph {
    ggml_cgraph *        graph     = nullptr;
    ggml_tensor *        mel       = nullptr;
    ggml_tensor *        lang_ids  = nullptr;
    ggml_tensor *        sel_first = nullptr;
    ggml_tensor *        sel_rest  = nullptr;
    ggml_tensor *        output    = nullptr;
    ZapStreamStackInputs stacks[k_zap_max_stacks];
    int                  n_stacks = 0;
    int                  chunk    = 0;
    int                  T_mel    = 0;
    bool                 first    = false;
};

void zap_stream_state_init(const Weights & w, const ZapConfig & cfg, ZapStreamState & st);

transcribe_status zap_build_stream_graph(ggml_context *    ctx,
                                         const Weights &   w,
                                         const ZapConfig & cfg,
                                         bool              first_chunk,
                                         ZapStreamGraph &  g);

void zap_fill_stream_inputs(const ZapStreamGraph & g,
                            const ZapConfig &      cfg,
                            const ZapStreamState & st,
                            const float *          mel,
                            int                    lang);

void zap_read_stream_outputs(const ZapStreamGraph & g, const ZapConfig & cfg, ZapStreamState & st);

}  // namespace transcribe::tinyasr
