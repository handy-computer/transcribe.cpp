#pragma once

#include "transcribe.h"
#include "zap_meta.h"

#include <string>
#include <unordered_map>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct gguf_context;

namespace transcribe {
class Tokenizer;
}

namespace transcribe::tinyasr {

// Per-stack Zipformer v9a geometry, read from stt.tinyasr.* metadata.
struct Stage {
    int dim            = 0;
    int layers         = 0;
    int factor         = 1;
    int heads          = 0;
    int query_head_dim = 0;
    int value_head_dim = 0;
    int pos_head_dim   = 0;
    int ff             = 0;
    int kernel         = 0;
};

struct Config {
    std::string              arch;
    int                      n_stacks           = 0;
    int                      shared             = 0;
    int                      lang_size          = 0;
    int                      n_langs            = 0;
    int                      vocab              = 0;
    int                      runtime_vocab      = 0;
    int                      dead_vocab         = 0;
    int                      active_lang_blocks = 0;
    int                      en_row             = -1;
    int                      decoder_dim        = 0;
    int                      joiner_dim         = 0;
    int                      context            = 0;
    int                      left_context       = 0;
    int                      chunk              = 0;
    int                      pos_dim            = 0;
    int                      blank              = 0;
    int                      encoder_width      = 0;
    std::vector<Stage>       stages;
    std::vector<std::string> languages;
};

// Upstream Zipformer v9a packs have five TDT duration bins and nn.Embedding(16, ...)
// language rows; packs with at most 12 languages index the first rows.
constexpr int k_durations = 5;
constexpr int k_lang_rows = 16;

struct Weights {
    Config config;

    // Borrowed from ctx_meta. All tensors are validated before backend allocation.
    std::unordered_map<std::string, ggml_tensor *> tensors;

    ggml_tensor * get(const std::string & name) const { return tensors.at(name); }

    bool has(const std::string & name) const { return tensors.find(name) != tensors.end(); }

    transcribe_status prepare_decoder();
    const float *     host(const std::string & name) const;

  private:
    std::unordered_map<std::string, std::vector<float>> decoder_f32;
};

transcribe_status read_header(const gguf_context * gguf,
                              Tokenizer &          tok,
                              Config &             config,
                              ZapConfig *          zap_cfg = nullptr);
transcribe_status build_weights(ggml_context * ctx, Weights & weights);
transcribe_status zap_bind_weights(ggml_context * ctx, Weights & weights, ZapConfig & cfg);

}  // namespace transcribe::tinyasr
