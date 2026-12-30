#pragma once

#include "transcribe.h"

#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;

namespace transcribe::tinyasr {

// Zapformer v10 c6 geometry is fixed per checkpoint config, but keep every
// field metadata-driven so all 26 packs share one runtime without hardcoded
// per-variant checks.
struct ZapStackCfg {
    int dim    = 0;
    int layers = 0;
    int ds     = 1;
    int heads  = 0;
    int qdim   = 0;
    int vdim   = 0;
    int pdim   = 0;
    int ff     = 0;
    int kernel = 0;
};

struct ZapConfig {
    int                      n_stacks           = 0;
    int                      out_ds             = 2;
    int                      left_context       = 128;
    int                      chunk              = 16;
    int                      context            = 6;
    int                      dec_conv2_k        = 4;
    int                      n_langs            = 0;
    int                      shared             = 0;
    int                      lang_size          = 0;
    int                      first_block_all    = 0;
    int                      vocab              = 0;
    int                      decoder_dim        = 512;
    int                      joiner_dim         = 512;
    int                      blank              = 0;
    int                      causal             = 1;
    int                      embed_causal       = 0;  // canonical training default: symmetric ConvNeXt padding
    int                      proj_raw           = 1;  // 1: raw proj.weight needs OrthogonalLinear scaling
    int                      active_lang_blocks = 0;
    int                      num_freqs          = 64;
    std::vector<std::string> own;  // stt.tinyasr.own.<row>, row-indexed; empty if absent
    std::vector<ZapStackCfg> stacks;
};

bool zap_is_arch(const gguf_context * gguf);

// Parse stt.tinyasr.* KVs for a zapformer GGUF. The Tokenizer is loaded by the
// caller because both architectures share tokenizer.ggml.* keys.
transcribe_status zap_read_config(const gguf_context * gguf, ZapConfig & cfg);

}  // namespace transcribe::tinyasr
