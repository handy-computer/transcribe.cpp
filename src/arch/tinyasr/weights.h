#pragma once

#include "transcribe.h"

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

// Fixed geometry of the en-ru-uk Zipformer v9a master checkpoint.
struct Stage {
    int dim;
    int layers;
    int factor;
    int heads;
    int ff;
    int kernel;
};

constexpr int   k_stage_count           = 6;
constexpr int   k_vocab                 = 3104;
constexpr int   k_chunk                 = 16;
constexpr int   k_left_context          = 128;
constexpr Stage k_stages[k_stage_count] = {
    { 192, 2, 1, 4, 512,  31 },
    { 256, 2, 2, 4, 768,  31 },
    { 384, 3, 4, 4, 1024, 15 },
    { 512, 3, 8, 8, 1536, 15 },
    { 384, 3, 4, 4, 1024, 15 },
    { 256, 2, 2, 4, 768,  31 },
};

struct Weights {
    // Borrowed from ctx_meta. All tensors are validated before backend allocation.
    std::unordered_map<std::string, ggml_tensor *> tensors;

    ggml_tensor * get(const std::string & name) const { return tensors.at(name); }

    transcribe_status prepare_decoder();
    const float *     host(const std::string & name) const;

  private:
    std::unordered_map<std::string, std::vector<float>> decoder_f32;
};

transcribe_status read_header(const gguf_context * gguf, Tokenizer & tok);
transcribe_status build_weights(ggml_context * ctx, Weights & weights);

}  // namespace transcribe::tinyasr
