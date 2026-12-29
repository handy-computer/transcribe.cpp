#include "weights.h"

#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-tokenizer.h"
#include "transcribe-weights-util.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace transcribe::tinyasr {

static transcribe_status bad_key(const char * key) {
    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: missing or incompatible metadata: %s", key);
    return TRANSCRIBE_ERR_GGUF;
}

transcribe_status read_header(const gguf_context * gguf, Tokenizer & tok) {
    if (!gguf) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    // The language index selects both an embedding row and a vocabulary range.
    std::vector<std::string> languages;
    if (read_string_array_kv(gguf, "general.languages", languages) != KvResult::Ok ||
        languages != std::vector<std::string>{ "en", "ru", "uk" }) {
        return bad_key("general.languages");
    }
    constexpr std::pair<const char *, const char *> strings[] = {
        { "stt.variant",            "tinyasr-en-ru-uk" },
        { "stt.frontend.window",    "povey"            },
        { "stt.frontend.normalize", "none"             },
        { "tokenizer.ggml.model",   "bpe"              },
    };
    for (const auto & [key, expected] : strings) {
        std::string value;
        if (read_string_kv(gguf, key, value) != KvResult::Ok || value != expected) {
            return bad_key(key);
        }
    }
    constexpr std::pair<const char *, uint32_t> integers[] = {
        { "stt.frontend.sample_rate",   16000          },
        { "stt.frontend.num_mels",      80             },
        { "stt.frontend.hop_length",    160            },
        { "stt.frontend.n_fft",         512            },
        { "stt.frontend.win_length",    400            },
        { "stt.tinyasr.shared",         32             },
        { "stt.tinyasr.lang_size",      1024           },
        { "stt.tinyasr.vocab",          k_vocab        },
        { "stt.tinyasr.decoder_dim",    512            },
        { "stt.tinyasr.joiner_dim",     512            },
        { "stt.tinyasr.context",        2              },
        { "stt.tinyasr.left_context",   k_left_context },
        { "stt.tinyasr.chunk",          k_chunk        },
        { "stt.tinyasr.pos_dim",        48             },
        { "stt.tinyasr.query_head_dim", 32             },
        { "stt.tinyasr.value_head_dim", 12             },
        { "stt.tinyasr.pos_head_dim",   4              },
    };
    for (const auto & [key, expected] : integers) {
        uint32_t value;
        if (read_uint32_kv(gguf, key, value) != KvResult::Ok || value != expected) {
            return bad_key(key);
        }
    }
    float value;
    if (read_float32_kv(gguf, "stt.frontend.pre_emphasis", value) != KvResult::Ok || value != 0.97f) {
        return bad_key("stt.frontend.pre_emphasis");
    }
    if (read_float32_kv(gguf, "stt.frontend.dither", value) != KvResult::Ok || value != 0.0f) {
        return bad_key("stt.frontend.dither");
    }
    constexpr std::pair<const char *, int Stage::*> stacks[] = {
        { "stt.tinyasr.encoder_dim",         &Stage::dim    },
        { "stt.tinyasr.num_encoder_layers",  &Stage::layers },
        { "stt.tinyasr.downsampling_factor", &Stage::factor },
        { "stt.tinyasr.num_heads",           &Stage::heads  },
        { "stt.tinyasr.feedforward_dim",     &Stage::ff     },
        { "stt.tinyasr.cnn_module_kernel",   &Stage::kernel },
    };
    for (const auto & [key, field] : stacks) {
        std::vector<int32_t> values;
        if (read_int32_array_kv(gguf, key, values) != KvResult::Ok || values.size() != k_stage_count) {
            return bad_key(key);
        }
        for (int i = 0; i < k_stage_count; ++i) {
            if (values[i] != k_stages[i].*field) {
                return bad_key(key);
            }
        }
    }
    if (const auto st = tok.load(gguf); st != TRANSCRIBE_OK) {
        return st;
    }
    if (tok.n_tokens() != k_vocab || tok.blank_id() != 0 || tok.bos_id() != 1 || tok.eos_id() != 1 ||
        tok.unk_id() != 2 || tok.token(0) != "<blk>" || tok.token(1) != "<sos/eos>" || tok.token(2) != "<unk>" ||
        tok.token(3) != "\xe2\x96\x81" || tok.token(12) != "\"") {
        return bad_key("tokenizer.ggml.tokens");
    }
    return TRANSCRIBE_OK;
}

// The CPU predictor and joiner operate on host floats. Expand only their
// non-F32 tensors once, without changing the read-only GGUF mapping.
transcribe_status Weights::prepare_decoder() {
    decoder_f32.clear();
    for (const auto & [name, t] : tensors) {
        if (name.rfind("decoder.", 0) != 0 && name.rfind("joiner.", 0) != 0) {
            continue;
        }
        if (!t->data || !ggml_is_contiguous(t)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        if (t->type == GGML_TYPE_F32) {
            continue;
        }
        const auto * traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: cannot convert %s to F32", name.c_str());
            return TRANSCRIBE_ERR_GGUF;
        }
        const int64_t count = ggml_nelements(t);
        auto &        data  = decoder_f32[name];
        data.resize(static_cast<size_t>(count));
        traits->to_float(t->data, data.data(), count);
    }
    return TRANSCRIBE_OK;
}

const float * Weights::host(const std::string & name) const {
    const ggml_tensor * t = get(name);
    return t->type == GGML_TYPE_F32 ? static_cast<const float *>(t->data) : decoder_f32.at(name).data();
}

// Shapes are in ggml order (innermost first).
#define GET_WEIGHT(key, types, ...)                                                                                   \
    do {                                                                                                              \
        const std::string name = (key);                                                                               \
        ggml_tensor * t = transcribe::weights::find_tensor(ctx, name.c_str(), { types }, { __VA_ARGS__ }, "tinyasr"); \
        if (!t) {                                                                                                     \
            return TRANSCRIBE_ERR_GGUF;                                                                               \
        }                                                                                                             \
        weights.tensors.emplace(name, t);                                                                             \
    } while (0)

#define GET_F32(key, ...)  GET_WEIGHT(key, GGML_TYPE_F32, __VA_ARGS__)
#define GET_CONV(key, ...) GET_WEIGHT(key, TRANSCRIBE_QUANT_CONV_TYPES, __VA_ARGS__)
#define GET_LIN(key, ...)  GET_WEIGHT(key, TRANSCRIBE_QUANT_LINEAR_TYPES, __VA_ARGS__)
#define GET_LINEAR(prefix, in, out)         \
    do {                                    \
        const std::string path = (prefix);  \
        GET_LIN(path + ".weight", in, out); \
        GET_F32(path + ".bias", out);       \
    } while (0)

transcribe_status build_weights(ggml_context * ctx, Weights & weights) {
    if (!ctx) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    weights.tensors.clear();
    GET_CONV("encoder_embed.conv.0.weight", 3, 3, 1, 8);
    GET_F32("encoder_embed.conv.0.bias", 8);
    GET_CONV("encoder_embed.conv.4.weight", 3, 3, 8, 32);
    GET_F32("encoder_embed.conv.4.bias", 32);
    GET_CONV("encoder_embed.conv.7.weight", 3, 3, 32, 128);
    GET_F32("encoder_embed.conv.7.bias", 128);
    GET_CONV("encoder_embed.convnext.depthwise_conv.weight", 7, 7, 1, 128);
    GET_F32("encoder_embed.convnext.depthwise_conv.bias", 128);
    GET_CONV("encoder_embed.convnext.pointwise_conv1.weight", 1, 1, 128, 384);
    GET_F32("encoder_embed.convnext.pointwise_conv1.bias", 384);
    GET_CONV("encoder_embed.convnext.pointwise_conv2.weight", 1, 1, 384, 128);
    GET_F32("encoder_embed.convnext.pointwise_conv2.bias", 128);
    GET_LINEAR("encoder_embed.out", 19 * 128, 192);
    GET_F32("encoder_embed.out_norm.bias", 192);
    GET_F32("encoder_embed.out_norm.log_scale", 1);
    GET_F32("lang_embed.weight", 192, 16);

    for (int i = 0; i < k_stage_count; ++i) {
        const Stage &     stage = k_stages[i];
        const int         c     = stage.dim;
        const int         h     = stage.heads;
        const int         k     = stage.kernel;
        const std::string stack = "enc." + std::to_string(i) + ".";
        if (stage.factor > 1) {
            GET_F32(stack + "downsample.bias", stage.factor);
            GET_F32(stack + "out_combiner.bypass_scale", c);
        }
        for (int j = 0; j < stage.layers; ++j) {
            const std::string layer = stack + std::to_string(j) + ".";
            GET_F32(layer + "bypass.bypass_scale", c);
            GET_F32(layer + "bypass_mid.bypass_scale", c);
            GET_F32(layer + "bypass_scale", c);
            GET_F32(layer + "norm.bias", c);
            GET_F32(layer + "norm.log_scale", 1);
            GET_LINEAR(layer + "attn.in_proj", c, h * (32 + 32 + 4));
            GET_LIN(layer + "attn.linear_pos.weight", 48, h * 4);
            GET_LINEAR(layer + "nlin.in_proj", c, 3 * (3 * c / 4));
            GET_LINEAR(layer + "nlin.out_proj", 3 * c / 4, c);
            for (int n = 1; n <= 3; ++n) {
                const std::string ff    = layer + "ff" + std::to_string(n);
                const int         width = stage.ff * (n + 2) / 4;
                GET_LINEAR(ff + ".in_proj", c, width);
                GET_LINEAR(ff + ".out_proj", width, c);
            }
            for (int n = 1; n <= 2; ++n) {
                const std::string sa = layer + "sa" + std::to_string(n);
                GET_LINEAR(sa + ".in_proj", c, h * 12);
                GET_LINEAR(sa + ".out_proj", h * 12, c);
                const std::string conv = layer + "conv" + std::to_string(n);
                GET_LINEAR(conv + ".in_proj", c, 2 * c);
                GET_LINEAR(conv + ".out_proj", c, c);
                GET_CONV(conv + ".dw.causal_conv.weight", k / 2 + 1, 1, c);
                GET_F32(conv + ".dw.causal_conv.bias", c);
                GET_CONV(conv + ".dw.chunkwise_conv.weight", k, 1, c);
                GET_F32(conv + ".dw.chunkwise_conv.bias", c);
                GET_F32(conv + ".dw.chunkwise_conv_scale", k, c, 2);
            }
        }
    }
    GET_F32("enc.downsample_output.bias", 2);

    GET_LIN("decoder.embedding.weight", 512, k_vocab);
    GET_CONV("decoder.conv.weight", 2, 4, 512);
    GET_LIN("decoder.lstm.weight_ih_l0", 512, 2048);
    GET_LIN("decoder.lstm.weight_hh_l0", 512, 2048);
    GET_F32("decoder.lstm.bias_ih_l0", 2048);
    GET_F32("decoder.lstm.bias_hh_l0", 2048);
    GET_F32("decoder.lstm_gate_m.g", 1);
    GET_LIN("decoder.lstm_proj.weight", 512, 512);
    GET_LINEAR("joiner.encoder_proj", 512, 512);
    GET_LINEAR("joiner.decoder_proj", 512, 512);
    GET_LINEAR("joiner.output_linear", 512, k_vocab);
    GET_LINEAR("joiner.duration_linear", 512, 5);
    return TRANSCRIBE_OK;
}

#undef GET_LINEAR
#undef GET_LIN
#undef GET_CONV
#undef GET_F32
#undef GET_WEIGHT

}  // namespace transcribe::tinyasr
