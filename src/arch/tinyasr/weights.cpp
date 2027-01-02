#include "weights.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-tokenizer.h"
#include "transcribe-weights-util.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace transcribe::tinyasr {

static transcribe_status bad_key(const char * key) {
    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: missing or incompatible metadata: %s", key);
    return TRANSCRIBE_ERR_GGUF;
}

namespace {

bool read_uint32_status(const gguf_context * gguf, const char * key, uint32_t & out) {
    return read_uint32_kv(gguf, key, out) == KvResult::Ok;
}

bool read_nonneg_int(const gguf_context * gguf, const char * key, int & out) {
    uint32_t u = 0;
    if (read_uint32_kv(gguf, key, u) == KvResult::Ok) {
        if (u > static_cast<uint32_t>(INT_MAX)) {
            return false;
        }
        out = static_cast<int>(u);
        return true;
    }
    int32_t v = 0;
    if (read_int32_kv(gguf, key, v) == KvResult::Ok && v >= 0) {
        out = static_cast<int>(v);
        return true;
    }
    return false;
}

enum class IntRead { Ok, Absent, Bad };

IntRead read_optional_nonneg_int(const gguf_context * gguf, const char * key, int & out) {
    uint32_t   u  = 0;
    const auto ur = read_uint32_kv(gguf, key, u);
    if (ur == KvResult::Ok) {
        if (u > static_cast<uint32_t>(INT_MAX)) {
            return IntRead::Bad;
        }
        out = static_cast<int>(u);
        return IntRead::Ok;
    }
    int32_t    v  = 0;
    const auto vr = read_int32_kv(gguf, key, v);
    if (vr == KvResult::Ok) {
        if (v < 0) {
            return IntRead::Bad;
        }
        out = static_cast<int>(v);
        return IntRead::Ok;
    }
    if (ur == KvResult::BadType || vr == KvResult::BadType) {
        return IntRead::Bad;
    }
    return IntRead::Absent;
}

bool read_int_array(const gguf_context * gguf, const char * key, int n, std::vector<int> & out) {
    std::vector<int32_t> values;
    if (read_int32_array_kv(gguf, key, values) != KvResult::Ok || static_cast<int>(values.size()) != n) {
        return false;
    }
    out.assign(values.begin(), values.end());
    return true;
}

// Per-stack head dimensions are int32 arrays; a scalar sets the same value for
// every stack.
bool read_dim_array(const gguf_context * gguf, const char * key, int n, std::vector<int> & out) {
    std::vector<int32_t> values;
    const auto           result = read_int32_array_kv(gguf, key, values);
    if (result == KvResult::Ok) {
        if (static_cast<int>(values.size()) != n) {
            return false;
        }
        out.assign(values.begin(), values.end());
        return true;
    }
    int value = 0;
    if (read_nonneg_int(gguf, key, value)) {
        out.assign(static_cast<size_t>(n), value);
        return true;
    }
    return false;
}

bool valid_languages(const std::vector<std::string> & languages) {
    for (size_t i = 0; i < languages.size(); ++i) {
        if (languages[i].empty()) {
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (languages[i] == languages[j]) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

transcribe_status read_header(const gguf_context * gguf, Tokenizer & tok, Config & config, ZapConfig * zap_cfg) {
    if (!gguf) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    config = Config{};
    if (zap_cfg != nullptr) {
        if (auto st = zap_read_config(gguf, *zap_cfg); st != TRANSCRIBE_OK) {
            return st;
        }
        std::string variant;
        if (read_string_kv(gguf, "stt.variant", variant) != KvResult::Ok || variant.empty()) {
            return bad_key("stt.variant");
        }
        constexpr std::pair<const char *, const char *> strings[] = {
            { "stt.frontend.window",    "povey" },
            { "stt.frontend.normalize", "none"  },
            { "tokenizer.ggml.model",   "bpe"   },
        };
        for (const auto & [key, expected] : strings) {
            std::string value;
            if (read_string_kv(gguf, key, value) != KvResult::Ok || value != expected) {
                return bad_key(key);
            }
        }
        constexpr std::pair<const char *, uint32_t> frontend_ints[] = {
            { "stt.frontend.sample_rate", 16000 },
            { "stt.frontend.num_mels",    80    },
            { "stt.frontend.hop_length",  160   },
            { "stt.frontend.n_fft",       512   },
            { "stt.frontend.win_length",  400   },
        };
        for (const auto & [key, expected] : frontend_ints) {
            uint32_t value = 0;
            if (!read_uint32_status(gguf, key, value) || value != expected) {
                return bad_key(key);
            }
        }
        float value = 0.0f;
        if (read_float32_kv(gguf, "stt.frontend.pre_emphasis", value) != KvResult::Ok || value != 0.97f) {
            return bad_key("stt.frontend.pre_emphasis");
        }
        if (read_float32_kv(gguf, "stt.frontend.dither", value) != KvResult::Ok || value != 0.0f) {
            return bad_key("stt.frontend.dither");
        }
        std::vector<std::string> languages;
        if (read_string_array_kv(gguf, "general.languages", languages) != KvResult::Ok ||
            static_cast<int>(languages.size()) != zap_cfg->n_langs || !valid_languages(languages)) {
            return bad_key("general.languages");
        }
        if (tok.load(gguf) != TRANSCRIBE_OK) {
            return TRANSCRIBE_ERR_GGUF;
        }
        if (tok.n_tokens() != zap_cfg->vocab || tok.blank_id() != zap_cfg->blank || tok.bos_id() != 1 ||
            tok.eos_id() != 1 || tok.unk_id() != 2 || tok.token(0) != "<blk>" || tok.token(1) != "<sos/eos>" ||
            tok.token(2) != "<unk>" || tok.token(3) != "\xe2\x96\x81" || tok.token(12) != "\"") {
            return bad_key("tokenizer.ggml.tokens");
        }
        config.arch               = "zapformer";
        config.languages          = std::move(languages);
        config.n_langs            = zap_cfg->n_langs;
        config.shared             = zap_cfg->shared;
        config.lang_size          = zap_cfg->lang_size;
        config.vocab              = zap_cfg->vocab;
        config.active_lang_blocks = zap_cfg->active_lang_blocks;
        return TRANSCRIBE_OK;
    }

    std::string variant;
    if (read_string_kv(gguf, "stt.variant", variant) != KvResult::Ok || variant.empty()) {
        return bad_key("stt.variant");
    }
    if (read_string_kv(gguf, "stt.tinyasr.arch", config.arch) != KvResult::Ok || config.arch != "zipformer") {
        return bad_key("stt.tinyasr.arch");
    }

    constexpr std::pair<const char *, const char *> strings[] = {
        { "stt.frontend.window",    "povey" },
        { "stt.frontend.normalize", "none"  },
        { "tokenizer.ggml.model",   "bpe"   },
    };
    for (const auto & [key, expected] : strings) {
        std::string value;
        if (read_string_kv(gguf, key, value) != KvResult::Ok || value != expected) {
            return bad_key(key);
        }
    }

    constexpr std::pair<const char *, uint32_t> frontend_ints[] = {
        { "stt.frontend.sample_rate", 16000 },
        { "stt.frontend.num_mels",    80    },
        { "stt.frontend.hop_length",  160   },
        { "stt.frontend.n_fft",       512   },
        { "stt.frontend.win_length",  400   },
    };
    for (const auto & [key, expected] : frontend_ints) {
        uint32_t value = 0;
        if (!read_uint32_status(gguf, key, value) || value != expected) {
            return bad_key(key);
        }
    }
    float value = 0.0f;
    if (read_float32_kv(gguf, "stt.frontend.pre_emphasis", value) != KvResult::Ok || value != 0.97f) {
        return bad_key("stt.frontend.pre_emphasis");
    }
    if (read_float32_kv(gguf, "stt.frontend.dither", value) != KvResult::Ok || value != 0.0f) {
        return bad_key("stt.frontend.dither");
    }

    constexpr std::pair<const char *, int Config::*> scalars[] = {
        { "stt.tinyasr.n_stacks",     &Config::n_stacks     },
        { "stt.tinyasr.shared",       &Config::shared       },
        { "stt.tinyasr.lang_size",    &Config::lang_size    },
        { "stt.tinyasr.n_langs",      &Config::n_langs      },
        { "stt.tinyasr.vocab",        &Config::vocab        },
        { "stt.tinyasr.decoder_dim",  &Config::decoder_dim  },
        { "stt.tinyasr.joiner_dim",   &Config::joiner_dim   },
        { "stt.tinyasr.context",      &Config::context      },
        { "stt.tinyasr.left_context", &Config::left_context },
        { "stt.tinyasr.chunk",        &Config::chunk        },
        { "stt.tinyasr.pos_dim",      &Config::pos_dim      },
        { "stt.tinyasr.blank",        &Config::blank        },
    };
    for (const auto & [key, field] : scalars) {
        if (!read_nonneg_int(gguf, key, config.*field)) {
            return bad_key(key);
        }
    }

    if (config.shared != 32) {
        return bad_key("stt.tinyasr.shared");
    }
    if (config.n_stacks < 1 || config.n_stacks > 16) {
        return bad_key("stt.tinyasr.n_stacks");
    }
    if (config.n_langs < 1 || config.n_langs > k_lang_rows) {
        return bad_key("stt.tinyasr.n_langs");
    }
    if (config.lang_size < 1 || config.lang_size > (1 << 20)) {
        return bad_key("stt.tinyasr.lang_size");
    }
    if (config.vocab <= config.shared || (config.vocab - config.shared) % config.lang_size != 0) {
        return bad_key("stt.tinyasr.vocab");
    }
    const int active_blocks = (config.vocab - config.shared) / config.lang_size;
    if (active_blocks < 1 || active_blocks > config.n_langs ||
        (active_blocks != 1 && active_blocks != config.n_langs)) {
        return bad_key("stt.tinyasr.vocab");
    }
    config.active_lang_blocks = active_blocks;
    int metadata_blocks       = 0;
    switch (read_optional_nonneg_int(gguf, "stt.tinyasr.active_lang_blocks", metadata_blocks)) {
        case IntRead::Ok:
            if (metadata_blocks != config.active_lang_blocks) {
                return bad_key("stt.tinyasr.active_lang_blocks");
            }
            break;
        case IntRead::Bad:
            return bad_key("stt.tinyasr.active_lang_blocks");
        case IntRead::Absent:
            break;
    }
    config.runtime_vocab       = config.shared + config.n_langs * config.lang_size;
    int metadata_runtime_vocab = 0;
    switch (read_optional_nonneg_int(gguf, "stt.tinyasr.runtime_vocab", metadata_runtime_vocab)) {
        case IntRead::Ok:
            if (metadata_runtime_vocab != config.runtime_vocab) {
                return bad_key("stt.tinyasr.runtime_vocab");
            }
            break;
        case IntRead::Bad:
            return bad_key("stt.tinyasr.runtime_vocab");
        case IntRead::Absent:
            break;
    }
    config.dead_vocab       = config.runtime_vocab - config.vocab;
    int metadata_dead_vocab = 0;
    switch (read_optional_nonneg_int(gguf, "stt.tinyasr.dead_vocab", metadata_dead_vocab)) {
        case IntRead::Ok:
            if (metadata_dead_vocab != config.dead_vocab) {
                return bad_key("stt.tinyasr.dead_vocab");
            }
            break;
        case IntRead::Bad:
            return bad_key("stt.tinyasr.dead_vocab");
        case IntRead::Absent:
            break;
    }
    if (config.blank != 0) {
        return bad_key("stt.tinyasr.blank");
    }
    if (config.decoder_dim < 1 || config.decoder_dim % 4 != 0) {
        return bad_key("stt.tinyasr.decoder_dim");
    }
    if (config.joiner_dim < 1) {
        return bad_key("stt.tinyasr.joiner_dim");
    }
    if (config.context < 2 || config.context > 16) {
        return bad_key("stt.tinyasr.context");
    }
    // The frontend takes the last three of `chunk` stem frames as future context.
    if (config.chunk < 4 || config.chunk % 2 != 0) {
        return bad_key("stt.tinyasr.chunk");
    }
    if (config.pos_dim < 2 || config.pos_dim % 2 != 0) {
        return bad_key("stt.tinyasr.pos_dim");
    }
    if (config.left_context < 0) {
        return bad_key("stt.tinyasr.left_context");
    }

    if (read_string_array_kv(gguf, "general.languages", config.languages) != KvResult::Ok ||
        static_cast<int>(config.languages.size()) != config.n_langs || !valid_languages(config.languages)) {
        return bad_key("general.languages");
    }
    config.en_row = -1;
    for (int i = 0; i < config.n_langs; ++i) {
        std::string tag = config.languages[static_cast<size_t>(i)];
        for (char & c : tag) {
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            }
        }
        const size_t dash = tag.find('-');
        if (dash != std::string::npos) {
            tag.resize(dash);
        }
        if (tag == "en") {
            config.en_row = i;
            break;
        }
    }

    std::vector<int> encoder_dim;
    std::vector<int> num_layers;
    std::vector<int> downsample_factor;
    std::vector<int> num_heads;
    std::vector<int> query_head_dim;
    std::vector<int> value_head_dim;
    std::vector<int> pos_head_dim;
    std::vector<int> feedforward_dim;
    std::vector<int> cnn_module_kernel;
    const int        n = config.n_stacks;
    if (!read_int_array(gguf, "stt.tinyasr.encoder_dim", n, encoder_dim)) {
        return bad_key("stt.tinyasr.encoder_dim");
    }
    if (!read_int_array(gguf, "stt.tinyasr.num_encoder_layers", n, num_layers)) {
        return bad_key("stt.tinyasr.num_encoder_layers");
    }
    if (!read_int_array(gguf, "stt.tinyasr.downsampling_factor", n, downsample_factor)) {
        return bad_key("stt.tinyasr.downsampling_factor");
    }
    if (!read_int_array(gguf, "stt.tinyasr.num_heads", n, num_heads)) {
        return bad_key("stt.tinyasr.num_heads");
    }
    if (!read_int_array(gguf, "stt.tinyasr.feedforward_dim", n, feedforward_dim)) {
        return bad_key("stt.tinyasr.feedforward_dim");
    }
    if (!read_int_array(gguf, "stt.tinyasr.cnn_module_kernel", n, cnn_module_kernel)) {
        return bad_key("stt.tinyasr.cnn_module_kernel");
    }
    if (!read_dim_array(gguf, "stt.tinyasr.query_head_dim", n, query_head_dim)) {
        return bad_key("stt.tinyasr.query_head_dim");
    }
    if (!read_dim_array(gguf, "stt.tinyasr.value_head_dim", n, value_head_dim)) {
        return bad_key("stt.tinyasr.value_head_dim");
    }
    if (!read_dim_array(gguf, "stt.tinyasr.pos_head_dim", n, pos_head_dim)) {
        return bad_key("stt.tinyasr.pos_head_dim");
    }

    config.stages.resize(static_cast<size_t>(n));
    config.encoder_width = 0;
    for (int i = 0; i < n; ++i) {
        Stage & stage        = config.stages[static_cast<size_t>(i)];
        stage.dim            = encoder_dim[i];
        stage.layers         = num_layers[i];
        stage.factor         = downsample_factor[i];
        stage.heads          = num_heads[i];
        stage.query_head_dim = query_head_dim[i];
        stage.value_head_dim = value_head_dim[i];
        stage.pos_head_dim   = pos_head_dim[i];
        stage.ff             = feedforward_dim[i];
        stage.kernel         = cnn_module_kernel[i];
        if (stage.dim < 1 || stage.dim % 4 != 0) {
            return bad_key("stt.tinyasr.encoder_dim");
        }
        if (stage.layers < 1) {
            return bad_key("stt.tinyasr.num_encoder_layers");
        }
        if (stage.factor < 1) {
            return bad_key("stt.tinyasr.downsampling_factor");
        }
        if (stage.heads < 1) {
            return bad_key("stt.tinyasr.num_heads");
        }
        if (stage.query_head_dim < 1) {
            return bad_key("stt.tinyasr.query_head_dim");
        }
        if (stage.value_head_dim < 1) {
            return bad_key("stt.tinyasr.value_head_dim");
        }
        if (stage.pos_head_dim < 1) {
            return bad_key("stt.tinyasr.pos_head_dim");
        }
        if (stage.ff < 1 || stage.ff % 4 != 0) {
            return bad_key("stt.tinyasr.feedforward_dim");
        }
        if (stage.kernel < 3 || stage.kernel % 2 == 0) {
            return bad_key("stt.tinyasr.cnn_module_kernel");
        }
        if (config.chunk % stage.factor != 0 || config.left_context % stage.factor != 0) {
            return bad_key("stt.tinyasr.downsampling_factor");
        }
        if (config.left_context < (stage.kernel / 2) * stage.factor) {
            return bad_key("stt.tinyasr.left_context");
        }
        config.encoder_width = std::max(config.encoder_width, stage.dim);
    }

    if (tok.load(gguf) != TRANSCRIBE_OK) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (tok.n_tokens() != config.vocab || tok.blank_id() != config.blank || tok.bos_id() != 1 || tok.eos_id() != 1 ||
        tok.unk_id() != 2 || tok.token(0) != "<blk>" || tok.token(1) != "<sos/eos>" || tok.token(2) != "<unk>" ||
        tok.token(3) != "\xe2\x96\x81" || tok.token(12) != "\"") {
        return bad_key("tokenizer.ggml.tokens");
    }
    return TRANSCRIBE_OK;
}

// The predictor and joiner always run on host floats, whatever backend runs the
// encoder, and the Zapformer graph builders read scalar parameters at build
// time. F32 tensors in host memory are used in place; anything else is
// copied (and expanded) once.
static const float * host_data(const ggml_tensor * t) {
    return t->buffer && ggml_backend_buffer_is_host(t->buffer) ? static_cast<const float *>(t->data) : nullptr;
}

transcribe_status Weights::prepare_host() {
    const std::string residual_scales = ".residual_scales";
    host_f32.clear();
    for (const auto & [name, t] : tensors) {
        const bool decoder =
            name.rfind("decoder.", 0) == 0 || name.rfind("joiner.", 0) == 0 || name.rfind("lang_dec.", 0) == 0;
        // Encoder parameters read while building a graph: scalars, and one
        // residual scale per layer whatever the depth.
        const bool parameter = ggml_nelements(t) == 1 || (name.size() > residual_scales.size() &&
                                                          name.compare(name.size() - residual_scales.size(),
                                                                       residual_scales.size(), residual_scales) == 0);
        if (!decoder && !parameter) {
            continue;
        }
        if (!t->data || !ggml_is_contiguous(t)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        const int64_t count = ggml_nelements(t);
        if (t->type == GGML_TYPE_F32) {
            if (!host_data(t)) {
                auto & data = host_f32[name];
                data.resize(static_cast<size_t>(count));
                ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            }
            continue;
        }
        const auto * traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: cannot convert %s to F32", name.c_str());
            return TRANSCRIBE_ERR_GGUF;
        }
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        auto & data = host_f32[name];
        data.resize(static_cast<size_t>(count));
        traits->to_float(raw.data(), data.data(), count);
    }
    return TRANSCRIBE_OK;
}

const float * Weights::host(const std::string & name) const {
    const auto it = host_f32.find(name);
    return it != host_f32.end() ? it->second.data() : static_cast<const float *>(get(name)->data);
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

#define GET_OPTIONAL_WEIGHT(key, types, ...)                                                                \
    do {                                                                                                    \
        const std::string name = (key);                                                                     \
        if (ggml_get_tensor(ctx, name.c_str()) != nullptr) {                                                \
            ggml_tensor * t =                                                                               \
                transcribe::weights::find_tensor(ctx, name.c_str(), { types }, { __VA_ARGS__ }, "tinyasr"); \
            if (!t) {                                                                                       \
                return TRANSCRIBE_ERR_GGUF;                                                                 \
            }                                                                                               \
            weights.tensors.emplace(name, t);                                                               \
        }                                                                                                   \
    } while (0)

#define GET_F32(key, ...)          GET_WEIGHT(key, GGML_TYPE_F32, __VA_ARGS__)
#define GET_CONV(key, ...)         GET_WEIGHT(key, TRANSCRIBE_QUANT_CONV_TYPES, __VA_ARGS__)
#define GET_LIN(key, ...)          GET_WEIGHT(key, TRANSCRIBE_QUANT_LINEAR_TYPES, __VA_ARGS__)
#define GET_OPTIONAL_LIN(key, ...) GET_OPTIONAL_WEIGHT(key, TRANSCRIBE_QUANT_LINEAR_TYPES, __VA_ARGS__)
#define GET_OPTIONAL_F32(key, ...) GET_OPTIONAL_WEIGHT(key, GGML_TYPE_F32, __VA_ARGS__)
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
    const Config & cfg = weights.config;
    if (cfg.stages.empty() || cfg.encoder_width < 1) {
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
    GET_LINEAR("encoder_embed.out", 19 * 128, cfg.stages[0].dim);
    GET_F32("encoder_embed.out_norm.bias", cfg.stages[0].dim);
    GET_F32("encoder_embed.out_norm.log_scale", 1);
    GET_F32("lang_embed.weight", cfg.stages[0].dim, k_lang_rows);

    for (int i = 0; i < cfg.n_stacks; ++i) {
        const Stage &     stage = cfg.stages[static_cast<size_t>(i)];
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
            GET_LINEAR(layer + "attn.in_proj", c, h * (2 * stage.query_head_dim + stage.pos_head_dim));
            GET_LIN(layer + "attn.linear_pos.weight", cfg.pos_dim, h * stage.pos_head_dim);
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
                GET_LINEAR(sa + ".in_proj", c, h * stage.value_head_dim);
                GET_LINEAR(sa + ".out_proj", h * stage.value_head_dim, c);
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

    GET_LIN("decoder.embedding.weight", cfg.decoder_dim, cfg.vocab);
    GET_CONV("decoder.conv.weight", cfg.context, 4, cfg.decoder_dim);
    const bool has_lstm = ggml_get_tensor(ctx, "decoder.lstm.weight_ih_l0") != nullptr;
    if (has_lstm) {
        GET_LIN("decoder.lstm.weight_ih_l0", cfg.decoder_dim, 4 * cfg.decoder_dim);
        GET_LIN("decoder.lstm.weight_hh_l0", cfg.decoder_dim, 4 * cfg.decoder_dim);
        GET_F32("decoder.lstm.bias_ih_l0", 4 * cfg.decoder_dim);
        GET_F32("decoder.lstm.bias_hh_l0", 4 * cfg.decoder_dim);
        GET_F32("decoder.lstm_gate_m.g", 1);
        GET_LIN("decoder.lstm_proj.weight", cfg.decoder_dim, cfg.decoder_dim);
    } else if (ggml_get_tensor(ctx, "decoder.lstm.weight_hh_l0") != nullptr ||
               ggml_get_tensor(ctx, "decoder.lstm.bias_ih_l0") != nullptr ||
               ggml_get_tensor(ctx, "decoder.lstm.bias_hh_l0") != nullptr ||
               ggml_get_tensor(ctx, "decoder.lstm_gate_m.g") != nullptr ||
               ggml_get_tensor(ctx, "decoder.lstm_proj.weight") != nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: partial decoder LSTM tensor set");
        return TRANSCRIBE_ERR_GGUF;
    }
    // Some exported checkpoints carry a per-language decoder vector. The
    // zipformer recipe does not consume it; bind it so it is not silently
    // dropped and leave it unused unless a reference proves otherwise.
    if (ggml_get_tensor(ctx, "lang_dec.weight") != nullptr) {
        GET_OPTIONAL_F32("lang_dec.weight", cfg.decoder_dim, k_lang_rows);
    }
    GET_LINEAR("joiner.encoder_proj", cfg.encoder_width, cfg.joiner_dim);
    GET_LINEAR("joiner.decoder_proj", cfg.decoder_dim, cfg.joiner_dim);
    GET_LINEAR("joiner.output_linear", cfg.joiner_dim, cfg.vocab);
    const bool has_duration = ggml_get_tensor(ctx, "joiner.duration_linear.weight") != nullptr;
    if (has_duration) {
        GET_LINEAR("joiner.duration_linear", cfg.joiner_dim, k_durations);
    } else if (ggml_get_tensor(ctx, "joiner.duration_linear.bias") != nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: partial duration head tensor set");
        return TRANSCRIBE_ERR_GGUF;
    }
    return TRANSCRIBE_OK;
}

#undef GET_OPTIONAL_F32
#undef GET_OPTIONAL_LIN
#undef GET_OPTIONAL_WEIGHT
#undef GET_LINEAR
#undef GET_LIN
#undef GET_CONV
#undef GET_F32
#undef GET_WEIGHT

}  // namespace transcribe::tinyasr
