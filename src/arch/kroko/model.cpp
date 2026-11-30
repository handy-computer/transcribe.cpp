// arch/kroko/model.cpp - family load/init/run wiring.
#include "decoder.h"
#include "encoder.h"
#include "frontend.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "kroko.h"
#include "transcribe-arch.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-phrase-boost.h"
#include "transcribe-weights-util.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>

namespace transcribe::kroko {

Model::~Model() {
    if (ctx_meta != nullptr) {
        ggml_free(ctx_meta);
    }
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
}

namespace {

constexpr const char * kTag            = "kroko";
constexpr const char * kDefaultVariant = "kroko-asr-xl-en-offline";

bool has_shape(const Model & model, const std::string & name, std::initializer_list<int64_t> shape) {
    const auto entry = model.w.find(name);
    if (entry == model.w.end()) {
        return false;
    }
    const auto & tensor = entry->second;
    int64_t      count  = 1;
    size_t       i      = 0;
    for (const auto dim : shape) {
        if (tensor.ne[i++] != dim) {
            return false;
        }
        count *= dim;
    }
    for (; i < tensor.ne.size(); ++i) {
        if (tensor.ne[i] != 1) {
            return false;
        }
    }
    return tensor.size() == size_t(count);
}

bool has_linear(const Model & model, const std::string & prefix, int in, int out) {
    return has_shape(model, prefix + ".weight", { in, out }) && has_shape(model, prefix + ".bias", { out });
}

bool has_projection_pair(const Model &       model,
                         const std::string & prefix,
                         int                 channels,
                         int                 hidden,
                         int                 input_groups = 1) {
    return has_linear(model, prefix + ".in_proj", channels, hidden * input_groups) &&
           has_linear(model, prefix + ".out_proj", hidden, channels);
}

bool ends_with(const std::string & value, const char * suffix) {
    const size_t n = std::char_traits<char>::length(suffix);
    return value.size() >= n && value.compare(value.size() - n, n, suffix) == 0;
}

bool contains(const std::string & value, const char * part) {
    return value.find(part) != std::string::npos;
}

// Kroko runs convolution, normalization and the predictor/joiner directly on
// host F32 buffers. The backend encoder graph also reads positional and
// downsampling constants on the host. Keep this list in sync with the quantizer
// policy; only encoder projections are safe to leave block-quantized for
// ggml_mul_mat.
bool requires_host_f32(const std::string & name) {
    if (ends_with(name, ".bias") || ends_with(name, "norm.log_scale") || ends_with(name, ".bypass_scale") ||
        contains(name, "downsample.weights") || ends_with(name, ".depthwise_conv.weight") || contains(name, ".conv.") ||
        name == "pred.decoder.embedding.weight" || name == "pred.decoder.conv.weight" ||
        name == "pred.decoder_proj.weight" || name == "joint.output_linear.weight") {
        return true;
    }
    return false;
}

bool is_quant_linear_type(ggml_type type) {
    const std::initializer_list<ggml_type> allowed = { TRANSCRIBE_QUANT_LINEAR_TYPES };
    return std::find(allowed.begin(), allowed.end(), type) != allowed.end();
}

bool validate_fixture_weights(const Model & model) {
    const auto linear = [&](const std::string & prefix, int in, int out) {
        return has_linear(model, prefix, in, out);
    };

    const struct {
        const char *                   name;
        std::initializer_list<int64_t> shape;
    } tensors[] = {
        { "enc.embed.conv.0.weight",                      { 3, 3, 1, 2 }  },
        { "enc.embed.conv.0.bias",                        { 2 }           },
        { "enc.embed.conv.4.weight",                      { 3, 3, 2, 4 }  },
        { "enc.embed.conv.4.bias",                        { 4 }           },
        { "enc.embed.conv.7.weight",                      { 3, 3, 4, 8 }  },
        { "enc.embed.conv.7.bias",                        { 8 }           },
        { "enc.embed.convnext.depthwise_conv.weight",     { 7, 7, 1, 8 }  },
        { "enc.embed.convnext.depthwise_conv.bias",       { 8 }           },
        { "enc.embed.convnext.pointwise_conv1.weight",    { 1, 1, 8, 16 } },
        { "enc.embed.convnext.pointwise_conv1.bias",      { 16 }          },
        { "enc.embed.convnext.pointwise_conv2.weight",    { 1, 1, 16, 8 } },
        { "enc.embed.convnext.pointwise_conv2.bias",      { 8 }           },
        { "enc.embed.out_norm.bias",                      { 4 }           },
        { "enc.embed.out_norm.log_scale",                 { 1 }           },
        { "enc.s0l0.self_attn_weights.linear_pos.weight", { 4, 2 }        },
        { "enc.s0l0.norm.bias",                           { 4 }           },
        { "enc.s0l0.norm.log_scale",                      { 1 }           },
        { "enc.s0l0.bypass.bypass_scale",                 { 4 }           },
        { "enc.s0l0.bypass_mid.bypass_scale",             { 4 }           },
        { "enc.s0l0.conv_module1.depthwise_conv.weight",  { 3, 1, 4 }     },
        { "enc.s0l0.conv_module2.depthwise_conv.weight",  { 3, 1, 4 }     },
        { "enc.out_downsample.weights",                   { 2 }           },
        { "pred.decoder.embedding.weight",                { 4, 8 }        },
        { "pred.decoder.conv.weight",                     { 2, 4, 4 }     },
    };

    for (const auto & tensor : tensors) {
        if (!has_shape(model, tensor.name, tensor.shape)) {
            return false;
        }
    }
    const bool linears_ok =
        linear("enc.embed.out", 16, 4) && linear("enc.s0l0.self_attn_weights.in_proj", 4, 6) &&
        linear("enc.s0l0.nonlin_attention.in_proj", 4, 9) && linear("enc.s0l0.nonlin_attention.out_proj", 3, 4) &&
        linear("enc.s0l0.self_attn1.in_proj", 4, 4) && linear("enc.s0l0.self_attn1.out_proj", 4, 4) &&
        linear("enc.s0l0.self_attn2.in_proj", 4, 4) && linear("enc.s0l0.self_attn2.out_proj", 4, 4) &&
        linear("enc.s0l0.conv_module1.in_proj", 4, 8) && linear("enc.s0l0.conv_module1.out_proj", 4, 4) &&
        linear("enc.s0l0.conv_module2.in_proj", 4, 8) && linear("enc.s0l0.conv_module2.out_proj", 4, 4) &&
        linear("enc.s0l0.feed_forward1.in_proj", 4, 8) && linear("enc.s0l0.feed_forward1.out_proj", 8, 4) &&
        linear("enc.s0l0.feed_forward2.in_proj", 4, 8) && linear("enc.s0l0.feed_forward2.out_proj", 8, 4) &&
        linear("enc.s0l0.feed_forward3.in_proj", 4, 8) && linear("enc.s0l0.feed_forward3.out_proj", 8, 4) &&
        linear("enc.proj", 4, 4) && linear("pred.decoder_proj", 4, 4) && linear("joint.output_linear", 4, 8);
    return linears_ok;
}

bool validate_weights(const Model & model) {
    if (model.synthetic) {
        return validate_fixture_weights(model);
    }
    if (!has_shape(model, "enc.out_downsample.weights", { 2 }) || !has_linear(model, "enc.proj", 768, 512) ||
        !has_shape(model, "pred.decoder.embedding.weight", { 512, 1000 }) ||
        !has_shape(model, "pred.decoder.conv.weight", { 2, 4, 512 }) ||
        !has_linear(model, "pred.decoder_proj", 512, 512) || !has_linear(model, "joint.output_linear", 512, 1000)) {
        return false;
    }

    const struct {
        const char * name;
        int          input;
        int          output;
        int          kernel;
    } embed_convs[] = {
        { "conv.0",                   1,   8,   3 },
        { "conv.4",                   8,   32,  3 },
        { "conv.7",                   32,  128, 3 },
        { "convnext.depthwise_conv",  1,   128, 7 },
        { "convnext.pointwise_conv1", 128, 384, 1 },
        { "convnext.pointwise_conv2", 384, 128, 1 },
    };

    for (const auto & conv : embed_convs) {
        const std::string prefix = std::string("enc.embed.") + conv.name;
        if (!has_shape(model, prefix + ".weight", { conv.kernel, conv.kernel, conv.input, conv.output }) ||
            !has_shape(model, prefix + ".bias", { conv.output })) {
            return false;
        }
    }
    if (!has_linear(model, "enc.embed.out", 2432, 192) || !has_shape(model, "enc.embed.out_norm.bias", { 192 }) ||
        !has_shape(model, "enc.embed.out_norm.log_scale", { 1 })) {
        return false;
    }
    constexpr int factors[] = { 1, 2, 4, 8, 4, 2 };
    for (int stack = 0; stack < model.hp.n_stacks; ++stack) {
        const int         channels     = model.hp.encoder_dims[size_t(stack)];
        const int         heads        = stack == 3 ? 8 : 4;
        const std::string stack_prefix = "enc.s" + std::to_string(stack);
        if (stack > 0 && (!has_shape(model, stack_prefix + ".downsample.weights", { factors[stack] }) ||
                          !has_shape(model, stack_prefix + ".out_combiner.bypass_scale", { channels }))) {
            return false;
        }
        for (int layer = 0; layer < model.hp.num_encoder_layers[size_t(stack)]; ++layer) {
            const std::string prefix = stack_prefix + "l" + std::to_string(layer);
            if (!has_linear(model, prefix + ".self_attn_weights.in_proj", channels, heads * 68) ||
                !has_shape(model, prefix + ".self_attn_weights.linear_pos.weight", { 48, heads * 4 }) ||
                !has_shape(model, prefix + ".norm.bias", { channels }) ||
                !has_shape(model, prefix + ".norm.log_scale", { 1 }) ||
                !has_shape(model, prefix + ".bypass.bypass_scale", { channels }) ||
                !has_shape(model, prefix + ".bypass_mid.bypass_scale", { channels }) ||
                !has_projection_pair(model, prefix + ".nonlin_attention", channels, channels * 3 / 4, 3)) {
                return false;
            }
            for (int block = 1; block <= 2; ++block) {
                const auto attention   = prefix + ".self_attn" + std::to_string(block);
                const auto convolution = prefix + ".conv_module" + std::to_string(block);
                if (!has_projection_pair(model, attention, channels, heads * 12) ||
                    !has_projection_pair(model, convolution, channels, channels, 2) ||
                    !has_shape(model, convolution + ".depthwise_conv.weight",
                               { model.hp.cnn_module_kernels[size_t(stack)], 1, channels }) ||
                    !has_shape(model, convolution + ".depthwise_conv.bias", { channels })) {
                    return false;
                }
            }
            for (int block = 1; block <= 3; ++block) {
                const auto feed_forward = prefix + ".feed_forward" + std::to_string(block);
                const auto bias         = model.w.find(feed_forward + ".in_proj.bias");
                if (bias == model.w.end() || bias->second.ne[0] <= 0 || bias->second.ne[0] > 8192 ||
                    !has_projection_pair(model, feed_forward, channels, int(bias->second.ne[0]))) {
                    return false;
                }
            }
        }
    }
    return true;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, Model & model) {
    const gguf_init_params                              init{ true, &model.ctx_meta };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> data(gguf_init_from_file(loader.path().c_str(), init),
                                                             gguf_free);
    if (!data) {
        return TRANSCRIBE_ERR_GGUF;
    }
    for (auto * t = ggml_get_first_tensor(model.ctx_meta); t != nullptr; t = ggml_get_next_tensor(model.ctx_meta, t)) {
        const std::string name       = ggml_get_name(t);
        const bool        needs_host = requires_host_f32(name);
        const bool        f16_norm   = ends_with(name, "norm.log_scale") && t->type == GGML_TYPE_F16;
        if (needs_host ? t->type != GGML_TYPE_F32 && !f16_norm : !is_quant_linear_type(t->type)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        Tensor tensor;
        std::copy_n(t->ne, tensor.ne.size(), tensor.ne.begin());
        tensor.count = ggml_nelements(t);
        tensor.type  = t->type;
        model.w.emplace(name, tensor);
    }
    if (!validate_weights(model)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    transcribe_device_t        device        = params != nullptr ? params->device : nullptr;
    transcribe_backend_request requested     = params != nullptr ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    int                        requested_raw = TRANSCRIBE_BACKEND_AUTO;
    std::memcpy(&requested_raw, &requested, sizeof(requested_raw));
    if (requested_raw == TRANSCRIBE_BACKEND_AUTO && device == nullptr) {
        requested = TRANSCRIBE_BACKEND_CPU;
    }
    if (auto st = load_common::init_backends(requested, device, kTag, model.plan); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = load_common::load_weights(loader.path(), data.get(), model.ctx_meta, model.plan, params, kTag,
                                            model.weight_storage);
        st != TRANSCRIBE_OK) {
        return st;
    }
    for (auto & entry : model.w) {
        auto * tensor         = ggml_get_tensor(model.ctx_meta, entry.first.c_str());
        entry.second.tensor   = tensor;
        entry.second.values   = static_cast<const float *>(tensor->data);
        const bool needs_host = requires_host_f32(entry.first) || ends_with(entry.first, ".linear_pos.weight");
        if (!needs_host) {
            continue;
        }
        std::vector<uint8_t> raw(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
        entry.second.host.resize(entry.second.count);
        if (tensor->type == GGML_TYPE_F32) {
            std::memcpy(entry.second.host.data(), raw.data(), raw.size());
        } else {
            const auto * traits = ggml_get_type_traits(tensor->type);
            if (traits == nullptr || traits->to_float == nullptr) {
                return TRANSCRIBE_ERR_GGUF;
            }
            traits->to_float(raw.data(), entry.second.host.data(), entry.second.count);
        }
    }
    return TRANSCRIBE_OK;
}

transcribe_status load(Loader & loader, const transcribe_model_load_params * params, transcribe_model ** out_model) {
    const int64_t load_start = ggml_time_us();
    auto          m          = std::make_unique<Model>();
    m->arch                  = &arch;
    m->variant               = loader.variant().empty() ? kDefaultVariant : loader.variant();
    if (auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    apply_family_invariants(*m);
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = m->tok.load(loader.gguf()); st != TRANSCRIBE_OK) {
        return st;
    }

    const gguf_context * gguf = loader.gguf();
    if (auto st = read_optional_bool_kv(gguf, "stt.kroko.synthetic_fixture", kTag, false, m->synthetic);
        st != TRANSCRIBE_OK) {
        return st;
    }

    const struct {
        const char * key;
        int32_t &    field;
        int32_t      expected;
    } fields[] = {
        { "stt.kroko.n_stacks",           m->hp.n_stacks,           6    },
        { "stt.kroko.n_layers",           m->hp.n_layers,           19   },
        { "stt.kroko.encoder_out_dim",    m->hp.encoder_out_dim,    512  },
        { "stt.kroko.subsampling_factor", m->hp.subsampling_factor, 4    },
        { "stt.kroko.predictor_context",  m->hp.predictor_context,  2    },
        { "stt.kroko.vocab_size",         m->hp.vocab_size,         1000 },
        { "stt.kroko.joiner_dim",         m->hp.joiner_dim,         512  },
    };

    for (const auto & field : fields) {
        if (read_int32_kv(gguf, field.key, field.field) != KvResult::Ok ||
            (!m->synthetic && field.field != field.expected)) {
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    if (read_int32_array_kv(gguf, "stt.kroko.encoder_dims", m->hp.encoder_dims) != KvResult::Ok ||
        read_int32_array_kv(gguf, "stt.kroko.num_encoder_layers", m->hp.num_encoder_layers) != KvResult::Ok ||
        read_int32_array_kv(gguf, "stt.kroko.cnn_module_kernels", m->hp.cnn_module_kernels) != KvResult::Ok) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (m->synthetic) {
        if (m->hp.n_stacks != 1 || m->hp.n_layers != 1 || m->hp.encoder_out_dim != 4 || m->hp.subsampling_factor != 4 ||
            m->hp.predictor_context != 2 || m->hp.vocab_size != 8 || m->hp.joiner_dim != 4 ||
            m->hp.encoder_dims != std::vector<int32_t>{ 4 } || m->hp.num_encoder_layers != std::vector<int32_t>{ 1 } ||
            m->hp.cnn_module_kernels != std::vector<int32_t>{ 3 }) {
            return TRANSCRIBE_ERR_GGUF;
        }
    } else if (m->hp.encoder_dims != std::vector<int32_t>{ 192, 256, 512, 768, 512, 256 } ||
               m->hp.num_encoder_layers != std::vector<int32_t>{ 2, 2, 4, 5, 4, 2 } ||
               m->hp.cnn_module_kernels != std::vector<int32_t>{ 31, 31, 15, 15, 15, 31 }) {
        return TRANSCRIBE_ERR_GGUF;
    }

    // Build ordered layer prefixes from the stacks.
    for (int s = 0; s < m->hp.n_stacks; ++s) {
        for (int l = 0; l < m->hp.num_encoder_layers[size_t(s)]; ++l) {
            m->hp.layer_prefixes.push_back("s" + std::to_string(s) + "l" + std::to_string(l));
        }
    }

    if (m->tok.n_tokens() != m->hp.vocab_size) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (auto st = load_weights(loader, params, *m); st != TRANSCRIBE_OK) {
        return st;
    }
    m->primary_backend = m->plan.primary;
    m->backend         = ggml_backend_name(m->primary_backend);
    m->t_load_us       = ggml_time_us() - load_start;
    *out_model         = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out) {
    auto s       = std::make_unique<Session>();
    s->n_threads = params != nullptr && params->n_threads > 0 ? std::min(params->n_threads, default_n_threads(0)) :
                                                                default_n_threads();
    s->model     = model;
    *out         = s.release();
    return TRANSCRIBE_OK;
}

enum class DecodeMode {
    Greedy,
    ModifiedBeam,
    PrefixBeam,
};

struct DecodeConfig {
    DecodeMode                      mode    = DecodeMode::Greedy;
    int                             beam    = 4;
    int                             nbest   = 1;
    const transcribe::PhraseBoost * phrases = nullptr;
};

int env_int(const char * name, int fallback, int low, int high) {
    const char * value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    const int parsed = std::atoi(value);
    return std::min(high, std::max(low, parsed));
}

float env_float(const char * name, float fallback, float low, float high) {
    const char * value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    const float parsed = std::atof(value);
    return std::min(high, std::max(low, parsed));
}

DecodeConfig decode_options(const Model & m, transcribe::PhraseBoost * boost) {
    DecodeConfig config;
    const char * mode = std::getenv("TRANSCRIBE_KROKO_DECODE");
    if (mode != nullptr && std::strcmp(mode, "modified_beam") == 0) {
        config.mode = DecodeMode::ModifiedBeam;
    } else if (mode != nullptr && std::strcmp(mode, "prefix_beam") == 0) {
        config.mode = DecodeMode::PrefixBeam;
    }
    config.beam       = env_int("TRANSCRIBE_KROKO_BEAM", 4, 1, 16);
    config.nbest      = env_int("TRANSCRIBE_KROKO_NBEST", 1, 1, 16);
    const float score = env_float("TRANSCRIBE_KROKO_BOOST_SCORE", 1.0F, 0.0F, 20.0F);

    const char * phrases = std::getenv("TRANSCRIBE_KROKO_PHRASES");
    if (phrases != nullptr && *phrases != '\0') {
        std::vector<std::vector<int32_t>> encoded;
        size_t                            begin = 0;
        while (begin <= std::strlen(phrases)) {
            size_t end = begin;
            while (phrases[end] != '\0' && phrases[end] != '|') {
                ++end;
            }
            const std::string    phrase(phrases + begin, end - begin);
            std::vector<int32_t> ids;
            if (!phrase.empty() && m.tok.encode(phrase, ids) == TRANSCRIBE_OK && !ids.empty()) {
                encoded.push_back(std::move(ids));
            }
            if (phrases[end] == '\0') {
                break;
            }
            begin = end + 1;
        }
        boost->build(encoded, score);
        config.phrases = boost;
    }
    return config;
}

transcribe_status run_one(transcribe_session *          ctx,
                          const float *                 pcm,
                          int                           n_samples,
                          const transcribe_run_params * params,
                          bool                          dump,
                          std::vector<float> *          batch_encoder) {
    (void) params;
    auto * s = static_cast<Session *>(ctx);
    auto * m = static_cast<Model *>(s->model);
    if (m->synthetic) {
        return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
    }
    if (pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (s->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (n_samples < 1360) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }
    if (n_samples > k_max_audio_ms * 16) {
        return TRANSCRIBE_ERR_INPUT_TOO_LONG;
    }
    int64_t       frames    = 0;
    const int64_t mel_start = ggml_time_us();
    auto          fbank     = compute_fbank(pcm, n_samples, frames);
    s->t_mel_us             = ggml_time_us() - mel_start;
    if (dump) {
        const long long shape[] = { frames, 80 };
        debug::dump_host_f32("frontend.fbank", fbank.data(), fbank.size(), shape, 2, "frontend");
    }
    const int64_t encode_start = ggml_time_us();
    auto          enc          = encode(*m, fbank, frames, *s, s->n_threads);
    s->t_encode_us             = ggml_time_us() - encode_start;
    if (s->was_aborted || s->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (dump) {
        const long long shape[]        = { frames, m->hp.encoder_out_dim };
        const long long scalar_shape[] = { 1 };
        const float     valid_frames   = float(frames);
        debug::dump_host_f32("enc.out", enc.data(), enc.size(), shape, 2, "encoder");
        debug::dump_host_f32("enc.out_lens", &valid_frames, 1, scalar_shape, 1, "encoder");
    }
    const int64_t           decode_start = ggml_time_us();
    transcribe::PhraseBoost boost;
    const auto              config = decode_options(*m, &boost);
    DecodeResult            result;
    transcribe_status       st = TRANSCRIBE_OK;
    switch (config.mode) {
        case DecodeMode::ModifiedBeam:
            st = decode_rnnt_modified_beam(*m, enc.data(), int(frames), m->hp.encoder_out_dim, config.beam,
                                           config.nbest, *s, result, config.phrases, dump);
            break;
        case DecodeMode::PrefixBeam:
            st = decode_rnnt_prefix_beam(*m, enc.data(), int(frames), m->hp.encoder_out_dim, config.beam, config.nbest,
                                         *s, result, config.phrases, dump);
            break;
        case DecodeMode::Greedy:
        default:
            st = decode_rnnt_greedy(*m, enc.data(), int(frames), m->hp.encoder_out_dim, *s, result, config.phrases,
                                    dump);
            break;
    }
    s->t_decode_us = ggml_time_us() - decode_start;
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    if (s->was_aborted) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    auto        ids  = std::move(result.tokens);
    std::string text = m->tok.decode(ids.data(), int(ids.size()));
    for (size_t i = 0; i + 2 < text.size();) {
        if (text[i] == char(0xE2) && text[i + 1] == char(0x96) && text[i + 2] == char(0x81)) {
            text.replace(i, 3, " ");
            i += 1;
        } else {
            ++i;
        }
    }
    if (!text.empty() && text.front() == ' ') {
        text.erase(text.begin());
    }
    for (const int id : ids) {
        transcribe_session::TokenEntry token{};
        token.id   = id;
        token.text = m->tok.token(id);
        ctx->tokens.push_back(std::move(token));
    }
    ctx->raw_text    = text;
    ctx->full_text   = std::move(text);
    ctx->has_result  = true;
    ctx->result_kind = TRANSCRIBE_TIMESTAMPS_NONE;
    if (batch_encoder != nullptr) {
        *batch_encoder = std::move(enc);
    }
    return TRANSCRIBE_OK;
}

transcribe_status run(transcribe_session *          ctx,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    return run_one(ctx, pcm, n_samples, params, debug::init(), nullptr);
}

transcribe_status run_batch(transcribe_session *          ctx,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    const bool                                 dump    = debug::init();
    const int                                  workers = ctx->abort_cb ? 1 : std::min(n, ctx->n_threads);
    std::vector<transcribe_session::ResultSet> results(static_cast<size_t>(n));
    // Each worker retains its own output when tensor dumps are requested.
    // File emission happens after joining the workers.
    std::vector<std::vector<float>>            encoders(dump ? static_cast<size_t>(n) : 0);
    parallel_for_all(n, workers, [&](int i) {
        if (ctx->abort_cb && (ctx->was_aborted || ctx->poll_abort())) {
            results[size_t(i)].status = TRANSCRIBE_ERR_ABORTED;
            return false;
        }
        Session item;
        item.model          = ctx->model;
        item.n_threads      = std::max(1, ctx->n_threads / workers);
        item.abort_cb       = ctx->abort_cb;
        item.abort_userdata = ctx->abort_userdata;
        auto *     encoder  = dump ? &encoders[size_t(i)] : nullptr;
        const auto status   = run_one(&item, pcm[i], n_samples[i], params, false, encoder);
        results[size_t(i)]  = item.capture_result(status);
        if (item.was_aborted) {
            ctx->was_aborted = true;
        }
        return status == TRANSCRIBE_OK;
    });
    if (dump) {
        const long long channels = static_cast<const Model *>(ctx->model)->hp.encoder_out_dim;
        for (int i = 0; i < n; ++i) {
            const auto & enc = encoders[size_t(i)];
            if (!enc.empty()) {
                const long long   count   = static_cast<long long>(enc.size());
                const long long   shape[] = { count / channels, channels };
                const std::string name    = "enc.out.b" + std::to_string(i);
                debug::dump_host_f32(name.c_str(), enc.data(), count, shape, 2, "encoder");
            }
        }
    }
    ctx->batch_results = std::move(results);
    if (ctx->was_aborted) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    return TRANSCRIBE_OK;
}

}  // namespace

const Arch arch = {
    /*.name             =*/"kroko",
    /*.load             =*/load,
    /*.init_context     =*/init_context,
    /*.run              =*/run,
    /*.run_batch        =*/run_batch,
    /*.stream_validate  =*/nullptr,
    /*.stream_begin     =*/nullptr,
    /*.stream_feed      =*/nullptr,
    /*.stream_finalize  =*/nullptr,
    /*.stream_reset     =*/nullptr,
    /*.accepts_ext_kind =*/nullptr,
    /*.run_validate     =*/nullptr,
};

}  // namespace transcribe::kroko
