// arch/tinyasr/weights.cpp - GGUF header and host weight extraction.
//
// TinyASR carries config.json and tokens.json as embedded GGUF files. The
// encoder graph reads most weights directly from ctx_meta; the small host
// constants (position projections, log scales, convolution chunk scales,
// downsampling logits, language embeddings) and the quantized decoder
// matrices are converted to F32 here.
//
// Ported from audio.cpp's TinyASR implementation
// (https://github.com/0xShug0/audio.cpp, Copyright 2026 ShugoAI LLC,
// Apache-2.0). The upstream TinyASR sources were also consulted while
// porting; this is not a clean-room implementation.

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "tinyasr.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace transcribe::tinyasr {
namespace {

// Sanity bounds on the config, well above any published pack (6 stacks, 23
// layers in total).
constexpr size_t  kMaxStacks         = 16;
constexpr int32_t kMaxLayersPerStack = 64;

bool ends_with(const std::string & value, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return value.size() >= n && value.compare(value.size() - n, n, suffix) == 0;
}

void skip_ws(const std::string & s, size_t & p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) {
        ++p;
    }
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool parse_json_string(const std::string & s, size_t & p, std::string & out) {
    skip_ws(s, p);
    if (p >= s.size() || s[p] != '"') {
        return false;
    }
    ++p;
    out.clear();
    while (p < s.size()) {
        const char c = s[p++];
        if (c == '"') {
            return true;
        }
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (p >= s.size()) {
            return false;
        }
        const char e = s[p++];
        switch (e) {
            case '"':
                out.push_back('"');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '/':
                out.push_back('/');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u':
                {
                    if (p + 4 > s.size()) {
                        return false;
                    }
                    auto hex = [&](char h) -> int {
                        if (h >= '0' && h <= '9') {
                            return h - '0';
                        }
                        if (h >= 'a' && h <= 'f') {
                            return h - 'a' + 10;
                        }
                        if (h >= 'A' && h <= 'F') {
                            return h - 'A' + 10;
                        }
                        return -1;
                    };
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int v = hex(s[p + i]);
                        if (v < 0) {
                            return false;
                        }
                        cp = (cp << 4) | static_cast<uint32_t>(v);
                    }
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                        uint32_t lo = 0;
                        bool     ok = true;
                        for (int i = 0; i < 4; ++i) {
                            const int v = hex(s[p + 2 + i]);
                            if (v < 0) {
                                ok = false;
                                break;
                            }
                            lo = (lo << 4) | static_cast<uint32_t>(v);
                        }
                        if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
            default:
                return false;
        }
    }
    return false;
}

bool find_json_key(const std::string & json, const char * key, size_t & pos) {
    const std::string needle = std::string("\"") + key + "\"";
    const size_t      at     = json.find(needle);
    if (at == std::string::npos) {
        return false;
    }
    pos = at + needle.size();
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != ':') {
        return false;
    }
    ++pos;
    skip_ws(json, pos);
    return true;
}

bool parse_i32(const std::string & json, const char * key, int32_t & out) {
    size_t p = 0;
    if (!find_json_key(json, key, p)) {
        return false;
    }
    const size_t start = p;
    if (p < json.size() && (json[p] == '-' || json[p] == '+')) {
        ++p;
    }
    while (p < json.size() && json[p] >= '0' && json[p] <= '9') {
        ++p;
    }
    if (p == start) {
        return false;
    }
    const std::string number = json.substr(start, p - start);
    errno                    = 0;
    char *          end      = nullptr;
    const long long value    = std::strtoll(number.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' || value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(value);
    return true;
}

bool parse_i32_array(const std::string & json, const char * key, std::vector<int32_t> & out) {
    size_t p = 0;
    if (!find_json_key(json, key, p) || p >= json.size() || json[p] != '[') {
        return false;
    }
    ++p;
    out.clear();
    while (true) {
        skip_ws(json, p);
        if (p < json.size() && json[p] == ']') {
            ++p;
            return true;
        }
        const size_t start = p;
        if (p < json.size() && (json[p] == '-' || json[p] == '+')) {
            ++p;
        }
        while (p < json.size() && json[p] >= '0' && json[p] <= '9') {
            ++p;
        }
        if (p == start) {
            return false;
        }
        const std::string number = json.substr(start, p - start);
        errno                    = 0;
        char *          end      = nullptr;
        const long long value    = std::strtoll(number.c_str(), &end, 10);
        if (errno != 0 || end == nullptr || *end != '\0' || value < std::numeric_limits<int32_t>::min() ||
            value > std::numeric_limits<int32_t>::max()) {
            return false;
        }
        out.push_back(static_cast<int32_t>(value));
        skip_ws(json, p);
        if (p < json.size() && json[p] == ',') {
            ++p;
        }
    }
}

bool parse_string_array(const std::string & json, const char * key, std::vector<std::string> & out) {
    size_t p = 0;
    if (!find_json_key(json, key, p) || p >= json.size() || json[p] != '[') {
        return false;
    }
    ++p;
    out.clear();
    while (true) {
        skip_ws(json, p);
        if (p < json.size() && json[p] == ']') {
            ++p;
            return true;
        }
        std::string value;
        if (!parse_json_string(json, p, value)) {
            return false;
        }
        out.push_back(std::move(value));
        skip_ws(json, p);
        if (p < json.size() && json[p] == ',') {
            ++p;
        }
    }
}

bool parse_tokens(const std::string & json, std::vector<std::string> & out) {
    size_t p = 0;
    skip_ws(json, p);
    if (p >= json.size() || json[p] != '[') {
        return false;
    }
    ++p;
    out.clear();
    while (true) {
        skip_ws(json, p);
        if (p < json.size() && json[p] == ']') {
            ++p;
            return true;
        }
        std::string value;
        if (!parse_json_string(json, p, value)) {
            return false;
        }
        out.push_back(std::move(value));
        skip_ws(json, p);
        if (p < json.size() && json[p] == ',') {
            ++p;
        }
    }
}

bool read_embedded_file(const gguf_context * gguf, const char * filename, std::vector<uint8_t> & out) {
    const int64_t names_id = gguf_find_key(gguf, "audiocpp.embedded_files.names");
    const int64_t offs_id  = gguf_find_key(gguf, "audiocpp.embedded_files.offsets");
    const int64_t data_id  = gguf_find_key(gguf, "audiocpp.embedded_files.data");
    if (names_id < 0 || offs_id < 0 || data_id < 0) {
        return false;
    }
    if (gguf_get_kv_type(gguf, names_id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf, names_id) != GGUF_TYPE_STRING ||
        gguf_get_kv_type(gguf, offs_id) != GGUF_TYPE_ARRAY || gguf_get_kv_type(gguf, data_id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(gguf, data_id) != GGUF_TYPE_UINT8) {
        return false;
    }
    const size_t n_names = gguf_get_arr_n(gguf, names_id);
    const size_t n_offs  = gguf_get_arr_n(gguf, offs_id);
    if (n_offs != n_names + 1) {
        return false;
    }
    int index = -1;
    for (size_t i = 0; i < n_names; ++i) {
        const char * name = gguf_get_arr_str(gguf, names_id, i);
        if (name != nullptr && std::strcmp(name, filename) == 0) {
            index = static_cast<int>(i);
            break;
        }
    }
    if (index < 0) {
        return false;
    }
    const void * offs_ptr = gguf_get_arr_data(gguf, offs_id);
    if (offs_ptr == nullptr) {
        return false;
    }
    uint64_t        begin     = 0;
    uint64_t        end       = 0;
    const gguf_type offs_type = gguf_get_arr_type(gguf, offs_id);
    if (offs_type == GGUF_TYPE_UINT64) {
        const auto * v = static_cast<const uint64_t *>(offs_ptr);
        begin          = v[index];
        end            = v[index + 1];
    } else if (offs_type == GGUF_TYPE_INT64) {
        const auto * v = static_cast<const int64_t *>(offs_ptr);
        begin          = static_cast<uint64_t>(v[index]);
        end            = static_cast<uint64_t>(v[index + 1]);
    } else if (offs_type == GGUF_TYPE_UINT32) {
        const auto * v = static_cast<const uint32_t *>(offs_ptr);
        begin          = v[index];
        end            = v[index + 1];
    } else if (offs_type == GGUF_TYPE_INT32) {
        const auto * v = static_cast<const int32_t *>(offs_ptr);
        begin          = static_cast<uint64_t>(v[index]);
        end            = static_cast<uint64_t>(v[index + 1]);
    } else {
        return false;
    }
    const size_t data_n = gguf_get_arr_n(gguf, data_id);
    if (end < begin || end > data_n) {
        return false;
    }
    const auto * data = static_cast<const uint8_t *>(gguf_get_arr_data(gguf, data_id));
    if (data == nullptr) {
        return false;
    }
    out.assign(data + begin, data + end);
    return true;
}

bool tensor_f32(const TinyAsrModel & model, const char * name, std::vector<float> & out) {
    ggml_tensor * t = ggml_get_tensor(model.ctx_meta, name);
    if (t == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: missing tensor %s", name);
        return false;
    }
    const int64_t n = ggml_nelements(t);
    out.resize(static_cast<size_t>(n));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, static_cast<size_t>(n) * sizeof(float));
        return true;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(ggml_nbytes(t)));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const ggml_type_traits * traits = ggml_get_type_traits(t->type);
    if (traits == nullptr || traits->to_float == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: unsupported type %s for %s", ggml_type_name(t->type), name);
        return false;
    }
    traits->to_float(raw.data(), out.data(), n);
    return true;
}

bool expect_tensor(const TinyAsrModel & model, const std::string & name, std::initializer_list<int64_t> dims) {
    ggml_tensor * t = ggml_get_tensor(model.ctx_meta, name.c_str());
    if (t == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: missing tensor %s", name.c_str());
        return false;
    }
    size_t i = 0;
    for (const int64_t want : dims) {
        if (i >= GGML_MAX_DIMS || t->ne[i] != want) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: tensor %s has wrong shape", name.c_str());
            return false;
        }
        ++i;
    }
    // Added or multiplied into F32 activations; ggml aborts on other types.
    if ((ends_with(name, ".bias") || ends_with(name, ".bypass_scale")) && t->type != GGML_TYPE_F32) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: tensor %s must be F32", name.c_str());
        return false;
    }
    for (; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] != 1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: tensor %s has wrong shape", name.c_str());
            return false;
        }
    }
    return true;
}

bool validate_zapformer_tensors(const TinyAsrModel & model) {
    const TinyAsrHParams & hp      = model.hp;
    const int64_t          edim0   = hp.encoder_dims.front();
    const int64_t          n_langs = static_cast<int64_t>(hp.languages.size());
    bool                   ok      = true;
    const auto             require = [&](const std::string & name, std::initializer_list<int64_t> dims) {
        ok = expect_tensor(model, name, dims) && ok;
    };

    require("encoder_embed.conv.0.weight", { 3, 3, 1, 16 });
    require("encoder_embed.conv.0.bias", { 16 });
    require("encoder_embed.conv.3.weight", { 3, 3, 16, 64 });
    require("encoder_embed.conv.3.bias", { 64 });
    require("encoder_embed.conv.5.weight", { 3, 3, 64, 128 });
    require("encoder_embed.conv.5.bias", { 128 });
    require("encoder_embed.convnext.depthwise_conv.weight", { 7, 7, 1, 128 });
    require("encoder_embed.convnext.depthwise_conv.bias", { 128 });
    require("encoder_embed.convnext.pointwise_conv1.weight", { 128, 384 });
    require("encoder_embed.convnext.pointwise_conv1.bias", { 384 });
    require("encoder_embed.convnext.pointwise_conv2.weight", { 384, 128 });
    require("encoder_embed.convnext.pointwise_conv2.bias", { 128 });
    require("encoder_embed.out.weight", { 2432, edim0 });
    require("encoder_embed.out.bias", { edim0 });
    require("encoder.out_norm.scale", { 1 });
    require("encoder.out_norm.eps", { 1 });

    if (ok) {
        ggml_tensor * lang = ggml_get_tensor(model.ctx_meta, "lang_embed.weight");
        if (lang == nullptr || lang->ne[0] != edim0 || lang->ne[1] < n_langs || lang->ne[2] != 1 || lang->ne[3] != 1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: lang_embed.weight has wrong shape");
            ok = false;
        }
    }

    const auto require_f32_f16 = [&](const std::string & name) {
        ggml_tensor * t = ggml_get_tensor(model.ctx_meta, name.c_str());
        if (t != nullptr && t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: tensor %s must be F32 or F16", name.c_str());
            ok = false;
        }
    };
    for (const char * conv : { "encoder_embed.conv.0.weight", "encoder_embed.conv.3.weight",
                               "encoder_embed.conv.5.weight", "encoder_embed.convnext.depthwise_conv.weight" }) {
        require_f32_f16(conv);
    }
    for (size_t stack = 0; stack < hp.encoder_dims.size(); ++stack) {
        const int64_t     dim          = hp.encoder_dims[stack];
        const int64_t     factor       = hp.downsampling_factors[stack];
        const int64_t     full_dim     = edim0 * factor;
        const std::string stack_prefix = "encoder." + std::to_string(stack);
        require(stack_prefix + ".proj.weight", { full_dim, dim });
        require(stack_prefix + ".proj_t.weight", { dim, full_dim });
        require(stack_prefix + ".input_scale", { 1 });
        require(stack_prefix + ".residual_scales", { hp.num_encoder_layers[stack] + 1 });
        const int64_t heads          = hp.num_heads[stack];
        const int64_t qdim           = hp.query_head_dims[stack];
        const int64_t vdim           = hp.value_head_dims[stack];
        const int64_t pdim           = hp.pos_head_dims[stack];
        const int64_t kernel         = hp.cnn_module_kernels[stack];
        const int64_t qkp_channels   = heads * (2 * qdim + pdim);
        const int64_t value_channels = heads * vdim;
        for (int64_t layer = 0; ok && layer < hp.num_encoder_layers[stack]; ++layer) {
            const std::string prefix = stack_prefix + ".layer." + std::to_string(layer);
            require(prefix + ".self_attn.in_norm.scale", { 1 });
            require(prefix + ".self_attn.in_norm.eps", { 1 });
            require(prefix + ".self_attn.qkp_in_proj.weight", { dim, qkp_channels });
            require(prefix + ".self_attn.qkp_in_proj.bias", { qkp_channels });
            require(prefix + ".self_attn.rel_pos.weight", { 128, pdim, heads });
            require_f32_f16(prefix + ".self_attn.rel_pos.weight");
            require(prefix + ".self_attn.vg_in_proj.weight", { dim, 3 * value_channels });
            require(prefix + ".self_attn.vg_in_proj.bias", { 3 * value_channels });
            require(prefix + ".self_attn.weighted_mean.weights", { value_channels });
            require(prefix + ".self_attn.out_proj.weight", { value_channels, dim });
            require(prefix + ".self_attn.out_proj.bias", { dim });
            for (const char * which : { "1", "2" }) {
                if (kernel == 0 && std::strcmp(which, "2") == 0) {
                    continue;
                }
                const std::string ff = prefix + ".feed_forward" + which;
                ggml_tensor *     in = ggml_get_tensor(model.ctx_meta, (ff + ".in_proj.weight").c_str());
                if (in == nullptr || in->ne[0] != dim || in->ne[1] <= 0 || in->ne[2] != 1 || in->ne[3] != 1) {
                    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: feed_forward%s has wrong shape", which);
                    ok = false;
                } else {
                    require(ff + ".in_proj.bias", { in->ne[1] });
                    require(ff + ".out_proj.weight", { in->ne[1], dim });
                    require(ff + ".out_proj.bias", { dim });
                }
            }
            if (kernel > 0) {
                const std::string conv = prefix + ".conv_module";
                require_f32_f16(conv + ".depthwise_conv.weight");
                require(conv + ".in_proj.weight", { dim, 2 * dim });
                require(conv + ".in_proj.bias", { 2 * dim });
                require(conv + ".depthwise_conv.weight", { kernel, 1, dim });
                require(conv + ".weighted_mean.weights", { dim });
                require(conv + ".out_proj.weight", { dim, dim });
                require(conv + ".out_proj.bias", { dim });
            }
            require(prefix + ".norm.scale", { 1 });
            require(prefix + ".norm.offset", { 1 });
            require(prefix + ".norm.ballast_rms", { 1 });
            require(prefix + ".norm.ballast_frames", { 1 });
        }
    }

    const int64_t k2 = hp.dec_conv2_k;
    const int64_t k1 = k2 > 1 ? hp.context_size - (k2 - 1) : hp.context_size;
    // Zapformer stacks preserve width and the output regroup produces
    // encoder_dims.front() * output_downsampling_factor channels.
    require("joiner.encoder_proj.weight", { edim0 * hp.output_downsampling_factor, hp.joiner_dim });
    require("joiner.encoder_proj.bias", { hp.joiner_dim });
    require("decoder.embedding.weight", { hp.decoder_dim, hp.vocab_size });
    require("decoder.conv.weight", { k1, 4, hp.decoder_dim });
    if (k2 > 1) {
        require("decoder.conv2_dw.weight", { k2, 1, hp.decoder_dim });
        require("decoder.conv2_dw.bias", { hp.decoder_dim });
        require("decoder.conv2_in.weight", { hp.decoder_dim, hp.decoder_dim });
        require("decoder.conv2_in.bias", { hp.decoder_dim });
        require("decoder.conv2_out.weight", { hp.decoder_dim / 2, hp.decoder_dim });
        require("decoder.conv2_gate.g", { 1 });
    }
    require("joiner.decoder_proj.weight", { hp.decoder_dim, hp.joiner_dim });
    require("joiner.decoder_proj.bias", { hp.joiner_dim });
    require("joiner.output_linear.weight", { hp.joiner_dim, hp.vocab_size });
    require("joiner.output_linear.bias", { hp.vocab_size });
    if (ggml_get_tensor(model.ctx_meta, "joiner.duration_linear.weight") != nullptr) {
        require("joiner.duration_linear.weight", { hp.joiner_dim, 5 });
        require("joiner.duration_linear.bias", { 5 });
    }
    if (ggml_get_tensor(model.ctx_meta, "lang_dec.weight") != nullptr) {
        ggml_tensor * lang_dec = ggml_get_tensor(model.ctx_meta, "lang_dec.weight");
        if (lang_dec == nullptr || lang_dec->ne[0] != hp.decoder_dim || lang_dec->ne[1] < n_langs ||
            lang_dec->ne[2] != 1 || lang_dec->ne[3] != 1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: lang_dec.weight has wrong shape");
            ok = false;
        }
    }
    return ok;
}

bool validate_tinyasr_tensors(const TinyAsrModel & model) {
    const TinyAsrHParams & hp = model.hp;
    if (hp.zapformer) {
        return validate_zapformer_tensors(model);
    }
    const int64_t edim0   = hp.encoder_dims.front();
    const int64_t n_langs = static_cast<int64_t>(hp.languages.size());
    bool          ok      = true;
    const auto    require = [&](const std::string & name, std::initializer_list<int64_t> dims) {
        ok = expect_tensor(model, name, dims) && ok;
    };

    require("encoder_embed.conv.0.weight", { 3, 3, 1, 8 });
    require("encoder_embed.conv.0.bias", { 8 });
    require("encoder_embed.conv.4.weight", { 3, 3, 8, 32 });
    require("encoder_embed.conv.4.bias", { 32 });
    require("encoder_embed.conv.7.weight", { 3, 3, 32, 128 });
    require("encoder_embed.conv.7.bias", { 128 });
    require("encoder_embed.convnext.depthwise_conv.weight", { 7, 7, 1, 128 });
    require("encoder_embed.convnext.depthwise_conv.bias", { 128 });
    require("encoder_embed.convnext.pointwise_conv1.weight", { 128, 384 });
    require("encoder_embed.convnext.pointwise_conv1.bias", { 384 });
    require("encoder_embed.convnext.pointwise_conv2.weight", { 384, 128 });
    require("encoder_embed.convnext.pointwise_conv2.bias", { 128 });
    require("encoder_embed.out.weight", { 2432, edim0 });
    require("encoder_embed.out.bias", { edim0 });
    require("encoder_embed.out_norm.bias", { edim0 });
    require("encoder_embed.out_norm.log_scale", { 1 });

    if (ok) {
        ggml_tensor * lang = ggml_get_tensor(model.ctx_meta, "lang_embed.weight");
        if (lang == nullptr || lang->ne[0] != edim0 || lang->ne[1] < n_langs || lang->ne[2] != 1 || lang->ne[3] != 1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: lang_embed.weight has wrong shape");
            ok = false;
        }
    }

    const auto require_f32_f16 = [&](const std::string & name) {
        ggml_tensor * t = ggml_get_tensor(model.ctx_meta, name.c_str());
        if (t != nullptr && t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: tensor %s must be F32 or F16", name.c_str());
            ok = false;
        }
    };
    for (const char * conv : { "encoder_embed.conv.0.weight", "encoder_embed.conv.4.weight",
                               "encoder_embed.conv.7.weight", "encoder_embed.convnext.depthwise_conv.weight" }) {
        require_f32_f16(conv);
    }
    int64_t max_encoder_dim = 0;
    for (size_t stack = 0; stack < hp.encoder_dims.size(); ++stack) {
        const int64_t dim              = hp.encoder_dims[stack];
        const int64_t factor           = hp.downsampling_factors[stack];
        max_encoder_dim                = std::max(max_encoder_dim, dim);
        const std::string stack_prefix = "encoder." + std::to_string(stack);
        if (factor > 1) {
            require(stack_prefix + ".downsample.bias", { factor });
            require(stack_prefix + ".out_combiner.bypass_scale", { dim });
        }
        const int64_t heads             = hp.num_heads[stack];
        const int64_t qdim              = hp.query_head_dims[stack];
        const int64_t vdim              = hp.value_head_dims[stack];
        const int64_t pdim              = hp.pos_head_dims[stack];
        const int64_t kernel            = hp.cnn_module_kernels[stack];
        const int64_t query_channels    = heads * qdim;
        const int64_t value_channels    = heads * vdim;
        const int64_t position_channels = heads * pdim;
        for (int64_t layer = 0; ok && layer < hp.num_encoder_layers[stack]; ++layer) {
            const std::string prefix = stack_prefix + ".layer." + std::to_string(layer);
            require(prefix + ".bypass.bypass_scale", { dim });
            require(prefix + ".bypass_mid.bypass_scale", { dim });

            require(prefix + ".self_attn_weights.in_proj.weight", { dim, 2 * query_channels + position_channels });
            require(prefix + ".self_attn_weights.in_proj.bias", { 2 * query_channels + position_channels });
            require(prefix + ".self_attn_weights.linear_pos.weight", { hp.pos_dim, position_channels });
            for (const char * which : { "1", "2" }) {
                const std::string attn = prefix + ".self_attn" + which;
                require(attn + ".in_proj.weight", { dim, value_channels });
                require(attn + ".in_proj.bias", { value_channels });
                require(attn + ".out_proj.weight", { value_channels, dim });
                require(attn + ".out_proj.bias", { dim });
            }
            for (const char * which : { "1", "2", "3" }) {
                const std::string ff = prefix + ".feed_forward" + which;
                ggml_tensor *     in = ggml_get_tensor(model.ctx_meta, (ff + ".in_proj.weight").c_str());
                if (in == nullptr || in->ne[0] != dim || in->ne[1] <= 0 || in->ne[2] != 1 || in->ne[3] != 1) {
                    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: feed_forward%s has wrong shape", which);
                    ok = false;
                } else {
                    require(ff + ".in_proj.bias", { in->ne[1] });
                    require(ff + ".out_proj.weight", { in->ne[1], dim });
                    require(ff + ".out_proj.bias", { dim });
                }
            }

            ggml_tensor * nonlin_in =
                ggml_get_tensor(model.ctx_meta, (prefix + ".nonlin_attention.in_proj.weight").c_str());
            if (nonlin_in == nullptr || nonlin_in->ne[0] != dim || nonlin_in->ne[1] <= 0 || nonlin_in->ne[1] % 3 != 0 ||
                nonlin_in->ne[2] != 1 || nonlin_in->ne[3] != 1) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: nonlin_attention has wrong shape");
                ok = false;
            } else {
                const int64_t hidden = nonlin_in->ne[1] / 3;
                require(prefix + ".nonlin_attention.in_proj.bias", { 3 * hidden });
                require(prefix + ".nonlin_attention.out_proj.weight", { hidden, dim });
                require(prefix + ".nonlin_attention.out_proj.bias", { dim });
            }

            for (const char * which : { "1", "2" }) {
                const std::string conv = prefix + ".conv_module" + which;
                require(conv + ".in_proj.weight", { dim, 2 * dim });
                require(conv + ".in_proj.bias", { 2 * dim });
                require_f32_f16(conv + ".causal_conv.weight");
                require_f32_f16(conv + ".chunkwise_conv.weight");
                require(conv + ".causal_conv.weight", { kernel / 2 + 1, 1, dim });
                require(conv + ".causal_conv.bias", { dim });
                require(conv + ".chunkwise_conv.weight", { kernel, 1, dim });
                require(conv + ".chunkwise_conv.bias", { dim });
                require(conv + ".chunkwise_conv_scale", { kernel, dim, 2 });
                require(conv + ".out_proj.weight", { dim, dim });
                require(conv + ".out_proj.bias", { dim });
            }
            require(prefix + ".norm.bias", { dim });
            require(prefix + ".norm.log_scale", { 1 });
        }
    }

    require("encoder.downsample_output.bias", { 2 });
    require("joiner.encoder_proj.weight", { max_encoder_dim, hp.joiner_dim });
    require("joiner.encoder_proj.bias", { hp.joiner_dim });
    require("decoder.embedding.weight", { hp.decoder_dim, hp.vocab_size });
    require("decoder.conv.weight", { 2, 4, hp.decoder_dim });
    require("joiner.decoder_proj.weight", { hp.decoder_dim, hp.joiner_dim });
    require("joiner.decoder_proj.bias", { hp.joiner_dim });
    require("joiner.output_linear.weight", { hp.joiner_dim, hp.vocab_size });
    require("joiner.output_linear.bias", { hp.vocab_size });
    const bool has_lstm = ggml_get_tensor(model.ctx_meta, "decoder.lstm.weight_ih_l0") != nullptr;
    if (has_lstm) {
        require("decoder.lstm.weight_ih_l0", { hp.decoder_dim, 4 * hp.decoder_dim });
        require("decoder.lstm.weight_hh_l0", { hp.decoder_dim, 4 * hp.decoder_dim });
        require("decoder.lstm.bias_ih_l0", { 4 * hp.decoder_dim });
        require("decoder.lstm.bias_hh_l0", { 4 * hp.decoder_dim });
        require("decoder.lstm_proj.weight", { hp.decoder_dim, hp.decoder_dim });
        require("decoder.lstm_gate_m.g", { 1 });
    }
    const bool has_duration = ggml_get_tensor(model.ctx_meta, "joiner.duration_linear.weight") != nullptr;
    if (has_duration) {
        require("joiner.duration_linear.weight", { hp.joiner_dim, 5 });
        require("joiner.duration_linear.bias", { 5 });
    }
    const bool has_lang_dec = ggml_get_tensor(model.ctx_meta, "lang_dec.weight") != nullptr;
    if (has_lang_dec) {
        ggml_tensor * lang_dec = ggml_get_tensor(model.ctx_meta, "lang_dec.weight");
        if (lang_dec == nullptr || lang_dec->ne[0] != hp.decoder_dim || lang_dec->ne[1] < n_langs ||
            lang_dec->ne[2] != 1 || lang_dec->ne[3] != 1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: lang_dec.weight has wrong shape");
            ok = false;
        }
    }
    return ok;
}

}  // namespace

transcribe_status read_tinyasr_header(const gguf_context *       gguf,
                                      TinyAsrHParams &           hp,
                                      std::vector<std::string> & token_raw,
                                      std::vector<std::string> & token_piece,
                                      std::vector<uint8_t> &     banned,
                                      std::string &              variant) {
    if (gguf == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    // audio.cpp uses the "audiocpp" architecture for every model it packs, so
    // the family KV decides. Packs without the KV are judged by their config.
    std::string family;
    if (const KvResult kv = read_string_kv(gguf, "audiocpp.model_spec.family", family); kv == KvResult::BadType) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: audiocpp.model_spec.family is not a string");
        return TRANSCRIBE_ERR_GGUF;
    } else if (kv == KvResult::Ok && family != "tinyasr") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: unsupported audio.cpp model family \"%s\"", family.c_str());
        return TRANSCRIBE_ERR_UNSUPPORTED_ARCH;
    }
    std::vector<uint8_t> config_bytes;
    std::vector<uint8_t> tokens_bytes;
    if (!read_embedded_file(gguf, "config.json", config_bytes) ||
        !read_embedded_file(gguf, "tokens.json", tokens_bytes)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: GGUF is missing embedded config.json or tokens.json");
        return TRANSCRIBE_ERR_GGUF;
    }
    const std::string config(reinterpret_cast<const char *>(config_bytes.data()), config_bytes.size());
    const std::string tokens_json(reinterpret_cast<const char *>(tokens_bytes.data()), tokens_bytes.size());

    if (!parse_string_array(config, "languages", hp.languages) || hp.languages.empty()) {
        // Fall back to general.languages if the config did not list them.
        if (read_string_array_kv(gguf, "general.languages", hp.languages) != KvResult::Ok || hp.languages.empty()) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: config has no languages");
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    if (!parse_string_array(config, "language_own", hp.language_own) || hp.language_own.size() != hp.languages.size()) {
        hp.language_own.assign(hp.languages.size(), "");
    }
    const char * int_keys[] = { "vocab_size",   "shared_tokens", "tokens_per_language", "blank_id",
                                "context_size", "decoder_dim",   "joiner_dim",          "pos_dim" };
    int32_t *    int_dst[]  = { &hp.vocab_size,   &hp.shared_tokens, &hp.tokens_per_language, &hp.blank_id,
                                &hp.context_size, &hp.decoder_dim,   &hp.joiner_dim,          &hp.pos_dim };
    for (size_t i = 0; i < sizeof(int_keys) / sizeof(int_keys[0]); ++i) {
        if (!parse_i32(config, int_keys[i], *int_dst[i])) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: config missing %s", int_keys[i]);
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    int32_t optional = 0;
    if (parse_i32(config, "zapformer_arch", optional)) {
        hp.zapformer = optional != 0;
    }
    if (parse_i32(config, "output_downsampling_factor", optional)) {
        hp.output_downsampling_factor = optional;
    }
    if (parse_i32(config, "chunk", optional)) {
        hp.chunk = optional;
    }
    if (parse_i32(config, "left_context", optional)) {
        hp.left_context = optional;
    }
    if (parse_i32(config, "dec_conv2_k", optional)) {
        hp.dec_conv2_k = optional;
    }
    if (parse_i32(config, "first_block_all", optional)) {
        hp.first_block_all = optional != 0;
    }
    if (!parse_i32_array(config, "num_encoder_layers", hp.num_encoder_layers) ||
        !parse_i32_array(config, "downsampling_factors", hp.downsampling_factors) ||
        !parse_i32_array(config, "encoder_dims", hp.encoder_dims) ||
        !parse_i32_array(config, "num_heads", hp.num_heads) ||
        !parse_i32_array(config, "query_head_dims", hp.query_head_dims) ||
        !parse_i32_array(config, "value_head_dims", hp.value_head_dims) ||
        !parse_i32_array(config, "pos_head_dims", hp.pos_head_dims) ||
        !parse_i32_array(config, "cnn_module_kernels", hp.cnn_module_kernels)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: config has an incomplete encoder description");
        return TRANSCRIBE_ERR_GGUF;
    }
    const size_t stacks   = hp.num_encoder_layers.size();
    const auto   positive = [](const std::vector<int32_t> & values) {
        return std::all_of(values.begin(), values.end(), [](int32_t value) { return value > 0; });
    };
    const auto non_negative = [](const std::vector<int32_t> & values) {
        return std::all_of(values.begin(), values.end(), [](int32_t value) { return value >= 0; });
    };
    // The chunkwise convolution pads by kernel / 2 on both sides, which keeps
    // the frame count only for odd kernels.
    const auto all_odd = [](const std::vector<int32_t> & values) {
        return std::all_of(values.begin(), values.end(), [](int32_t value) { return value % 2 != 0; });
    };
    const bool token_blocks_ok =
        hp.zapformer ?
            (hp.tokens_per_language == 0 ?
                 hp.vocab_size == hp.shared_tokens :
                 hp.tokens_per_language > 0 && (hp.vocab_size - hp.shared_tokens) % hp.tokens_per_language == 0 &&
                     (hp.vocab_size - hp.shared_tokens) / hp.tokens_per_language ==
                         static_cast<int32_t>(hp.languages.size())) :
            hp.tokens_per_language > 0 && (hp.vocab_size - hp.shared_tokens) % hp.tokens_per_language == 0 &&
                (hp.vocab_size - hp.shared_tokens) / hp.tokens_per_language ==
                    static_cast<int32_t>(hp.languages.size());
    const bool context_ok = hp.zapformer ? hp.context_size >= 2 && hp.context_size <= 16 &&
                                               (hp.dec_conv2_k <= 1 || (hp.dec_conv2_k >= 2 && hp.dec_conv2_k <= 16 &&
                                                                        hp.context_size >= hp.dec_conv2_k)) :
                                           hp.context_size == 2 && hp.dec_conv2_k == 0;
    const bool kernel_ok  = hp.zapformer ? non_negative(hp.cnn_module_kernels) && hp.output_downsampling_factor >= 1 &&
                                               hp.output_downsampling_factor <= 16 :
                                           positive(hp.cnn_module_kernels) && all_odd(hp.cnn_module_kernels);
    const bool depth_ok =
        stacks <= kMaxStacks && std::all_of(hp.num_encoder_layers.begin(), hp.num_encoder_layers.end(),
                                            [](int32_t value) { return value <= kMaxLayersPerStack; });
    // Every stage and the output regroup reshape the padded frame axis, so the
    // largest factor must be a multiple of every smaller one.
    // Non-positive factors are rejected below and must not reach the modulo.
    bool zap_layout_ok = true;
    if (hp.zapformer && kernel_ok && positive(hp.downsampling_factors)) {
        int32_t ds_max = 1;
        for (const int32_t factor : hp.downsampling_factors) {
            ds_max = std::max(ds_max, factor);
        }
        if (ds_max % hp.output_downsampling_factor != 0) {
            zap_layout_ok = false;
        }
        for (const int32_t factor : hp.downsampling_factors) {
            if (ds_max % factor != 0) {
                zap_layout_ok = false;
            }
        }
    }
    // The chunkwise graphs split both spans evenly at every stack rate.
    bool stream_ok = hp.chunk > 0 && hp.chunk <= 1024 && hp.chunk % 2 == 0 && hp.left_context <= 1024;
    if (hp.zapformer && hp.output_downsampling_factor >= 1) {
        stream_ok = stream_ok && hp.chunk % hp.output_downsampling_factor == 0;
    }
    if (stream_ok && positive(hp.downsampling_factors)) {
        for (const int32_t factor : hp.downsampling_factors) {
            stream_ok = stream_ok && hp.chunk % factor == 0 && hp.left_context % factor == 0;
        }
    }
    if (stacks == 0 || hp.downsampling_factors.size() != stacks || hp.encoder_dims.size() != stacks ||
        hp.num_heads.size() != stacks || hp.query_head_dims.size() != stacks || hp.value_head_dims.size() != stacks ||
        hp.pos_head_dims.size() != stacks || hp.cnn_module_kernels.size() != stacks || !context_ok ||
        hp.languages.empty() || hp.shared_tokens <= hp.blank_id || hp.blank_id < 0 ||
        hp.vocab_size < hp.shared_tokens || !token_blocks_ok || hp.decoder_dim <= 0 || hp.joiner_dim <= 0 ||
        (!hp.zapformer && hp.pos_dim <= 0) || hp.decoder_dim % 4 != 0 || hp.downsampling_factors.front() != 1 ||
        !positive(hp.num_encoder_layers) || !positive(hp.downsampling_factors) || !positive(hp.encoder_dims) ||
        !positive(hp.num_heads) || !positive(hp.query_head_dims) || !positive(hp.value_head_dims) ||
        !positive(hp.pos_head_dims) || hp.chunk <= 0 || hp.left_context < 0 || !kernel_ok || !depth_ok ||
        !zap_layout_ok || !stream_ok) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: inconsistent configuration");
        return TRANSCRIBE_ERR_GGUF;
    }

    std::vector<std::string> tokens;
    if (!parse_tokens(tokens_json, tokens) || static_cast<int32_t>(tokens.size()) != hp.vocab_size) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: tokens.json does not match vocab_size");
        return TRANSCRIBE_ERR_GGUF;
    }
    token_raw = tokens;
    token_piece.resize(tokens.size());
    banned.assign(tokens.size(), 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        token_piece[i] = token_text(tokens[i]);
        // Author TinyASR treats token 12 as the end-of-utterance marker, not
        // text (src/text.rs EOU_TOKEN); duplicate quote pieces in the
        // per-language blocks stay ordinary punctuation.
        banned[i]      = i == 12 ? 1 : 0;
    }

    variant = "tinyasr";
    return TRANSCRIBE_OK;
}

transcribe_status fill_tinyasr_host(TinyAsrModel & model) {
    if (!validate_tinyasr_tensors(model)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    // Decoder matrices are quantized; copy them to F32 once.
    if (!tensor_f32(model, "decoder.embedding.weight", model.decoder.embedding) ||
        !tensor_f32(model, "decoder.conv.weight", model.decoder.context_kernel) ||
        !tensor_f32(model, "joiner.decoder_proj.weight", model.decoder.decoder_proj_w) ||
        !tensor_f32(model, "joiner.decoder_proj.bias", model.decoder.decoder_proj_b) ||
        !tensor_f32(model, "joiner.output_linear.weight", model.decoder.joiner_w) ||
        !tensor_f32(model, "joiner.output_linear.bias", model.decoder.joiner_b)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    const size_t vocab = static_cast<size_t>(model.hp.vocab_size);
    const size_t ddim  = static_cast<size_t>(model.hp.decoder_dim);
    const size_t jdim  = static_cast<size_t>(model.hp.joiner_dim);
    const size_t width = 4;
    const size_t k2    = model.hp.dec_conv2_k > 1 ? static_cast<size_t>(model.hp.dec_conv2_k) : 0;
    const size_t k1 =
        k2 > 0 ? static_cast<size_t>(model.hp.context_size) - (k2 - 1) : static_cast<size_t>(model.hp.context_size);
    if (model.decoder.embedding.size() != vocab * ddim || model.decoder.context_kernel.size() != ddim * width * k1 ||
        model.decoder.decoder_proj_w.size() != jdim * ddim || model.decoder.decoder_proj_b.size() != jdim ||
        model.decoder.joiner_w.size() != vocab * jdim || model.decoder.joiner_b.size() != vocab) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: decoder tensor sizes do not match config");
        return TRANSCRIBE_ERR_GGUF;
    }
    if (k2 > 1) {
        std::vector<float> gate;
        if (!tensor_f32(model, "decoder.conv2_dw.weight", model.decoder.conv2_dw_w) ||
            !tensor_f32(model, "decoder.conv2_dw.bias", model.decoder.conv2_dw_b) ||
            !tensor_f32(model, "decoder.conv2_in.weight", model.decoder.conv2_in_w) ||
            !tensor_f32(model, "decoder.conv2_in.bias", model.decoder.conv2_in_b) ||
            !tensor_f32(model, "decoder.conv2_out.weight", model.decoder.conv2_out_w) ||
            !tensor_f32(model, "decoder.conv2_gate.g", gate) || gate.size() != 1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: could not read conv2 decoder tensors");
            return TRANSCRIBE_ERR_GGUF;
        }
        if (model.decoder.conv2_dw_w.size() != ddim * k2 || model.decoder.conv2_dw_b.size() != ddim ||
            model.decoder.conv2_in_w.size() != ddim * ddim || model.decoder.conv2_in_b.size() != ddim ||
            model.decoder.conv2_out_w.size() != ddim * (ddim / 2)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: conv2 decoder tensor sizes do not match config");
            return TRANSCRIBE_ERR_GGUF;
        }
        model.decoder.conv2_k    = static_cast<int32_t>(k2);
        model.decoder.conv2_gate = gate[0];
        model.decoder.has_conv2  = true;
    }
    if (ggml_get_tensor(model.ctx_meta, "decoder.lstm.weight_ih_l0") != nullptr) {
        std::vector<float> gate;
        if (!tensor_f32(model, "decoder.lstm.weight_ih_l0", model.decoder.lstm_w_ih) ||
            !tensor_f32(model, "decoder.lstm.weight_hh_l0", model.decoder.lstm_w_hh) ||
            !tensor_f32(model, "decoder.lstm.bias_ih_l0", model.decoder.lstm_b_ih) ||
            !tensor_f32(model, "decoder.lstm.bias_hh_l0", model.decoder.lstm_b_hh) ||
            !tensor_f32(model, "decoder.lstm_proj.weight", model.decoder.lstm_proj) ||
            !tensor_f32(model, "decoder.lstm_gate_m.g", gate) || gate.size() != 1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: could not read recurrent decoder tensors");
            return TRANSCRIBE_ERR_GGUF;
        }
        if (model.decoder.lstm_w_ih.size() != 4 * ddim * ddim || model.decoder.lstm_w_hh.size() != 4 * ddim * ddim ||
            model.decoder.lstm_b_ih.size() != 4 * ddim || model.decoder.lstm_b_hh.size() != 4 * ddim ||
            model.decoder.lstm_proj.size() != ddim * ddim) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: recurrent decoder tensor sizes do not match config");
            return TRANSCRIBE_ERR_GGUF;
        }
        model.decoder.lstm_gate_m = gate[0];
        model.decoder.has_lstm    = true;
    }
    if (ggml_get_tensor(model.ctx_meta, "joiner.duration_linear.weight") != nullptr) {
        if (!tensor_f32(model, "joiner.duration_linear.weight", model.decoder.duration_w) ||
            !tensor_f32(model, "joiner.duration_linear.bias", model.decoder.duration_b) ||
            model.decoder.duration_w.size() != 5 * jdim || model.decoder.duration_b.size() != 5) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: could not read duration tensors");
            return TRANSCRIBE_ERR_GGUF;
        }
        model.decoder.has_duration = true;
    }
    if (ggml_get_tensor(model.ctx_meta, "lang_dec.weight") != nullptr) {
        if (!tensor_f32(model, "lang_dec.weight", model.decoder.lang_dec) ||
            model.decoder.lang_dec.size() < model.hp.languages.size() * ddim) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: could not read decoder language embeddings");
            return TRANSCRIBE_ERR_GGUF;
        }
        model.decoder.has_lang_dec = true;
    }

    // Small host constants needed by the graph builder and language table.
    for (ggml_tensor * t = ggml_get_first_tensor(model.ctx_meta); t != nullptr;
         t               = ggml_get_next_tensor(model.ctx_meta, t)) {
        const std::string name = t->name;
        const bool        host_tensor =
            name == "lang_embed.weight" || name == "encoder.downsample_output.bias" ||
            ends_with(name, ".linear_pos.weight") || ends_with(name, ".log_scale") ||
            ends_with(name, ".chunkwise_conv_scale") || ends_with(name, ".downsample.bias") ||
            (model.hp.zapformer && (ends_with(name, ".scale") || ends_with(name, ".eps") ||
                                    ends_with(name, ".offset") || ends_with(name, ".ballast_rms") ||
                                    ends_with(name, ".ballast_frames") || ends_with(name, ".weighted_mean.weights") ||
                                    ends_with(name, ".residual_scales") || ends_with(name, ".input_scale")));
        if (!host_tensor) {
            continue;
        }
        std::vector<float> values;
        if (!tensor_f32(model, t->name, values)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        model.host.emplace(name, std::move(values));
    }
    const auto lang_it = model.host.find("lang_embed.weight");
    if (lang_it == model.host.end()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: missing lang_embed.weight");
        return TRANSCRIBE_ERR_GGUF;
    }
    const size_t n_langs = model.hp.languages.size();
    const size_t edim    = static_cast<size_t>(model.hp.encoder_dims.front());
    if (lang_it->second.size() < n_langs * edim) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: lang_embed.weight is too small");
        return TRANSCRIBE_ERR_GGUF;
    }
    model.language_embeddings.assign(lang_it->second.begin(), lang_it->second.begin() + n_langs * edim);
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::tinyasr
