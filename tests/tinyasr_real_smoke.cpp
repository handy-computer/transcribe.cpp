// tinyasr_real_smoke.cpp - real-model TinyASR structural smoke.
//
// Loads a TinyASR GGUF (F32 reference or quantized) through the public C ABI
// and verifies the loader's hparams, capabilities, tensor catalog and target
// shapes. Runtime gating: set TRANSCRIBE_TINYASR_GGUF to the GGUF path; unset
// exits 77 so default ctest stays hermetic.

#include "arch/tinyasr/tinyasr.h"
#include "ggml.h"
#include "transcribe.h"

#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CHECK_EQ(actual, expected)                                                                               \
    do {                                                                                                         \
        const long long _a = static_cast<long long>(actual);                                                     \
        const long long _e = static_cast<long long>(expected);                                                   \
        if (_a != _e) {                                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s = %lld, expected %lld\n", __FILE__, __LINE__, #actual, _a, _e); \
            ++g_failures;                                                                                        \
        }                                                                                                        \
    } while (0)

bool file_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

void check_shape(const char * label, const ggml_tensor * t, const std::vector<int64_t> & want) {
    if (t == nullptr) {
        std::fprintf(stderr, "FAIL shape %s: tensor is null\n", label);
        ++g_failures;
        return;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t w = i < static_cast<int>(want.size()) ? want[static_cast<size_t>(i)] : 1;
        if (t->ne[i] != w) {
            std::fprintf(stderr, "FAIL shape %s: ne[%d] = %lld, expected %lld\n", label, i,
                         static_cast<long long>(t->ne[i]), static_cast<long long>(w));
            ++g_failures;
        }
    }
}

}  // namespace

int main() {
    const char * env = std::getenv("TRANSCRIBE_TINYASR_GGUF");
    if (env == nullptr || env[0] == '\0') {
        std::fprintf(stderr, "tinyasr_real_smoke: TRANSCRIBE_TINYASR_GGUF not set; skipping\n");
        return 77;
    }
    if (!file_exists(env)) {
        std::fprintf(stderr, "tinyasr_real_smoke: file not found: %s\n", env);
        return 77;
    }

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                    = TRANSCRIBE_BACKEND_CPU;
    transcribe_model *      model = nullptr;
    const transcribe_status st    = transcribe_model_load_file(env, &mp, &model);
    if (st != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "FAIL load: %s\n", transcribe_status_string(st));
        return EXIT_FAILURE;
    }

    CHECK(std::strcmp(transcribe_model_arch_string(model), "audiocpp") == 0);
    CHECK(std::strcmp(transcribe_model_variant_string(model), "tinyasr") == 0);

    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    CHECK_EQ(caps.native_sample_rate, 16000);
    CHECK_EQ(caps.max_audio_ms, 30000);
    CHECK_EQ(caps.max_timestamp_kind, TRANSCRIBE_TIMESTAMPS_TOKEN);
    CHECK(!caps.supports_language_detect);
    CHECK(!caps.supports_translate);
    CHECK(caps.supports_streaming);
    CHECK(caps.n_languages >= 1);

    const auto * tm = static_cast<const transcribe::tinyasr::TinyAsrModel *>(model);
    const auto & hp = tm->hp;
    CHECK_EQ(caps.n_languages, static_cast<int32_t>(hp.languages.size()));
    if (caps.n_languages > 0 && caps.languages != nullptr && !hp.languages.empty()) {
        CHECK(std::strcmp(caps.languages[0], hp.languages[0].c_str()) == 0);
    }
    CHECK(hp.vocab_size > 0);
    CHECK(hp.shared_tokens > 0);
    CHECK(hp.tokens_per_language >= 0);
    CHECK_EQ(hp.blank_id, 0);
    CHECK(hp.context_size >= 2);
    CHECK(hp.decoder_dim > 0 && hp.decoder_dim % 128 == 0);
    CHECK(hp.joiner_dim > 0);
    CHECK(hp.pos_dim >= 0);
    CHECK(!hp.encoder_dims.empty());
    CHECK(hp.num_encoder_layers.size() == hp.encoder_dims.size());
    CHECK(hp.encoder_dim() > 0);
    if (!hp.zapformer) {
        CHECK(hp.pos_dim > 0);
    }

    int n_tensors = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(tm->ctx_meta); t != nullptr;
         t               = ggml_get_next_tensor(tm->ctx_meta, t)) {
        ++n_tensors;
    }
    CHECK(n_tensors > 0);

    check_shape("encoder_embed.out.weight", ggml_get_tensor(tm->ctx_meta, "encoder_embed.out.weight"),
                { 2432, hp.encoder_dims.front() });
    check_shape("decoder.embedding.weight", ggml_get_tensor(tm->ctx_meta, "decoder.embedding.weight"),
                { hp.decoder_dim, hp.vocab_size });
    check_shape("joiner.output_linear.weight", ggml_get_tensor(tm->ctx_meta, "joiner.output_linear.weight"),
                { hp.joiner_dim, hp.vocab_size });
    check_shape("joiner.encoder_proj.weight", ggml_get_tensor(tm->ctx_meta, "joiner.encoder_proj.weight"),
                { hp.joiner_dim, hp.joiner_dim });
    if (!hp.zapformer) {
        // The primary Zipformer pack has the full Zipformer2 encoder shape
        // and tensor count; other Zipformer packs may differ, so only assert
        // the exact catalog on the known reference pack.
        if (hp.vocab_size == 4128) {
            check_shape("encoder_embed.conv.7.weight", ggml_get_tensor(tm->ctx_meta, "encoder_embed.conv.7.weight"),
                        { 3, 3, 32, 128 });
            check_shape("encoder.3.layer.0.feed_forward1.in_proj.weight",
                        ggml_get_tensor(tm->ctx_meta, "encoder.3.layer.0.feed_forward1.in_proj.weight"), { 512, 1152 });
            CHECK_EQ(n_tensors, 771);
        }
    } else {
        check_shape("encoder_embed.conv.0.weight", ggml_get_tensor(tm->ctx_meta, "encoder_embed.conv.0.weight"),
                    { 3, 3, 1, 16 });
        check_shape("encoder_embed.convnext.depthwise_conv.weight",
                    ggml_get_tensor(tm->ctx_meta, "encoder_embed.convnext.depthwise_conv.weight"), { 7, 7, 1, 128 });
    }

    transcribe_model_free(model);
    if (g_failures != 0) {
        std::fprintf(stderr, "tinyasr_real_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "tinyasr_real_smoke: ok\n");
    return EXIT_SUCCESS;
}
