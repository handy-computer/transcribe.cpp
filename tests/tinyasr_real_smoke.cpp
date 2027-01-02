// Structural checks on the converted en-ru-uk F32 checkpoint.
#include "arch/tinyasr/tinyasr.h"
#include "ggml.h"
#include "transcribe.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace {

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

void check_shape(const transcribe::tinyasr::Weights & weights, const char * name, int a, int b, int c = 1, int d = 1) {
    const auto          it = weights.tensors.find(name);
    const ggml_tensor * t  = it == weights.tensors.end() ? nullptr : it->second;
    if (!t || !t->data || t->type != GGML_TYPE_F32 || t->ne[0] != a || t->ne[1] != b || t->ne[2] != c ||
        t->ne[3] != d) {
        std::fprintf(stderr, "FAIL %s: expected populated F32 [%d, %d, %d, %d]\n", name, a, b, c, d);
        ++failures;
    }
}

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_TINYASR_GGUF");
    if (!path || !*path || !std::filesystem::exists(path)) {
        std::fprintf(stderr, "TRANSCRIBE_TINYASR_GGUF unset or missing; skipping\n");
        return 77;
    }
    transcribe_model_load_params params;
    transcribe_model_load_params_init(&params);
    params.backend           = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    const auto         st    = transcribe_model_load_file(path, &params, &model);
    if (st != TRANSCRIBE_OK || !model || std::strcmp(transcribe_model_arch_string(model), "tinyasr") != 0) {
        std::fprintf(stderr, "FAIL loading TinyASR: %s\n", transcribe_status_string(st));
        transcribe_model_free(model);
        return EXIT_FAILURE;
    }
    CHECK(std::strcmp(transcribe_model_variant_string(model), "tinyasr-en-ru-uk") == 0);
    CHECK(transcribe_model_backend(model)[0] != '\0');
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    CHECK(caps.native_sample_rate == 16000 && caps.max_audio_ms == 0);
    CHECK(!caps.supports_translate && !caps.supports_language_detect && caps.supports_streaming);
    CHECK(transcribe_model_supports(model, TRANSCRIBE_FEATURE_LONG_FORM));
    CHECK(caps.max_timestamp_kind == TRANSCRIBE_TIMESTAMPS_TOKEN);
    CHECK(caps.n_languages == 3 && caps.languages && std::strcmp(caps.languages[0], "en") == 0 &&
          std::strcmp(caps.languages[1], "ru") == 0 && std::strcmp(caps.languages[2], "uk") == 0);

    const auto * tiny = static_cast<const transcribe::tinyasr::TinyASRModel *>(model);
    CHECK(tiny->tok.n_tokens() == 3104 && tiny->tok.blank_id() == 0);
    CHECK(tiny->tok.is_control(12));  // v5tok end-of-utterance marker
    const auto & weights = tiny->weights;
    CHECK(weights.tensors.size() == 794);
    check_shape(weights, "encoder_embed.conv.7.weight", 3, 3, 32, 128);
    check_shape(weights, "lang_embed.weight", 192, 16);
    check_shape(weights, "enc.3.2.attn.in_proj.weight", 512, 544);
    check_shape(weights, "enc.5.1.conv2.dw.chunkwise_conv_scale", 31, 256, 2);
    check_shape(weights, "decoder.lstm.weight_ih_l0", 512, 2048);
    check_shape(weights, "joiner.output_linear.weight", 512, 3104);
    check_shape(weights, "joiner.duration_linear.weight", 512, 5);
    transcribe_model_free(model);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
