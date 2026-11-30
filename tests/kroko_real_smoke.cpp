
#include "arch/kroko/kroko.h"
#include "transcribe.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

bool check(bool condition, const char * description) {
    if (!condition) {
        std::fprintf(stderr, "Kroko structural smoke failed: %s\n", description);
    }
    return condition;
}

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_KROKO_GGUF");
    if (path == nullptr || *path == '\0') {
        std::fprintf(stderr,
                     "Set TRANSCRIBE_KROKO_GGUF to a converted F32 or quantized Kroko model to run this test.\n");
        return 77;
    }

    transcribe_model_load_params params;
    transcribe_model_load_params_init(&params);
    params.backend            = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * loaded = nullptr;
    const auto         status = transcribe_model_load_file(path, &params, &loaded);
    const std::unique_ptr<transcribe_model, decltype(&transcribe_model_free)> model(loaded, transcribe_model_free);
    if (!check(status == TRANSCRIBE_OK && model != nullptr, transcribe_status_string(status)) ||
        !check(std::strcmp(transcribe_model_arch_string(model.get()), "kroko") == 0, "architecture")) {
        return EXIT_FAILURE;
    }

    bool ok =
        check(std::strcmp(transcribe_model_variant_string(model.get()), "kroko-asr-xl-en-offline") == 0, "variant");
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    ok &= check(transcribe_model_get_capabilities(model.get(), &caps) == TRANSCRIBE_OK &&
                    caps.native_sample_rate == 16000 && caps.n_languages == 1 && caps.languages != nullptr &&
                    std::strcmp(caps.languages[0], "en") == 0 && caps.max_audio_ms == 60000 &&
                    caps.max_timestamp_kind == TRANSCRIBE_TIMESTAMPS_NONE && !caps.supports_streaming &&
                    !caps.supports_translate && !caps.supports_language_detect,
                "English offline capabilities and limits");

    const auto & kroko = static_cast<const transcribe::kroko::Model &>(*model);
    ok &= check(kroko.hp.n_layers == 19 && kroko.hp.n_stacks == 6 && kroko.hp.subsampling_factor == 4 &&
                    kroko.hp.predictor_context == 2 && kroko.hp.encoder_out_dim == 512 && kroko.hp.joiner_dim == 512 &&
                    kroko.tok.n_tokens() == 1000,
                "encoder and predictor metadata");
    ok &= check(kroko.w.size() == 858, "tensor count");

    ggml_type expected_projection_type = GGML_TYPE_COUNT;
    if (std::strstr(path, "-F32.gguf") != nullptr) {
        expected_projection_type = GGML_TYPE_F32;
    } else if (std::strstr(path, "-F16.gguf") != nullptr) {
        expected_projection_type = GGML_TYPE_F16;
    } else if (std::strstr(path, "-Q8_0.gguf") != nullptr) {
        expected_projection_type = GGML_TYPE_Q8_0;
    } else if (std::strstr(path, "-Q6_K.gguf") != nullptr) {
        expected_projection_type = GGML_TYPE_Q6_K;
    } else if (std::strstr(path, "-Q5_K_M.gguf") != nullptr) {
        expected_projection_type = GGML_TYPE_Q5_K;
    } else if (std::strstr(path, "-Q4_K_M.gguf") != nullptr) {
        expected_projection_type = GGML_TYPE_Q4_K;
    }
    const auto tensor_type = [&](const char * name) {
        return kroko.w.at(name).type;
    };
    ok &=
        check(expected_projection_type != GGML_TYPE_COUNT && tensor_type("enc.proj.weight") == expected_projection_type,
              "encoder projection exact stored dtype");
    ok &= check(tensor_type("pred.decoder.embedding.weight") == GGML_TYPE_F32 &&
                    tensor_type("pred.decoder.conv.weight") == GGML_TYPE_F32 &&
                    tensor_type("joint.output_linear.weight") == GGML_TYPE_F32,
                "host predictor/joiner tensors stay F32");
    ok &= check(tensor_type("enc.embed.conv.0.weight") == GGML_TYPE_F32 &&
                    tensor_type("enc.s0l0.conv_module1.depthwise_conv.weight") == GGML_TYPE_F32 &&
                    tensor_type("enc.s0l0.norm.log_scale") == GGML_TYPE_F32,
                "host convolution/norm tensors stay F32");

    const struct {
        const char *           name;
        std::array<int64_t, 4> shape;
    } tensors[] = {
        { "enc.embed.convnext.depthwise_conv.weight",  { 7, 7, 1, 128 }    },
        { "enc.s3l0.self_attn_weights.in_proj.weight", { 768, 544, 1, 1 }  },
        { "enc.proj.weight",                           { 768, 512, 1, 1 }  },
        { "pred.decoder.conv.weight",                  { 2, 4, 512, 1 }    },
        { "joint.output_linear.weight",                { 512, 1000, 1, 1 } },
    };

    for (const auto & expected : tensors) {
        const auto found = kroko.w.find(expected.name);
        ok &= check(found != kroko.w.end() && found->second.ne == expected.shape && found->second.values != nullptr,
                    expected.name);
    }
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
