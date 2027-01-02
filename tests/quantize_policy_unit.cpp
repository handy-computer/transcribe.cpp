// quantize_policy_unit.cpp - unit test for transcribe-quantize's policy table.
//
// Some loaders read a tensor through a GET_F32 slot because the graph feeds
// it to ggml_get_rows as a small lookup table. If the quantizer's policy
// routes such a tensor to the Linear bucket, every quantized GGUF of that
// model fails to load while the F32 reference still works, so the gap only
// shows once the quant matrix is produced. This pins those tables to F32 for
// every preset, and pins that the neighbouring GigaAM Multilingual-v2
// conditioning projections land on a type whose block size fits their
// 128-wide rows.

#include "policy.h"

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

void expect(bool ok, const char * preset, const char * name, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s %s: %s\n", preset, name, what);
        ++g_failures;
    }
}

}  // namespace

int main() {
    using transcribe::quantize::preset_table;
    using transcribe::quantize::resolve_target_type;

    // F32-only get_rows tables: name and ne0.
    struct Table {
        const char * name;
        int64_t      ne0;
    };

    const Table f32_tables[] = {
        { "enc.embed.weight",                                  560 }, // sensevoice prefix-token table
        { "lang.embed.weight",                                 128 }, // gigaam multilingual language slots
        // tinyasr zapformer: transposed rel_pos, host-read means/scalars, lang table
        { "encoder.0.layer.0.self_attn.rel_pos.weight",        128 },
        { "encoder.0.layer.0.self_attn.weighted_mean.weights", 256 },
        { "encoder.0.layer.0.norm.scale",                      1   },
        { "encoder.0.layer.0.norm.eps",                        1   },
        { "encoder.0.layer.0.norm.offset",                     1   },
        { "encoder.0.layer.0.norm.ballast_rms",                1   },
        { "encoder.0.layer.0.norm.ballast_frames",             1   },
        { "encoder.out_norm.scale",                            1   },
        { "encoder.out_norm.eps",                              1   },
        { "encoder.0.layer.0.self_attn.in_norm.scale",         1   },
        { "encoder.0.layer.0.self_attn.in_norm.eps",           1   },
        { "encoder.0.residual_scales",                         5   },
        { "encoder.0.input_scale",                             1   },
        { "lang_dec.weight",                                   512 },
    };

    // Linear operands of the GigaAM Multilingual-v2 conditioning path.
    const Table linear[] = {
        { "lang.film.3.weight",       128  },
        { "lang.fusion.0.emb.weight", 128  },
        { "lang.fusion.0.weight",     1024 },
        { "lang.fusion.1.weight",     2048 },
    };

    size_t       n       = 0;
    const auto * presets = preset_table(n);
    for (size_t i = 0; i < n; ++i) {
        const auto & p = presets[i];
        for (const auto & t : f32_tables) {
            expect(resolve_target_type(p, t.name, t.ne0) == GGML_TYPE_F32, p.name, t.name, "expected F32");
        }
        for (const auto & t : linear) {
            const ggml_type type = resolve_target_type(p, t.name, t.ne0);
            expect(t.ne0 % ggml_blck_size(type) == 0, p.name, t.name, "block size does not divide ne0");
        }
    }

    // Conformer relative-position projection is an ordinary mul_mat operand
    // in Parakeet/Canary/Cohere/Sortformer; a TinyASR-only name match must not
    // pull it into Norm and leave a d_model^2 matrix unquantized.
    const Table conformer_linear[] = {
        { "enc.blocks.0.attn.linear_pos.weight", 512 },
        { "enc.blocks.0.attn.linear_pos.weight", 384 },
    };
    const auto * q4 = transcribe::quantize::find_preset("Q4_K_M");
    for (const auto & t : conformer_linear) {
        const ggml_type type = resolve_target_type(*q4, t.name, t.ne0);
        expect(type != GGML_TYPE_F32 && type != GGML_TYPE_F16, q4->name, t.name, "expected a quantized type");
        expect(t.ne0 % ggml_blck_size(type) == 0, q4->name, t.name, "block size does not divide ne0");
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "quantize_policy_unit: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("quantize_policy_unit: OK (%zu presets)\n", n);
    return EXIT_SUCCESS;
}
