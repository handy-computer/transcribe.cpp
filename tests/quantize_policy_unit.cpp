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
        { "enc.embed.weight",  560 }, // sensevoice prefix-token table
        { "lang.embed.weight", 128 }, // gigaam multilingual language slots
    };

    // Linear operands of the GigaAM Multilingual-v2 conditioning path.
    const Table linear[] = {
        { "lang.film.3.weight",       128  },
        { "lang.fusion.0.emb.weight", 128  },
        { "lang.fusion.0.weight",     1024 },
        { "lang.fusion.1.weight",     2048 },
    };

    // TinyASR arch-scoped policy (adapted from PR #350's zipformer slice,
    // extended to Zapformer). F32-only tables, conv kernels, dense conv
    // module projections and linear weights.
    const Table tinyasr_f32[] = {
        { "lang_embed.weight",                     192  },
        { "lang_dec.weight",                       512  },
        { "encoder_embed.out_norm.log_scale",      1    },
        { "enc.0.0.sa.rel_pos.weight",             128  },
        { "enc.2.proj.weight",                     1024 },
        { "enc.0.0.bypass.bypass_scale",           192  },
        { "enc.0.0.conv1.dw.chunkwise_conv_scale", 31   },
        { "enc.0.0.conv1.in_proj.bias",            384  },
        { "enc.0.0.sa.wmean.weights",              256  },
        { "enc.2.0.conv.wmean.weights",            512  },
        { "enc.0.0.norm.ballast_frames",           1    },
        { "enc.out_norm.eps",                      1    },
        { "decoder.lstm_gate_m.g",                 1    },
        { "decoder.conv2_gate.g",                  1    },
        { "decoder.conv2_dw.bias",                 512  },
        { "decoder.lstm.bias_ih_l0",               2048 },
    };
    const Table tinyasr_conv[] = {
        { "encoder_embed.conv.4.weight",                   3  },
        { "encoder_embed.conv.7.weight",                   3  },
        { "encoder_embed.convnext.pointwise_conv1.weight", 1  },
        { "enc.0.0.conv1.dw.causal_conv.weight",           16 },
        { "enc.0.0.conv2.dw.chunkwise_conv.weight",        31 },
        { "enc.2.0.conv.dw.weight",                        31 },
        { "decoder.conv.weight",                           2  },
        { "decoder.conv2_dw.weight",                       4  },
    };
    const Table tinyasr_linear[] = {
        { "encoder_embed.out.weight",      2432 },
        { "enc.0.0.attn.in_proj.weight",   192  },
        { "enc.0.0.conv1.out_proj.weight", 512  },
        { "enc.2.0.conv.in_proj.weight",   512  },
        { "enc.2.0.conv.out_proj.weight",  512  },
        { "enc.0.0.sa.qkp_in_proj.weight", 512  },
        { "enc.0.0.sa.vg_in_proj.weight",  512  },
        { "decoder.embedding.weight",      512  },
        { "decoder.lstm.weight_ih_l0",     512  },
        { "decoder.lstm.weight_hh_l0",     512  },
        { "decoder.lstm_proj.weight",      512  },
        { "decoder.conv2_in.weight",       512  },
        { "decoder.conv2_out.weight",      512  },
        { "joiner.output_linear.weight",   512  },
        { "joiner.duration_linear.weight", 512  },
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
        for (const auto & t : tinyasr_f32) {
            expect(resolve_target_type(p, t.name, t.ne0, "tinyasr") == GGML_TYPE_F32, p.name, t.name, "expected F32");
        }
        for (const auto & t : tinyasr_conv) {
            expect(resolve_target_type(p, t.name, t.ne0, "tinyasr") == p.conv, p.name, t.name, "expected conv policy");
        }
        for (const auto & t : tinyasr_linear) {
            const auto target = t.ne0 % ggml_blck_size(p.linear_main) == 0 ? p.linear_main : p.linear_fallback;
            expect(resolve_target_type(p, t.name, t.ne0, "tinyasr") == target, p.name, t.name,
                   "expected linear policy");
        }
        const char * pos = "enc.0.0.attn.linear_pos.weight";
        expect(resolve_target_type(p, pos, 48, "tinyasr") == GGML_TYPE_F16, p.name, pos, "expected F16 floor");
        expect(resolve_target_type(p, "lang_embed.weight", 512, "other") == p.linear_main, p.name, "lang_embed.weight",
               "TinyASR override leaked to another family");
        expect(resolve_target_type(p, "decoder.conv2_dw.weight", 512, "other") == p.linear_main, p.name,
               "decoder.conv2_dw.weight", "TinyASR override leaked to another family");
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "quantize_policy_unit: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("quantize_policy_unit: OK (%zu presets)\n", n);
    return EXIT_SUCCESS;
}
