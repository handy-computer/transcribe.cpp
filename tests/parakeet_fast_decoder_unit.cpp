// Parity unit test: Q8_0 fused transducer decoder vs F32 reference.

#include "arch/parakeet/decoder.h"
#include "arch/parakeet/parakeet.h"
#include "arch/parakeet/weights.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace pk = transcribe::parakeet;

namespace {

struct Fixture {
    pk::ParakeetModel     m;
    ggml_backend_t        be  = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_context *        ctx = ggml_init({ ggml_tensor_overhead() * 32, nullptr, true });
    ggml_backend_buffer_t buf = nullptr;

    ~Fixture() {
        if (buf) {
            transcribe::safe_buffer_free(buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        if (be) {
            transcribe::safe_backend_free(be);
        }
    }

    bool init(pk::HeadKind kind, int vocab, int H, bool gb, bool fast, uint64_t s) {
#ifdef _WIN32
        _putenv_s("TRANSCRIBE_PARAKEET_FAST_DECODER", fast ? "1" : "0");
#else
        setenv("TRANSCRIBE_PARAKEET_FAST_DECODER", fast ? "1" : "0", 1);
#endif
        auto & hp      = m.hparams;
        hp.head_kind   = kind;
        hp.enc_d_model = hp.pred_hidden = hp.joint_hidden = H;
        hp.pred_n_layers                                  = 2;
        hp.pred_vocab                                     = vocab;
        hp.joint_activation                               = "relu";
        hp.tdt_max_symbols                                = 4;
        hp.tdt_global_symbol_budget                       = gb;
        if (kind == pk::HeadKind::TDT) {
            hp.tdt_durations           = { 0, 1, 2, 3, 4 };
            hp.joint_num_extra_outputs = 5;
        }
        const int                                    jn = hp.joint_n_classes();
        std::vector<std::pair<ggml_tensor *, float>> specs;
        auto                                         mk2 = [&](int c, int r, float mag) {
            auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c, r);
            specs.push_back({ t, mag });
            return t;
        };
        auto mk1 = [&](int n, float mag) {
            auto * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            specs.push_back({ t, mag });
            return t;
        };
        auto & pw  = m.weights.predictor;
        auto & jw  = m.weights.joint;
        pw.embed_w = mk2(H, vocab, 0.3f);
        pw.lstm.resize(2);
        for (auto & l : pw.lstm) {
            l.Wx = mk2(H, 4 * H, 0.2f);
            l.Wh = mk2(H, 4 * H, 0.2f);
            l.b  = mk1(4 * H, 0.1f);
        }
        jw.enc_w  = mk2(H, H, 0.25f);
        jw.enc_b  = mk1(H, 0.1f);
        jw.pred_w = mk2(H, H, 0.25f);
        jw.pred_b = mk1(H, 0.1f);
        jw.out_w  = mk2(H, jn, 0.8f);
        jw.out_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, jn);
        buf       = ggml_backend_alloc_ctx_tensors(ctx, be);
        for (auto [t, mag] : specs) {
            std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
            for (float & x : v) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                x = (static_cast<float>(static_cast<uint32_t>(s >> 32)) / 2147483648.0f - 1.0f) * mag;
            }
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        }
        std::vector<float> ob(static_cast<size_t>(jn), -3.0f);
        ob[static_cast<size_t>(vocab - 1)] = 0.9f;
        for (int k = 0; k < 4; ++k) {
            ob[static_cast<size_t>(k)] = 0.2f * k;
        }
        if (kind == pk::HeadKind::TDT) {
            for (int d = 0; d < 5; ++d) {
                ob[static_cast<size_t>(vocab + d)] = 0.6f * d;
            }
        }
        ggml_backend_tensor_set(jw.out_b, ob.data(), 0, ob.size() * sizeof(float));
        const ggml_type ex = fast ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
        return pk::build_host_decoder_weights(m, m.host_decoder) == TRANSCRIBE_OK &&
               m.host_decoder.predictor.lstm[0].g_Wxh->type == ex && m.host_decoder.joint.gw_w->type == ex;
    }
};

bool eq(const char * tag, const std::vector<pk::TdtToken> & a, const std::vector<pk::TdtToken> & b) {
    if (a.size() != b.size() || a.empty()) {
        return std::fprintf(stderr, "FAIL %s: len %zu vs %zu\n", tag, a.size(), b.size()), false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id || a[i].step_at_emit != b[i].step_at_emit ||
            a[i].duration_frames != b[i].duration_frames || std::fabs(a[i].p - b[i].p) > 0.02f) {
            return std::fprintf(stderr, "FAIL %s: tok %zu\n", tag, i), false;
        }
    }
    return true;
}

}  // namespace

int main() {
    const int          H = 64, T = 24;
    std::vector<float> enc(static_cast<size_t>(T * H));
    uint64_t           s = 42;
    for (float & x : enc) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        x = static_cast<float>(static_cast<uint32_t>(s >> 32)) / 2147483648.0f - 1.0f;
    }

    Fixture r32, r8;
    if (!r32.init(pk::HeadKind::RNNT, 64, H, false, false, 101) ||
        !r8.init(pk::HeadKind::RNNT, 64, H, false, true, 101)) {
        return 1;
    }
    std::vector<pk::TdtToken> ref, f4, f1, sr, sf;
    pk::decode_rnnt_greedy(r32.m.host_decoder, enc.data(), T, H, 4, ref);
    pk::decode_rnnt_greedy(r8.m.host_decoder, enc.data(), T, H, 4, f4);
    pk::decode_rnnt_greedy(r8.m.host_decoder, enc.data(), T, H, 1, f1);
    if (!eq("rnnt_t4", ref, f4) || !eq("rnnt_t1", ref, f1)) {
        return 1;
    }
    pk::LstmState st_r, st_f;
    int           lt_r = -1, lt_f = -1;
    for (int c = 0; c < 3; ++c) {
        const float * p = enc.data() + static_cast<size_t>(c * 8 * H);
        pk::decode_rnnt_greedy_streaming(r32.m.host_decoder, p, 8, H, st_r, lt_r, c * 8, 4, sr);
        pk::decode_rnnt_greedy_streaming(r8.m.host_decoder, p, 8, H, st_f, lt_f, c * 8, 4, sf);
    }
    if (!eq("rnnt_stream", sr, sf) || lt_r != lt_f) {
        return 1;
    }

    for (bool gb : { false, true }) {
        Fixture t32, t8;
        if (!t32.init(pk::HeadKind::TDT, 64, H, gb, false, gb ? 303 : 404) ||
            !t8.init(pk::HeadKind::TDT, 64, H, gb, true, gb ? 303 : 404)) {
            return 1;
        }
        std::vector<pk::TdtToken> tr, tg;
        pk::decode_tdt_greedy(t32.m.host_decoder, enc.data(), T, H, 4, tr);
        pk::decode_tdt_greedy(t8.m.host_decoder, enc.data(), T, H, 4, tg);
        if (!eq(gb ? "tdt_gb" : "tdt", tr, tg)) {
            return 1;
        }
    }
    return 0;
}
