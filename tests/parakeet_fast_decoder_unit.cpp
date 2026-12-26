// Unit test comparing the fast ARM64 NEON + BLAS transducer decoder against
// the ggml reference path across RNN-T, streaming RNN-T, TDT (standard and
// global-budget), small vocab (embedding LUT) and large vocab (int8 [Wx0|Wh0]),
// and single/multi-threaded execution.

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
#include <vector>

namespace pk = transcribe::parakeet;

namespace {

void set_fast_env(bool enable) {
    const char * val = enable ? "1" : "0";
#ifdef _WIN32
    _putenv_s("TRANSCRIBE_PARAKEET_FAST_DECODER", val);
#else
    setenv("TRANSCRIBE_PARAKEET_FAST_DECODER", val, 1);
#endif
}

struct Rng {
    uint64_t state;

    explicit Rng(uint64_t seed) : state(seed) {}

    float uniform(float lo, float hi) {
        state     = state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t u = static_cast<uint32_t>(state >> 32);
        float    f = static_cast<float>(u) / 4294967296.0f;
        return lo + (hi - lo) * f;
    }
};

struct SyntheticFixture {
    pk::ParakeetModel     model;
    ggml_backend_t        backend = nullptr;
    ggml_context *        ctx     = nullptr;
    ggml_backend_buffer_t buf     = nullptr;

    ~SyntheticFixture() {
        if (buf != nullptr) {
            transcribe::safe_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        if (backend != nullptr) {
            transcribe::safe_backend_free(backend);
        }
    }
};

bool init_fixture(SyntheticFixture & f,
                  pk::HeadKind       kind,
                  int                pred_vocab,
                  int                H,
                  int                joint_h,
                  int                d_enc,
                  bool               global_budget,
                  uint64_t           seed) {
    f.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (f.backend == nullptr) {
        return false;
    }

    auto & hp                   = f.model.hparams;
    hp.head_kind                = kind;
    hp.enc_d_model              = d_enc;
    hp.pred_hidden              = H;
    hp.pred_n_layers            = 2;
    hp.pred_vocab               = pred_vocab;
    hp.joint_hidden             = joint_h;
    hp.joint_activation         = "relu";
    hp.tdt_max_symbols          = 4;
    hp.tdt_global_symbol_budget = global_budget;
    if (kind == pk::HeadKind::TDT) {
        hp.tdt_durations           = { 0, 1, 2, 3, 4 };
        hp.joint_num_extra_outputs = static_cast<int32_t>(hp.tdt_durations.size());
    }
    const int joint_n = hp.joint_n_classes();

    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 32;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    f.ctx         = ggml_init(ip);
    if (f.ctx == nullptr) {
        return false;
    }

    auto & pw  = f.model.weights.predictor;
    pw.embed_w = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, H, pred_vocab);
    pw.lstm.resize(2);
    for (int l = 0; l < 2; ++l) {
        pw.lstm[static_cast<size_t>(l)].Wx = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, H, 4 * H);
        pw.lstm[static_cast<size_t>(l)].Wh = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, H, 4 * H);
        pw.lstm[static_cast<size_t>(l)].b  = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, 4 * H);
    }
    auto & jw = f.model.weights.joint;
    jw.enc_w  = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, d_enc, joint_h);
    jw.enc_b  = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, joint_h);
    jw.pred_w = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, H, joint_h);
    jw.pred_b = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, joint_h);
    jw.out_w  = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, joint_h, joint_n);
    jw.out_b  = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, joint_n);

    f.buf = ggml_backend_alloc_ctx_tensors(f.ctx, f.backend);
    if (f.buf == nullptr) {
        return false;
    }

    Rng  rng(seed);
    auto fill_tensor = [&](ggml_tensor * t, float lo, float hi) {
        const size_t       n = static_cast<size_t>(ggml_nelements(t));
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) {
            tmp[i] = rng.uniform(lo, hi);
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, n * sizeof(float));
    };

    fill_tensor(pw.embed_w, -0.4f, 0.4f);
    for (int l = 0; l < 2; ++l) {
        fill_tensor(pw.lstm[static_cast<size_t>(l)].Wx, -0.25f, 0.25f);
        fill_tensor(pw.lstm[static_cast<size_t>(l)].Wh, -0.25f, 0.25f);
        fill_tensor(pw.lstm[static_cast<size_t>(l)].b, -0.15f, 0.15f);
    }
    fill_tensor(jw.enc_w, -0.3f, 0.3f);
    fill_tensor(jw.enc_b, -0.1f, 0.1f);
    fill_tensor(jw.pred_w, -0.3f, 0.3f);
    fill_tensor(jw.pred_b, -0.1f, 0.1f);
    // Give the joint output clear class separation so int8 quantization noise
    // (~1e-3) never sits on a knife-edge tie between random weights.
    {
        const size_t       nw = static_cast<size_t>(ggml_nelements(jw.out_w));
        std::vector<float> w_tmp(nw);
        for (size_t i = 0; i < nw; ++i) {
            w_tmp[i] = rng.uniform(-0.8f, 0.8f);
        }
        ggml_backend_tensor_set(jw.out_w, w_tmp.data(), 0, nw * sizeof(float));

        std::vector<float> b_tmp(static_cast<size_t>(joint_n), -1.5f);
        // Make a small set of tokens + blank clearly competitive.
        b_tmp[static_cast<size_t>(pred_vocab - 1)] = 0.8f;  // blank
        for (int k = 0; k < 6 && k < pred_vocab - 1; ++k) {
            b_tmp[static_cast<size_t>(k)] = 0.5f;
        }
        if (kind == pk::HeadKind::TDT) {
            for (int d = 0; d < static_cast<int>(hp.tdt_durations.size()); ++d) {
                b_tmp[static_cast<size_t>(pred_vocab + d)] = 0.2f * static_cast<float>(d);
            }
        }
        ggml_backend_tensor_set(jw.out_b, b_tmp.data(), 0, b_tmp.size() * sizeof(float));
    }

    return pk::build_host_decoder_weights(f.model, f.model.host_decoder) == TRANSCRIBE_OK;
}

bool check_tokens_equal(const char *                      tag,
                        const std::vector<pk::TdtToken> & ref,
                        const std::vector<pk::TdtToken> & got) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL %s: token count mismatch (ref=%zu got=%zu)\n", tag, ref.size(), got.size());
        return false;
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i].id != got[i].id || ref[i].step_at_emit != got[i].step_at_emit ||
            ref[i].duration_frames != got[i].duration_frames) {
            std::fprintf(stderr,
                         "FAIL %s: token[%zu] mismatch ref=(id=%d step=%d dur=%d) got=(id=%d step=%d dur=%d)\n", tag,
                         i, ref[i].id, ref[i].step_at_emit, ref[i].duration_frames, got[i].id, got[i].step_at_emit,
                         got[i].duration_frames);
            return false;
        }
        if (std::fabs(ref[i].p - got[i].p) > 0.02f) {
            std::fprintf(stderr, "FAIL %s: token[%zu] confidence drift ref=%.4f got=%.4f\n", tag, i, ref[i].p,
                         got[i].p);
            return false;
        }
    }
    return true;
}

std::vector<float> make_enc(int T_enc, int d_enc, uint64_t seed) {
    Rng                rng(seed);
    std::vector<float> enc(static_cast<size_t>(T_enc) * static_cast<size_t>(d_enc));
    for (float & v : enc) {
        v = rng.uniform(-1.0f, 1.0f);
    }
    return enc;
}

}  // namespace

int main() {
    const int H       = 32;
    const int joint_h = 32;
    const int d_enc   = 32;
    const int T_enc   = 24;

    // 1. RNN-T offline + streaming + threads=1 vs threads=4 (LUT path, pred_vocab=64).
    {
        SyntheticFixture f;
        if (!init_fixture(f, pk::HeadKind::RNNT, 64, H, joint_h, d_enc, false, 101)) {
            std::fprintf(stderr, "FAIL: init RNNT fixture\n");
            return 1;
        }
        auto enc = make_enc(T_enc, d_enc, 202);

        std::vector<pk::TdtToken> ref, fast4, fast1;
        set_fast_env(false);
        if (pk::decode_rnnt_greedy(f.model.host_decoder, enc.data(), T_enc, d_enc, 4, ref) != TRANSCRIBE_OK) {
            return 1;
        }
        set_fast_env(true);
        if (pk::decode_rnnt_greedy(f.model.host_decoder, enc.data(), T_enc, d_enc, 4, fast4) != TRANSCRIBE_OK) {
            return 1;
        }
        if (pk::decode_rnnt_greedy(f.model.host_decoder, enc.data(), T_enc, d_enc, 1, fast1) != TRANSCRIBE_OK) {
            return 1;
        }
        if (!check_tokens_equal("rnnt_offline_t4", ref, fast4) || !check_tokens_equal("rnnt_offline_t1", ref, fast1)) {
            return 1;
        }

        // Streaming across 3 chunks of 8 frames.
        std::vector<pk::TdtToken> s_ref, s_fast;
        pk::LstmState             st_ref, st_fast;
        st_ref.reset(2, H);
        st_fast.reset(2, H);
        int lt_ref = -1, lt_fast = -1;
        for (int c = 0; c < 3; ++c) {
            const float * ptr = enc.data() + static_cast<size_t>(c * 8) * static_cast<size_t>(d_enc);
            set_fast_env(false);
            if (pk::decode_rnnt_greedy_streaming(f.model.host_decoder, ptr, 8, d_enc, st_ref, lt_ref, c * 8, 4,
                                                 s_ref) != TRANSCRIBE_OK) {
                return 1;
            }
            set_fast_env(true);
            if (pk::decode_rnnt_greedy_streaming(f.model.host_decoder, ptr, 8, d_enc, st_fast, lt_fast, c * 8, 4,
                                                 s_fast) != TRANSCRIBE_OK) {
                return 1;
            }
        }
        if (!check_tokens_equal("rnnt_streaming", s_ref, s_fast) || lt_ref != lt_fast) {
            std::fprintf(stderr, "FAIL rnnt_streaming: last_token ref=%d fast=%d\n", lt_ref, lt_fast);
            return 1;
        }
    }

    // 2. TDT offline (LUT path, standard & global symbol budget).
    for (bool global_budget : { false, true }) {
        SyntheticFixture f;
        if (!init_fixture(f, pk::HeadKind::TDT, 64, H, joint_h, d_enc, global_budget, global_budget ? 303 : 404)) {
            std::fprintf(stderr, "FAIL: init TDT fixture\n");
            return 1;
        }
        auto                      enc = make_enc(T_enc, d_enc, 505);
        std::vector<pk::TdtToken> ref, fast;
        set_fast_env(false);
        if (pk::decode_tdt_greedy(f.model.host_decoder, enc.data(), T_enc, d_enc, 4, ref) != TRANSCRIBE_OK) {
            return 1;
        }
        set_fast_env(true);
        if (pk::decode_tdt_greedy(f.model.host_decoder, enc.data(), T_enc, d_enc, 4, fast) != TRANSCRIBE_OK) {
            return 1;
        }
        if (!check_tokens_equal(global_budget ? "tdt_global_budget" : "tdt_standard", ref, fast)) {
            return 1;
        }
    }

    // 3. Large-vocab TDT (>2048, exercises non-LUT w0_cat_i8 path).
    {
        SyntheticFixture f;
        if (!init_fixture(f, pk::HeadKind::TDT, 2064, H, joint_h, d_enc, false, 606)) {
            std::fprintf(stderr, "FAIL: init large-vocab TDT fixture\n");
            return 1;
        }
        auto                      enc = make_enc(T_enc, d_enc, 707);
        std::vector<pk::TdtToken> ref, fast;
        set_fast_env(false);
        if (pk::decode_tdt_greedy(f.model.host_decoder, enc.data(), T_enc, d_enc, 4, ref) != TRANSCRIBE_OK) {
            return 1;
        }
        set_fast_env(true);
        if (pk::decode_tdt_greedy(f.model.host_decoder, enc.data(), T_enc, d_enc, 4, fast) != TRANSCRIBE_OK) {
            return 1;
        }
        if (!check_tokens_equal("tdt_large_vocab_nolut", ref, fast)) {
            return 1;
        }
    }

    std::printf("parakeet_fast_decoder_unit: OK\n");
    return 0;
}
