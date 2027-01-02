// parakeet_fast_decoder_unit.cpp - Q8_0 vs F32 transducer decoder parity.
//
// Builds synthetic 2-layer LSTM predictor + joint models with identical
// weights under TRANSCRIBE_PARAKEET_FAST_DECODER=0 (F32 resident weights)
// and =1 (Q8_0 resident weights), then verifies:
//
//   1. Resident weight types switch cleanly between F32 and Q8_0.
//   2. Greedy RNN-T (offline at threads=4 and threads=1, plus 3-chunk
//      streaming with carried LstmState) matches between F32 and Q8_0.
//   3. Greedy TDT (both per-step symbol budget and global symbol budget)
//      matches between F32 and Q8_0.

#include "arch/parakeet/decoder.h"
#include "arch/parakeet/parakeet.h"
#include "arch/parakeet/weights.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "test-env.h"
#include "transcribe-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace pk = transcribe::parakeet;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define REQUIRE(cond)                                                                  \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "SETUP FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return false;                                                              \
        }                                                                              \
    } while (0)

const char * kFastDecoderEnv = "TRANSCRIBE_PARAKEET_FAST_DECODER";

constexpr int kHidden = 64;
constexpr int kVocab  = 64;
constexpr int kFrames = 24;

std::vector<float> make_values(size_t count, float scale, uint64_t & seed) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        seed   = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        out[i] = (static_cast<float>(static_cast<uint32_t>(seed >> 32)) / 2147483648.0f - 1.0f) * scale;
    }
    return out;
}

void upload_f32(ggml_tensor * tensor, float scale, uint64_t & seed) {
    const std::vector<float> values = make_values(static_cast<size_t>(ggml_nelements(tensor)), scale, seed);
    ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
}

struct DecoderFixture {
    pk::ParakeetModel     model;
    ggml_backend_t        backend = nullptr;
    ggml_context *        ctx     = nullptr;
    ggml_backend_buffer_t buffer  = nullptr;

    ~DecoderFixture() {
        if (buffer != nullptr) {
            transcribe::safe_buffer_free(buffer);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        if (backend != nullptr) {
            transcribe::safe_backend_free(backend);
        }
    }

    bool init(pk::HeadKind kind, bool global_budget, bool fast_decoder, uint64_t seed) {
        transcribe::test::set_env(kFastDecoderEnv, fast_decoder ? "1" : "0");

        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        REQUIRE(backend != nullptr);

        ggml_init_params init_params{};
        init_params.mem_size = ggml_tensor_overhead() * 32;
        init_params.no_alloc = true;
        ctx                  = ggml_init(init_params);
        REQUIRE(ctx != nullptr);

        pk::ParakeetHParams & hp    = model.hparams;
        hp.head_kind                = kind;
        hp.enc_d_model              = kHidden;
        hp.pred_hidden              = kHidden;
        hp.joint_hidden             = kHidden;
        hp.pred_n_layers            = 2;
        hp.pred_vocab               = kVocab;
        hp.joint_activation         = "relu";
        hp.tdt_max_symbols          = 4;
        hp.tdt_global_symbol_budget = global_budget;
        if (kind == pk::HeadKind::TDT) {
            hp.tdt_durations           = { 0, 1, 2, 3, 4 };
            hp.joint_num_extra_outputs = 5;
        }
        const int joint_classes = hp.joint_n_classes();

        auto & pred  = model.weights.predictor;
        auto & joint = model.weights.joint;
        pred.embed_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, kVocab);
        pred.lstm.resize(2);
        for (size_t l = 0; l < pred.lstm.size(); ++l) {
            pred.lstm[l].Wx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 4 * kHidden);
            pred.lstm[l].Wh = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 4 * kHidden);
            pred.lstm[l].b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * kHidden);
        }
        joint.enc_w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, kHidden);
        joint.enc_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHidden);
        joint.pred_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, kHidden);
        joint.pred_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHidden);
        joint.out_w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, joint_classes);
        joint.out_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, joint_classes);

        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);

        upload_f32(pred.embed_w, 0.3f, seed);
        for (size_t l = 0; l < pred.lstm.size(); ++l) {
            upload_f32(pred.lstm[l].Wx, 0.2f, seed);
            upload_f32(pred.lstm[l].Wh, 0.2f, seed);
            upload_f32(pred.lstm[l].b, 0.1f, seed);
        }
        upload_f32(joint.enc_w, 0.25f, seed);
        upload_f32(joint.enc_b, 0.1f, seed);
        upload_f32(joint.pred_w, 0.25f, seed);
        upload_f32(joint.pred_b, 0.1f, seed);
        upload_f32(joint.out_w, 0.8f, seed);

        // Bias a few tokens and blank above the rest so both RNN-T and TDT
        // emit a mix of blanks and symbols across frames.
        std::vector<float> out_bias(static_cast<size_t>(joint_classes), -3.0f);
        out_bias[static_cast<size_t>(kVocab - 1)] = 0.9f;
        for (int k = 0; k < 4; ++k) {
            out_bias[static_cast<size_t>(k)] = 0.2f * static_cast<float>(k);
        }
        if (kind == pk::HeadKind::TDT) {
            for (int d = 0; d < 5; ++d) {
                out_bias[static_cast<size_t>(kVocab + d)] = 0.6f * static_cast<float>(d);
            }
        }
        ggml_backend_tensor_set(joint.out_b, out_bias.data(), 0, out_bias.size() * sizeof(float));

        REQUIRE(pk::build_host_decoder_weights(model, model.host_decoder) == TRANSCRIBE_OK);
        const ggml_type expected = fast_decoder ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
        CHECK(model.host_decoder.predictor.lstm[0].g_Wxh->type == expected);
        CHECK(model.host_decoder.joint.g_pred_w->type == expected);
        CHECK(model.host_decoder.joint.gw_w->type == expected);
        return true;
    }
};

void check_tokens_match(const char *                      tag,
                        const std::vector<pk::TdtToken> & ref,
                        const std::vector<pk::TdtToken> & got) {
    CHECK(!ref.empty());
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL %s: token count %zu vs %zu\n", tag, ref.size(), got.size());
        ++g_failures;
        return;
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i].id != got[i].id || ref[i].step_at_emit != got[i].step_at_emit ||
            ref[i].duration_frames != got[i].duration_frames || std::fabs(ref[i].p - got[i].p) > 0.02f) {
            std::fprintf(stderr, "FAIL %s: mismatch at token %zu (id %d vs %d, step %d vs %d, dur %d vs %d)\n", tag, i,
                         ref[i].id, got[i].id, ref[i].step_at_emit, got[i].step_at_emit, ref[i].duration_frames,
                         got[i].duration_frames);
            ++g_failures;
            return;
        }
    }
}

void test_rnnt(const std::vector<float> & enc) {
    DecoderFixture ref_fx;
    DecoderFixture q8_fx;
    if (!ref_fx.init(pk::HeadKind::RNNT, false, false, 101) || !q8_fx.init(pk::HeadKind::RNNT, false, true, 101)) {
        ++g_failures;
        return;
    }

    std::vector<pk::TdtToken> ref_tokens;
    std::vector<pk::TdtToken> q8_tokens_t4;
    std::vector<pk::TdtToken> q8_tokens_t1;
    CHECK(pk::decode_rnnt_greedy(ref_fx.model.host_decoder, enc.data(), kFrames, kHidden, 4, ref_tokens) ==
          TRANSCRIBE_OK);
    CHECK(pk::decode_rnnt_greedy(q8_fx.model.host_decoder, enc.data(), kFrames, kHidden, 4, q8_tokens_t4) ==
          TRANSCRIBE_OK);
    CHECK(pk::decode_rnnt_greedy(q8_fx.model.host_decoder, enc.data(), kFrames, kHidden, 1, q8_tokens_t1) ==
          TRANSCRIBE_OK);
    check_tokens_match("rnnt_t4", ref_tokens, q8_tokens_t4);
    check_tokens_match("rnnt_t1", ref_tokens, q8_tokens_t1);

    pk::LstmState             ref_state;
    pk::LstmState             q8_state;
    int                       ref_last_token = -1;
    int                       q8_last_token  = -1;
    std::vector<pk::TdtToken> ref_stream;
    std::vector<pk::TdtToken> q8_stream;
    const int                 chunk_frames = kFrames / 3;
    for (int chunk = 0; chunk < 3; ++chunk) {
        const int     frame_offset = chunk * chunk_frames;
        const float * chunk_ptr    = enc.data() + static_cast<size_t>(frame_offset) * static_cast<size_t>(kHidden);
        CHECK(pk::decode_rnnt_greedy_streaming(ref_fx.model.host_decoder, chunk_ptr, chunk_frames, kHidden, ref_state,
                                               ref_last_token, frame_offset, 4, ref_stream) == TRANSCRIBE_OK);
        CHECK(pk::decode_rnnt_greedy_streaming(q8_fx.model.host_decoder, chunk_ptr, chunk_frames, kHidden, q8_state,
                                               q8_last_token, frame_offset, 4, q8_stream) == TRANSCRIBE_OK);
    }
    check_tokens_match("rnnt_stream", ref_stream, q8_stream);
    CHECK(ref_last_token == q8_last_token);
}

void test_tdt(const std::vector<float> & enc, bool global_budget, uint64_t seed) {
    DecoderFixture ref_fx;
    DecoderFixture q8_fx;
    if (!ref_fx.init(pk::HeadKind::TDT, global_budget, false, seed) ||
        !q8_fx.init(pk::HeadKind::TDT, global_budget, true, seed)) {
        ++g_failures;
        return;
    }

    std::vector<pk::TdtToken> ref_tokens;
    std::vector<pk::TdtToken> q8_tokens;
    CHECK(pk::decode_tdt_greedy(ref_fx.model.host_decoder, enc.data(), kFrames, kHidden, 4, ref_tokens) ==
          TRANSCRIBE_OK);
    CHECK(pk::decode_tdt_greedy(q8_fx.model.host_decoder, enc.data(), kFrames, kHidden, 4, q8_tokens) == TRANSCRIBE_OK);
    check_tokens_match(global_budget ? "tdt_global_budget" : "tdt_standard", ref_tokens, q8_tokens);
}

}  // namespace

int main() {
    ggml_backend_t probe = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (probe == nullptr) {
        std::fprintf(stderr, "SKIP: could not init CPU backend\n");
        return 77;
    }
    transcribe::safe_backend_free(probe);

    uint64_t                 enc_seed = 42;
    const std::vector<float> enc      = make_values(static_cast<size_t>(kFrames * kHidden), 1.0f, enc_seed);

    test_rnnt(enc);
    test_tdt(enc, false, 404);
    test_tdt(enc, true, 303);

    transcribe::test::set_env(kFastDecoderEnv, nullptr);

    if (g_failures > 0) {
        std::fprintf(stderr, "\n%d assertion(s) FAILED\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "parakeet_fast_decoder_unit: ok\n");
    return EXIT_SUCCESS;
}
