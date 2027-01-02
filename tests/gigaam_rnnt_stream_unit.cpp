// gigaam_rnnt_stream_unit.cpp - streaming RNN-T decode must equal one shot.
//
// Feeds the same encoder frames through decode_rnnt_greedy and through
// decode_rnnt_stream split into two and three chunks, and compares the tokens
// and their utterance-relative frames. Synthetic weights: the test is about
// state carry-over, not model quality.

#include "arch/gigaam/decoder.h"
#include "arch/gigaam/gigaam.h"

#include <cstdio>
#include <cstring>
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

struct Lcg {
    unsigned state = 0x12345678u;

    float next() {
        state = state * 1664525u + 1013904223u;
        return (static_cast<float>((state >> 8) & 0xffffu) / 65535.0f - 0.5f) * 0.2f;
    }
};

transcribe::gigaam::GigaamHParams make_hparams() {
    transcribe::gigaam::GigaamHParams hp;
    hp.pred_hidden     = 4;
    hp.enc_d_model     = 8;
    hp.joint_hidden    = 4;
    hp.joint_n_classes = 6;  // last class is blank
    hp.pred_vocab      = 6;
    hp.pred_n_layers   = 1;
    return hp;
}

transcribe::gigaam::HostDecoderWeights make_weights(const transcribe::gigaam::GigaamHParams & hp) {
    using transcribe::gigaam::HostDecoderWeights;
    HostDecoderWeights w;
    Lcg                rng;
    const int          H = hp.pred_hidden;
    w.pred_embed.assign(static_cast<size_t>(hp.pred_vocab) * H, 0.0f);
    for (float & v : w.pred_embed) {
        v = rng.next();
    }
    w.lstm_Wx.resize(1);
    w.lstm_Wh.resize(1);
    w.lstm_b.resize(1);
    w.lstm_Wx[0].assign(static_cast<size_t>(4 * H) * H, 0.0f);
    w.lstm_Wh[0].assign(static_cast<size_t>(4 * H) * H, 0.0f);
    w.lstm_b[0].assign(static_cast<size_t>(4 * H), 0.0f);
    for (float & v : w.lstm_Wx[0]) {
        v = rng.next();
    }
    for (float & v : w.lstm_Wh[0]) {
        v = rng.next();
    }
    w.joint_enc_w.assign(static_cast<size_t>(hp.joint_hidden) * hp.enc_d_model, 0.0f);
    w.joint_enc_b.assign(static_cast<size_t>(hp.joint_hidden), 0.0f);
    w.joint_pred_b.assign(static_cast<size_t>(hp.joint_hidden), 0.0f);
    // The joint must see the predictor state, or a test of state carry-over
    // cannot fail: route h[0] into joint lane 0 and let the output rows read
    // that lane, so class 0 wins on h[0] > 0 and class 1 on h[0] < 0.
    w.joint_pred_w.assign(static_cast<size_t>(hp.joint_hidden) * H, 0.0f);
    w.joint_pred_w[0] = 0.5f;
    w.joint_out_w.assign(static_cast<size_t>(hp.joint_n_classes) * hp.joint_hidden, 0.0f);
    w.joint_out_w[0]                                    = 1.0f;
    w.joint_out_w[static_cast<size_t>(hp.joint_hidden)] = -1.0f;
    w.joint_out_b.assign(static_cast<size_t>(hp.joint_n_classes), 0.0f);
    w.joint_out_b.back() = -5.0f;
    return w;
}

std::vector<float> make_encoded(const transcribe::gigaam::GigaamHParams & hp, int T) {
    Lcg                rng;
    std::vector<float> encoded(static_cast<size_t>(T) * hp.enc_d_model);
    for (float & v : encoded) {
        v = rng.next();
    }
    return encoded;
}

struct Result {
    std::vector<int> tokens;
    std::vector<int> frames;
};

Result one_shot(const transcribe::gigaam::HostDecoderWeights & w,
                const transcribe::gigaam::GigaamHParams &      hp,
                const std::vector<float> &                     encoded,
                int                                            T) {
    Result r;
    CHECK(transcribe::gigaam::decode_rnnt_greedy(w, hp, encoded.data(), T, /*max_symbols=*/4, r.tokens, r.frames) ==
          TRANSCRIBE_OK);
    return r;
}

Result streamed(const transcribe::gigaam::HostDecoderWeights & w,
                const transcribe::gigaam::GigaamHParams &      hp,
                const std::vector<float> &                     encoded,
                const std::vector<int> &                       cuts,
                transcribe::gigaam::RnntDecodeState *          out_state = nullptr) {
    using transcribe::gigaam::RnntDecodeState;
    Result          r;
    RnntDecodeState state;
    int             start = 0;
    for (int end : cuts) {
        const int T = end - start;
        CHECK(transcribe::gigaam::decode_rnnt_stream(w, hp,
                                                     encoded.data() + static_cast<size_t>(start) * hp.enc_d_model, T,
                                                     /*max_symbols=*/4, state, r.tokens, r.frames) == TRANSCRIBE_OK);
        start = end;
    }
    if (out_state != nullptr) {
        *out_state = state;
    }
    return r;
}

void check_eq_int(long long actual, long long expected, const char * what, int line) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL %s:%d: %s = %lld, expected %lld\n", __FILE__, line, what, actual, expected);
        ++g_failures;
    }
}

#define CHECK_EQ_INT(actual, expected) check_eq_int((actual), (expected), #actual, __LINE__)

bool all_zero(const std::vector<float> & v) {
    for (float x : v) {
        if (x != 0.0f) {
            return false;
        }
    }
    return true;
}

void compare(const Result & a, const Result & b, const char * label) {
    CHECK(a.tokens.size() == b.tokens.size());
    CHECK(a.frames.size() == b.frames.size());
    if (a.tokens.size() != b.tokens.size()) {
        std::fprintf(stderr, "%s: %zu tokens vs %zu\n", label, a.tokens.size(), b.tokens.size());
        return;
    }
    for (size_t i = 0; i < a.tokens.size(); ++i) {
        if (a.tokens[i] != b.tokens[i] || a.frames[i] != b.frames[i]) {
            std::fprintf(stderr, "%s: token %zu is (%d @ %d), expected (%d @ %d)\n", label, i, b.tokens[i], b.frames[i],
                         a.tokens[i], a.frames[i]);
            ++g_failures;
            return;
        }
    }
}

}  // namespace

int main() {
    const auto hp      = make_hparams();
    const auto w       = make_weights(hp);
    const int  T_total = 12;
    const auto encoded = make_encoded(hp, T_total);

    const Result base = one_shot(w, hp, encoded, T_total);
    CHECK(!base.tokens.empty());

    transcribe::gigaam::RnntDecodeState carried;
    compare(base, streamed(w, hp, encoded, { 5, T_total }, &carried), "two chunks");
    compare(base, streamed(w, hp, encoded, { 4, 8, T_total }), "three chunks");
    compare(base, streamed(w, hp, encoded, { 1, 2, 3, 7, T_total }), "five chunks");

    CHECK(!carried.fresh);
    CHECK_EQ_INT(carried.frame_offset, T_total);

    // The comparisons above would also hold if the decoder ignored the state
    // it was handed, so prove the state is an input: run the same tail from
    // two different predictor states and require a different result.
    const auto run_tail = [&](transcribe::gigaam::RnntDecodeState state) {
        Result r;
        CHECK(transcribe::gigaam::decode_rnnt_stream(w, hp, encoded.data() + 5 * hp.enc_d_model, T_total - 5,
                                                     /*max_symbols=*/4, state, r.tokens, r.frames) == TRANSCRIBE_OK);
        return std::pair<Result, transcribe::gigaam::RnntDecodeState>(r, state);
    };

    transcribe::gigaam::RnntDecodeState from_carried = carried;
    const auto [tail_a, after_a]                     = run_tail(from_carried);
    transcribe::gigaam::RnntDecodeState from_other   = carried;
    from_other.h[0] += 1000.0f;
    const auto [tail_b, after_b] = run_tail(from_other);
    // h[0] is an input: the state left behind differs, which it cannot if the
    // decoder resets the predictor at entry.
    CHECK(after_a.h != after_b.h);
    (void) tail_a;
    (void) tail_b;

    // Write-back: the caller's state must move, not a local copy of it. Force
    // a token on every frame (a joint bias makes class 0 win whatever the
    // state) so the predictor state is committed; a decoder that mutates only
    // copies would leave it at its zero initialization.
    auto forced_w           = w;
    forced_w.joint_enc_b[0] = 10.0f;
    transcribe::gigaam::RnntDecodeState forced_state;
    Result                              forced;
    CHECK(transcribe::gigaam::decode_rnnt_stream(forced_w, hp, encoded.data(), 4, /*max_symbols=*/4, forced_state,
                                                 forced.tokens, forced.frames) == TRANSCRIBE_OK);
    // max_symbols_per_step=4 on each of 4 frames, and class 0 always wins.
    CHECK_EQ_INT(forced.tokens.size(), 16);
    CHECK(!all_zero(forced_state.h));
    CHECK(!all_zero(forced_state.c));

    // A fresh state numbers its frames from zero; the carried one keeps
    // counting from the utterance start.
    transcribe::gigaam::RnntDecodeState fresh_state;
    Result                              tail_only;
    CHECK(transcribe::gigaam::decode_rnnt_stream(w, hp, encoded.data() + 5 * hp.enc_d_model, T_total - 5,
                                                 /*max_symbols=*/4, fresh_state, tail_only.tokens,
                                                 tail_only.frames) == TRANSCRIBE_OK);
    CHECK_EQ_INT(fresh_state.frame_offset, T_total - 5);

    // A carried token outside the predictor vocab would index past the
    // embedding table; it must be refused before the loop runs.
    transcribe::gigaam::RnntDecodeState bad_state = carried;
    bad_state.prev_token                          = hp.pred_vocab;
    Result ignored;
    CHECK(transcribe::gigaam::decode_rnnt_stream(w, hp, encoded.data(), T_total, /*max_symbols=*/4, bad_state,
                                                 ignored.tokens, ignored.frames) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(ignored.tokens.empty());
    CHECK(ignored.frames.empty());
    CHECK_EQ_INT(bad_state.frame_offset, carried.frame_offset);

    // The same bound from below, and invalid input shapes, are refused the
    // same way: nothing appended, the frame base untouched.
    transcribe::gigaam::RnntDecodeState negative_state = carried;
    negative_state.prev_token                          = -1;
    CHECK(transcribe::gigaam::decode_rnnt_stream(w, hp, encoded.data(), T_total, /*max_symbols=*/4, negative_state,
                                                 ignored.tokens, ignored.frames) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(ignored.tokens.empty());
    CHECK_EQ_INT(negative_state.frame_offset, carried.frame_offset);

    transcribe::gigaam::RnntDecodeState null_state;
    CHECK(transcribe::gigaam::decode_rnnt_stream(w, hp, nullptr, 4, /*max_symbols=*/4, null_state, ignored.tokens,
                                                 ignored.frames) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(ignored.tokens.empty());
    CHECK_EQ_INT(null_state.frame_offset, 0);

    transcribe::gigaam::RnntDecodeState empty_state;
    CHECK(transcribe::gigaam::decode_rnnt_stream(w, hp, encoded.data(), 0, /*max_symbols=*/4, empty_state,
                                                 ignored.tokens, ignored.frames) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(ignored.tokens.empty());
    CHECK_EQ_INT(empty_state.frame_offset, 0);

    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_rnnt_stream_unit: %d failures\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "gigaam_rnnt_stream_unit: ok (%zu tokens)\n", base.tokens.size());
    return 0;
}
