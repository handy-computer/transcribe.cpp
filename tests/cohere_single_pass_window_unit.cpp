// Unit test for the Cohere single-pass decode window (issue #128).
//
// The encoder accepts ~400 s, but single-pass greedy decode loses content
// past ~50 s while was_truncated() stays false. run() and run_batch() gate
// on single_pass_window_exceeded() and return TRANSCRIBE_ERR_INPUT_TOO_LONG.
// This pins the boundary and the unknown-rate fallback.

#include "arch/cohere/cohere.h"

#include <cstdio>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

transcribe::cohere::CohereHParams hparams_at(int sample_rate) {
    transcribe::cohere::CohereHParams hp;
    hp.fe_sample_rate = sample_rate;
    return hp;
}

}  // namespace

int main() {
    const auto hp = hparams_at(16000);

    // Exactly 50 s is still inside the window; one sample past is not.
    CHECK(!transcribe::cohere::single_pass_window_exceeded(hp, 800000));
    CHECK(transcribe::cohere::single_pass_window_exceeded(hp, 800001));
    CHECK(transcribe::cohere::single_pass_window_exceeded(hp, 816000));  // 51 s
    CHECK(!transcribe::cohere::single_pass_window_exceeded(hp, 0));
    CHECK(!transcribe::cohere::single_pass_window_exceeded(hp, -1));

    // The boundary follows the model's frontend rate.
    const auto hp8 = hparams_at(8000);
    CHECK(!transcribe::cohere::single_pass_window_exceeded(hp8, 400000));
    CHECK(transcribe::cohere::single_pass_window_exceeded(hp8, 400001));

    // A model with no usable rate must not reject input.
    const auto hp_unknown = hparams_at(0);
    CHECK(!transcribe::cohere::single_pass_window_exceeded(hp_unknown, 16000 * 600));

    // Published max_audio_ms never advertises more than the single-pass
    // window, and keeps a smaller encoder bound as-is.
    CHECK(transcribe::cohere::published_max_audio_ms(400000) == 50000);
    CHECK(transcribe::cohere::published_max_audio_ms(50000) == 50000);
    CHECK(transcribe::cohere::published_max_audio_ms(640) == 640);
    CHECK(transcribe::cohere::published_max_audio_ms(0) == 0);

    if (g_failures == 0) {
        std::printf("cohere single-pass window unit: OK\n");
    }
    return g_failures == 0 ? 0 : 1;
}
