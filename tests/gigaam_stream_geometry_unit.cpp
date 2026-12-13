// gigaam_stream_geometry_unit.cpp - streaming feed arithmetic, the band
// attention mask and the cache roll.
//
// The mask is the part of the streaming port that is easy to get subtly
// wrong: chunk alignment over absolute frames, the left band, and key
// validity for a partially valid final feed. Scenarios are hand-computed
// from the reference's _attention_mask / _stream_geometry, plus invariant
// sweeps that do not restate the formula.

#include "arch/gigaam/stream.h"

#include <cstdio>
#include <cstring>
#include <utility>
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

bool masked(float v) {
    return v < -1e30f;
}

// allowed[q] is the set of key indices the query may attend.
struct Scenario {
    const char *                      name;
    int                               n_q;
    int                               n_keys;
    long long                         position;
    int                               ds;
    int                               n_past;
    int                               n_past_valid;
    int                               n_valid;
    transcribe::gigaam::StreamContext geom;
    std::vector<std::vector<int>>     allowed;
};

void check_scenario(const Scenario & s) {
    std::vector<float> bias(static_cast<size_t>(s.n_q) * s.n_keys, 0.0f);
    transcribe::gigaam::stream_attn_bias_f32(bias.data(), s.n_q, s.n_keys, s.position, s.ds, s.n_past, s.n_past_valid,
                                             s.n_valid, s.geom);
    for (int q = 0; q < s.n_q; ++q) {
        for (int k = 0; k < s.n_keys; ++k) {
            bool expect_allowed = false;
            for (int allowed : s.allowed[q]) {
                if (allowed == k) {
                    expect_allowed = true;
                }
            }
            const float v = bias[static_cast<size_t>(q) * s.n_keys + k];
            if (expect_allowed && masked(v)) {
                std::fprintf(stderr, "FAIL %s: q=%d k=%d masked, expected allowed\n", s.name, q, k);
                ++g_failures;
            }
            if (!expect_allowed && !masked(v)) {
                std::fprintf(stderr, "FAIL %s: q=%d k=%d allowed (%.1f), expected masked\n", s.name, q, k, v);
                ++g_failures;
            }
        }
    }
}

void check_invariants(const Scenario & s) {
    std::vector<float> bias(static_cast<size_t>(s.n_q) * s.n_keys, 0.0f);
    transcribe::gigaam::stream_attn_bias_f32(bias.data(), s.n_q, s.n_keys, s.position, s.ds, s.n_past, s.n_past_valid,
                                             s.n_valid, s.geom);
    const long long base = s.position - static_cast<long long>(s.n_past) * s.ds;
    for (int q = 0; q < s.n_q; ++q) {
        const long long q_abs = s.position + static_cast<long long>(q) * s.ds;
        for (int k = 0; k < s.n_keys; ++k) {
            const long long k_abs   = base + static_cast<long long>(k) * s.ds;
            const float     v       = bias[static_cast<size_t>(q) * s.n_keys + k];
            const bool      allowed = !masked(v);
            const bool      valid   = k >= s.n_past - s.n_past_valid && k < s.n_past + s.n_valid;
            // Only two values exist.
            CHECK(v == 0.0f || masked(v));
            if (!valid) {
                CHECK(!allowed);
                continue;
            }
            if (s.geom.chunk <= 0) {
                // Full attention: every valid key is open.
                CHECK(allowed);
                continue;
            }
            // A key never attends from behind the left band unless the chunk
            // rule reaches it, and a future key only through the chunk rule.
            if (allowed && k_abs < q_abs) {
                CHECK(k_abs >= q_abs - s.geom.left || q_abs / s.geom.chunk == k_abs / s.geom.chunk);
            }
            if (allowed && k_abs > q_abs) {
                CHECK(s.geom.chunk > 0 && q_abs / s.geom.chunk == k_abs / s.geom.chunk);
            }
            // Conversely, the band and the chunk itself are always open.
            if (k_abs <= q_abs && k_abs >= q_abs - s.geom.left) {
                CHECK(allowed);
            }
            if (s.geom.chunk > 0 && q_abs / s.geom.chunk == k_abs / s.geom.chunk) {
                CHECK(allowed);
            }
        }
    }
}

void test_ready_frames() {
    int rem = -1;
    CHECK(transcribe::gigaam::stream_ready_frames(0, 4, 4, false, &rem) == 4 && rem == 0);
    CHECK(transcribe::gigaam::stream_ready_frames(0, 3, 4, false, &rem) == 0 && rem == 3);
    CHECK(transcribe::gigaam::stream_ready_frames(3, 5, 4, false, &rem) == 8 && rem == 0);
    CHECK(transcribe::gigaam::stream_ready_frames(3, 5, 4, true, &rem) == 8 && rem == 0);
    CHECK(transcribe::gigaam::stream_ready_frames(0, 3, 4, true, &rem) == 3 && rem == 0);
    CHECK(transcribe::gigaam::stream_ready_frames(2, 4, 8, false, &rem) == 0 && rem == 6);
    CHECK(transcribe::gigaam::stream_ready_frames(6, 10, 8, false, &rem) == 16 && rem == 0);
    CHECK(transcribe::gigaam::stream_ready_frames(0, 5, 0, false, &rem) == 0 && rem == 5);
    CHECK(transcribe::gigaam::stream_ready_frames(0, 5, 0, true, &rem) == 5 && rem == 0);
}

void test_cache_roll() {
    // src is a [3, 6] history; the cache keeps its last 4 rows.
    std::vector<float> src(3 * 6);
    for (int t = 0; t < 6; ++t) {
        for (int c = 0; c < 3; ++c) {
            src[static_cast<size_t>(t) * 3 + c] = static_cast<float>(10 * t + c);
        }
    }
    std::vector<float> dst(3 * 4, -7.0f);
    transcribe::gigaam::stream_cache_roll_f32(dst.data(), 4, src.data(), 6, 4, 3);
    for (int t = 0; t < 4; ++t) {
        for (int c = 0; c < 3; ++c) {
            CHECK(dst[static_cast<size_t>(t) * 3 + c] == src[static_cast<size_t>(t + 2) * 3 + c]);
        }
    }

    // Fewer source rows than cache slots: the front is zeroed.
    std::vector<float> short_src(3 * 2, 5.0f);
    dst.assign(3 * 4, -7.0f);
    transcribe::gigaam::stream_cache_roll_f32(dst.data(), 4, short_src.data(), 2, 4, 3);
    for (int c = 0; c < 3; ++c) {
        CHECK(dst[static_cast<size_t>(0) * 3 + c] == 0.0f);
        CHECK(dst[static_cast<size_t>(1) * 3 + c] == 0.0f);
        CHECK(dst[static_cast<size_t>(2) * 3 + c] == 5.0f);
        CHECK(dst[static_cast<size_t>(3) * 3 + c] == 5.0f);
    }

    // Zero rows wipes the cache; null inputs are a no-op.
    dst.assign(3 * 4, -7.0f);
    transcribe::gigaam::stream_cache_roll_f32(dst.data(), 4, src.data(), 6, 0, 3);
    for (float v : dst) {
        CHECK(v == 0.0f);
    }
    transcribe::gigaam::stream_cache_roll_f32(nullptr, 4, src.data(), 6, 4, 3);
    transcribe::gigaam::stream_cache_roll_f32(dst.data(), 4, nullptr, 6, 4, 3);
}

void test_masks() {
    using transcribe::gigaam::StreamContext;

    // First feed: empty cache, chunk 4, left 32. Every key in the first chunk
    // is visible and nothing before it is.
    const Scenario first{
        "first feed",
        4,
        36,
        0,
        1,
        32,
        0,
        4,
        StreamContext{ 4, 32 },
        { { 32, 33, 34, 35 }, { 32, 33, 34, 35 }, { 32, 33, 34, 35 }, { 32, 33, 34, 35 } },
    };
    check_scenario(first);
    check_invariants(first);

    // Narrow left band: q=20 sees keys 18..20 through the band and 20..23
    // through the chunk; keys 16, 17 are out of both.
    const Scenario narrow{
        "narrow band",
        4,
        8,
        20,
        1,
        4,
        4,
        4,
        StreamContext{ 4, 2 },
        { { 2, 3, 4, 5, 6, 7 }, { 3, 4, 5, 6, 7 }, { 4, 5, 6, 7 }, { 4, 5, 6, 7 } },
    };
    check_scenario(narrow);
    check_invariants(narrow);

    // Partial final feed: only 2 of the 4 chunk frames are real, so keys 22
    // and 23 stay masked even though they share the chunk.
    const Scenario partial{
        "partial final feed",
        4,
        8,
        20,
        1,
        4,
        4,
        2,
        StreamContext{ 4, 2 },
        { { 2, 3, 4, 5 }, { 3, 4, 5 }, { 4, 5 }, { 4, 5 } },
    };
    check_scenario(partial);
    check_invariants(partial);

    // Stage downsampling 2: positions are spaced 2, the chunk is still in
    // absolute frontend frames, and only the valid tail of the cache counts.
    const Scenario downsampled{
        "ds=2", 2, 6, 16, 2, 4, 2, 2, StreamContext{ 8,              4           },
                { { 2, 3, 4, 5 }, { 3, 4, 5 } },
    };
    check_scenario(downsampled);
    check_invariants(downsampled);

    // Zero valid keys (a degenerate feed): every row would be all-masked and
    // softmax would be NaN, so the builder opens the first cell of each row.
    {
        std::vector<float> bias(static_cast<size_t>(2) * 2, 0.0f);
        transcribe::gigaam::stream_attn_bias_f32(bias.data(), 2, 2, 0, 1, 0, 0, 0, StreamContext{ 4, 0 });
        for (int q = 0; q < 2; ++q) {
            CHECK(bias[static_cast<size_t>(q) * 2 + 0] == 0.0f);
            CHECK(masked(bias[static_cast<size_t>(q) * 2 + 1]));
        }
    }

    // Full attention (chunk <= 0) opens every valid cell.
    const Scenario full{
        "full attention", 2, 4, 0, 1, 2, 2, 2, StreamContext{ 0,              0              },
                { { 0, 1, 2, 3 }, { 0, 1, 2, 3 } },
    };
    check_scenario(full);
    check_invariants(full);
}

void test_mel_buffer() {
    using transcribe::gigaam::StreamMelBuffer;
    constexpr int kMels  = 2;
    constexpr int kTotal = 96;

    // Frame t carries {t, 1000 + t}, band-major. Any misindexing changes the
    // values, unlike a constant (silence) signal.
    auto run = [](const std::vector<std::pair<int, int>> & steps) {
        StreamMelBuffer    buf;
        std::vector<float> ref(static_cast<size_t>(kTotal) * kMels);
        for (int t = 0; t < kTotal; ++t) {
            ref[static_cast<size_t>(t)]          = static_cast<float>(t);
            ref[static_cast<size_t>(kTotal) + t] = 1000.0f + static_cast<float>(t);
        }
        buf.reset(kMels);
        bool ok       = true;
        int  appended = 0;
        int  popped   = 0;
        auto emit     = [&](const std::vector<float> & chunk, int n) {
            for (int m = 0; m < kMels; ++m) {
                for (int t = 0; t < n; ++t) {
                    if (chunk[static_cast<size_t>(m) * n + t] != ref[static_cast<size_t>(m) * kTotal + popped + t]) {
                        ok = false;
                    }
                }
            }
            popped += n;
        };
        for (const auto & [app, popn] : steps) {
            std::vector<float> frames(static_cast<size_t>(kMels) * app);
            for (int m = 0; m < kMels; ++m) {
                for (int t = 0; t < app; ++t) {
                    frames[static_cast<size_t>(m) * app + t] =
                        (m == 0 ? static_cast<float>(appended + t) : 1000.0f + static_cast<float>(appended + t));
                }
            }
            appended += app;
            ok = ok && buf.append(frames.data(), app);
            if (popn > 0 && buf.frames >= popn) {
                std::vector<float> chunk(static_cast<size_t>(kMels) * popn);
                buf.pop(chunk.data(), popn, popn);
                emit(chunk, popn);
            }
        }
        while (buf.frames > 0) {
            const int          n = std::min(buf.frames, 8);
            std::vector<float> chunk(static_cast<size_t>(kMels) * n);
            buf.pop(chunk.data(), n, n);
            emit(chunk, n);
        }
        return ok && appended == kTotal && popped == kTotal && buf.frames == 0;
    };

    // Uniform chunks, small chunks, and a pattern that leaves a non-zero
    // consumed prefix smaller than half the capacity when the next append
    // arrives (the indexing case that used to corrupt the buffer).
    CHECK(run({
        { 32, 32 },
        { 32, 32 },
        { 32, 32 }
    }));
    CHECK(run({
        { 16, 16 },
        { 16, 16 },
        { 16, 16 },
        { 16, 16 },
        { 16, 16 },
        { 16, 16 }
    }));
    CHECK(run({
        { 30, 8 },
        { 30, 8 },
        { 30, 8 },
        { 6,  0 }
    }));
}

}  // namespace

int main() {
    test_ready_frames();
    test_cache_roll();
    test_masks();
    test_mel_buffer();
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_stream_geometry_unit: %d failures\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "gigaam_stream_geometry_unit: ok\n");
    return 0;
}
