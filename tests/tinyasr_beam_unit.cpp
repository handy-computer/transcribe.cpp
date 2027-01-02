// TinyASR beam search (src/arch/tinyasr/beam.h) on hand-made probability
// tables, no model.
#include "arch/tinyasr/beam.h"
#include "arch/tinyasr/linear_batch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>
#include <vector>

namespace {

using transcribe::tinyasr::beam_search;
using transcribe::tinyasr::BeamSpec;
using transcribe::tinyasr::TokenTime;

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

// The predictor state is the tokens emitted so far.
using State = std::vector<int32_t>;
// Token probabilities at a frame for a state; ids are {0 (blank), 1, 2}.
using Table = std::function<std::vector<float>(int, const State &)>;

struct Result {
    std::vector<int32_t>   ids;
    std::vector<TokenTime> times;
};

// span < 0: no duration head (RNN-T). Otherwise every duration but `span` has
// no probability.
Result search(int frames, int width, int span, const Table & table, int64_t offset_ms = 0) {
    const std::vector<int32_t> allowed = { 0, 1, 2 };
    BeamSpec                   spec;
    spec.frames    = frames;
    spec.width     = width;
    spec.durations = span < 0 ? 0 : 5;
    spec.offset_ms = offset_ms;
    spec.allowed   = &allowed;
    Result          out;
    std::set<State> advanced;
    const auto      status = beam_search(
        spec, State(),
        [&](int frame, const State * const * states, int n, float * const * tokens, float * const * spans) {
            CHECK(n >= 1 && n <= width);
            for (int h = 0; h < n; ++h) {
                const std::vector<float> p = table(frame, *states[h]);
                for (size_t i = 0; i < p.size(); ++i) {
                    tokens[h][i] = std::log(p[i] + 1e-20f);
                }
                for (int d = 0; d < spec.durations; ++d) {
                    spans[h][d] = d == span ? 0.0f : -100.0f;
                }
            }
        },
        [&](State * const * states, const int32_t * tokens, int n) {
            for (int h = 0; h < n; ++h) {
                states[h]->push_back(tokens[h]);
                // A token sequence is fed to the predictor once.
                CHECK(advanced.insert(*states[h]).second);
            }
        },
        out.ids, out.times);
    CHECK(status == TRANSCRIBE_OK);
    CHECK(out.ids.size() == out.times.size());
    return out;
}

// Token 1 is likelier at first and leads nowhere; token 2 is followed by a
// certain blank.
std::vector<float> trap(int frame, const State & state) {
    if (frame == 0) {
        return { 0.0f, 0.55f, 0.45f };
    }
    if (!state.empty() && state.front() == 1) {
        return { 0.34f, 0.33f, 0.33f };
    }
    return { 0.9f, 0.05f, 0.05f };
}

// Blank is the best single choice on both frames, but "1" on either of them
// adds up to more than no text.
std::vector<float> split(int, const State & state) {
    if (!state.empty()) {
        return { 1.0f, 0.0f, 0.0f };
    }
    return { 0.7f, 0.3f, 0.0f };
}

}  // namespace

// linear_blocked() with worker threads gives the bytes it gives without them.
void check_row_pool() {
    constexpr int      rows = 1000, cols = 301, n = 7;
    std::vector<float> matrix(rows * cols), bias(rows), x(n * cols);
    for (size_t i = 0; i < matrix.size(); ++i) {
        matrix[i] = std::sin(static_cast<float>(i));
    }
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = std::cos(static_cast<float>(i));
    }
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(0.7f * static_cast<float>(i));
    }
    std::vector<float> alone(n * rows), pooled(n * rows);
    const float *      in[n];
    float *            alone_out[n];
    float *            pooled_out[n];
    for (int v = 0; v < n; ++v) {
        in[v]         = x.data() + v * cols;
        alone_out[v]  = alone.data() + v * rows;
        pooled_out[v] = pooled.data() + v * rows;
    }
    transcribe::tinyasr::RowPool pool(4);
    for (int vectors = 1; vectors <= n; ++vectors) {
        transcribe::tinyasr::linear_blocked(matrix.data(), bias.data(), in, alone_out, vectors, rows, cols);
        transcribe::tinyasr::linear_blocked(matrix.data(), bias.data(), in, pooled_out, vectors, rows, cols, &pool);
        CHECK(std::memcmp(alone.data(), pooled.data(), sizeof(float) * vectors * rows) == 0);
    }
}

int main() {
    check_row_pool();
    for (const int span : { 1, -1 }) {
        const Result narrow = search(2, 1, span, trap);
        CHECK(narrow.ids == std::vector<int32_t>({ 1 }));
        const Result wide = search(2, 2, span, trap, 1000);
        CHECK(wide.ids == std::vector<int32_t>({ 2 }));
        CHECK(wide.times.size() == 1 && wide.times[0].t0_ms == 1000 && wide.times[0].t1_ms == 1040);

        CHECK(search(2, 1, span, split).ids.empty());
        // The times are those of the likelier alignment: "1" on the first frame.
        const Result merged = search(2, 3, span, split);
        CHECK(merged.ids == std::vector<int32_t>({ 1 }));
        CHECK(merged.times.size() == 1 && merged.times[0].t0_ms == 0);
    }

    // A duration moves past frames: tokens at frames 0, 2 and 4.
    const auto always = [](int, const State &) {
        return std::vector<float>{ 0.0f, 1.0f, 0.0f };
    };
    const Result spaced = search(5, 1, 2, always);
    CHECK(spaced.ids.size() == 3);
    CHECK(spaced.times.size() == 3 && spaced.times[1].t0_ms == 80 && spaced.times[2].t0_ms == 160 &&
          spaced.times[2].t1_ms == 240);

    // Zero durations cannot stall the search: six tokens per frame, then one
    // frame on.
    for (const int width : { 1, 4 }) {
        const Result stuck = search(2, width, 0, always);
        CHECK(stuck.ids.size() == 12);
        CHECK(stuck.times.size() == 12 && stuck.times[5].t0_ms == 0 && stuck.times[6].t0_ms == 40);
    }

    CHECK(search(0, 4, 1, always).ids.empty());
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
