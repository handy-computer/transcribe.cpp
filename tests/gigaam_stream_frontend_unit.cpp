// gigaam_stream_frontend_unit.cpp - the streaming frontend is feed-size
// independent.
//
// Builds a toy Zapformer frontend, runs the same mel sequence as one feed and
// as several feeds of 4 * chunk, and requires the outputs to match. The
// caches are the only state carried between feeds; a wrong, missing or stale
// cache row shows up as a mismatch in the frames that follow.
//
// Mel values are laid out the way ggml sees them, ne=[frames, mels]: frame
// index runs fastest, so a feed's slice is gathered per mel band.

#include "arch/gigaam/encoder.h"
#include "arch/gigaam/weights.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    unsigned state = 0x9e3779b9u;

    float next() {
        state = state * 1664525u + 1013904223u;
        return (static_cast<float>((state >> 8) & 0xffffu) / 65535.0f - 0.5f);
    }
};

constexpr int64_t kMels   = 8;
constexpr int64_t kC0     = 2;
constexpr int64_t kC1     = 4;
constexpr int64_t kC2     = 4;
constexpr int64_t kDModel = 8;

struct Tensors {
    transcribe::gigaam::ZapformerFrontendWeights fe;
    std::vector<ggml_tensor *>                   tensors;
    std::vector<size_t>                          elems;
};

ggml_tensor * add_tensor(ggml_context * ctx, Tensors & t, int n_dims, const int64_t * ne) {
    ggml_tensor * x = nullptr;
    switch (n_dims) {
        case 1:
            x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            break;
        case 2:
            x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1]);
            break;
        case 3:
            x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
            break;
        default:
            x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
            break;
    }
    t.tensors.push_back(x);
    t.elems.push_back(static_cast<size_t>(ggml_nelements(x)));
    return x;
}

Tensors make_weights(ggml_context * ctx) {
    Tensors       t{};
    const int64_t conv0_w[4] = { 3, 3, 1, kC0 };
    const int64_t conv1_w[4] = { 3, 3, kC0, kC1 };
    const int64_t conv2_w[4] = { 3, 3, kC1, kC2 };
    const int64_t cn_dw[4]   = { 3, 3, 1, kC2 };
    const int64_t cn_pw1[4]  = { 1, 1, kC2, 3 * kC2 };
    const int64_t cn_pw2[4]  = { 1, 1, 3 * kC2, kC2 };
    const int64_t out_w[2]   = { kC2, kDModel };  // the frequency axis collapses to 1
    const int64_t cn_pw1_b_n = 3 * kC2;

    t.fe.conv0_w  = add_tensor(ctx, t, 4, conv0_w);
    t.fe.conv0_b  = add_tensor(ctx, t, 1, &kC0);
    t.fe.conv1_w  = add_tensor(ctx, t, 4, conv1_w);
    t.fe.conv1_b  = add_tensor(ctx, t, 1, &kC1);
    t.fe.conv2_w  = add_tensor(ctx, t, 4, conv2_w);
    t.fe.conv2_b  = add_tensor(ctx, t, 1, &kC2);
    t.fe.cn_dw_w  = add_tensor(ctx, t, 4, cn_dw);
    t.fe.cn_dw_b  = add_tensor(ctx, t, 1, &kC2);
    t.fe.cn_pw1_w = add_tensor(ctx, t, 4, cn_pw1);
    t.fe.cn_pw1_b = add_tensor(ctx, t, 1, &cn_pw1_b_n);
    t.fe.cn_pw2_w = add_tensor(ctx, t, 4, cn_pw2);
    t.fe.cn_pw2_b = add_tensor(ctx, t, 1, &kC2);
    t.fe.out_w    = add_tensor(ctx, t, 2, out_w);
    t.fe.out_b    = add_tensor(ctx, t, 1, &kDModel);
    return t;
}

void fill_weights(Tensors & t, ggml_backend_t backend) {
    Lcg                rng;
    std::vector<float> buf;
    for (size_t i = 0; i < t.tensors.size(); ++i) {
        buf.resize(t.elems[i]);
        for (float & v : buf) {
            v = rng.next();
        }
        ggml_backend_tensor_set(t.tensors[i], buf.data(), 0, buf.size() * sizeof(float));
    }
}

// Frame-fastest layout: mel[m * frames + t].
std::vector<float> make_mel(int64_t frames) {
    Lcg                rng;
    std::vector<float> mel(static_cast<size_t>(kMels * frames));
    for (float & v : mel) {
        v = rng.next();
    }
    return mel;
}

std::vector<float> feed_slice(const std::vector<float> & mel, int64_t total_frames, int64_t first, int64_t n_frames) {
    std::vector<float> out(static_cast<size_t>(kMels * n_frames));
    for (int64_t m = 0; m < kMels; ++m) {
        for (int64_t t = 0; t < n_frames; ++t) {
            out[static_cast<size_t>(m * n_frames + t)] = mel[static_cast<size_t>(m * total_frames + first + t)];
        }
    }
    return out;
}

void fill_full_valid(const transcribe::gigaam::ZapStreamFrontend & fe, ggml_backend_t backend) {
    for (ggml_tensor * mask : fe.valid_in) {
        std::vector<float> v(static_cast<size_t>(mask->ne[1]), 1.0f);
        ggml_backend_tensor_set(mask, v.data(), 0, v.size() * sizeof(float));
    }
}

bool run_graph(ggml_backend_t backend, ggml_cgraph * graph, ggml_tensor * out, std::vector<float> & result) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    result.resize(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    return true;
}

// Feed the sequence through `n_feeds` graphs of `4 * chunk` mel frames each,
// carrying every cache to the next feed, and return the concatenated encoder
// frames.
bool run_streaming(const std::vector<float> & mel,
                   int64_t                    total_frames,
                   int64_t                    chunk,
                   int64_t                    n_feeds,
                   std::vector<float> &       out) {
    const int64_t mels_per_feed = 4 * chunk;
    if (total_frames != n_feeds * mels_per_feed) {
        return false;
    }

    ggml_init_params params{ 64u * 1024 * 1024, nullptr, true };
    ggml_context *   ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }
    Tensors t = make_weights(ctx);

    std::vector<transcribe::gigaam::ZapStreamFrontend> feeds;
    for (int64_t f = 0; f < n_feeds; ++f) {
        auto sf = transcribe::gigaam::build_zapformer_stream_frontend(ctx, t.fe, kMels, chunk,
                                                                      /*direct_conv=*/false);
        if (sf.out == nullptr) {
            ggml_free(ctx);
            return false;
        }
        feeds.push_back(sf);
    }

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == nullptr) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_backend_free(backend);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0);
    fill_weights(t, backend);
    for (const auto & feed : feeds) {
        fill_full_valid(feed, backend);
    }

    for (int64_t f = 0; f < n_feeds; ++f) {
        const std::vector<float> feed = feed_slice(mel, total_frames, f * mels_per_feed, mels_per_feed);
        ggml_backend_tensor_set(feeds[f].mel_in, feed.data(), 0, feed.size() * sizeof(float));
    }

    bool ok = true;
    for (int64_t f = 0; f < n_feeds && ok; ++f) {
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(graph, feeds[f].out);
        for (ggml_tensor * c : feeds[f].cache_out) {
            ggml_build_forward_expand(graph, c);
        }
        std::vector<float> chunk_out;
        ok = run_graph(backend, graph, feeds[f].out, chunk_out);
        if (!ok) {
            break;
        }
        out.insert(out.end(), chunk_out.begin(), chunk_out.end());

        if (f + 1 < n_feeds) {
            for (int c = 0; c < 4; ++c) {
                std::vector<float> cache(static_cast<size_t>(ggml_nelements(feeds[f].cache_out[c])));
                ggml_backend_tensor_get(feeds[f].cache_out[c], cache.data(), 0, cache.size() * sizeof(float));
                ggml_backend_tensor_set(feeds[f + 1].cache_in[c], cache.data(), 0, cache.size() * sizeof(float));
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

void test_feed_size_independence() {
    // One feed processes 4 mel frames per encoder frame, so 48 mel frames are
    // 12 encoder frames: one chunk of 12, or three chunks of 4.
    const int64_t      total_mels = 48;
    std::vector<float> mel        = make_mel(total_mels);

    std::vector<float> one_shot;
    CHECK(run_streaming(mel, total_mels, /*chunk=*/total_mels / 4, /*n_feeds=*/1, one_shot));
    std::vector<float> chunked;
    CHECK(run_streaming(mel, total_mels, /*chunk=*/4, /*n_feeds=*/3, chunked));

    CHECK(one_shot.size() == chunked.size());
    if (one_shot.size() != chunked.size()) {
        return;
    }
    float  max_abs = 0.0f;
    double sum_abs = 0.0;
    for (size_t i = 0; i < one_shot.size(); ++i) {
        const float d = std::fabs(one_shot[i] - chunked[i]);
        max_abs       = std::max(max_abs, d);
        sum_abs += d;
    }
    if (max_abs > 1e-5f) {
        std::fprintf(stderr, "FAIL one shot vs chunked: max abs %.3e (mean %.3e), %zu values\n", max_abs,
                     sum_abs / static_cast<double>(one_shot.size()), one_shot.size());
        ++g_failures;
    }
}

void test_invalid_args() {
    ggml_init_params params{ 1024 * 1024, nullptr, true };
    ggml_context *   ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    Tensors t = make_weights(ctx);
    CHECK(transcribe::gigaam::build_zapformer_stream_frontend(ctx, t.fe, kMels, 0, false).out == nullptr);
    CHECK(transcribe::gigaam::build_zapformer_stream_frontend(ctx, t.fe, 0, 4, false).out == nullptr);
    ggml_free(ctx);
}

}  // namespace

int main() {
    test_feed_size_independence();
    test_invalid_args();
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_stream_frontend_unit: %d failures\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "gigaam_stream_frontend_unit: ok\n");
    return 0;
}
