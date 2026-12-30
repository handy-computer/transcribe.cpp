// tinylid_smoke.cpp - end-to-end smoke of the tinylid family (LANGID role)
// against the tiny synthetic GGUF fixture, through the public C API.

#include "transcribe.h"
#include "transcribe/langid.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_TEST_FIXTURES_DIR
#    error "TRANSCRIBE_TEST_FIXTURES_DIR must be defined by the build"
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

std::vector<float> noise(size_t n, uint32_t seed) {
    std::vector<float> out(n);
    uint32_t           s = seed | 1u;
    for (size_t i = 0; i < n; ++i) {
        s      = s * 1664525u + 1013904223u;
        out[i] = static_cast<float>((s >> 8) & 0xFFFFFF) / 16777216.0f - 0.5f;
    }
    return out;
}

transcribe_model * load_cpu(const char * name) {
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                   = TRANSCRIBE_BACKEND_CPU;
    const std::string       path = std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/" + name;
    transcribe_model *      m    = nullptr;
    const transcribe_status st   = transcribe_model_load_file(path.c_str(), &mp, &m);
    CHECK(st == TRANSCRIBE_OK);
    return m;
}

transcribe_langid_session * open_session(transcribe_model * m, int n_threads) {
    transcribe_langid_session_params sp;
    transcribe_langid_session_params_init(&sp);
    sp.n_threads                  = n_threads;
    transcribe_langid_session * s = nullptr;
    CHECK(transcribe_langid_session_init(m, &sp, &s) == TRANSCRIBE_OK);
    return s;
}

transcribe_langid_result result_of(const transcribe_langid_session * s) {
    transcribe_langid_result r;
    transcribe_langid_result_init(&r);
    CHECK(transcribe_langid_get_result(s, &r) == TRANSCRIBE_OK);
    return r;
}

std::vector<transcribe_langid_candidate> candidates_of(const transcribe_langid_session * s) {
    const transcribe_langid_result           r = result_of(s);
    std::vector<transcribe_langid_candidate> out(static_cast<size_t>(r.n_candidates));
    for (int i = 0; i < r.n_candidates; ++i) {
        transcribe_langid_candidate_init(&out[static_cast<size_t>(i)]);
        CHECK(transcribe_langid_get_candidate(s, i, &out[static_cast<size_t>(i)]) == TRANSCRIBE_OK);
    }
    return out;
}

void test_model_surface(transcribe_model * m) {
    CHECK(transcribe_model_roles(m) == TRANSCRIBE_ROLE_LANGID);
    CHECK(std::strcmp(transcribe_model_arch_string(m), "tinylid") == 0);
    CHECK(std::strcmp(transcribe_model_variant_string(m), "tinylid-toy") == 0);
    CHECK(transcribe_model_supports(m, TRANSCRIBE_FEATURE_CANCELLATION));

    transcribe_langid_info info;
    transcribe_langid_info_init(&info);
    CHECK(transcribe_langid_get_info(m, &info) == TRANSCRIBE_OK);
    CHECK(info.sample_rate == 16000 && info.n_labels == 5 && info.min_audio_ms == 500 && info.max_audio_ms == 30000);
    CHECK(std::strcmp(transcribe_langid_label_code(m, 2), "cc") == 0);
    CHECK(transcribe_langid_label_index(m, "xx") == 0);

    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(m, &caps) == TRANSCRIBE_ERR_UNSUPPORTED_ROLE);
    transcribe_session * asr = nullptr;
    CHECK(transcribe_session_init(m, nullptr, &asr) == TRANSCRIBE_ERR_UNSUPPORTED_ROLE);
    CHECK(asr == nullptr);
}

void test_run(transcribe_model * m) {
    transcribe_langid_session * s   = open_session(m, 1);
    const std::vector<float>    pcm = noise(16000, 7);  // 1 s

    CHECK(transcribe_langid_run(s, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    const transcribe_langid_result r = result_of(s);
    CHECK(r.n_candidates == 5 && r.allowed_mass == 1.0f);
    const auto first = candidates_of(s);
    double     sum   = 0.0;
    for (size_t i = 0; i < first.size(); ++i) {
        CHECK(std::isfinite(first[i].p) && std::isfinite(first[i].logit));
        CHECK(first[i].code != nullptr && first[i].name != nullptr);
        if (i > 0) {
            CHECK(first[i - 1].p >= first[i].p);
        }
        sum += first[i].p;
    }
    CHECK(std::fabs(sum - 1.0) < 1e-5);

    // Allowed set restricts the ranking and reports the unrestricted mass.
    const char *             allowed[] = { "bb", "cc" };
    transcribe_langid_params lp;
    transcribe_langid_params_init(&lp);
    lp.allowed   = allowed;
    lp.n_allowed = 2;
    CHECK(transcribe_langid_run(s, pcm.data(), static_cast<int>(pcm.size()), &lp) == TRANSCRIBE_OK);
    const transcribe_langid_result r2 = result_of(s);
    CHECK(r2.n_candidates == 2 && r2.allowed_mass > 0.0f && r2.allowed_mass <= 1.0f);
    const auto restricted = candidates_of(s);
    CHECK(restricted.size() == 2);
    if (restricted.size() == 2) {
        CHECK(std::fabs(restricted[0].p + restricted[1].p - 1.0) < 1e-5);
        CHECK(restricted[0].code[0] == 'b' || restricted[0].code[0] == 'c');
    }

    // Determinism: a second run is bit-identical.
    CHECK(transcribe_langid_run(s, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    const auto again = candidates_of(s);
    CHECK(again.size() == first.size());
    for (size_t i = 0; i < first.size() && i < again.size(); ++i) {
        CHECK(again[i].index == first[i].index && again[i].logit == first[i].logit);
    }

    // Silence is valid input; below the 500 ms minimum is not.
    const std::vector<float> zeros(16000, 0.0f);
    CHECK(transcribe_langid_run(s, zeros.data(), 16000, nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_langid_run(s, zeros.data(), 4000, nullptr) == TRANSCRIBE_ERR_INPUT_TOO_SHORT);

    // Abort before compute.
    transcribe_langid_set_abort_callback(s, [](void *) { return true; }, nullptr);
    CHECK(transcribe_langid_run(s, pcm.data(), 16000, nullptr) == TRANSCRIBE_ERR_ABORTED);
    CHECK(result_of(s).n_candidates == 0);
    transcribe_langid_set_abort_callback(s, nullptr, nullptr);

    transcribe_langid_session_free(s);
}

void test_threads(transcribe_model * m) {
    const std::vector<float>    pcm = noise(16000, 11);
    transcribe_langid_session * a   = open_session(m, 1);
    transcribe_langid_session * b   = open_session(m, 4);
    CHECK(transcribe_langid_run(a, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    CHECK(transcribe_langid_run(b, pcm.data(), static_cast<int>(pcm.size()), nullptr) == TRANSCRIBE_OK);
    const auto ca = candidates_of(a);
    const auto cb = candidates_of(b);
    CHECK(ca.size() == cb.size());
    for (size_t i = 0; i < ca.size() && i < cb.size(); ++i) {
        CHECK(ca[i].index == cb[i].index);
        CHECK(std::fabs(ca[i].logit - cb[i].logit) < 1e-4f);
    }
    transcribe_langid_session_free(a);
    transcribe_langid_session_free(b);
}

}  // namespace

int main() {
    transcribe_model * m = load_cpu("arch_tinylid_minimal.gguf");
    if (m == nullptr) {
        return EXIT_FAILURE;
    }
    test_model_surface(m);
    test_run(m);
    test_threads(m);
    transcribe_model_free(m);
    if (g_failures != 0) {
        std::fprintf(stderr, "tinylid_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "tinylid_smoke: ok\n");
    return EXIT_SUCCESS;
}
