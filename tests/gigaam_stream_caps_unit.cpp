// gigaam_stream_caps_unit.cpp - the GigaAM streaming capability guard and the
// GGUF default context preset (src/arch/gigaam/stream_caps.h).
//
// A Multilingual-v2 GGUF (language conditioning, swish) must only report
// supports_streaming when the runtime's chunked encoder implements the
// Multilingual-v2 graph version the file asks for; otherwise it would stream
// with SiLU and without FiLM/fusion and return wrong text without an error.
// GigaAM-v4 GGUFs keep stt.capability.streaming unchanged.
//
// Fixtures (tests/fixtures/make_gguf_fixtures.py):
//   arch_gigaam_v4_minimal.gguf              v4, capability true, no default
//   arch_gigaam_v4_default_ctx.gguf          v4 with default_context_ms=320
//   arch_gigaam_multilingual_v2_minimal.gguf ML-v2, capability true, no
//                                            version KV (older converter)
//   arch_gigaam_multilingual_v2_stream.gguf  ML-v2 as the converter writes it
//                                            now: capability false, graph
//                                            version 1, default 640 ms
//   arch_gigaam_v4_bad_stream_*              refused extras

#include "arch/gigaam/gigaam.h"
#include "arch/gigaam/stream_caps.h"
#include "transcribe.h"

#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_TEST_FIXTURES_DIR
#    error "TRANSCRIBE_TEST_FIXTURES_DIR must be defined by the build system"
#endif

namespace {

using transcribe::gigaam::GigaamHParams;
using transcribe::gigaam::GigaamModel;
using transcribe::gigaam::kMl2StreamGraphVersion;
using transcribe::gigaam::stream_capability;
using transcribe::gigaam::stream_context_index;
using transcribe::gigaam::stream_graph_supported;
using transcribe::gigaam::stream_needs_ml2_graph;

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CHECK_EQ(actual, expected)                                                                               \
    do {                                                                                                         \
        const long long _a = static_cast<long long>(actual);                                                     \
        const long long _e = static_cast<long long>(expected);                                                   \
        if (_a != _e) {                                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s = %lld, expected %lld\n", __FILE__, __LINE__, #actual, _a, _e); \
            ++g_failures;                                                                                        \
        }                                                                                                        \
    } while (0)

std::string fixture_path(const char * name) {
    return std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/" + name;
}

bool file_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

std::mutex               g_log_mu;
std::vector<std::string> g_log;

void capture_log(transcribe_log_level level, const char * msg, void * /*userdata*/) {
    if (msg == nullptr || level == TRANSCRIBE_LOG_LEVEL_DEBUG || level == TRANSCRIBE_LOG_LEVEL_CONT) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_log_mu);
    g_log.emplace_back(msg);
}

bool log_has(const char * needle) {
    std::lock_guard<std::mutex> lock(g_log_mu);
    for (const auto & line : g_log) {
        if (line.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

void clear_log() {
    std::lock_guard<std::mutex> lock(g_log_mu);
    g_log.clear();
}

transcribe_model * load(const char * name) {
    transcribe_model_load_params lp;
    transcribe_model_load_params_init(&lp);
    lp.backend                 = TRANSCRIBE_BACKEND_CPU;
    transcribe_model *      m  = nullptr;
    const transcribe_status st = transcribe_model_load_file(fixture_path(name).c_str(), &lp, &m);
    if (st != TRANSCRIBE_OK || m == nullptr) {
        std::fprintf(stderr, "FAIL load %s: %s\n", name, transcribe_status_string(st));
        ++g_failures;
        return nullptr;
    }
    return m;
}

bool api_supports_streaming(const transcribe_model * model) {
    transcribe_capabilities caps;
    transcribe_capabilities_init(&caps);
    CHECK(transcribe_model_get_capabilities(model, &caps) == TRANSCRIBE_OK);
    return caps.supports_streaming;
}

// transcribe_stream_begin must agree with supports_streaming: OK when the
// capability is on, an error (never a silently wrong stream) when it is off.
void check_stream_begin(transcribe_model * model, bool expect_ok) {
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    transcribe_session * session = nullptr;
    if (transcribe_session_init(model, &sp, &session) != TRANSCRIBE_OK || session == nullptr) {
        std::fprintf(stderr, "FAIL session init\n");
        ++g_failures;
        return;
    }
    transcribe_run_params    rp;
    transcribe_stream_params stp;
    transcribe_run_params_init(&rp);
    transcribe_stream_params_init(&stp);
    const transcribe_status st = transcribe_stream_begin(session, &rp, &stp);
    if ((st == TRANSCRIBE_OK) != expect_ok) {
        std::fprintf(stderr, "FAIL stream_begin returned %s, expected %s\n", transcribe_status_string(st),
                     expect_ok ? "OK" : "an error");
        ++g_failures;
    }
    if (st == TRANSCRIBE_OK) {
        transcribe_stream_update update;
        transcribe_stream_update_init(&update);
        CHECK(transcribe_stream_finalize(session, &update) == TRANSCRIBE_OK);
    }
    transcribe_session_free(session);
}

const GigaamHParams & hparams(const transcribe_model * model) {
    return static_cast<const GigaamModel *>(model)->hparams;
}

void check_v4() {
    transcribe_model * model = load("arch_gigaam_v4_minimal.gguf");
    if (model == nullptr) {
        return;
    }
    const GigaamHParams & hp = hparams(model);
    CHECK(!stream_needs_ml2_graph(hp));
    CHECK(stream_graph_supported(hp, 0));
    // v4 keeps the capability KV whatever the runtime's ML-v2 graph version.
    CHECK(stream_capability(hp, true, 0));
    CHECK(!stream_capability(hp, false, 0));
    CHECK(stream_capability(hp, true, 7));
    CHECK(api_supports_streaming(model));
    CHECK_EQ(hp.stream_default_context_ms, 0);
    CHECK_EQ(hp.stream_ml2_graph_version, 0);
    // No GGUF default: the smallest preset (160 ms); the env knob picks any
    // advertised preset and ignores anything else.
    CHECK_EQ(stream_context_index(hp, nullptr), 0);
    CHECK_EQ(stream_context_index(hp, ""), 0);
    CHECK_EQ(stream_context_index(hp, "640"), 2);
    CHECK_EQ(stream_context_index(hp, "480"), 0);
    check_stream_begin(model, true);
    transcribe_model_free(model);

    model = load("arch_gigaam_v4_default_ctx.gguf");
    if (model == nullptr) {
        return;
    }
    const GigaamHParams & hd = hparams(model);
    CHECK_EQ(hd.stream_default_context_ms, 320);
    CHECK_EQ(stream_context_index(hd, nullptr), 1);
    CHECK_EQ(stream_context_index(hd, "160"), 0);
    CHECK_EQ(stream_context_index(hd, "480"), 1);
    CHECK(api_supports_streaming(model));
    transcribe_model_free(model);
}

void check_ml2_old_shape() {
    // Capability true and no version KV: what a converter without the guard
    // writes. Still needs graph version 1.
    transcribe_model * model = load("arch_gigaam_multilingual_v2_minimal.gguf");
    if (model == nullptr) {
        return;
    }
    const GigaamHParams & hp = hparams(model);
    CHECK(stream_needs_ml2_graph(hp));
    CHECK_EQ(hp.stream_ml2_graph_version, 0);
    CHECK(!stream_graph_supported(hp, 0));
    CHECK(stream_graph_supported(hp, 1));
    CHECK(!stream_capability(hp, true, 0));
    CHECK(stream_capability(hp, true, 1));
    // Neither a capability claim nor a version KV: offline.
    CHECK(!stream_capability(hp, false, 1));
    const bool expect = kMl2StreamGraphVersion >= 1;
    CHECK(api_supports_streaming(model) == expect);
    check_stream_begin(model, expect);
    transcribe_model_free(model);
}

void check_ml2_new_shape() {
    transcribe_model * model = load("arch_gigaam_multilingual_v2_stream.gguf");
    if (model == nullptr) {
        return;
    }
    const GigaamHParams & hp = hparams(model);
    CHECK(stream_needs_ml2_graph(hp));
    CHECK(hp.has_streaming());
    CHECK_EQ(hp.stream_ml2_graph_version, 1);
    CHECK_EQ(hp.stream_default_context_ms, 640);
    CHECK_EQ(hp.rnnt_max_symbols, 3);
    // stt.capability.streaming=false in the file; the version KV is the
    // streaming claim this runtime honors.
    CHECK(!stream_capability(hp, false, 0));
    CHECK(stream_capability(hp, false, 1));
    CHECK(stream_capability(hp, false, 2));
    CHECK_EQ(stream_context_index(hp, nullptr), 2);
    CHECK_EQ(stream_context_index(hp, "160"), 0);

    // A file asking for a newer graph than the runtime has stays offline.
    GigaamHParams newer            = hp;
    newer.stream_ml2_graph_version = 2;
    CHECK(!stream_capability(newer, false, 1));
    CHECK(stream_capability(newer, false, 2));
    // Without the streaming config there is nothing to stream.
    GigaamHParams offline = hp;
    offline.stream_future_context_ms.clear();
    offline.stream_left_context.clear();
    CHECK(!stream_capability(offline, true, 1));
    // Swish alone (no language codes) also needs the graph.
    GigaamHParams swish_only = hp;
    swish_only.language_codes.clear();
    CHECK(stream_needs_ml2_graph(swish_only));
    CHECK(!stream_capability(swish_only, true, 0));

    const bool expect = kMl2StreamGraphVersion >= 1;
    CHECK(api_supports_streaming(model) == expect);
    check_stream_begin(model, expect);
    transcribe_model_free(model);
}

struct Mutant {
    const char * file;
    const char * expect;
};

void check_mutants() {
    static const Mutant kMutants[] = {
        { "arch_gigaam_v4_bad_stream_default_not_advertised.gguf", "default_context_ms is 480"                },
        { "arch_gigaam_v4_bad_stream_ml2_graph_version_zero.gguf", "ml2_graph_version is 0, expected 1..1000" },
    };
    for (const Mutant & m : kMutants) {
        clear_log();
        transcribe_model_load_params lp;
        transcribe_model_load_params_init(&lp);
        lp.backend                     = TRANSCRIBE_BACKEND_CPU;
        transcribe_model *      bad    = nullptr;
        const transcribe_status bad_st = transcribe_model_load_file(fixture_path(m.file).c_str(), &lp, &bad);
        if (bad_st != TRANSCRIBE_ERR_GGUF || !log_has(m.expect)) {
            std::fprintf(stderr, "FAIL %s: load returned %s, expected TRANSCRIBE_ERR_GGUF with \"%s\"\n", m.file,
                         transcribe_status_string(bad_st), m.expect);
            ++g_failures;
        }
        CHECK(bad == nullptr);
        if (bad != nullptr) {
            transcribe_model_free(bad);
        }
    }
}

}  // namespace

int main() {
    for (const char * f :
         { "arch_gigaam_v4_minimal.gguf", "arch_gigaam_v4_default_ctx.gguf", "arch_gigaam_multilingual_v2_minimal.gguf",
           "arch_gigaam_multilingual_v2_stream.gguf", "arch_gigaam_v4_bad_stream_default_not_advertised.gguf",
           "arch_gigaam_v4_bad_stream_ml2_graph_version_zero.gguf" }) {
        if (!file_exists(fixture_path(f))) {
            std::fprintf(stderr, "gigaam_stream_caps_unit: fixture not found: %s\n", fixture_path(f).c_str());
            return 77;
        }
    }
    // The env knob would change which preset the default checks see.
    if (const char * env = std::getenv("TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS"); env != nullptr && env[0] != '\0') {
        std::fprintf(stderr, "gigaam_stream_caps_unit: unset TRANSCRIBE_GIGAAM_STREAM_CONTEXT_MS\n");
        return 77;
    }
    transcribe_log_set(capture_log, nullptr);
    check_v4();
    check_ml2_old_shape();
    check_ml2_new_shape();
    check_mutants();
    transcribe_log_set(nullptr, nullptr);
    if (g_failures != 0) {
        std::fprintf(stderr, "gigaam_stream_caps_unit: %d failures (runtime ML-v2 graph version %d)\n", g_failures,
                     kMl2StreamGraphVersion);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "gigaam_stream_caps_unit: ok (runtime ML-v2 graph version %d)\n", kMl2StreamGraphVersion);
    return EXIT_SUCCESS;
}
