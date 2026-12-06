// metadata_only_unit.cpp - header-only model loads
// (transcribe_model_load_params::metadata_only).
//
// Fixture-driven, runs in CI. For every fixture family that loads on the CPU:
//   - a metadata-only load answers every introspection call (arch, variant,
//     roles, features, capabilities, role info, langid labels, tokenize)
//     exactly as a full load does, and reports no backend or device;
//   - the same holds for a file cut right after its header (at the data
//     offset), which a full load rejects cleanly;
//   - every session init on a metadata-only model, and transcribe_open with
//     metadata_only, returns INVALID_ARG with a NULL out-pointer;
//   - a caller built before metadata_only existed (shorter struct_size) gets
//     a full load, whatever byte sits where the field would be.
//
// The same checks run on a real Sortformer GGUF (DIARIZE role, including
// transcribe_diarize_info::supports_streaming) when TRANSCRIBE_SORTFORMER_GGUF
// points at one; no fixture serves that role. The whisper.cpp / Silero .bin
// loaders, which have no fixtures either, are checked when the env vars of
// whisper_bin_parser_unit point at real files: a .bin answers the same either
// way, and a truncated one (for-tests-*.bin, or a real one cut inside its
// tensor data) is rejected under metadata_only too.

#include "gguf.h"
#include "transcribe.h"
#include "transcribe/diarize.h"
#include "transcribe/langid.h"
#include "transcribe/turn.h"
#include "transcribe/vad.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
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

std::string fixture(const char * name) {
    return std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/" + name;
}

transcribe_model * load(const std::string & path, bool metadata_only, transcribe_status * st_out = nullptr) {
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                 = TRANSCRIBE_BACKEND_CPU;
    mp.metadata_only           = metadata_only;
    transcribe_model *      m  = nullptr;
    const transcribe_status st = transcribe_model_load_file(path.c_str(), &mp, &m);
    if (st_out != nullptr) {
        *st_out = st;
    }
    if (st != TRANSCRIBE_OK) {
        CHECK(m == nullptr);
    }
    return m;
}

std::string join(const char * const * items, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) {
        out += items[i] != nullptr ? items[i] : "(null)";
        out += ',';
    }
    return out;
}

// Everything a model reports without running, as one comparable string.
std::string introspect(const transcribe_model * m) {
    char           buf[512];
    std::string    out   = std::string("arch=") + transcribe_model_arch_string(m) +
                           " variant=" + transcribe_model_variant_string(m) +
                           " general.name=" + transcribe_model_meta_val_str(m, "general.name");
    const uint32_t roles = transcribe_model_roles(m);
    std::snprintf(buf, sizeof(buf), " roles=%u features=", roles);
    out += buf;
    for (int f = 0; f <= TRANSCRIBE_FEATURE_TRANSCRIPT_PREFIX; ++f) {
        out += transcribe_model_supports(m, static_cast<transcribe_feature>(f)) ? '1' : '0';
    }
    if ((roles & TRANSCRIBE_ROLE_ASR) != 0) {
        transcribe_capabilities caps;
        transcribe_capabilities_init(&caps);
        CHECK(transcribe_model_get_capabilities(m, &caps) == TRANSCRIBE_OK);
        std::snprintf(buf, sizeof(buf), " sr=%d ts=%d ld=%d tr=%d st=%d sd=%d max_audio_ms=%lld",
                      caps.native_sample_rate, static_cast<int>(caps.max_timestamp_kind), caps.supports_language_detect,
                      caps.supports_translate, caps.supports_streaming, caps.supports_spec_decode,
                      static_cast<long long>(caps.max_audio_ms));
        out += buf;
        out += " languages=" + join(caps.languages, caps.n_languages);
        out += " targets=" + join(caps.translate_target_languages, caps.n_translate_target_languages);
        int32_t   tokens[64];
        const int n = transcribe_tokenize(m, "hello world", tokens, 64);
        out += " tokens=";
        for (int i = 0; i < n && i < 64; ++i) {
            out += std::to_string(tokens[i]) + ',';
        }
        std::snprintf(buf, sizeof(buf), "(%d)", n);
        out += buf;
    }
    if ((roles & TRANSCRIBE_ROLE_LANGID) != 0) {
        transcribe_langid_info info;
        transcribe_langid_info_init(&info);
        CHECK(transcribe_langid_get_info(m, &info) == TRANSCRIBE_OK);
        std::snprintf(buf, sizeof(buf), " langid=%d/%d/%d/%d labels=", info.sample_rate, info.n_labels,
                      info.min_audio_ms, info.max_audio_ms);
        out += buf;
        for (int32_t i = 0; i < info.n_labels; ++i) {
            out += std::string(transcribe_langid_label_code(m, i)) + ',';
        }
    }
    if ((roles & TRANSCRIBE_ROLE_TURN) != 0) {
        transcribe_turn_info info;
        transcribe_turn_info_init(&info);
        CHECK(transcribe_turn_get_info(m, &info) == TRANSCRIBE_OK);
        std::snprintf(buf, sizeof(buf), " turn=%d/%d/%d/%d/%g", info.sample_rate, info.max_audio_ms, info.frame_samples,
                      info.has_speech, info.threshold);
        out += buf;
    }
    if ((roles & TRANSCRIBE_ROLE_VAD) != 0) {
        transcribe_vad_info info;
        transcribe_vad_info_init(&info);
        CHECK(transcribe_vad_get_info(m, &info) == TRANSCRIBE_OK);
        std::snprintf(buf, sizeof(buf), " vad=%d/%d", info.sample_rate, info.frame_samples);
        out += buf;
    }
    if ((roles & TRANSCRIBE_ROLE_DIARIZE) != 0) {
        transcribe_diarize_info info;
        transcribe_diarize_info_init(&info);
        CHECK(transcribe_diarize_get_info(m, &info) == TRANSCRIBE_OK);
        std::snprintf(buf, sizeof(buf), " diarize=%d/%d/%d", info.sample_rate, info.max_speakers,
                      info.supports_streaming);
        out += buf;
    }
    return out;
}

// Every session init refuses a metadata-only model and leaves *out NULL.
void check_sessions_refused(transcribe_model * m) {
    const uint32_t roles = transcribe_model_roles(m);
    if ((roles & TRANSCRIBE_ROLE_ASR) != 0) {
        auto * s = reinterpret_cast<transcribe_session *>(&g_failures);  // non-NULL sentinel
        CHECK(transcribe_session_init(m, nullptr, &s) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(s == nullptr);
    }
    if ((roles & TRANSCRIBE_ROLE_LANGID) != 0) {
        auto * s = reinterpret_cast<transcribe_langid_session *>(&g_failures);
        CHECK(transcribe_langid_session_init(m, nullptr, &s) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(s == nullptr);
    }
    if ((roles & TRANSCRIBE_ROLE_VAD) != 0) {
        auto * s = reinterpret_cast<transcribe_vad_session *>(&g_failures);
        CHECK(transcribe_vad_session_init(m, nullptr, &s) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(s == nullptr);
    }
    if ((roles & TRANSCRIBE_ROLE_TURN) != 0) {
        auto * s = reinterpret_cast<transcribe_turn_session *>(&g_failures);
        CHECK(transcribe_turn_session_init(m, nullptr, &s) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(s == nullptr);
    }
    if ((roles & TRANSCRIBE_ROLE_DIARIZE) != 0) {
        auto * s = reinterpret_cast<transcribe_diarize_session *>(&g_failures);
        CHECK(transcribe_diarize_session_init(m, nullptr, &s) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(s == nullptr);
        // Every diarize stream entry point takes a session, so none is
        // reachable; with the NULL the refusal leaves, each still says so.
        const float pcm[160] = {};
        CHECK(transcribe_diarize_stream_begin(s, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(transcribe_diarize_stream_feed(s, pcm, 160) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(transcribe_diarize_stream_flush(s) == TRANSCRIBE_ERR_INVALID_ARG);
        transcribe_diarize_stream_reset(s);
        transcribe_diarize_result result;
        transcribe_diarize_result_init(&result);
        CHECK(transcribe_diarize_get_result(s, &result) == TRANSCRIBE_ERR_INVALID_ARG);
    }
}

// The file's bytes up to the start of its tensor data: what a catalog
// range-fetches from a published repo.
std::string write_header_only(const std::string & src, const char * stem) {
    gguf_init_params ip{};
    ip.no_alloc         = true;
    ip.ctx              = nullptr;
    gguf_context * g    = gguf_init_from_file(src.c_str(), ip);
    const size_t   size = g != nullptr ? gguf_get_data_offset(g) : 0;
    if (g != nullptr) {
        gguf_free(g);
    }
    CHECK(size > 0);
    std::ifstream     in(src, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(bytes.size() > size);
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path  dst = fs::temp_directory_path(ec) / (std::string("transcribe_metadata_only_") + stem + "_" +
                                                         std::to_string(std::rand()) + ".gguf");
    std::ofstream   out(dst, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(std::min(size, bytes.size())));
    return dst.string();
}

void check_model(const std::string & path, const char * file) {
    transcribe_status  st   = TRANSCRIBE_OK;
    transcribe_model * full = load(path, false, &st);
    if (full == nullptr) {
        std::fprintf(stderr, "FAIL %s: full load returned %d\n", file, static_cast<int>(st));
        ++g_failures;
        return;
    }
    const std::string want = introspect(full);
    CHECK(std::strlen(transcribe_model_backend(full)) > 0);

    transcribe_model * meta = load(path, true, &st);
    CHECK(meta != nullptr);
    if (meta != nullptr) {
        const std::string got = introspect(meta);
        if (got != want) {
            std::fprintf(stderr, "FAIL %s: metadata-only reports\n  %s\nfull load reports\n  %s\n", file, got.c_str(),
                         want.c_str());
            ++g_failures;
        }
        CHECK(std::strcmp(transcribe_model_backend(meta), "") == 0);
        CHECK(transcribe_model_device(meta) == nullptr);
        check_sessions_refused(meta);
        transcribe_model_free(meta);
    }

    // A header-only file: metadata-only loads it identically; a full load
    // fails cleanly.
    const std::string  header = write_header_only(path, file);
    transcribe_model * cut    = load(header, true, &st);
    CHECK(cut != nullptr);
    if (cut != nullptr) {
        CHECK(introspect(cut) == want);
        transcribe_model_free(cut);
    }
    transcribe_model * cut_full = load(header, false, &st);
    CHECK(cut_full == nullptr);
    CHECK(st != TRANSCRIBE_OK);
    std::error_code ec;
    std::filesystem::remove(header, ec);

    // transcribe_open cannot open a session on a metadata-only load.
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                      = TRANSCRIBE_BACKEND_CPU;
    mp.metadata_only                = true;
    transcribe_session *    session = nullptr;
    const transcribe_status open_st = transcribe_open(path.c_str(), &mp, nullptr, &session);
    if ((transcribe_model_roles(full) & TRANSCRIBE_ROLE_ASR) != 0) {
        CHECK(open_st == TRANSCRIBE_ERR_INVALID_ARG);
    } else {
        CHECK(open_st == TRANSCRIBE_ERR_UNSUPPORTED_ROLE);
    }
    CHECK(session == nullptr);

    transcribe_model_free(full);
}

// A caller built before metadata_only existed passes a struct_size that ends
// before it; whatever byte sits there, the load is a full one.
// A legacy .bin: metadata-only reports what a full load does; a copy cut
// inside its tensor data is rejected either way (the tensor table is checked
// even when no weights are read).
void check_bin(const std::string & path, const char * name) {
    transcribe_status  st   = TRANSCRIBE_OK;
    transcribe_model * full = load(path, false, &st);
    if (full == nullptr) {
        std::fprintf(stderr, "FAIL %s: full load returned %d\n", name, static_cast<int>(st));
        ++g_failures;
        return;
    }
    transcribe_model * meta = load(path, true, &st);
    CHECK(meta != nullptr);
    if (meta != nullptr) {
        CHECK(introspect(meta) == introspect(full));
        check_sessions_refused(meta);
        transcribe_model_free(meta);
    }
    transcribe_model_free(full);

    std::ifstream     in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path cut = fs::temp_directory_path(ec) /
                         (std::string("transcribe_metadata_only_") + name + "_" + std::to_string(std::rand()) + ".bin");
    {
        std::ofstream out(cut, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
    }
    for (const bool metadata_only : { true, false }) {
        CHECK(load(cut.string(), metadata_only, &st) == nullptr);
        CHECK(st == TRANSCRIBE_ERR_GGUF);
    }
    fs::remove(cut, ec);
}

void check_old_struct_size() {
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                 = TRANSCRIBE_BACKEND_CPU;
    mp.metadata_only           = true;
    mp.struct_size             = offsetof(transcribe_model_load_params, metadata_only);
    transcribe_model *      m  = nullptr;
    const transcribe_status st = transcribe_model_load_file(fixture("arch_silero_vad.gguf").c_str(), &mp, &m);
    CHECK(st == TRANSCRIBE_OK);
    CHECK(m != nullptr);
    if (m != nullptr) {
        CHECK(std::strlen(transcribe_model_backend(m)) > 0);
        transcribe_vad_session * s = nullptr;
        CHECK(transcribe_vad_session_init(m, nullptr, &s) == TRANSCRIBE_OK);
        transcribe_vad_session_free(s);
        transcribe_model_free(m);
    }
}

}  // namespace

int main() {
    std::srand(4242);
    if (const char * sortformer = std::getenv("TRANSCRIBE_SORTFORMER_GGUF"); sortformer != nullptr && *sortformer) {
        check_model(sortformer, "sortformer");
    }
    if (const char * bin = std::getenv("TRANSCRIBE_WHISPER_BIN_TINY_Q8_0"); bin != nullptr && *bin) {
        check_bin(bin, "whisper_bin");
    }
    if (const char * bin = std::getenv("TRANSCRIBE_WHISPER_BIN_SILERO"); bin != nullptr && *bin) {
        check_bin(bin, "silero_bin");
    }
    if (const char * bin = std::getenv("TRANSCRIBE_WHISPER_BIN_TRUNCATED"); bin != nullptr && *bin) {
        transcribe_status st = TRANSCRIBE_OK;
        CHECK(load(bin, true, &st) == nullptr);
        CHECK(st == TRANSCRIBE_ERR_GGUF);
    }
    for (const char * file : {
             "arch_cohere_minimal.gguf",
             "tokenizer_minimal.gguf",
             "tokenizer_minimal_v3.gguf",
             "tokenizer_minimal_streaming_cache_aware.gguf",
             "tokenizer_minimal_prompt_buffered.gguf",
             "arch_qwen3_asr_minimal.gguf",
             "arch_granite5_ctc_minimal.gguf",
             "arch_gigaam_v4_minimal.gguf",
             "arch_gigaam_multilingual_v2_minimal.gguf",
             "arch_ecapa_tdnn_minimal.gguf",
             "arch_ecapa_tdnn_q8_0.gguf",
             "arch_silero_vad.gguf",
             "arch_smart_turn.gguf",
             "arch_sava.gguf",
         }) {
        check_model(fixture(file), file);
    }
    check_old_struct_size();
    if (g_failures != 0) {
        std::fprintf(stderr, "metadata_only_unit: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("metadata_only_unit: OK\n");
    return 0;
}
