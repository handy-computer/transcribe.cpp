// tinylid_real_smoke.cpp - the real TinyLID GGUF through the public LANGID
// API: label table, aliases, top-1 on committed FLEURS clips, and an allowed
// set restricted to en/es/fr/nl. Gated by TRANSCRIBE_TINYLID_GGUF (RC 77 skip).

#include "transcribe.h"
#include "transcribe/langid.h"
#include "wav.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

bool load_sample(const char * name, std::vector<float> & pcm) {
    std::string err;
    if (!transcribe_cli::load_wav_mono_16k(std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/" + name, pcm, err)) {
        std::fprintf(stderr, "FAIL: %s: %s\n", name, err.c_str());
        ++g_failures;
        return false;
    }
    return true;
}

std::string top1(transcribe_langid_session *      s,
                 const std::vector<float> &       pcm,
                 const transcribe_langid_params * lp,
                 float *                          p_out) {
    const transcribe_status st = transcribe_langid_run(s, pcm.data(), static_cast<int>(pcm.size()), lp);
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "FAIL: run: %s\n", transcribe_status_string(st));
        ++g_failures;
        return "";
    }
    transcribe_langid_candidate c;
    transcribe_langid_candidate_init(&c);
    CHECK(transcribe_langid_get_candidate(s, 0, &c) == TRANSCRIBE_OK);
    *p_out = c.p;
    return c.code != nullptr ? c.code : "";
}

}  // namespace

int main() {
    const char * path = std::getenv("TRANSCRIBE_TINYLID_GGUF");
    if (path == nullptr || path[0] == '\0') {
        std::fprintf(stderr, "tinylid_real_smoke: TRANSCRIBE_TINYLID_GGUF not set; skipping.\n");
        return 77;
    }
    transcribe_log_set(nullptr, nullptr);

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                  = TRANSCRIBE_BACKEND_CPU;
    transcribe_model *      m   = nullptr;
    const transcribe_status lst = transcribe_model_load_file(path, &mp, &m);
    if (lst != TRANSCRIBE_OK || m == nullptr) {
        std::fprintf(stderr, "FAIL: load %s: %s\n", path, transcribe_status_string(lst));
        return EXIT_FAILURE;
    }

    CHECK(transcribe_model_roles(m) == TRANSCRIBE_ROLE_LANGID);
    transcribe_langid_info info;
    transcribe_langid_info_init(&info);
    CHECK(transcribe_langid_get_info(m, &info) == TRANSCRIBE_OK);
    CHECK(info.n_labels == 79 && info.sample_rate == 16000 && info.min_audio_ms == 500 && info.max_audio_ms == 30000);
    CHECK(transcribe_langid_label_index(m, "en") >= 0);
    CHECK(transcribe_langid_label_index(m, "es") >= 0);
    CHECK(transcribe_langid_label_index(m, "fr") >= 0);
    CHECK(transcribe_langid_label_index(m, "nl") >= 0);
    // Aliases for codes spelled differently across families. Check both
    // sides resolve to a real label so a broken alias table cannot pass as
    // (-1 == -1).
    const int32_t ckb = transcribe_langid_label_index(m, "ckb");
    const int32_t kmr = transcribe_langid_label_index(m, "kmr");
    const int32_t nb  = transcribe_langid_label_index(m, "nb");
    const int32_t fil = transcribe_langid_label_index(m, "fil");
    const int32_t iw  = transcribe_langid_label_index(m, "iw");
    CHECK(ckb >= 0 && ckb == transcribe_langid_label_index(m, "ku-Sorani"));
    CHECK(kmr >= 0 && kmr == transcribe_langid_label_index(m, "ku-Kurmanji"));
    CHECK(nb >= 0 && nb == transcribe_langid_label_index(m, "no"));
    CHECK(fil >= 0 && fil == transcribe_langid_label_index(m, "tl"));
    CHECK(iw >= 0 && iw == transcribe_langid_label_index(m, "he"));

    transcribe_langid_session_params sp;
    transcribe_langid_session_params_init(&sp);
    transcribe_langid_session * s = nullptr;
    CHECK(transcribe_langid_session_init(m, &sp, &s) == TRANSCRIBE_OK);

    const char * cases[][2] = {
        { "fleurs-en.wav", "en" },
        { "fleurs-es.wav", "es" },
        { "fleurs-fr.wav", "fr" },
        { "fleurs-de.wav", "de" },
        // Held-out clips outside the FLEURS golden set.
        { "jfk.wav",       "en" },
        { "german.wav",    "de" },
        { "ja.wav",        "ja" },
        { "ru.wav",        "ru" },
    };
    for (const auto & c : cases) {
        std::vector<float> pcm;
        if (!load_sample(c[0], pcm)) {
            continue;
        }
        float             p    = 0.0f;
        const std::string code = top1(s, pcm, nullptr, &p);
        if (code != c[1] || !(p >= 0.5f)) {
            std::fprintf(stderr, "FAIL: %s: top-1 %s (p=%.3f), want %s\n", c[0], code.c_str(), p, c[1]);
            ++g_failures;
        }
    }

    // Allowed set {en, es, fr, nl}: English audio still picks en, and the
    // candidate list contains exactly the four allowed labels.
    {
        std::vector<float> pcm;
        if (load_sample("fleurs-en.wav", pcm)) {
            const char *             allowed[] = { "en", "es", "fr", "nl" };
            transcribe_langid_params lp;
            transcribe_langid_params_init(&lp);
            lp.allowed             = allowed;
            lp.n_allowed           = 4;
            float             p    = 0.0f;
            const std::string code = top1(s, pcm, &lp, &p);
            CHECK(code == "en" && p >= 0.5f);
            transcribe_langid_result r;
            transcribe_langid_result_init(&r);
            CHECK(transcribe_langid_get_result(s, &r) == TRANSCRIBE_OK);
            CHECK(r.n_candidates == 4);
            CHECK(r.allowed_mass > 0.9f && r.allowed_mass <= 1.0f);
        }
    }

    transcribe_langid_session_free(s);
    transcribe_model_free(m);
    if (g_failures != 0) {
        std::fprintf(stderr, "tinylid_real_smoke: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "tinylid_real_smoke: ok\n");
    return EXIT_SUCCESS;
}
