// tinyasr_text_unit.cpp - text cleanup and language lookup for the TinyASR
// family.

#include "arch/tinyasr/tinyasr.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check_text(const std::vector<std::string> & pieces,
                const std::vector<int32_t> &     tokens,
                const std::string &              expected) {
    transcribe::tinyasr::TinyAsrModel model;
    model.token_piece        = pieces;
    const std::string actual = transcribe::tinyasr::decode_tinyasr_text(model, tokens);
    if (actual != expected) {
        std::fprintf(stderr, "FAIL: got \"%s\", expected \"%s\"\n", actual.c_str(), expected.c_str());
        ++failures;
    }
}

void check_language(const std::vector<std::string> & languages, const char * wanted, int32_t expected) {
    const int32_t actual = transcribe::tinyasr::find_tinyasr_language(languages, wanted);
    if (actual != expected) {
        std::fprintf(stderr, "FAIL: language \"%s\" -> %d, expected %d\n", wanted, actual, expected);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace transcribe::tinyasr;
    check_language({ "bg", "sr", "sr-latn" }, "sr", 1);
    check_language({ "bg", "sr", "sr-latn" }, "sr_latn", 2);
    check_language({ "bg", "sr", "sr_latn" }, "sr-Latn", 2);
    check_language({ "en", "uz-Latn", "uz-Cyrl" }, "uz", 1);
    check_language({ "en", "uz-Latn", "uz-Cyrl" }, "uz-Cyrl", 2);
    check_language({ "en", "uz", "uz-Cyrl" }, "uz-Latn", 1);
    check_language({ "en", "es" }, "es-AR", 1);
    check_language({ "en", "es" }, "e", -1);
    check_language({ "en", "es" }, "", -1);
    check_language({ "en", "es" }, "fr", -1);

    check_text({ "<blk>", "\xE2\x96\x81hello", ",", " ", "world", "." }, { 1, 2, 3, 4, 5 }, "Hello, world.");
    check_text({ "<blk>",
                 "\xE2\x96\x81"
                 "so",
                 " \"it\"",
                 "\xE2\x96\x81"
                 "is",
                 "," },
               { 1, 2, 3, 4 }, "So it is");
    check_text({ "<blk>", ",", ".", "-", " ", "\xE2\x80\x94" }, { 1, 2, 3, 4, 5 }, "");
    check_text({ "<blk>", "\xD2\x91\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xBA", "!" }, { 1, 2 },
               "\xD2\x90\xD0\xB0\xD0\xBD\xD0\xBE\xD0\xBA!");
    check_text({ "<blk>", "\xC9\x99tir", "!" }, { 1, 2 }, "\xC6\x8Ftir!");
    check_text({ "<blk>", "\xC3\x9F",
                 " "
                 "a" },
               { 1, 2 }, "SS a");
    return failures == 0 ? 0 : 1;
}
