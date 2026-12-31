// tinyasr_text_unit.cpp - text cleanup and language lookup for the TinyASR
// family. Text cleanup follows the author runtime's text.rs words() +
// balance_quotes(): split on the word marker, drop the EOU token (id 12), and
// fix/drop unmatched guillemets by position.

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

    // Words split on the marker; punctuation attaches to the previous word.
    check_text({ "", "\xE2\x96\x81hello", ",", " ", "world", "." }, { 1, 2, 3, 4, 5 }, "hello, world.");

    // EOU token 12 is not text; duplicate quote tokens in language blocks stay.
    std::vector<std::string> pieces(42, "");
    pieces[1]  = "\xE2\x96\x81hi";
    pieces[2]  = ",";
    pieces[12] = "\"";
    pieces[41] = "\"";
    check_text(pieces, { 1, 2, 12 }, "hi,");
    check_text(pieces, { 1, 41 }, "hi\"");

    // No uppercase pass and no trailing-punctuation trim (author whole-clip path).
    check_text({ "", "\xE2\x96\x81\xC9\x99tir", "!" }, { 1, 2 }, "\xC9\x99tir!");
    check_text({ "", "\xE2\x96\x81hello", "," }, { 1, 2 }, "hello,");

    // balance_quotes: unmatched marks drop; wrong direction is fixed by position.
    check_text({ "", "\xE2\x96\x81\xD0\x9F\xD1\x80\xD0\xBE\xD0\xB5\xD0\xBA\xD1\x82",
                 "\xE2\x96\x81\xC2\xAB\xD0\x9A\xD1\x82\xD0\xBE",
                 "\xE2\x96\x81\xD1\x81\xD0\xB2\xD0\xB5\xD1\x80\xD1\x85\xD1\x83" },
               { 1, 2, 3 },
               "\xD0\x9F\xD1\x80\xD0\xBE\xD0\xB5\xD0\xBA\xD1\x82 \xD0\x9A\xD1\x82\xD0\xBE "
               "\xD1\x81\xD0\xB2\xD0\xB5\xD1\x80\xD1\x85\xD1\x83");
    check_text({ "", "\xE2\x96\x81\xD1\x84\xD0\xB8\xD0\xBB\xD1\x8C\xD0\xBC",
                 "\xE2\x96\x81\xC2\xBB\xD0\x9E\xD0\xB4\xD0\xB8\xD1\x81\xD1\x81\xD0\xB5\xD1\x8F\xC2\xAB",
                 "\xE2\x96\x81\xD1\x81\xD0\xBE\xD0\xB1\xD1\x80\xD0\xB0\xD0\xBB" },
               { 1, 2, 3 },
               "\xD1\x84\xD0\xB8\xD0\xBB\xD1\x8C\xD0\xBC "
               "\xC2\xAB\xD0\x9E\xD0\xB4\xD0\xB8\xD1\x81\xD1\x81\xD0\xB5\xD1\x8F\xC2\xBB "
               "\xD1\x81\xD0\xBE\xD0\xB1\xD1\x80\xD0\xB0\xD0\xBB");
    check_text({ "", "\xE2\x96\x81\xC2\xAB\xD0\x94\xD0\xB0\xC2\xBB,",
                 "\xE2\x96\x81\xD1\x81\xD0\xBA\xD0\xB0\xD0\xB7\xD0\xB0\xD0\xBB", "\xE2\x96\x81\xD0\xBE\xD0\xBD" },
               { 1, 2, 3 },
               "\xC2\xAB\xD0\x94\xD0\xB0\xC2\xBB, \xD1\x81\xD0\xBA\xD0\xB0\xD0\xB7\xD0\xB0\xD0\xBB \xD0\xBE\xD0\xBD");
    check_text({ "", "\xE2\x96\x81\xD0\xA4\xD0\xB8\xD0\xBB\xD1\x8C\xD0\xBC",
                 "\xE2\x96\x81\xD0\x9E\xD0\xB4\xD0\xB8\xD1\x81\xD1\x81\xD0\xB5\xD1\x8F\xC2\xBB",
                 "\xE2\x96\x81\xD1\x81\xD0\xBE\xD0\xB1\xD1\x80\xD0\xB0\xD0\xBB" },
               { 1, 2, 3 },
               "\xD0\xA4\xD0\xB8\xD0\xBB\xD1\x8C\xD0\xBC \xD0\x9E\xD0\xB4\xD0\xB8\xD1\x81\xD1\x81\xD0\xB5\xD1\x8F "
               "\xD1\x81\xD0\xBE\xD0\xB1\xD1\x80\xD0\xB0\xD0\xBB");
    check_text({ "", "\xE2\x96\x81\xD1\x81\xD0\xBA\xD0\xB0\xD0\xB7\xD0\xB0\xD0\xBB", "\xE2\x96\x81\xC2\xAB",
                 "\xE2\x96\x81\xD0\xB4\xD0\xB0" },
               { 1, 2, 3 }, "\xD1\x81\xD0\xBA\xD0\xB0\xD0\xB7\xD0\xB0\xD0\xBB \xD0\xB4\xD0\xB0");
    return failures == 0 ? 0 : 1;
}
