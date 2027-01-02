// granite_pretok_unit.cpp - pure-host test of the two Granite pretokenizer
// flavors, no model required.
//
// "granite" (pre = "granite") is the 4.0/4.1 behaviour: the punctuation branch
// stops before the trailing newlines, so "?" and "\n" are separate pretokens
// (the released 4.1 prompt ends in ids 30, 198 = "?" + "\n").
//
// "llama-bpe" (pre = "llama-bpe") keeps the tokenizer.json regex's `[\r\n]*`
// tail, so "?\n" is one pretoken (5.0-2b: id 5380). The name is llama.cpp's
// for exactly this regex (LLAMA_VOCAB_PRE_TYPE_LLAMA3), which is what
// granite-speech-5.0-2b's PreTrainedTokenizerFast tokenization produces.
//
// Expected splits were read back from the checkpoints' AutoTokenizer
// (transformers 5.8.1, tokenizers 0.22.2): 4.1-2b resolves to GPT2Tokenizer
// and 5.0-2b to PreTrainedTokenizerFast, and they disagree only on that tail.

#include "gguf.h"
#include "transcribe-tokenizer.h"
#include "transcribe-unicode.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

std::string byte_encode(const std::string & raw) {
    std::string out;
    for (char c : raw) {
        out += transcribe::unicode::byte_to_unicode(static_cast<uint8_t>(c));
    }
    return out;
}

struct Case {
    const char *                             text;
    transcribe::unicode::GranitePretokFlavor flavor;
    std::vector<std::string>                 expected;  // raw UTF-8 pretokens
};

void check_case(const Case & c) {
    const std::vector<std::string> got = transcribe::unicode::pretokenize_granite(c.text, c.flavor);
    bool                           ok  = got.size() == c.expected.size();
    for (size_t i = 0; ok && i < got.size(); ++i) {
        ok = got[i] == byte_encode(c.expected[i]);
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL pretokenize_granite(\"%s\", %s): got %zu pieces, expected %zu\n", c.text,
                     c.flavor == transcribe::unicode::GranitePretokFlavor::classic ? "granite" : "llama-bpe",
                     got.size(), c.expected.size());
        for (size_t i = 0; i < got.size(); ++i) {
            std::fprintf(stderr, "  got[%zu] = \"%s\"\n", i, got[i].c_str());
        }
        for (size_t i = 0; i < c.expected.size(); ++i) {
            std::fprintf(stderr, "  want[%zu] = \"%s\"\n", i, byte_encode(c.expected[i]).c_str());
        }
        ++g_failures;
    }
}

// Dispatch from tokenizer.ggml.pre through Tokenizer::encode. The toy vocab
// makes each flavor visible: qwen2 (also the fallback for an unknown name)
// splits every digit, "granite" separates "." from the newline.
void check_dispatch(const char * pre, const std::vector<int32_t> & expected) {
    // "\u010a" is "\n" after the GPT-2 byte-to-unicode remap.
    const char * tokens[] = { "1", "2", "3", "4", ".", "\xC4\x8A", "12", "123", ".\xC4\x8A" };
    const char * merges[] = { "1 2", "12 3", ". \xC4\x8A" };

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gguf, "tokenizer.ggml.pre", pre);
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, sizeof(tokens) / sizeof(tokens[0]));
    gguf_set_arr_str(gguf, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));

    transcribe::Tokenizer tok;
    std::vector<int32_t>  ids;
    if (tok.load(gguf) != TRANSCRIBE_OK || tok.encode("1234.\n", ids) != TRANSCRIBE_OK || ids != expected) {
        std::fprintf(stderr, "FAIL encode with pre=\"%s\":", pre);
        for (int32_t id : ids) {
            std::fprintf(stderr, " %d", id);
        }
        std::fprintf(stderr, "\n");
        ++g_failures;
    }
    gguf_free(gguf);
}

}  // namespace

int main() {
    using F                       = transcribe::unicode::GranitePretokFlavor;
    const std::vector<Case> cases = {
        // The prompt tail, both flavors: classic keeps the newline separate,
        // llama-bpe folds it into the punctuation run.
        { u8"text.\n ASSISTANT:", F::classic,   { u8"text", u8".", u8"\n", u8" ASSISTANT", u8":" } },
        { u8"text.\n ASSISTANT:", F::llama_bpe, { u8"text", u8".\n", u8" ASSISTANT", u8":" }       },
        { u8"text.\n\nfoo",       F::classic,   { u8"text", u8".", u8"\n\n", u8"foo" }             },
        { u8"text.\n\nfoo",       F::llama_bpe, { u8"text", u8".\n\n", u8"foo" }                   },
        { u8"hi!\r\n x",          F::classic,   { u8"hi", u8"!", u8"\r\n", u8" x" }                },
        { u8"hi!\r\n x",          F::llama_bpe, { u8"hi", u8"!\r\n", u8" x" }                      },
        { u8"x-\ny",              F::classic,   { u8"x", u8"-", u8"\n", u8"y" }                    },
        { u8"x-\ny",              F::llama_bpe, { u8"x", u8"-\n", u8"y" }                          },
        // Flavor-independent cases.
        { u8"yes...really",       F::classic,   { u8"yes", u8"...", u8"really" }                   },
        { u8"the U.S.A.",         F::classic,   { u8"the", u8" U", u8".S", u8".A", u8"." }         },
        { u8"line one\nline two", F::classic,   { u8"line", u8" one", u8"\n", u8"line", u8" two" } },
        { u8"a 12345 b",          F::classic,   { u8"a", u8" ", u8"123", u8"45", u8" b" }          },
        { u8"1,234.56",           F::classic,   { u8"1", u8",", u8"234", u8".", u8"56" }           },
        { u8"don't stop",         F::classic,   { u8"don", u8"'t", u8" stop" }                     },
        { u8"I'll've",            F::classic,   { u8"I", u8"'ll", u8"'ve" }                        },
        { u8"hello world",        F::classic,   { u8"hello", u8" world" }                          },
        { u8"word   spaces",      F::classic,   { u8"word", u8"  ", u8" spaces" }                  },
        { u8"",                   F::classic,   {}                                                 },
        { u8"",                   F::llama_bpe, {}                                                 },
    };
    for (const Case & c : cases) {
        check_case(c);
    }

    check_dispatch("llama-bpe", { 7, 3, 8 });
    check_dispatch("granite", { 7, 3, 4, 5 });

    if (g_failures > 0) {
        std::fprintf(stderr, "granite_pretok_unit: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "granite_pretok_unit: ok\n");
    return EXIT_SUCCESS;
}
