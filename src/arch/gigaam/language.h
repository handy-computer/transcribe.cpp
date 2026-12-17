// arch/gigaam/language.h - GigaAM-Multilingual-v2 language hints.
//
// The model is conditioned on a language embedding: a normalized mix of the
// rows of lang.embed (row 0 = "auto", rows 1..N = the GGUF language codes).
// A hint names one code ("nl"), the "auto" slot, or a '-'-joined mix
// ("ru-en"), as gigaam.language.LanguageEmbedding._vector parses it: the
// hint is trimmed and lower-cased, split on '-', duplicate parts count once,
// each part is trimmed again and "kz" is an alias of "kk". Every listed slot
// gets weight 1 and the vector is divided by its sum. A null hint is "auto".

#pragma once

#include <string>
#include <vector>

namespace transcribe::gigaam {

// Fill `weights` (size codes.size() + 1, slot 0 = auto) for `hint`. Returns
// false for an empty part, an unknown code or a JSON/dict hint (not
// supported).
bool language_slot_weights(const std::vector<std::string> & codes, const char * hint, std::vector<float> & weights);

// sum_s weights[s] * table[s] over a row-major [n_rows, dim] table. A single
// slot with weight 1 copies the row exactly (the reference's one-hot product
// is exact too). Rows past the table are ignored.
void language_embedding_mix(const std::vector<float> & table,
                            int                        dim,
                            const std::vector<float> & weights,
                            std::vector<float> &       out);

}  // namespace transcribe::gigaam
