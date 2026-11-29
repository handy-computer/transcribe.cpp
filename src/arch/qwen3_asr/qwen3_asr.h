// arch/qwen3_asr/qwen3_asr.h - Qwen3-ASR model and context types.
//
// INTERNAL to src/arch/qwen3_asr/. Concrete transcribe_model /
// transcribe_session subclasses for the Qwen3-ASR family (audio-LLM: audio
// encoder + Qwen3 causal LM with audio-token injection).

#pragma once

#include "causal_lm/causal_lm.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-backend.h"
#include "transcribe-load-common.h"
#include "transcribe-mel.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"
#include "weights.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_backend_sched;
typedef struct ggml_backend *        ggml_backend_t;
typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
typedef struct ggml_backend_sched *  ggml_backend_sched_t;

namespace transcribe::qwen3_asr {

void apply_family_invariants(transcribe_model & model);

// Encode "language {Name}<asr_text>" for the given BCP-47 code: the token-id
// sequence the chat template seeds the assistant turn with on a forced hint.
// Declared here (not in model.cpp's anon namespace) so the BPE parity test can
// verify the full prefix against the HF reference.
//
// Returns:
//   TRANSCRIBE_OK                     on success, out_ids populated.
//   TRANSCRIBE_ERR_INVALID_ARG        bcp47 null or empty.
//   TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE  bcp47 not in the publisher's
//                                     support list (the static map
//                                     in model.cpp is the source of
//                                     truth; drift vs. caps.languages
//                                     surfaces here).
//   TRANSCRIBE_ERR_GGUF               tokenizer has no encoder
//                                     (missing merges) or vocab
//                                     missing <asr_text> special.
transcribe_status encode_language_prefix(const transcribe::Tokenizer & tok,
                                         const char *                  bcp47,
                                         std::vector<int32_t> &        out_ids);

// Language allowlist (transcribe_run_params::allowed_languages, no explicit
// `language`). The list names the languages the speaker uses, and a
// transcript may switch between them mid-sentence, so nothing here forces one
// language. Two constraints, both unions over the list:
//   - the envelope: auto-detect opens the answer with "language X<asr_text>".
//     A pass is seeded with BPE("language") (`probe_ids`) and the first token
//     it generates, the start of " X", is limited to the allowed languages'
//     names (`first_allowed`), plus "None", the model's own answer for mixed
//     speech, after which it transcribes every language it hears. The name
//     is the model's hint for the dominant language, never a lock: the text
//     after <asr_text> stays free. Only when the model can name every listed
//     language (otherwise "language English" could be forced onto speech in a
//     language it cannot name);
//   - the alphabet (transcribe-lang-alphabet.h): `bias` holds 0 for every token
//     an allowed language may write and -inf for the rest, added to the logits
//     of every step (host for the first token, the step graph's logit_bias_in
//     after it). Empty when any listed language has no alphabet entry (fail
//     open).
// Built once per session per list (`key`): the vocab scan costs a few tens of
// milliseconds.
struct LanguageConstraint {
    std::string          key;
    std::vector<int32_t> probe_ids;
    std::vector<int32_t> first_allowed;  // sorted, unique
    std::vector<float>   bias;           // [dec_vocab_size] or empty

    bool probe() const { return !first_allowed.empty(); }

    bool active() const { return probe() || !bias.empty(); }
};

// The probe's text: what the envelope reads before the language name.
inline constexpr const char * k_language_probe_text = "language";

// Fill `lc` for `params`. Inactive (cleared) when `params` sets a language or
// no list. Unknown codes are skipped with a WARN; a list with no language this
// model detects is UNSUPPORTED_LANGUAGE; an empty code is INVALID_ARG.
transcribe_status prepare_language_constraint(const transcribe::Tokenizer & tok,
                                              int                           vocab,
                                              const transcribe_run_params * params,
                                              LanguageConstraint &          lc);

// ---------------------------------------------------------------------------
// Model / Context
// ---------------------------------------------------------------------------

// Qwen3 chat-template special-token ids, resolved through the loaded tokenizer
// at load time so a future vocab reorder fails loudly. Reference ids on the
// 0.6B/1.7B vocab are stable but never hardcoded at runtime.
struct ChatTokens {
    int32_t im_start       = -1;
    int32_t im_end         = -1;
    int32_t newline        = -1;
    int32_t role_system    = -1;
    int32_t role_user      = -1;
    int32_t role_assistant = -1;
};

struct QwenAsrModel final : public transcribe_model {
    Tokenizer      tok;
    QwenAsrHParams hparams;
    QwenAsrWeights weights;
    ggml_context * ctx_meta = nullptr;

    transcribe::BackendPlan                    plan;
    transcribe::load_common::WeightStorage     weight_storage;
    transcribe::causal_lm::PackedGateUpHandles packed_gate_up;

    std::optional<transcribe::MelFrontend> mel;

    // Jinja chat template string from the GGUF KV (empty == none).
    std::string chat_template;

    // Resolved chat-template token ids (see resolve_chat_tokens in model.cpp).
    ChatTokens chat_tokens;

    QwenAsrModel() = default;
    ~QwenAsrModel() override;

    const transcribe::Tokenizer * tokenizer() const override { return &tok; }
};

struct QwenAsrSession final : public transcribe_session {
    transcribe::causal_lm::KvCache kv_cache;

    // Batched KV cache for offline transcribe_run_batch (n_batch slabs).
    // Allocated/resized lazily by run_batch; freed in the destructor.
    transcribe::causal_lm::KvCache kv_cache_batch;
    int                            kv_batch_cap   = 0;  // allocated n_batch
    int                            kv_batch_n_ctx = 0;  // allocated n_ctx

    std::vector<float> mel_buf;
    std::vector<float> enc_host;  // audio encoder output, pre-injection

    bool encoder_use_flash = true;
    bool decoder_use_flash = true;

    // Language allowlist constraint of the current run; rebuilt (or cleared)
    // by every run(), reused while the list repeats.
    LanguageConstraint lang_constraint;

    QwenAsrSession() = default;
    ~QwenAsrSession() override;
};

}  // namespace transcribe::qwen3_asr
