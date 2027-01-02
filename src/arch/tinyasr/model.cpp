#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "tinyasr.h"
#include "transcribe-arch.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace transcribe::tinyasr {

extern const Arch arch;

TinyASRModel::~TinyASRModel() {
    ggml_free(ctx_meta);
    storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
}

namespace {

std::string ascii_lower(std::string value) {
    for (char & c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

std::string language_base(const std::string & tag) {
    const size_t end = tag.find_first_of("-_");
    return end == std::string::npos ? tag : tag.substr(0, end);
}

std::vector<std::string> build_language_aliases(const Config & config) {
    std::vector<std::string> aliases;
    auto                     add = [&](const std::string & alias) {
        if (alias.empty()) {
            return;
        }
        if (std::find(config.languages.begin(), config.languages.end(), alias) != config.languages.end()) {
            return;
        }
        if (std::find(aliases.begin(), aliases.end(), alias) == aliases.end()) {
            aliases.push_back(alias);
        }
    };
    for (const auto & language : config.languages) {
        const std::string lower = ascii_lower(language);
        add(lower);
        add(language_base(lower));
    }
    return aliases;
}

transcribe_status load_header(Loader & loader, const transcribe_model_load_params *, transcribe_model ** out) {
    auto m     = std::make_unique<TinyASRModel>();
    m->arch    = &arch;
    m->variant = loader.variant();
    m->is_zap  = zap_is_arch(loader.gguf());
    if (auto st = read_header(loader.gguf(), m->tok, m->config, m->is_zap ? &m->zap_cfg : nullptr);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->caps.n_languages != m->config.n_langs || m->caps.languages == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: general.languages does not match n_langs");
        return TRANSCRIBE_ERR_GGUF;
    }
    for (int i = 0; i < m->config.n_langs; ++i) {
        if (!m->caps.languages[i] || m->config.languages[static_cast<size_t>(i)] != m->caps.languages[i]) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: general.languages changed between header phases");
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    m->set_language_aliases(build_language_aliases(m->config));
    if (auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->caps.supports_translate || m->caps.supports_language_detect) {
        return TRANSCRIBE_ERR_GGUF;
    }
    apply_family_invariants(*m);
    *out = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto * m       = static_cast<TinyASRModel *>(model);
    // Let the common loader validate an exact device against the original request.
    auto   request = params->backend;
    if (!params->device && request == TRANSCRIBE_BACKEND_AUTO) {
        request = TRANSCRIBE_BACKEND_CPU_ACCEL;
    }
    std::unique_ptr<gguf_context, decltype(&gguf_free)> data(
        gguf_init_from_file(loader.path().c_str(), { true, &m->ctx_meta }), gguf_free);
    if (!data) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (m->is_zap) {
        if (auto st = zap_bind_weights(m->ctx_meta, m->weights, m->zap_cfg); st != TRANSCRIBE_OK) {
            return st;
        }
    } else {
        m->weights.config = m->config;
        if (auto st = build_weights(m->ctx_meta, m->weights); st != TRANSCRIBE_OK) {
            return st;
        }
    }
    if (auto st = load_common::init_backends(request, params->device, "tinyasr", m->plan); st != TRANSCRIBE_OK) {
        return st;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;
    if (auto st =
            load_common::load_weights(loader.path(), data.get(), m->ctx_meta, m->plan, params, "tinyasr", m->storage);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = m->weights.prepare_host(); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->is_zap) {
        return zap_prepare_decoder(m->weights, m->zap_cfg, m->tok, m->zap_host);
    }
    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out) {
    auto session       = std::make_unique<TinyASRSession>();
    session->model     = model;
    session->n_threads = params->n_threads;
    session->kv_type   = params->kv_type;
    *out               = session.release();
    return TRANSCRIBE_OK;
}

}  // namespace

namespace {

std::string norm_lang(const char * s) {
    std::string out;
    if (!s) {
        return out;
    }
    for (; *s; ++s) {
        char c = *s;
        if (c == '_') {
            c = '-';
        }
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        out.push_back(c);
    }
    return out;
}

}  // namespace

int language_index(const transcribe_model & model, const char * language) {
    // No hint selects the first pack row.
    if (language == nullptr || language[0] == '\0') {
        return 0;
    }
    const int n = model.caps.n_languages;
    if (n > 0 && model.caps.languages != nullptr) {
        const std::string want = norm_lang(language);
        for (int i = 0; i < n; ++i) {
            if (norm_lang(model.caps.languages[i]) == want) {
                return i;
            }
        }
        // Base-code alias: e.g. "no" -> first "no-*" row, or a subtag whose
        // primary code matches a row's primary code.
        for (int i = 0; i < n; ++i) {
            const std::string cand = norm_lang(model.caps.languages[i]);
            if (cand.size() > want.size() && cand.compare(0, want.size(), want) == 0 && cand[want.size()] == '-') {
                return i;
            }
        }
        const size_t dash = want.find('-');
        if (dash != std::string::npos) {
            const std::string base = want.substr(0, dash);
            for (int i = 0; i < n; ++i) {
                const std::string cand = norm_lang(model.caps.languages[i]);
                if (cand == base || (cand.size() > base.size() && cand.compare(0, base.size(), base) == 0 &&
                                     cand[base.size()] == '-')) {
                    return i;
                }
            }
        }
    }
    return -1;
}

namespace {

// SentencePiece word-boundary marker (U+2581).
constexpr char k_word_marker[] = "\xE2\x96\x81";

// Han and kana are written without spaces, so each such piece starts a word.
// The long-vowel mark, middle dot and voicing marks never start one.
bool starts_with_cjk(const std::string & piece) {
    if (piece.size() < 3) {
        return false;
    }
    const auto a = static_cast<unsigned char>(piece[0]);
    const auto b = static_cast<unsigned char>(piece[1]);
    const auto c = static_cast<unsigned char>(piece[2]);
    if (a == 0xF0 && b >= 0xA0) {
        return true;  // planes 2 and 3 hold the Han extensions
    }
    if ((a & 0xF0) != 0xE0) {
        return false;
    }
    const uint32_t cp = ((a & 0x0Fu) << 12) | ((b & 0x3Fu) << 6) | (c & 0x3Fu);
    if ((cp >= 0x3099 && cp <= 0x309C) || cp == 0x30FB || cp == 0x30FC) {
        return false;
    }
    return (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0xF900 && cp <= 0xFAFF);
}

// The boundary marker alone is a separator with no text of its own.
bool has_text(const Tokenizer & tok, int id) {
    return is_text_token(id) && tok.token(id) != k_word_marker;
}

// Group text tokens into words; times is parallel to the token rows. A lone
// marker piece only separates words; the EOU marker and other specials have no
// text and never open one.
void build_words(transcribe_session & s, const Tokenizer & tok, const std::vector<TokenTime> & times) {
    std::vector<int> pieces;
    bool             boundary = true;
    bool             cjk_word = false;
    auto             close    = [&]() {
        if (s.words.empty() || pieces.empty()) {
            return;
        }
        auto &      word  = s.words.back();
        std::string text  = tok.decode(pieces.data(), static_cast<int>(pieces.size()));
        const auto  first = text.find_first_not_of(' ');
        word.text =
            first == std::string::npos ? std::string() : text.substr(first, text.find_last_not_of(' ') - first + 1);
        pieces.clear();
    };
    for (size_t i = 0; i < s.tokens.size(); ++i) {
        auto & token     = s.tokens[i];
        token.word_index = -1;
        if (!is_text_token(token.id)) {
            continue;
        }
        std::string piece  = tok.token(token.id);
        const bool  marked = piece.rfind(k_word_marker, 0) == 0;
        if (marked) {
            piece.erase(0, sizeof(k_word_marker) - 1);
        }
        if (piece.empty()) {
            boundary = true;
            continue;
        }
        const bool cjk       = starts_with_cjk(piece);
        // Latin text and digits that follow Han or kana are a word of their own.
        const bool after_cjk = cjk_word && std::isalnum(static_cast<unsigned char>(piece[0])) != 0;
        if (boundary || marked || cjk || after_cjk) {
            close();
            transcribe_session::WordEntry word;
            word.t0_ms       = times[i].t0_ms;
            word.first_token = static_cast<int>(i);
            s.words.push_back(std::move(word));
            boundary = false;
            cjk_word = cjk;
        }
        auto & word      = s.words.back();
        word.t1_ms       = times[i].t1_ms;
        word.n_tokens    = static_cast<int>(i) - word.first_token + 1;
        token.word_index = static_cast<int>(s.words.size()) - 1;
        pieces.push_back(token.id);
    }
    close();
}

// Offline results drop the rows finer than the request. Streams keep their
// token rows, because commitment is counted in tokens.
void elide_rows(transcribe_session & s, transcribe_timestamp_kind kind) {
    if (kind == TRANSCRIBE_TIMESTAMPS_TOKEN) {
        return;
    }
    s.tokens.clear();
    for (auto & word : s.words) {
        word.first_token = 0;
        word.n_tokens    = 0;
    }
    for (auto & segment : s.segments) {
        segment.n_tokens = 0;
    }
}

}  // namespace

transcribe_timestamp_kind resolve_timestamps(const transcribe_run_params * params) {
    const auto kind = params ? params->timestamps : TRANSCRIBE_TIMESTAMPS_AUTO;
    return kind == TRANSCRIBE_TIMESTAMPS_AUTO ? TRANSCRIBE_TIMESTAMPS_TOKEN : kind;
}

void populate(transcribe_session &           s,
              const Tokenizer &              tok,
              const std::vector<int32_t> &   ids,
              const std::vector<TokenTime> & times,
              int64_t                        n_samples,
              transcribe_timestamp_kind      kind) {
    const auto * m     = static_cast<const TinyASRModel *>(s.model);
    const bool   timed = kind != TRANSCRIBE_TIMESTAMPS_NONE;
    s.full_text        = m && m->is_zap ? zap_render(tok, ids) : render(tok, ids);
    s.raw_text         = ids.empty() ? std::string() : tok.decode(ids.data(), static_cast<int>(ids.size()));
    s.tokens.reserve(ids.size());
    for (size_t i = s.tokens.size(); i < ids.size(); ++i) {
        const int                      id = ids[i];
        transcribe_session::TokenEntry token;
        token.id = id;
        token.p  = std::numeric_limits<float>::quiet_NaN();
        if (is_text_token(id)) {
            token.text = tok.decode(&id, 1);
        }
        if (kind == TRANSCRIBE_TIMESTAMPS_TOKEN) {
            token.t0_ms = times[i].t0_ms;
            token.t1_ms = times[i].t1_ms;
        }
        s.tokens.push_back(std::move(token));
    }
    s.words.clear();
    if (!ids.empty()) {
        if (kind == TRANSCRIBE_TIMESTAMPS_WORD || kind == TRANSCRIBE_TIMESTAMPS_TOKEN) {
            build_words(s, tok, times);
        }
        s.segments.resize(1);
        auto & segment   = s.segments.front();
        segment.text     = s.full_text;
        segment.t0_ms    = 0;
        segment.t1_ms    = (n_samples + 8) / 16;
        segment.n_tokens = static_cast<int>(ids.size());
        segment.n_words  = static_cast<int>(s.words.size());
        if (timed) {
            // The segment spans the text, not the silence around it.
            for (size_t i = 0; i < ids.size(); ++i) {
                if (has_text(tok, ids[i])) {
                    segment.t0_ms = times[i].t0_ms;
                    break;
                }
            }
            for (size_t i = ids.size(); i > 0; --i) {
                if (has_text(tok, ids[i - 1])) {
                    segment.t1_ms = times[i - 1].t1_ms;
                    break;
                }
            }
        }
    }
    s.result_kind = kind;
    s.has_result  = true;
}

static transcribe_status graph_oom(const char * stage) {
    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: out of memory during %s", stage);
    return TRANSCRIBE_ERR_OOM;
}

const float * read_output(const ggml_tensor * output, std::vector<float> & copy) {
    if (ggml_backend_buffer_is_host(output->buffer)) {
        return ggml_get_data_f32(output);
    }
    copy.resize(static_cast<size_t>(ggml_nelements(output)));
    ggml_backend_tensor_get(output, copy.data(), 0, ggml_nbytes(output));
    return copy.data();
}

transcribe_status compute_graph(transcribe_session & s, const EncoderGraph & g) {
    const auto status = ggml_backend_sched_graph_compute(s.sched, g.graph);
    if (status == GGML_STATUS_ALLOC_FAILED) {
        return graph_oom("encoder computation");
    }
    return status == GGML_STATUS_SUCCESS ? TRANSCRIBE_OK : TRANSCRIBE_ERR_BACKEND;
}

transcribe_status build_graph(transcribe_session &          s,
                              EncoderGraph &                g,
                              int                           frames,
                              int                           lang,
                              std::vector<ggml_backend_t> & backends,
                              bool                          streaming) {
    auto &           m     = *static_cast<TinyASRModel *>(s.model);
    constexpr size_t nodes = 16384;
    const size_t     arena = nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false);
    s.compute_ctx          = ggml_init({ arena, nullptr, true });
    auto * ctx             = s.compute_ctx;
    if (!ctx) {
        return graph_oom("graph creation");
    }
    if (lang < 0 || lang >= m.config.n_langs) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    g.is_zap = m.is_zap;
    if (m.is_zap) {
        if (streaming) {
            if (auto st = zap_build_stream_graph(ctx, m.weights, m.zap_cfg, g.zap_stream); st != TRANSCRIBE_OK) {
                return st;
            }
            g.graph    = g.zap_stream.graph;
            g.input    = g.zap_stream.mel;
            g.features = nullptr;
            g.output   = g.zap_stream.output;
            ggml_set_output(g.output);
        } else {
            if (auto st = zap_build_full_graph(ctx, m.weights, m.zap_cfg, frames, lang, g.zap); st != TRANSCRIBE_OK) {
                return st;
            }
            g.graph    = g.zap.graph;
            g.input    = g.zap.inputs.mel;
            g.features = g.zap.dumps.subsample;
            g.output   = g.zap.dumps.final;
            ggml_set_output(g.output);
        }
    } else {
        g.graph = ggml_new_graph_custom(ctx, nodes, false);
        g.input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, frames);
        ggml_set_input(g.input);
        g.features = subsample(ctx, m.weights, g.input, streaming ? &g.stem : nullptr);
        debug::mark_tensor_for_dump(g.features);
        auto * table = m.weights.get("lang_embed.weight");
        if (lang >= table->ne[1]) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        auto * embedding = ggml_view_1d(ctx, table, table->ne[0], static_cast<size_t>(lang) * table->nb[1]);
        g.output         = encode(ctx, m.weights, ggml_add(ctx, g.features, embedding), g.inputs, streaming);
        ggml_set_output(g.output);
        ggml_build_forward_expand(g.graph, g.output);
        if (streaming) {
            ggml_build_forward_expand(g.graph, g.stem.output);
        }
    }
    s.sched = ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()), nodes, false, true);
    if (!s.sched) {
        return graph_oom("scheduler creation");
    }
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s.sched, g.graph, "tinyasr")) {
        return graph_oom("graph allocation");
    }
    configure_sched_n_threads(s.sched, s.n_threads);
    return TRANSCRIBE_OK;
}

namespace {

// EXPERIMENTAL and temporary, not a public interface: TRANSCRIBE_TINYASR_BEAM=<n>
// decodes offline and batch audio with a beam search of width n (beam.h).
// Unset, empty or not a number from 1 to 64 keeps greedy search. Streaming is
// always greedy.
int experimental_beam_width() {
    const char * env = std::getenv("TRANSCRIBE_TINYASR_BEAM");
    if (!env || !*env) {
        return 0;
    }
    char *     end   = nullptr;
    const long width = std::strtol(env, &end, 10);
    return *end == '\0' && width >= 1 && width <= 64 ? static_cast<int>(width) : 0;
}

// Decode one full-context utterance into ids without touching the session
// result. run_one() and the long-form segment loop share this step.
transcribe_status decode_full_context(transcribe_session &          s,
                                      const float *                 pcm,
                                      int                           n_samples,
                                      int                           lang,
                                      std::vector<ggml_backend_t> & backends,
                                      int                           batch_index,
                                      int64_t                       offset_ms,
                                      std::vector<int32_t> &        ids,
                                      std::vector<TokenTime> &      times) {
    auto &             m     = *static_cast<TinyASRModel *>(s.model);
    const auto         start = ggml_time_us();
    std::vector<float> mel;
    const int          frames = compute_fbank(pcm, n_samples, mel);
    if (frames < 9) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }
    const auto encode_start = ggml_time_us();
    s.t_mel_us += encode_start - start;
    EncoderGraph g;
    if (auto st = build_graph(s, g, frames, lang, backends, false); st != TRANSCRIBE_OK) {
        return st;
    }
    ggml_backend_tensor_set(g.input, mel.data(), 0, mel.size() * sizeof(float));
    if (g.is_zap) {
        zap_fill_full_inputs(g.zap, m.zap_cfg);
    } else {
        set_encoder_inputs(g.inputs, m.config);
    }
    if (batch_index < 0) {
        debug::dump_tensor("enc.mel.in", g.input, "frontend");
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    if (auto st = compute_graph(s, g); st != TRANSCRIBE_OK) {
        return st;
    }
    const auto decode_start = ggml_time_us();
    s.t_encode_us += decode_start - encode_start;
    auto * output = g.output;
    if (debug::enabled() && batch_index < 0) {
        if (g.is_zap) {
            debug::dump_tensor("enc.pre_encode.out", g.zap.dumps.subsample, "encoder");
            for (int ss = 0; ss < g.zap.n_stacks; ++ss) {
                char nm[32];
                std::snprintf(nm, sizeof(nm), "enc.stack.%d.out", ss);
                debug::dump_tensor(nm, g.zap.dumps.stack[ss], "encoder");
            }
            debug::dump_tensor("enc.final", output, "encoder");
        } else {
            debug::dump_tensor("enc.pre_encode.out", g.features, "encoder");
            if (!g.inputs.stacks.empty()) {
                debug::dump_tensor("enc.block.0.out", g.inputs.stacks[0], "encoder");
            }
            const int mid  = m.config.n_stacks / 2;
            const int last = m.config.n_stacks - 1;
            if (mid > 0 && mid < last) {
                const auto name = "enc.block." + std::to_string(mid) + ".out";
                debug::dump_tensor(name.c_str(), g.inputs.stacks[static_cast<size_t>(mid)], "encoder");
            }
            if (last > 0) {
                const auto name = "enc.block." + std::to_string(last) + ".out";
                debug::dump_tensor(name.c_str(), g.inputs.stacks[static_cast<size_t>(last)], "encoder");
            }
            debug::dump_tensor("enc.final", output, "encoder");
        }
    } else if (debug::enabled()) {
        const auto name = "enc.final.b" + std::to_string(batch_index);
        debug::dump_tensor(name.c_str(), output, "encoder");
    }
    std::vector<float>     copy;
    const float *          encoded = read_output(output, copy);
    std::vector<int32_t>   piece;
    std::vector<TokenTime> piece_times;
    auto *                 callback_session = batch_index < 0 || s.abort_cb ? &s : nullptr;
    transcribe_status      st;
    const int              beam = experimental_beam_width();
    if (g.is_zap) {
        st = zap_decode(m.zap_cfg, m.zap_host, encoded, static_cast<int>(output->ne[1]), lang, callback_session,
                        offset_ms, piece, piece_times, beam);
    } else {
        st = decode(m.weights, encoded, static_cast<int>(output->ne[1]), lang, callback_session, offset_ms, piece,
                    piece_times, beam);
    }
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    clamp_times(piece_times, offset_ms + (static_cast<int64_t>(n_samples) + 8) / 16);
    ids.insert(ids.end(), piece.begin(), piece.end());
    times.insert(times.end(), piece_times.begin(), piece_times.end());
    s.t_decode_us += ggml_time_us() - decode_start;
    return TRANSCRIBE_OK;
}

transcribe_status run_one(transcribe_session &          s,
                          const float *                 pcm,
                          int                           n_samples,
                          const char *                  language,
                          std::vector<ggml_backend_t> & backends,
                          int                           batch_index,
                          transcribe_timestamp_kind     kind) {
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (!pcm || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const int lang = language_index(m, language);
    if (lang < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    s.t_mel_us    = 0;
    s.t_encode_us = 0;
    s.t_decode_us = 0;
    std::vector<int32_t>   ids;
    std::vector<TokenTime> times;
    if (auto st = decode_full_context(s, pcm, n_samples, lang, backends, batch_index, 0, ids, times);
        st != TRANSCRIBE_OK) {
        return st;
    }
    populate(s, m.tok, ids, times, n_samples, kind);
    elide_rows(s, kind);
    return TRANSCRIBE_OK;
}

// Energy of 10 ms blocks, with the quietest 200 ms window chosen in the last
// k_look_ms before a 30 s cut target (same criterion as streaming pauses).
constexpr int k_block        = 160;
constexpr int k_pause_window = 20;     // 200 ms
constexpr int k_long_look_ms = 10000;  // search the last 10 s before 30 s

}  // namespace

std::vector<int> long_form_cut_points(const float * pcm, int n_samples) {
    std::vector<int>   cuts;
    const int          n_blocks = n_samples / k_block;
    std::vector<float> energy(static_cast<size_t>(n_blocks), 0.0f);
    for (int b = 0; b < n_blocks; ++b) {
        double sum = 0.0;
        for (int i = 0; i < k_block; ++i) {
            const float v = pcm[static_cast<size_t>(b) * k_block + i];
            sum += static_cast<double>(v) * v;
        }
        energy[static_cast<size_t>(b)] = static_cast<float>(sum / k_block);
    }
    const int max_seg_blocks = k_long_form_max_segment_ms / 10;
    const int look_blocks    = k_long_look_ms / 10;
    int       start_block    = 0;
    while (n_samples - start_block * k_block > k_full_context_max_ms * 16) {
        const int lo         = start_block + max_seg_blocks - look_blocks;
        const int hi         = std::min(start_block + max_seg_blocks, n_blocks);
        const int last_start = std::min(hi, n_blocks) - k_pause_window;
        int       best       = std::min(start_block + max_seg_blocks, n_blocks);
        double    best_e     = std::numeric_limits<double>::infinity();
        for (int c = std::max(start_block + 1, lo); c <= last_start; ++c) {
            double sum = 0.0;
            for (int j = 0; j < k_pause_window; ++j) {
                sum += energy[static_cast<size_t>(c + j)];
            }
            if (sum < best_e) {
                best_e = sum;
                best   = c + k_pause_window / 2;
            }
        }
        if (best <= start_block || best >= n_blocks) {
            best = std::min(start_block + max_seg_blocks, n_blocks);
        }
        const int cut = best * k_block;
        cuts.push_back(cut);
        start_block = best;
    }
    return cuts;
}

transcribe_status run_long_offline(transcribe_session &      s,
                                   const float *             pcm,
                                   int                       n_samples,
                                   const char *              language,
                                   transcribe_timestamp_kind kind) {
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (!pcm || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const int lang = language_index(m, language);
    if (lang < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    std::vector<int> cuts = long_form_cut_points(pcm, n_samples);
    cuts.push_back(n_samples);
    s.t_mel_us    = 0;
    s.t_encode_us = 0;
    s.t_decode_us = 0;
    std::vector<int32_t>   ids;
    std::vector<TokenTime> times;
    int                    pos = 0;
    for (int cut : cuts) {
        if (cut <= pos) {
            continue;
        }
        if (s.poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        if (auto st =
                decode_full_context(s, pcm + pos, cut - pos, lang, m.plan.scheduler_list, -1, pos / 16, ids, times);
            st != TRANSCRIBE_OK) {
            return st;
        }
        // Each segment has its own graph size; release the scheduler and
        // compute context so long-form peak memory stays at one segment.
        s.release_scratch();
        pos = cut;
    }
    populate(s, m.tok, ids, times, n_samples, kind);
    elide_rows(s, kind);
    return TRANSCRIBE_OK;
}

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    debug::init();
    auto & m = *static_cast<TinyASRModel *>(session->model);
    session->release_scratch();
    if (n_samples > 16 * k_full_context_max_ms) {
        if (!pcm) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        return run_long_offline(*session, pcm, n_samples, params->language, resolve_timestamps(params));
    }
    return run_one(*session, pcm, n_samples, params->language, m.plan.scheduler_list, -1, resolve_timestamps(params));
}

transcribe_status run_batch(transcribe_session *          session,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    debug::init();
    auto & m        = *static_cast<TinyASRModel *>(session->model);
    bool   any_long = false;
    for (int i = 0; i < n; ++i) {
        if (n_samples[i] > 16 * k_full_context_max_ms) {
            any_long = true;
        }
    }
    // Never invoke a caller callback from a worker. A long item is cut and
    // decoded on the calling thread, so any long item sends the whole batch
    // through the serial path; its segments use the session's graph scratch.
    // GPU batches are serial too: workers would only contend for one device.
    if (session->abort_cb || session->n_threads == 1 || n == 1 || any_long || m.plan.primary_kind != BackendKind::Cpu) {
        return run_batch_serial(session, pcm, n_samples, n, [&](const float * samples, int count) {
            session->release_scratch();
            // The serial helper records invalid slots without calling this lambda.
            const int index = static_cast<int>(session->batch_results.size());
            if (count > 16 * k_full_context_max_ms) {
                return run_long_offline(*session, samples, count, params->language, resolve_timestamps(params));
            }
            return run_one(*session, samples, count, params->language, m.plan.scheduler_list, index,
                           resolve_timestamps(params));
        });
    }
    // Independent graphs avoid padding variable lengths through the
    // chunkwise convolutions. Each worker needs its own backend workspace.
    const int threads = session->n_threads > 0 ? session->n_threads : default_n_threads();
    // Bound the number of simultaneous quadratic attention workspaces.
    const int workers = std::min({ n, threads, 2 });
    std::vector<std::unique_ptr<ggml_backend, decltype(&safe_backend_free)>> owned;
    std::vector<ggml_backend_t>                                              secondary;
    owned.reserve(m.plan.scheduler_list.size());
    for (auto * backend : m.plan.scheduler_list) {
        owned.emplace_back(ggml_backend_dev_init(ggml_backend_get_device(backend), nullptr), safe_backend_free);
        if (!owned.back()) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        secondary.push_back(owned.back().get());
    }
    session->batch_results.resize(n);
    run_on_threads(workers, [&](int worker) {
        auto & backends = worker == 0 ? m.plan.scheduler_list : secondary;
        for (int i = worker; i < n; i += workers) {
            transcribe_session item;
            item.model     = session->model;
            item.n_threads = threads / workers;
            auto st = run_one(item, pcm[i], n_samples[i], params->language, backends, i, resolve_timestamps(params));
            session->batch_results[i] = item.capture_result(st);
        }
    });
    return TRANSCRIBE_OK;
}

extern const Arch arch = {
    "tinyasr",
    load_header,
    load_weights,
    init_context,
    run,
    run_batch,
    /* stream_validate */ nullptr,
    stream_begin,
    stream_feed,
    stream_finalize,
    stream_reset,
    /* accepts_ext_kind */ nullptr,
    /* run_validate */ nullptr,
    /* non-ASR roles */ nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace transcribe::tinyasr
