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
    if (!params->device) {
        if (request == TRANSCRIBE_BACKEND_AUTO) {
            request = TRANSCRIBE_BACKEND_CPU_ACCEL;
        } else if (request != TRANSCRIBE_BACKEND_CPU && request != TRANSCRIBE_BACKEND_CPU_ACCEL) {
            return TRANSCRIBE_ERR_BACKEND;
        }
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
    // The predictor reads host weights directly. Reject GPU primaries before placing weights.
    if (m->plan.primary_kind != BackendKind::Cpu) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: CPU device required");
        return TRANSCRIBE_ERR_BACKEND;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;
    if (auto st =
            load_common::load_weights(loader.path(), data.get(), m->ctx_meta, m->plan, params, "tinyasr", m->storage);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = m->weights.prepare_decoder(); st != TRANSCRIBE_OK) {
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

void populate(transcribe_session & s, const Tokenizer & tok, const std::vector<int32_t> & ids, int64_t n_samples) {
    const auto * m = static_cast<const TinyASRModel *>(s.model);
    s.full_text    = m && m->is_zap ? zap_render(tok, ids) : render(tok, ids);
    s.raw_text     = ids.empty() ? std::string() : tok.decode(ids.data(), static_cast<int>(ids.size()));
    s.tokens.reserve(ids.size());
    for (size_t i = s.tokens.size(); i < ids.size(); ++i) {
        const int                      id = ids[i];
        transcribe_session::TokenEntry token;
        token.id = id;
        token.p  = std::numeric_limits<float>::quiet_NaN();
        if (is_text_token(id)) {
            token.text = tok.decode(&id, 1);
        }
        s.tokens.push_back(std::move(token));
    }
    if (!ids.empty()) {
        s.segments.resize(1);
        auto & segment   = s.segments.front();
        segment.text     = s.full_text;
        segment.t1_ms    = (n_samples + 8) / 16;
        segment.n_tokens = static_cast<int>(ids.size());
    }
    s.result_kind = TRANSCRIBE_TIMESTAMPS_NONE;
    s.has_result  = true;
}

static transcribe_status graph_oom(const char * stage) {
    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: out of memory during %s", stage);
    return TRANSCRIBE_ERR_OOM;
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
            if (auto st = zap_build_stream_graph(ctx, m.weights, m.zap_cfg, false, g.zap_stream); st != TRANSCRIBE_OK) {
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

transcribe_status run_one(transcribe_session &          s,
                          const float *                 pcm,
                          int                           n_samples,
                          const char *                  language,
                          std::vector<ggml_backend_t> & backends,
                          int                           batch_index) {
    auto & m = *static_cast<TinyASRModel *>(s.model);
    if (!pcm || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (n_samples > 16 * m.caps.max_audio_ms) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "tinyasr: split audio into utterances of at most %lld ms",
                static_cast<long long>(m.caps.max_audio_ms));
        return TRANSCRIBE_ERR_INPUT_TOO_LONG;
    }
    if (s.poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const int lang = language_index(m, language);
    if (lang < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    const auto         start = ggml_time_us();
    std::vector<float> mel;
    const int          frames = compute_fbank(pcm, n_samples, mel);
    if (frames < 9) {
        return TRANSCRIBE_ERR_INPUT_TOO_SHORT;
    }
    const auto encode_start = ggml_time_us();
    s.t_mel_us              = encode_start - start;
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
    s.t_encode_us           = decode_start - encode_start;
    auto * output           = g.output;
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
    std::vector<int32_t> ids;
    auto *               callback_session = batch_index < 0 || s.abort_cb ? &s : nullptr;
    transcribe_status    st;
    if (g.is_zap) {
        st = zap_decode(m.zap_cfg, m.zap_host, ggml_get_data_f32(output), static_cast<int>(output->ne[1]), lang,
                        callback_session, ids);
    } else {
        st = decode(m.weights, ggml_get_data_f32(output), static_cast<int>(output->ne[1]), lang, callback_session, ids);
    }
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    populate(s, m.tok, ids, n_samples);
    s.t_decode_us = ggml_time_us() - decode_start;
    return TRANSCRIBE_OK;
}

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    debug::init();
    auto & m = *static_cast<TinyASRModel *>(session->model);
    session->release_scratch();
    return run_one(*session, pcm, n_samples, params->language, m.plan.scheduler_list, -1);
}

transcribe_status run_batch(transcribe_session *          session,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    debug::init();
    auto & m = *static_cast<TinyASRModel *>(session->model);
    // Never invoke a caller callback from a worker.
    if (session->abort_cb || session->n_threads == 1 || n == 1) {
        return run_batch_serial(session, pcm, n_samples, n, [&](const float * samples, int count) {
            session->release_scratch();
            // The serial helper records invalid slots without calling this lambda.
            const int index = static_cast<int>(session->batch_results.size());
            return run_one(*session, samples, count, params->language, m.plan.scheduler_list, index);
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
            item.model                = session->model;
            item.n_threads            = threads / workers;
            auto st                   = run_one(item, pcm[i], n_samples[i], params->language, backends, i);
            session->batch_results[i] = item.capture_result(st);
        }
    });
    return TRANSCRIBE_OK;
}

}  // namespace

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
