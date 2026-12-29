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
#include <cstring>
#include <limits>
#include <memory>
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

transcribe_status load_header(Loader & loader, const transcribe_model_load_params *, transcribe_model ** out) {
    auto m     = std::make_unique<TinyASRModel>();
    m->arch    = &arch;
    m->variant = loader.variant();
    if (auto st = read_header(loader.gguf(), m->tok); st != TRANSCRIBE_OK) {
        return st;
    }
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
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
    if (auto st = build_weights(m->ctx_meta, m->weights); st != TRANSCRIBE_OK) {
        return st;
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
    return m->weights.prepare_decoder();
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

int language_index(const char * language) {
    // The dispatcher validates hints. No hint selects the first pack row.
    return language && std::strcmp(language, "ru") == 0 ? 1 : language && std::strcmp(language, "uk") == 0 ? 2 : 0;
}

void populate(transcribe_session & s, const Tokenizer & tok, const std::vector<int32_t> & ids, int64_t n_samples) {
    s.full_text = render(tok, ids);
    s.raw_text  = ids.empty() ? std::string() : tok.decode(ids.data(), static_cast<int>(ids.size()));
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
    constexpr size_t nodes = 8192;
    const size_t     arena = nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false);
    s.compute_ctx          = ggml_init({ arena, nullptr, true });
    auto * ctx             = s.compute_ctx;
    if (!ctx) {
        return graph_oom("graph creation");
    }
    g.graph = ggml_new_graph_custom(ctx, nodes, false);
    g.input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, frames);
    ggml_set_input(g.input);
    g.features = subsample(ctx, m.weights, g.input, streaming ? &g.stem : nullptr);
    debug::mark_tensor_for_dump(g.features);
    auto * table     = m.weights.get("lang_embed.weight");
    auto * embedding = ggml_view_1d(ctx, table, table->ne[0], lang * table->nb[1]);
    g.output         = encode(ctx, m.weights, ggml_add(ctx, g.features, embedding), g.inputs, streaming);
    ggml_set_output(g.output);
    ggml_build_forward_expand(g.graph, g.output);
    if (streaming) {
        ggml_build_forward_expand(g.graph, g.stem.output);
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
    const int          lang  = language_index(language);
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
    set_encoder_inputs(g.inputs);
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
        debug::dump_tensor("enc.pre_encode.out", g.features, "encoder");
        debug::dump_tensor("enc.block.0.out", g.inputs.stacks[0], "encoder");
        debug::dump_tensor("enc.block.3.out", g.inputs.stacks[3], "encoder");
        debug::dump_tensor("enc.block.5.out", g.inputs.stacks[5], "encoder");
        debug::dump_tensor("enc.final", output, "encoder");
    } else if (debug::enabled()) {
        const auto name = "enc.final.b" + std::to_string(batch_index);
        debug::dump_tensor(name.c_str(), output, "encoder");
    }
    std::vector<int32_t> ids;
    auto *               callback_session = batch_index < 0 || s.abort_cb ? &s : nullptr;
    const auto           st =
        decode(m.weights, ggml_get_data_f32(output), static_cast<int>(output->ne[1]), lang, callback_session, ids);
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
