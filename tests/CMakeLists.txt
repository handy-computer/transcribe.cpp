# transcribe.cpp test suite.
#
# Tests in pass 2A:
#
#   transcribe_api_smoke    - pure C smoke of the public ABI. Built as
#                             C11 (not C++) on purpose so it doubles as
#                             a "header is C-clean" canary.
#
#   transcribe_loader_smoke - C++ fixture-driven test of the GGUF loader
#                             and per-family arch dispatch. Reads three
#                             tiny GGUFs from tests/fixtures/ that are
#                             generated at BUILD TIME by
#                             make_gguf_fixtures.py via uv. Only
#                             registered when uv is on PATH.
#
#   transcribe_wav_loader_smoke - example WAV loader unit smoke.
#
#   transcribe_cli_smoke    - end-to-end exit-0 + duration-line check
#                             on the example CLI.
#
# Fixture pipeline rationale: previous attempts ran the generator at
# configure time via execute_process and treated failure as a warning.
# That created a real false-green path: a broken generator could be
# silently masked by stale .gguf files left over from a previous
# successful run, because the only post-generation check was a runtime
# existence test. The current setup uses add_custom_command(OUTPUT)
# with DEPENDS on the script, so generation runs at BUILD time (not
# configure time), the build graph tracks the script as a dependency,
# and any uv failure produces a hard build error with the actual uv
# message in the build log. When uv is not installed at all, the
# loader test is not registered — a skipped test is honest, a passed
# test against stale fixtures is not.

# -----------------------------------------------------------------------------
# Pure C ABI smoke
# -----------------------------------------------------------------------------

add_executable(transcribe_api_smoke
    api_smoke.c
)

set_target_properties(transcribe_api_smoke PROPERTIES
    C_STANDARD          11
    C_STANDARD_REQUIRED ON
    LINKER_LANGUAGE     C
)

target_link_libraries(transcribe_api_smoke PRIVATE transcribe)

# C-only target: do not apply our C++-flavored shadow/pedantic flags here.
# transcribe_apply_warnings would still work for C, but the test file is
# tiny enough that the existing -Wall -Wextra inherited from CMAKE flags
# is enough.

add_test(NAME transcribe_api_smoke COMMAND transcribe_api_smoke)

# Allowed-backend mask (transcribe_init_backends_ex). The mask is fixed per
# process, so each scenario is its own test invocation.
add_executable(transcribe_backend_mask_unit
    backend_mask_unit.c
)

set_target_properties(transcribe_backend_mask_unit PROPERTIES
    C_STANDARD          11
    C_STANDARD_REQUIRED ON
    LINKER_LANGUAGE     C
)

target_link_libraries(transcribe_backend_mask_unit PRIVATE transcribe)

foreach(mode cpu default env-cpu late)
    add_test(NAME transcribe_backend_mask_unit_${mode}
        COMMAND transcribe_backend_mask_unit ${mode})
    set_tests_properties(transcribe_backend_mask_unit_${mode} PROPERTIES
        ENVIRONMENT "TRANSCRIBE_TEST_BACKEND_DIR=$<TARGET_FILE_DIR:transcribe_backend_mask_unit>")
endforeach()
set_tests_properties(transcribe_backend_mask_unit_env-cpu PROPERTIES
    ENVIRONMENT "TRANSCRIBE_TEST_BACKEND_DIR=$<TARGET_FILE_DIR:transcribe_backend_mask_unit>;TRANSCRIBE_BACKENDS=cpu")

add_test(
    NAME transcribe_extension_umbrella_check
    COMMAND ${CMAKE_COMMAND}
        -DTRANSCRIBE_SOURCE_DIR=${PROJECT_SOURCE_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_extension_umbrella.cmake)

# -----------------------------------------------------------------------------
# Shared-library build: only the public-ABI smoke is meaningful
# -----------------------------------------------------------------------------
#
# Every test below this point is a C++ white-box test: it links `transcribe`
# AND reaches into src/ internal headers, calling non-TRANSCRIBE_API symbols.
# Those symbols are hidden in a shared libtranscribe (visibility=hidden), so the
# white-box suite cannot link against it. A shared build (TRANSCRIBE_BUILD_SHARED
# =ON) is the packaging/binding configuration; build static (the default) to run
# the full suite. The pure-C api_smoke above stays — against a shared lib it
# doubles as an exported-surface canary: it proves every public symbol resolves
# from a clean C consumer with no internal-header reach.
if(BUILD_SHARED_LIBS)
    message(STATUS
        "transcribe: shared-library build — registering only the public-ABI "
        "smoke; the C++ white-box test suite requires a static build "
        "(-DTRANSCRIBE_BUILD_SHARED=OFF).")
    return()
endif()

# -----------------------------------------------------------------------------
# Backend classification unit test
# -----------------------------------------------------------------------------
#
# Covers the pure backend-kind mapping used by the runtime backend selector.
# This keeps vendor registry names such as ggml Metal's "MTL" tested without
# requiring that CI have the corresponding backend hardware available.

add_executable(transcribe_backend_classification_unit
    backend_classification_unit.cpp)

target_link_libraries(transcribe_backend_classification_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_backend_classification_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_backend_classification_unit)

add_test(NAME transcribe_backend_classification_unit
    COMMAND transcribe_backend_classification_unit)

# -----------------------------------------------------------------------------
# Backend GPU probe order unit test
# -----------------------------------------------------------------------------
#
# Covers the pure discrete-before-integrated GPU ordering used by the
# runtime backend selector, so the policy stays tested without requiring
# a hybrid-graphics (iGPU + dGPU) machine in CI.

add_executable(transcribe_backend_probe_order_unit
    backend_probe_order_unit.cpp)

target_link_libraries(transcribe_backend_probe_order_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_backend_probe_order_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_backend_probe_order_unit)

add_test(NAME transcribe_backend_probe_order_unit
    COMMAND transcribe_backend_probe_order_unit)

# -----------------------------------------------------------------------------
# Backend init_backends() runtime behavior
# -----------------------------------------------------------------------------
#
# Covers the runtime backend-selection matrix: strict CPU invariants,
# conditional explicit-backend error paths, AUTO fallback, and invalid
# enum rejection. Hardware-dependent cases (vendor GPU present or
# absent) are probed at runtime inside the test binary — the test
# always runs but exercises different branches depending on what the
# build configured and what hardware is available.

add_executable(transcribe_backend_init_unit
    backend_init_unit.cpp)

target_link_libraries(transcribe_backend_init_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_backend_init_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_backend_init_unit)

add_test(NAME transcribe_backend_init_unit
    COMMAND transcribe_backend_init_unit)

# -----------------------------------------------------------------------------
# Parakeet chunked_limited_with_rc attention mask unit test
# -----------------------------------------------------------------------------
#
# Validates compute_chunked_limited_with_rc_mask against an inline
# reproduction of NeMo's ConformerEncoder._create_masks formula for the
# chunked_limited_with_rc branch. The buffered streaming driver
# (parakeet-unified-en-0.6b) feeds this mask into rel_pos_mhsa; any
# divergence from NeMo would break the streaming WER gate.

add_executable(transcribe_parakeet_chunked_limited_with_rc_mask_unit
    parakeet_chunked_limited_with_rc_mask_unit.cpp)

target_link_libraries(transcribe_parakeet_chunked_limited_with_rc_mask_unit
    PRIVATE transcribe ggml)

target_include_directories(transcribe_parakeet_chunked_limited_with_rc_mask_unit
    PRIVATE ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_parakeet_chunked_limited_with_rc_mask_unit)

add_test(NAME transcribe_parakeet_chunked_limited_with_rc_mask_unit
    COMMAND transcribe_parakeet_chunked_limited_with_rc_mask_unit)

# Compact offline ChunkedLimited attention mask. Proves that the bounded
# [window,chunk,n_chunks] representation reconstructs the original dense
# [T,T] chunk topology and relative-position offsets for ragged geometries.

add_executable(transcribe_parakeet_chunked_limited_window_mask_unit
    parakeet_chunked_limited_window_mask_unit.cpp)

target_link_libraries(transcribe_parakeet_chunked_limited_window_mask_unit
    PRIVATE transcribe ggml)

target_include_directories(transcribe_parakeet_chunked_limited_window_mask_unit
    PRIVATE ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_parakeet_chunked_limited_window_mask_unit)

add_test(NAME transcribe_parakeet_chunked_limited_window_mask_unit
    COMMAND transcribe_parakeet_chunked_limited_window_mask_unit)

# Streaming RNN-T decode must equal one shot over the same frames.
add_executable(transcribe_gigaam_rnnt_stream_unit gigaam_rnnt_stream_unit.cpp)
target_link_libraries(transcribe_gigaam_rnnt_stream_unit PRIVATE transcribe ggml)
target_include_directories(transcribe_gigaam_rnnt_stream_unit PRIVATE ${CMAKE_SOURCE_DIR}/src)
transcribe_apply_warnings(transcribe_gigaam_rnnt_stream_unit)
add_test(NAME transcribe_gigaam_rnnt_stream_unit COMMAND transcribe_gigaam_rnnt_stream_unit)

# Long-form pause segmenter vs kestrel-generated expected cut points.
add_executable(transcribe_parakeet_longform_unit parakeet_longform_unit.cpp)
target_link_libraries(transcribe_parakeet_longform_unit PRIVATE transcribe ggml)
target_include_directories(transcribe_parakeet_longform_unit PRIVATE ${CMAKE_SOURCE_DIR}/src)
transcribe_apply_warnings(transcribe_parakeet_longform_unit)
add_test(NAME transcribe_parakeet_longform_unit COMMAND transcribe_parakeet_longform_unit)

# -----------------------------------------------------------------------------
# Variable-length batch mask and causal subsampling unit test
# -----------------------------------------------------------------------------

add_executable(transcribe_batch_mask_unit
    batch_mask_unit.cpp)

target_link_libraries(transcribe_batch_mask_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_batch_mask_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_batch_mask_unit)

add_test(NAME transcribe_batch_mask_unit COMMAND transcribe_batch_mask_unit)

# -----------------------------------------------------------------------------
# Tekken (Mistral / Voxtral) pretokenizer split (pure host, no model)
# -----------------------------------------------------------------------------

add_executable(transcribe_tekken_pretok_unit
    tekken_pretok_unit.cpp)

target_link_libraries(transcribe_tekken_pretok_unit PRIVATE transcribe)

target_include_directories(transcribe_tekken_pretok_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_tekken_pretok_unit)

add_test(NAME transcribe_tekken_pretok_unit COMMAND transcribe_tekken_pretok_unit)

# -----------------------------------------------------------------------------
# Chunked-prefill causal mask geometry (pure host, no model)

add_executable(transcribe_prefill_chunk_mask_unit
    prefill_chunk_mask_unit.cpp)

target_link_libraries(transcribe_prefill_chunk_mask_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_prefill_chunk_mask_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_prefill_chunk_mask_unit)

add_test(NAME transcribe_prefill_chunk_mask_unit COMMAND transcribe_prefill_chunk_mask_unit)

# -----------------------------------------------------------------------------
# granite_nar BPE CTC pool: in-graph pooled head vs the frame-level reference
# (pure host, no model)

add_executable(transcribe_granite_nar_bpe_pool_unit
    granite_nar_bpe_pool_unit.cpp)

target_link_libraries(transcribe_granite_nar_bpe_pool_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_granite_nar_bpe_pool_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_granite_nar_bpe_pool_unit)

add_test(NAME transcribe_granite_nar_bpe_pool_unit
    COMMAND transcribe_granite_nar_bpe_pool_unit)

# -----------------------------------------------------------------------------
# Per-run decode budget rule (pure host, no model)

add_executable(transcribe_decode_budget_unit
    decode_budget_unit.cpp)

target_include_directories(transcribe_decode_budget_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_decode_budget_unit)

add_test(NAME transcribe_decode_budget_unit COMMAND transcribe_decode_budget_unit)

# -----------------------------------------------------------------------------
# Phrase boosting automaton (pure host, no model)

add_executable(transcribe_phrase_boost_unit
    phrase_boost_unit.cpp
    ${CMAKE_SOURCE_DIR}/src/transcribe-phrase-boost.cpp)

target_include_directories(transcribe_phrase_boost_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_phrase_boost_unit)

add_test(NAME transcribe_phrase_boost_unit COMMAND transcribe_phrase_boost_unit)

# -----------------------------------------------------------------------------
# Greedy-decode repetition guard (pure host, no model)

add_executable(transcribe_repetition_guard_unit
    repetition_guard_unit.cpp)

target_link_libraries(transcribe_repetition_guard_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_repetition_guard_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_repetition_guard_unit)

add_test(NAME transcribe_repetition_guard_unit COMMAND transcribe_repetition_guard_unit)

# -----------------------------------------------------------------------------
# MOSS diarized-transcript parser unit test (pure host, no model)
# -----------------------------------------------------------------------------

add_executable(transcribe_moss_diarize_parser_unit
    moss_diarize_parser_unit.cpp)

target_link_libraries(transcribe_moss_diarize_parser_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_moss_diarize_parser_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_moss_diarize_parser_unit)

add_test(NAME transcribe_moss_diarize_parser_unit COMMAND transcribe_moss_diarize_parser_unit)

# -----------------------------------------------------------------------------
# Granite speaker-attribution splitter unit test (pure host, no model)
# -----------------------------------------------------------------------------

add_executable(transcribe_granite_diarize_parser_unit
    granite_diarize_parser_unit.cpp)

target_link_libraries(transcribe_granite_diarize_parser_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_granite_diarize_parser_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_granite_diarize_parser_unit)

add_test(NAME transcribe_granite_diarize_parser_unit COMMAND transcribe_granite_diarize_parser_unit)

# -----------------------------------------------------------------------------
# F16 → F32 conv pointwise promotion unit test
# -----------------------------------------------------------------------------
#
# Tests promote_conv_pw_f16_to_f32_on_cpu() directly with
# programmatically created F16 tensors rather than GGUF fixtures.
# The synthetic Parakeet fixture emits only F32 tensors, so a
# fixture-based test would be a false positive. This creates real F16
# data, verifies the CPU path promotes and round-trips correctly, and
# confirms the non-CPU path is a clean no-op.

add_executable(transcribe_conv_pw_promote_unit
    conv_pw_promote_unit.cpp)

target_link_libraries(transcribe_conv_pw_promote_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_conv_pw_promote_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_conv_pw_promote_unit)

add_test(NAME transcribe_conv_pw_promote_unit
    COMMAND transcribe_conv_pw_promote_unit)

# -----------------------------------------------------------------------------
# conv_module() with 2-D pointwise kernels
# -----------------------------------------------------------------------------
#
# A 2-D [in, out] pointwise kernel (F32 or quantized) must take the direct
# mul_mat path under an im2col policy and match the [1, in, out] layout.

add_executable(transcribe_conformer_pw_layout_unit
    conformer_pw_layout_unit.cpp)

target_link_libraries(transcribe_conformer_pw_layout_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_conformer_pw_layout_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_conformer_pw_layout_unit)

add_test(NAME transcribe_conformer_pw_layout_unit
    COMMAND transcribe_conformer_pw_layout_unit)

# -----------------------------------------------------------------------------
# transcribe-quantize policy: F32-only lookup tables stay F32 in every preset
# -----------------------------------------------------------------------------
#
# Compiles the quantizer's policy table directly, so it runs whether or not
# TRANSCRIBE_BUILD_TOOLS builds the quantizer itself.

add_executable(transcribe_quantize_policy_unit
    quantize_policy_unit.cpp
    ${CMAKE_SOURCE_DIR}/tools/transcribe-quantize/policy.cpp)

target_link_libraries(transcribe_quantize_policy_unit PRIVATE ggml)

target_include_directories(transcribe_quantize_policy_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/tools/transcribe-quantize)

transcribe_apply_warnings(transcribe_quantize_policy_unit)

add_test(NAME transcribe_quantize_policy_unit
    COMMAND transcribe_quantize_policy_unit)

# -----------------------------------------------------------------------------
# causal_lm::pack_gate_up: alias / copy / mismatch, no model needed
# -----------------------------------------------------------------------------

add_executable(transcribe_pack_gate_up_unit
    pack_gate_up_unit.cpp)

target_link_libraries(transcribe_pack_gate_up_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_pack_gate_up_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_pack_gate_up_unit)

add_test(NAME transcribe_pack_gate_up_unit
    COMMAND transcribe_pack_gate_up_unit)

# -----------------------------------------------------------------------------
# Dispatcher-level transcribe_run behavior
# -----------------------------------------------------------------------------

add_executable(transcribe_run_dispatch_unit
    run_dispatch_unit.cpp)

target_link_libraries(transcribe_run_dispatch_unit PRIVATE transcribe)

target_include_directories(transcribe_run_dispatch_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_run_dispatch_unit)

add_test(NAME transcribe_run_dispatch_unit
    COMMAND transcribe_run_dispatch_unit)

# -----------------------------------------------------------------------------
# Dispatcher units against fake arches: roles, host thread pool, non-finite
# input, throwing stream hooks, DIARIZE, LANGID, VAD (segmentation,
# lookahead) and TURN roles
# -----------------------------------------------------------------------------

foreach(_t role_resolve run_on_threads nonfinite_input stream_hook_throw diarize_dispatch langid_dispatch vad_segments vad_lookahead turn_dispatch)
    add_executable(transcribe_${_t}_unit ${_t}_unit.cpp)
    target_link_libraries(transcribe_${_t}_unit PRIVATE transcribe)
    target_include_directories(transcribe_${_t}_unit PRIVATE ${CMAKE_SOURCE_DIR}/src)
    transcribe_apply_warnings(transcribe_${_t}_unit)
    add_test(NAME transcribe_${_t}_unit COMMAND transcribe_${_t}_unit)
endforeach()

# -----------------------------------------------------------------------------
# Dispatcher-level streaming entry-point behavior
# -----------------------------------------------------------------------------

add_executable(transcribe_stream_dispatch_unit
    stream_dispatch_unit.cpp)

target_link_libraries(transcribe_stream_dispatch_unit PRIVATE transcribe)

target_include_directories(transcribe_stream_dispatch_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_stream_dispatch_unit)

add_test(NAME transcribe_stream_dispatch_unit
    COMMAND transcribe_stream_dispatch_unit)

# -----------------------------------------------------------------------------
# Log sink contract (three states + ggml bridge level mapping)
# -----------------------------------------------------------------------------

add_executable(transcribe_log_unit
    log_unit.cpp)

# ggml for ggml_log_get / GGML_LOG_LEVEL_*: the test drives the bridge
# transcribe_log_set installs, pinning the cross-enum level mapping.
target_link_libraries(transcribe_log_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_log_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_log_unit)

add_test(NAME transcribe_log_unit
    COMMAND transcribe_log_unit)

# -----------------------------------------------------------------------------
# CPU thread-count helpers (affinity-aware default + sched resolution)
# -----------------------------------------------------------------------------
#
# Pins default_n_threads()/configure_sched_n_threads() in transcribe-batch-util:
# cap+range, the null-sched resolution contract, and (Linux) that the default
# honors the process affinity mask rather than the host core count — the
# property whose absence caused the oversubscription livelock.

add_executable(transcribe_thread_default_unit
    thread_default_unit.cpp)

target_link_libraries(transcribe_thread_default_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_thread_default_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_thread_default_unit)

add_test(NAME transcribe_thread_default_unit
    COMMAND transcribe_thread_default_unit)

# -----------------------------------------------------------------------------
# Device-init exception containment
# -----------------------------------------------------------------------------
#
# Pins throw -> skip -> CPU-fallback behavior in backend probing.

add_executable(transcribe_backend_init_throw_unit
    backend_init_throw_unit.cpp)

target_link_libraries(transcribe_backend_init_throw_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_backend_init_throw_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_backend_init_throw_unit)

add_test(NAME transcribe_backend_init_throw_unit
    COMMAND transcribe_backend_init_throw_unit)

# -----------------------------------------------------------------------------
# Pins the AUTO-selection gate that skips a Metal device with no simdgroup
# matrix multiply (pre-Apple7 GPUs) and falls back to CPU (Handy issue #1608).

add_executable(transcribe_backend_metal_simdgroup_gate_unit
    backend_metal_simdgroup_gate_unit.cpp)

target_link_libraries(transcribe_backend_metal_simdgroup_gate_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_backend_metal_simdgroup_gate_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_backend_metal_simdgroup_gate_unit)

add_test(NAME transcribe_backend_metal_simdgroup_gate_unit
    COMMAND transcribe_backend_metal_simdgroup_gate_unit)

# -----------------------------------------------------------------------------
# No-throw teardown wrappers (safe_backend_free & co.)
# -----------------------------------------------------------------------------
#
# The unit test proves safe_* contains injected throws under noexcept callers.
# The lint keeps raw ggml backend teardown calls out of src/**.

add_executable(transcribe_teardown_safety_unit
    teardown_safety_unit.cpp)

target_link_libraries(transcribe_teardown_safety_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_teardown_safety_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_teardown_safety_unit)

add_test(NAME transcribe_teardown_safety_unit
    COMMAND transcribe_teardown_safety_unit)

add_test(NAME transcribe_lint_teardown
    COMMAND ${CMAKE_COMMAND}
        -DSRC_DIR=${CMAKE_SOURCE_DIR}/src
        -P ${CMAKE_CURRENT_SOURCE_DIR}/lint_teardown.cmake)

# -----------------------------------------------------------------------------
# Threadpool barrier under CPU oversubscription (regression for the MSVC
# non-OpenMP ggml_barrier livelock; see ggml-cpu.c ggml_thread_yield)
# -----------------------------------------------------------------------------
#
# Pins the process to 2 logical CPUs and runs a 4-thread graph in a loop with a
# watchdog: a barrier deadlock turns into exit 2 instead of an indefinite hang.
# Only exercises the custom barrier on a GGML_OPENMP=OFF build (a GGML_OPENMP=ON
# build uses `#pragma omp barrier` and passes trivially) — it is load-bearing in
# the OpenMP-OFF lanes. Links ggml only; no transcribe/model dependency.

add_executable(transcribe_threadpool_oversubscription
    threadpool_oversubscription.c)

target_link_libraries(transcribe_threadpool_oversubscription PRIVATE ggml)

transcribe_apply_warnings(transcribe_threadpool_oversubscription)

add_test(NAME transcribe_threadpool_oversubscription
    COMMAND transcribe_threadpool_oversubscription)

# -----------------------------------------------------------------------------
# Synthetic GGUF fixtures (for the loader smoke test)
# -----------------------------------------------------------------------------

set(TRANSCRIBE_FIXTURE_GENERATOR
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/make_gguf_fixtures.py)

set(TRANSCRIBE_FIXTURE_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_parakeet.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_sensevoice.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_funasr_nano.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_unknown.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/corrupt_magic.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tokenizer_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tokenizer_minimal_v3.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tokenizer_minimal_prompt.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tokenizer_minimal_streaming.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tokenizer_minimal_streaming_cache_aware.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tokenizer_minimal_streaming_buffered.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tokenizer_minimal_prompt_buffered.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_cohere_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_cohere_v2_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_granite5_ctc_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_multilingual_v2_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_multilingual_v2_duplicate.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_odd_qdim.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_even_conv_kernel.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_zero_downsampling.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_intermediate_downsampling.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_mixed_qdim.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_symmetric_frontend.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_short_stage_array.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_squeezeformer.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_frame_mismatch.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_frame_zero.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_future_not_multiple.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_future_out_of_bounds.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_left_out_of_bounds.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_too_many_contexts.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_frontend_hop_zero.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_frontend_win_gt_fft.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_pred_zero_layers.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_pred_two_layers.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_default_not_advertised.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_bad_stream_ml2_graph_version_zero.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_multilingual_v2_stream.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_gigaam_v4_default_ctx.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_qwen3_asr_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_ecapa_tdnn_minimal.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_ecapa_tdnn_q8_0.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_ecapa_tdnn_q8_0_as_f16.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_ecapa_tdnn_bad_hop0.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_ecapa_tdnn_bad_win_gt_fft.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_silero_vad.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_silero_vad_misaligned.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_smart_turn.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_smart_turn_bad_window.gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_sava.gguf)

find_program(TRANSCRIBE_UV uv)

if(TRANSCRIBE_UV)
    # add_custom_command(OUTPUT ...) makes the .gguf files first-class
    # build outputs. The build graph treats the generator script as a
    # source dependency, so the fixtures are regenerated whenever the
    # script changes — and a failing uv invocation produces a hard
    # build error rather than a configure-time warning.
    add_custom_command(
        OUTPUT  ${TRANSCRIBE_FIXTURE_FILES}
        COMMAND ${TRANSCRIBE_UV} run --quiet ${TRANSCRIBE_FIXTURE_GENERATOR}
        DEPENDS ${TRANSCRIBE_FIXTURE_GENERATOR}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/fixtures
        COMMENT "Generating synthetic GGUF fixtures"
        VERBATIM)

    # Aggregate target. The loader test target depends on this; building
    # `fixtures` directly is the supported way to hand-regenerate.
    add_custom_target(fixtures
        DEPENDS ${TRANSCRIBE_FIXTURE_FILES})
else()
    message(STATUS
        "uv not found on PATH; transcribe_loader_smoke will not be "
        "registered. Install uv (https://docs.astral.sh/uv/) and "
        "reconfigure to enable.")
endif()

# -----------------------------------------------------------------------------
# GGUF loader / arch dispatch smoke
# -----------------------------------------------------------------------------
#
# Only registered when uv is available. The build dependency on the
# `fixtures` target guarantees the .gguf files are present and current
# at test time. loader_smoke.cpp keeps a runtime existence backstop for
# the pathological "fixtures deleted between build and test" case, but
# under normal use it should never fire.

if(TRANSCRIBE_UV)
    add_executable(transcribe_loader_smoke
        loader_smoke.cpp)

    target_link_libraries(transcribe_loader_smoke PRIVATE transcribe)

    target_compile_definitions(transcribe_loader_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_loader_smoke)

    # Build dependency: the loader test cannot link until the fixtures
    # custom target has succeeded, which means uv must have produced
    # current .gguf files for the current generator script.
    add_dependencies(transcribe_loader_smoke fixtures)

    add_test(NAME transcribe_loader_smoke COMMAND transcribe_loader_smoke)
    set_tests_properties(transcribe_loader_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Non-ASCII (UTF-8) path handling through the public C ABI
# -----------------------------------------------------------------------------
#
# Regression test for Handy issue #1585: on Windows, non-ASCII paths
# failed model load and backend-dir validation because narrow
# stat()/ifstream calls read the UTF-8 bytes in the ANSI code page.
# Copies two fixtures into a non-ASCII-named temp directory and drives
# transcribe_model_load_file / transcribe_init_backends through it. On
# POSIX this pins the UTF-8 contract; on Windows it exercises the
# wide-path conversion in src/transcribe-path.h. Public-API only.
# Fixture-dependent, so gated on uv like loader_smoke.

if(TRANSCRIBE_UV)
    add_executable(transcribe_utf8_path_unit
        utf8_path_unit.cpp)

    target_link_libraries(transcribe_utf8_path_unit PRIVATE transcribe)

    target_compile_definitions(transcribe_utf8_path_unit PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_utf8_path_unit)

    add_dependencies(transcribe_utf8_path_unit fixtures)

    add_test(NAME transcribe_utf8_path_unit COMMAND transcribe_utf8_path_unit)
    set_tests_properties(transcribe_utf8_path_unit PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Tokenizer ingest smoke (success path through the public ABI)
# -----------------------------------------------------------------------------
#
# Goes one level deeper than loader_smoke: it actually loads
# tokenizer_minimal.gguf, then reaches into internal headers to inspect
# the resulting Tokenizer's vocabulary, special token ids, and decode
# behavior. The internal-header reach is fenced behind a PRIVATE include
# of ${CMAKE_SOURCE_DIR}/src so the test target can pull in
# transcribe-model.h / transcribe-tokenizer.h / arch/parakeet/parakeet.h
# without exposing them on the public include path.

if(TRANSCRIBE_UV)
    add_executable(transcribe_tokenizer_smoke
        tokenizer_smoke.cpp)

    target_link_libraries(transcribe_tokenizer_smoke PRIVATE transcribe ggml)

    # Internal-header access. PRIVATE so it stays scoped to this test
    # target.
    target_include_directories(transcribe_tokenizer_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    target_compile_definitions(transcribe_tokenizer_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_tokenizer_smoke)

    add_dependencies(transcribe_tokenizer_smoke fixtures)

    add_test(NAME transcribe_tokenizer_smoke COMMAND transcribe_tokenizer_smoke)
    set_tests_properties(transcribe_tokenizer_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # -------------------------------------------------------------------------
    # Streaming capability gate against a real loaded model (Phase 3)
    # -------------------------------------------------------------------------
    #
    # Uses two parakeet fixtures (default capability + KV-override) to
    # pin (a) supports_streaming reads correctly from both family default
    # and stt.capability.streaming KV, and (b) transcribe_stream_begin
    # returns NOT_IMPLEMENTED in both cases — once on the capability
    # gate, once on the dispatcher's hook-set check. Public-API only
    # (no internal-header reach).
    add_executable(transcribe_stream_capability_unit
        stream_capability_unit.cpp)

    target_link_libraries(transcribe_stream_capability_unit PRIVATE transcribe)

    target_compile_definitions(transcribe_stream_capability_unit PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_stream_capability_unit)

    add_dependencies(transcribe_stream_capability_unit fixtures)

    add_test(NAME transcribe_stream_capability_unit
        COMMAND transcribe_stream_capability_unit)
    set_tests_properties(transcribe_stream_capability_unit PROPERTIES
        SKIP_RETURN_CODE 77)

    # -------------------------------------------------------------------------
    # Source-language gate on a prompt-conditioned parakeet model
    # -------------------------------------------------------------------------
    #
    # Toy one-hot language prompt fixture: unadvertised family aliases
    # ("en-US", "English", "auto") pass the generic gate on run and
    # run_batch; a dictionary key on an unadvertised slot ("es-ES") and
    # unknown codes are UNSUPPORTED_LANGUAGE.
    add_executable(transcribe_parakeet_prompt_language_unit
        parakeet_prompt_language_unit.cpp)
    target_link_libraries(transcribe_parakeet_prompt_language_unit PRIVATE transcribe)
    target_compile_definitions(transcribe_parakeet_prompt_language_unit PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
    transcribe_apply_warnings(transcribe_parakeet_prompt_language_unit)
    add_dependencies(transcribe_parakeet_prompt_language_unit fixtures)
    add_test(NAME transcribe_parakeet_prompt_language_unit
        COMMAND transcribe_parakeet_prompt_language_unit)

    # Unified (chunked_limited_with_rc + prompt) gates: stream_begin language
    # gate, the offline full-attention switch and its env override, and
    # batch == serial routing past the switch. Reaches internal parakeet
    # helpers, so it includes src/.
    add_executable(transcribe_parakeet_unified_gate_unit
        parakeet_unified_gate_unit.cpp)
    target_link_libraries(transcribe_parakeet_unified_gate_unit PRIVATE transcribe ggml)
    target_include_directories(transcribe_parakeet_unified_gate_unit PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_compile_definitions(transcribe_parakeet_unified_gate_unit PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
    transcribe_apply_warnings(transcribe_parakeet_unified_gate_unit)
    add_dependencies(transcribe_parakeet_unified_gate_unit fixtures)
    add_test(NAME transcribe_parakeet_unified_gate_unit
        COMMAND transcribe_parakeet_unified_gate_unit)

    # -------------------------------------------------------------------------
    # Parakeet streaming extension sentinel-reject regression
    # -------------------------------------------------------------------------
    #
    # Pins the per-field "< -1 sentinel returns INVALID_ARG" rule for
    # both the cache-aware (transcribe_parakeet_stream_ext) and the
    # chunked-attention buffered (transcribe_parakeet_buffered_stream_ext)
    # streaming extensions. Uses toy ChunkedLimited and ChunkedLimitedWithRc
    # fixtures so the parakeet stream_begin hook routes into each
    # validation path; the rejection fires before any compute, so the
    # toy fixtures without real weights are sufficient.
    add_executable(transcribe_parakeet_stream_ext_reject_unit
        parakeet_stream_ext_reject_unit.cpp)

    target_link_libraries(transcribe_parakeet_stream_ext_reject_unit
        PRIVATE transcribe)

    target_compile_definitions(transcribe_parakeet_stream_ext_reject_unit PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_parakeet_stream_ext_reject_unit)

    add_dependencies(transcribe_parakeet_stream_ext_reject_unit fixtures)

    add_test(NAME transcribe_parakeet_stream_ext_reject_unit
        COMMAND transcribe_parakeet_stream_ext_reject_unit)
    set_tests_properties(transcribe_parakeet_stream_ext_reject_unit PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Parakeet weight ingest smoke (full Parakeet model load through the public ABI)
# -----------------------------------------------------------------------------
#
# Loads the same tokenizer_minimal.gguf fixture as transcribe_tokenizer_smoke
# (which is now a structurally complete minimal Parakeet model with 78
# weight tensors filled with deterministic toy float32 data) and exercises
# the 2C tensor ingest path. Asserts hparams match the fixture, every named
# slot in ParakeetWeights is populated, a couple of tensor shapes line up
# with the per-block formulas in arch/parakeet/weights.cpp, and the first
# element of two specific tensors equals the deterministic value the
# fixture wrote (proves the data section was actually copied).
#
# Same internal-header access pattern as tokenizer_smoke: PRIVATE include
# of ${CMAKE_SOURCE_DIR}/src so the test can pull in
# arch/parakeet/parakeet.h and arch/parakeet/weights.h without exposing
# them on the public include path.

if(TRANSCRIBE_UV)
    add_executable(transcribe_parakeet_smoke
        parakeet_smoke.cpp)

    target_link_libraries(transcribe_parakeet_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_parakeet_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    target_compile_definitions(transcribe_parakeet_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_parakeet_smoke)

    add_dependencies(transcribe_parakeet_smoke fixtures)

    add_test(NAME transcribe_parakeet_smoke COMMAND transcribe_parakeet_smoke)
    set_tests_properties(transcribe_parakeet_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Granite Speech 5.0 TurboCTC weight ingest smoke
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    add_executable(transcribe_granite5_ctc_smoke
        granite5_ctc_smoke.cpp)

    target_link_libraries(transcribe_granite5_ctc_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_granite5_ctc_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    target_compile_definitions(transcribe_granite5_ctc_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_granite5_ctc_smoke)
    add_dependencies(transcribe_granite5_ctc_smoke fixtures)

    add_test(NAME transcribe_granite5_ctc_smoke
        COMMAND transcribe_granite5_ctc_smoke)
    set_tests_properties(transcribe_granite5_ctc_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# GigaAM-v4 (Zapformer) fixture loader smoke
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    add_executable(transcribe_gigaam_smoke
        gigaam_smoke.cpp)

    target_link_libraries(transcribe_gigaam_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_gigaam_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    target_compile_definitions(transcribe_gigaam_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_gigaam_smoke)
    add_dependencies(transcribe_gigaam_smoke fixtures)

    add_test(NAME transcribe_gigaam_smoke
        COMMAND transcribe_gigaam_smoke)
    set_tests_properties(transcribe_gigaam_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# GigaAM streaming capability guard (Multilingual-v2 graph version) and the
# GGUF default context preset
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    add_executable(transcribe_gigaam_stream_caps_unit
        gigaam_stream_caps_unit.cpp)

    target_link_libraries(transcribe_gigaam_stream_caps_unit PRIVATE transcribe ggml)

    target_include_directories(transcribe_gigaam_stream_caps_unit PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    target_compile_definitions(transcribe_gigaam_stream_caps_unit PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_gigaam_stream_caps_unit)
    add_dependencies(transcribe_gigaam_stream_caps_unit fixtures)

    add_test(NAME transcribe_gigaam_stream_caps_unit
        COMMAND transcribe_gigaam_stream_caps_unit)
    set_tests_properties(transcribe_gigaam_stream_caps_unit PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# ecapa_tdnn (LANGID role) fixture smoke
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    add_executable(transcribe_ecapa_tdnn_smoke ecapa_tdnn_smoke.cpp)
    target_link_libraries(transcribe_ecapa_tdnn_smoke PRIVATE transcribe)
    target_compile_definitions(transcribe_ecapa_tdnn_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
    transcribe_apply_warnings(transcribe_ecapa_tdnn_smoke)
    add_dependencies(transcribe_ecapa_tdnn_smoke fixtures)
    add_test(NAME transcribe_ecapa_tdnn_smoke COMMAND transcribe_ecapa_tdnn_smoke)
endif()

# -----------------------------------------------------------------------------
# silero_vad (VAD role) fixture smoke
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    add_executable(transcribe_silero_vad_smoke silero_vad_smoke.cpp)
    target_link_libraries(transcribe_silero_vad_smoke PRIVATE transcribe)
    target_compile_definitions(transcribe_silero_vad_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
    transcribe_apply_warnings(transcribe_silero_vad_smoke)
    add_dependencies(transcribe_silero_vad_smoke fixtures)
    add_test(NAME transcribe_silero_vad_smoke COMMAND transcribe_silero_vad_smoke)
endif()

# -----------------------------------------------------------------------------
# smart_turn (TURN role) and sava (TURN + VAD roles) fixture smokes
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    foreach(_t smart_turn sava)
        add_executable(transcribe_${_t}_smoke ${_t}_smoke.cpp)
        target_link_libraries(transcribe_${_t}_smoke PRIVATE transcribe)
        target_compile_definitions(transcribe_${_t}_smoke PRIVATE
            "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
        transcribe_apply_warnings(transcribe_${_t}_smoke)
        add_dependencies(transcribe_${_t}_smoke fixtures)
        add_test(NAME transcribe_${_t}_smoke COMMAND transcribe_${_t}_smoke)
    endforeach()
endif()

# -----------------------------------------------------------------------------
# Memory-mapped weights (no_mmap / TRANSCRIBE_NO_MMAP) across the fixture
# families: mapping decision, mapped-vs-copied equivalence, misaligned and
# truncated files, two models on one file, Metal when present.
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    add_executable(transcribe_weights_mmap_smoke weights_mmap_smoke.cpp)
    target_link_libraries(transcribe_weights_mmap_smoke PRIVATE transcribe)
    target_compile_definitions(transcribe_weights_mmap_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
    transcribe_apply_warnings(transcribe_weights_mmap_smoke)
    add_dependencies(transcribe_weights_mmap_smoke fixtures)
    add_test(NAME transcribe_weights_mmap_smoke COMMAND transcribe_weights_mmap_smoke)
endif()

# -----------------------------------------------------------------------------
# metadata_only loads across the fixture families.
# -----------------------------------------------------------------------------

if(TRANSCRIBE_UV)
    add_executable(transcribe_metadata_only_unit metadata_only_unit.cpp)
    target_link_libraries(transcribe_metadata_only_unit PRIVATE transcribe ggml)
    target_compile_definitions(transcribe_metadata_only_unit PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
    transcribe_apply_warnings(transcribe_metadata_only_unit)
    add_dependencies(transcribe_metadata_only_unit fixtures)
    add_test(NAME transcribe_metadata_only_unit COMMAND transcribe_metadata_only_unit)
endif()

# -----------------------------------------------------------------------------
# Real-model gated test (developer-local, never CI)
# -----------------------------------------------------------------------------
#
# Loads a real Parakeet GGUF (the output of scripts/convert-parakeet.py
# against a real exported model directory) and asserts that the
# loader produces a fully populated ParakeetModel with the right
# 0.6B-variant hparams and a populated 697-tensor catalog.
#
# Gated two ways: by the CMake option above (so the binary is not
# built unless the developer opts in) AND by the runtime
# TRANSCRIBE_PARAKEET_GGUF env var (so a configured-but-no-file
# build still skips the test cleanly via SKIP_RETURN_CODE 77 instead
# of failing the suite).

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_parakeet_real_smoke
        parakeet_real_smoke.cpp)

    target_link_libraries(transcribe_parakeet_real_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_parakeet_real_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    transcribe_apply_warnings(transcribe_parakeet_real_smoke)

    add_test(NAME transcribe_parakeet_real_smoke
        COMMAND transcribe_parakeet_real_smoke)
    set_tests_properties(transcribe_parakeet_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Real-model granite5_ctc converter + loader gate.
    add_executable(transcribe_granite5_ctc_real_smoke
        granite5_ctc_real_smoke.cpp)

    target_link_libraries(transcribe_granite5_ctc_real_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_granite5_ctc_real_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    transcribe_apply_warnings(transcribe_granite5_ctc_real_smoke)

    add_test(NAME transcribe_granite5_ctc_real_smoke
        COMMAND transcribe_granite5_ctc_real_smoke)
    set_tests_properties(transcribe_granite5_ctc_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Public-ABI transcript and no-timestamps contract gate.
    add_executable(transcribe_granite5_ctc_e2e_smoke
        granite5_ctc_e2e_smoke.cpp)

    target_link_libraries(transcribe_granite5_ctc_e2e_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_granite5_ctc_e2e_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_granite5_ctc_e2e_smoke)

    add_test(NAME transcribe_granite5_ctc_e2e_smoke
        COMMAND transcribe_granite5_ctc_e2e_smoke)
    set_tests_properties(transcribe_granite5_ctc_e2e_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # GigaAM-v4 (Zapformer) public-ABI transcript gate, single and batched.
    add_executable(transcribe_gigaam_v4_e2e_smoke
        gigaam_v4_e2e_smoke.cpp)

    # ggml for gguf.h: the test reads general.file_type to pick its checks.
    target_link_libraries(transcribe_gigaam_v4_e2e_smoke
        PRIVATE transcribe transcribe-common-example ggml)

    target_compile_definitions(transcribe_gigaam_v4_e2e_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_gigaam_v4_e2e_smoke)

    add_test(NAME transcribe_gigaam_v4_e2e_smoke
        COMMAND transcribe_gigaam_v4_e2e_smoke)
    set_tests_properties(transcribe_gigaam_v4_e2e_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Offline Multilingual-v2 language hints and public-ABI batch parity.
    add_executable(transcribe_gigaam_multilingual_v2_smoke gigaam_multilingual_v2_smoke.cpp)
    target_compile_options(transcribe_gigaam_multilingual_v2_smoke PRIVATE "$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")
    target_link_libraries(transcribe_gigaam_multilingual_v2_smoke PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_gigaam_multilingual_v2_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")
    transcribe_apply_warnings(transcribe_gigaam_multilingual_v2_smoke)
    add_test(NAME transcribe_gigaam_multilingual_v2_smoke COMMAND transcribe_gigaam_multilingual_v2_smoke)
    set_tests_properties(transcribe_gigaam_multilingual_v2_smoke PROPERTIES SKIP_RETURN_CODE 77)

    # Real-model GigaAM-v4 streaming parity with the reference at 160/320/640 ms.
    add_executable(transcribe_gigaam_stream_real_smoke
        gigaam_stream_real_smoke.cpp)

    target_link_libraries(transcribe_gigaam_stream_real_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_gigaam_stream_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_gigaam_stream_real_smoke)

    add_test(NAME transcribe_gigaam_stream_real_smoke
        COMMAND transcribe_gigaam_stream_real_smoke)
    set_tests_properties(transcribe_gigaam_stream_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Real-model GigaAM-Multilingual-v2 streaming parity (F32 GGUF).
    add_executable(transcribe_gigaam_ml2_stream_real_smoke
        gigaam_ml2_stream_real_smoke.cpp)

    target_link_libraries(transcribe_gigaam_ml2_stream_real_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_gigaam_ml2_stream_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    target_compile_options(transcribe_gigaam_ml2_stream_real_smoke PRIVATE "$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")

    transcribe_apply_warnings(transcribe_gigaam_ml2_stream_real_smoke)

    add_test(NAME transcribe_gigaam_ml2_stream_real_smoke
        COMMAND transcribe_gigaam_ml2_stream_real_smoke)
    set_tests_properties(transcribe_gigaam_ml2_stream_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Real-model GigaAM workspace-retention regression.
    add_executable(transcribe_gigaam_workspace_release_smoke
        gigaam_workspace_release_smoke.cpp)

    target_link_libraries(transcribe_gigaam_workspace_release_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_gigaam_workspace_release_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    transcribe_apply_warnings(transcribe_gigaam_workspace_release_smoke)

    add_test(NAME transcribe_gigaam_workspace_release_smoke
        COMMAND transcribe_gigaam_workspace_release_smoke)
    set_tests_properties(transcribe_gigaam_workspace_release_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Multitalker bundle end-to-end smoke (diarize=ON on the composed
    # parakeet + sortformer bundle; both supervision modes). Gated on
    # TRANSCRIBE_MULTITALKER_BUNDLE_GGUF at runtime, exit 77 when unset.
    add_executable(transcribe_parakeet_multitalker_e2e_smoke
        parakeet_multitalker_e2e_smoke.cpp)

    target_link_libraries(transcribe_parakeet_multitalker_e2e_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_parakeet_multitalker_e2e_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_parakeet_multitalker_e2e_smoke)

    add_test(NAME transcribe_parakeet_multitalker_e2e_smoke
        COMMAND transcribe_parakeet_multitalker_e2e_smoke)
    set_tests_properties(transcribe_parakeet_multitalker_e2e_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Buffered-stream tail regression; skips when the unified model is absent.
    add_executable(transcribe_parakeet_buffered_stream_eos_smoke
        parakeet_buffered_stream_eos_smoke.cpp)

    target_link_libraries(transcribe_parakeet_buffered_stream_eos_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_parakeet_buffered_stream_eos_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_parakeet_buffered_stream_eos_smoke)

    add_test(NAME transcribe_parakeet_buffered_stream_eos_smoke
        COMMAND transcribe_parakeet_buffered_stream_eos_smoke)
    set_tests_properties(transcribe_parakeet_buffered_stream_eos_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Unified-model offline switch (batch == serial around the full-attention
    # limit) and an off-menu buffered tuple; skips without the unified model.
    add_executable(transcribe_parakeet_unified_real_smoke
        parakeet_unified_real_smoke.cpp)
    target_link_libraries(transcribe_parakeet_unified_real_smoke
        PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_parakeet_unified_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")
    transcribe_apply_warnings(transcribe_parakeet_unified_real_smoke)
    add_test(NAME transcribe_parakeet_unified_real_smoke
        COMMAND transcribe_parakeet_unified_real_smoke)
    set_tests_properties(transcribe_parakeet_unified_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # SenseVoice "auto" alias at the generic language gate.
    add_executable(transcribe_sensevoice_language_gate_smoke
        sensevoice_language_gate_smoke.cpp)
    target_link_libraries(transcribe_sensevoice_language_gate_smoke
        PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_sensevoice_language_gate_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")
    transcribe_apply_warnings(transcribe_sensevoice_language_gate_smoke)
    add_test(NAME transcribe_sensevoice_language_gate_smoke
        COMMAND transcribe_sensevoice_language_gate_smoke)
    set_tests_properties(transcribe_sensevoice_language_gate_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Decoder + result accessor accuracy test (real-model gated)
# -----------------------------------------------------------------------------
#
# Phase 5 acceptance gate: end-to-end transcription on jfk.wav. Loads
# a real Parakeet v2 or Phonon-2 GGUF, runs transcribe_run, and asserts
# the full text matches its JFK reference (edit distance 3 for v2,
# exact for Phonon-2). Tensor-level numerical validation lives in
# scripts/validate.py.
# Also exercises every public result accessor (segment / word / token
# levels) including the safe-sentinel out-of-bounds path.
#
# Same gating as the other real-model tests: built only when
# TRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON; skipped at run time when
# TRANSCRIBE_PARAKEET_GGUF is unset. The reference text is
# baked into the test source, not a golden file on disk, so the
# test is hermetic — it does not need a golden generation step.

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_moonshine_streaming_stream_parity
        moonshine_streaming_stream_parity.cpp)

    target_link_libraries(transcribe_moonshine_streaming_stream_parity
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_moonshine_streaming_stream_parity PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_moonshine_streaming_stream_parity)

    add_test(NAME transcribe_moonshine_streaming_stream_parity
        COMMAND transcribe_moonshine_streaming_stream_parity)
    set_tests_properties(transcribe_moonshine_streaming_stream_parity PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# Streaming <-> offline interleave on one session (release_scratch after
# offline runs must be transparent to a following stream and vice versa).
# Runs for each streaming model env var that is set; RC 77 when none is.
if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_stream_offline_interleave_smoke
        stream_offline_interleave_smoke.cpp)

    target_link_libraries(transcribe_stream_offline_interleave_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_stream_offline_interleave_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_stream_offline_interleave_smoke)

    add_test(NAME transcribe_stream_offline_interleave_smoke
        COMMAND transcribe_stream_offline_interleave_smoke)
    set_tests_properties(transcribe_stream_offline_interleave_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# moonshine_streaming input cap (81.92 s, the adapter position table): one-shot,
# run_batch and streaming past it, on the default backend and CPU.
# Skipped (RC 77) when TRANSCRIBE_MOONSHINE_STREAMING_TINY_GGUF is unset.
if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_moonshine_streaming_input_cap
        moonshine_streaming_input_cap.cpp)

    target_link_libraries(transcribe_moonshine_streaming_input_cap
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_moonshine_streaming_input_cap PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_moonshine_streaming_input_cap)

    add_test(NAME transcribe_moonshine_streaming_input_cap
        COMMAND transcribe_moonshine_streaming_input_cap)
    set_tests_properties(transcribe_moonshine_streaming_input_cap PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# Per-utterance OUTPUT_TRUNCATED in transcribe_run / transcribe_run_batch for a
# causal_lm (LLM-decoder) family. Guards the shared src/causal_lm batched step
# loop's truncation detection. Skipped (RC 77) when
# TRANSCRIBE_QWEN3_ASR_0_6B_GGUF is unset.
if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_qwen3_asr_batch_truncation
        qwen3_asr_batch_truncation.cpp)

    target_link_libraries(transcribe_qwen3_asr_batch_truncation
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_qwen3_asr_batch_truncation PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_qwen3_asr_batch_truncation)

    add_test(NAME transcribe_qwen3_asr_batch_truncation
        COMMAND transcribe_qwen3_asr_batch_truncation)
    set_tests_properties(transcribe_qwen3_asr_batch_truncation PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# Input-length contract for the chunked/unbounded voxtral_realtime family:
# n_ctx is a no-op, limits stay unbounded, and a tiny n_ctx neither rejects
# (one-shot) nor crashes (batch). Skipped (RC 77) when
# TRANSCRIBE_VOXTRAL_REALTIME_GGUF is unset.
if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_voxtral_realtime_real_smoke
        voxtral_realtime_real_smoke.cpp)

    target_link_libraries(transcribe_voxtral_realtime_real_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_voxtral_realtime_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_voxtral_realtime_real_smoke)

    add_test(NAME transcribe_voxtral_realtime_real_smoke
        COMMAND transcribe_voxtral_realtime_real_smoke)
    set_tests_properties(transcribe_voxtral_realtime_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_stream_committed_pointer_stability
        stream_committed_pointer_stability.cpp)

    target_link_libraries(transcribe_stream_committed_pointer_stability
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_stream_committed_pointer_stability PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_stream_committed_pointer_stability)

    add_test(NAME transcribe_stream_committed_pointer_stability
        COMMAND transcribe_stream_committed_pointer_stability)
    set_tests_properties(transcribe_stream_committed_pointer_stability PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_decoder_smoke
        decoder_smoke.cpp)

    target_link_libraries(transcribe_decoder_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_decoder_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_decoder_smoke)

    add_test(NAME transcribe_decoder_smoke COMMAND transcribe_decoder_smoke)
    set_tests_properties(transcribe_decoder_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Cohere ASR synthetic fixture smoke (default-built)
# -----------------------------------------------------------------------------
#
# Same role as transcribe_parakeet_smoke for the Parakeet family:
# loads arch_cohere_minimal.gguf (a structurally complete minimal
# Cohere ASR model with the full encoder + enc_dec_proj + decoder +
# head tensor catalog at toy dims), then reaches into internal headers
# to assert hparams round-trip, every CohereWeights slot is populated,
# the post-load BN fuse + Q-bias fuse + conv-pw promote steps ran, and
# the streamed tensor data is non-zero at known indices. Catches
# converter/loader drift in default CI without needing a real model.
#
# Only registered when uv is available (the fixture generator is a uv
# script). The transcribe_cohere_e2e_smoke and transcribe_cohere_real_smoke
# tests below cover the real-model paths.

if(TRANSCRIBE_UV)
    add_executable(transcribe_cohere_smoke
        cohere_smoke.cpp)

    target_link_libraries(transcribe_cohere_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_cohere_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    target_compile_definitions(transcribe_cohere_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_cohere_smoke)

    add_dependencies(transcribe_cohere_smoke fixtures)

    add_test(NAME transcribe_cohere_smoke COMMAND transcribe_cohere_smoke)
    set_tests_properties(transcribe_cohere_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Qwen3-ASR loader smoke test (fixture-backed, always on)
# -----------------------------------------------------------------------------
#
# Loads arch_qwen3_asr_minimal.gguf and asserts the hparams, tokenizer,
# capabilities, chat-template token resolution, and the full Qwen3-ASR
# weight catalog all come through the loader cleanly. Does not call
# transcribe_run — toy weights produce nonsense. Run-path coverage is
# in qwen3_asr_real_smoke_{0_6b,1_7b}.cpp.

if(TRANSCRIBE_UV)
    add_executable(transcribe_qwen3_asr_smoke
        qwen3_asr_smoke.cpp)

    target_link_libraries(transcribe_qwen3_asr_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_qwen3_asr_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    target_compile_definitions(transcribe_qwen3_asr_smoke PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")

    transcribe_apply_warnings(transcribe_qwen3_asr_smoke)

    add_dependencies(transcribe_qwen3_asr_smoke fixtures)

    add_test(NAME transcribe_qwen3_asr_smoke COMMAND transcribe_qwen3_asr_smoke)
    set_tests_properties(transcribe_qwen3_asr_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Cohere ASR end-to-end smoke test (real-model gated)
# -----------------------------------------------------------------------------
#
# Loads a real Cohere ASR GGUF, runs transcription on a WAV file, and
# verifies the output text contains expected content words, timing info
# is present and reasonable, and no crashes or leaks occur. This is an
# API and structural behavior test, not a numerical accuracy gate;
# tensor-level validation lives in scripts/validate.py.
#
# Same gating as the Parakeet real-model tests: built only when
# TRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON. At run time,
# TRANSCRIBE_COHERE_GGUF must point at a Cohere ASR GGUF. Exits 77
# (CTest "skipped") when the env var is unset or the file is missing.

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_cohere_e2e_smoke
        cohere_e2e_smoke.cpp)

    target_link_libraries(transcribe_cohere_e2e_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_cohere_e2e_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_cohere_e2e_smoke)

    add_test(NAME transcribe_cohere_e2e_smoke COMMAND transcribe_cohere_e2e_smoke)
    set_tests_properties(transcribe_cohere_e2e_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Whisper end-to-end / capability smoke test (real-model gated)
# -----------------------------------------------------------------------------
#
# Loads a real Whisper GGUF and verifies the public capabilities match the
# runtime behavior: language detection runs when no language hint is supplied,
# default params use no-timestamp decode, explicit SEGMENT returns segment
# timestamps, and WORD timestamps are rejected until the DTW alignment path lands.

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_whisper_e2e_smoke
        whisper_e2e_smoke.cpp)

    target_link_libraries(transcribe_whisper_e2e_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_whisper_e2e_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_whisper_e2e_smoke)

    add_test(NAME transcribe_whisper_e2e_smoke
        COMMAND transcribe_whisper_e2e_smoke)
    set_tests_properties(transcribe_whisper_e2e_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Legacy whisper.cpp `.bin` end-to-end smoke. Gated by
    # TRANSCRIBE_WHISPER_BIN_TINY_Q8_0 so CI without an upstream
    # `.bin` skips cleanly (RC 77). Same gating pattern as the
    # other real-model tests.
    add_executable(transcribe_whisper_bin_e2e_smoke
        whisper_bin_e2e_smoke.cpp)

    target_link_libraries(transcribe_whisper_bin_e2e_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_whisper_bin_e2e_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_whisper_bin_e2e_smoke)

    add_test(NAME transcribe_whisper_bin_e2e_smoke
        COMMAND transcribe_whisper_bin_e2e_smoke)
    set_tests_properties(transcribe_whisper_bin_e2e_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Tokenizer parity: tiktoken-style raw-bytes encoder (.bin) vs
    # HF GPT-2 byte-level BPE with merges (GGUF). Both surfaces feed
    # transcribe_tokenize; the parity test asserts byte-for-byte
    # identical token id sequences across a representative probe set.
    add_executable(transcribe_whisper_bin_tokenize_parity
        whisper_bin_tokenize_parity.cpp)

    target_link_libraries(transcribe_whisper_bin_tokenize_parity
        PRIVATE transcribe)

    transcribe_apply_warnings(transcribe_whisper_bin_tokenize_parity)

    add_test(NAME transcribe_whisper_bin_tokenize_parity
        COMMAND transcribe_whisper_bin_tokenize_parity)
    set_tests_properties(transcribe_whisper_bin_tokenize_parity PROPERTIES
        SKIP_RETURN_CODE 77)

    # Stage 1 parity: HF-byte-identical tokenization for Whisper,
    # including digit and contraction edge cases that the GPT-2
    # pretokenizer regex handles differently from Qwen2.
    add_executable(transcribe_whisper_tokenize_parity
        whisper_tokenize_parity.cpp)

    target_link_libraries(transcribe_whisper_tokenize_parity
        PRIVATE transcribe)

    transcribe_apply_warnings(transcribe_whisper_tokenize_parity)

    add_test(NAME transcribe_whisper_tokenize_parity
        COMMAND transcribe_whisper_tokenize_parity)
    set_tests_properties(transcribe_whisper_tokenize_parity PROPERTIES
        SKIP_RETURN_CODE 77)

    # Voxtral: token ids match mistral-common's Tekkenizer (Tekken
    # pretokenizer + converter-rebuilt merges). Gated by
    # TRANSCRIBE_VOXTRAL_GGUF.
    add_executable(transcribe_voxtral_tokenize_parity
        voxtral_tokenize_parity.cpp)

    target_link_libraries(transcribe_voxtral_tokenize_parity
        PRIVATE transcribe)

    transcribe_apply_warnings(transcribe_voxtral_tokenize_parity)

    add_test(NAME transcribe_voxtral_tokenize_parity
        COMMAND transcribe_voxtral_tokenize_parity)
    set_tests_properties(transcribe_voxtral_tokenize_parity PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Cohere ASR structural / loader test (real-model gated)
# -----------------------------------------------------------------------------
#
# Loads a real Cohere ASR GGUF (same one cohere_smoke uses), then
# reaches into the CohereModel via PRIVATE include of ${CMAKE_SOURCE_DIR}/src
# and asserts the full hparams catalog, the 2103-tensor count formula,
# the language list ordering, and a handful of canonical weight shapes.
# This is the converter regression gate -- if read_cohere_hparams or
# build_cohere_weights ever drift from the converter tables, this test
# trips well before any numerical test would.
#
# Gated two ways: by TRANSCRIBE_BUILD_REAL_MODEL_TESTS (so the binary
# is not built unless the developer opts in) AND by the runtime
# TRANSCRIBE_COHERE_GGUF env var (same var that cohere_e2e_smoke.cpp
# uses, so a single export drives both tests). Skipped via
# SKIP_RETURN_CODE 77 when the env var is unset or the file is
# missing.

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    add_executable(transcribe_cohere_real_smoke
        cohere_real_smoke.cpp)

    target_link_libraries(transcribe_cohere_real_smoke PRIVATE transcribe ggml)

    target_include_directories(transcribe_cohere_real_smoke PRIVATE
        ${CMAKE_SOURCE_DIR}/src)

    transcribe_apply_warnings(transcribe_cohere_real_smoke)

    add_test(NAME transcribe_cohere_real_smoke
        COMMAND transcribe_cohere_real_smoke)
    set_tests_properties(transcribe_cohere_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Qwen3-ASR structural + end-to-end tests (real-model gated)
# -----------------------------------------------------------------------------
#
# Structural loader tests are now split by variant so the 0.6B and
# 1.7B GGUFs can each be validated against their own hparam roster.
# Each structural test looks for its variant-specific env var and
# skips (RC 77) when unset:
#
#   TRANSCRIBE_QWEN3_ASR_0_6B_GGUF  -> transcribe_qwen3_asr_real_smoke_0_6b
#   TRANSCRIBE_QWEN3_ASR_1_7B_GGUF  -> transcribe_qwen3_asr_real_smoke_1_7b
#
# The e2e smoke still uses TRANSCRIBE_QWEN3_ASR_GGUF (variant-agnostic
# — either variant is a valid e2e target). Built only when
# TRANSCRIBE_BUILD_REAL_MODEL_TESTS=ON.

if(TRANSCRIBE_BUILD_REAL_MODEL_TESTS)
    foreach(_variant 0_6b 1_7b)
        set(_target transcribe_qwen3_asr_real_smoke_${_variant})
        add_executable(${_target} qwen3_asr_real_smoke_${_variant}.cpp)
        target_link_libraries(${_target} PRIVATE transcribe ggml)
        target_include_directories(${_target} PRIVATE
            ${CMAKE_SOURCE_DIR}/src)
        transcribe_apply_warnings(${_target})
        add_test(NAME ${_target} COMMAND ${_target})
        set_tests_properties(${_target} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    # MOSS max_audio_ms vs session limits. Gated by TRANSCRIBE_MOSS_GGUF (RC 77).
    add_executable(transcribe_moss_real_smoke moss_real_smoke.cpp)
    target_link_libraries(transcribe_moss_real_smoke PRIVATE transcribe)
    transcribe_apply_warnings(transcribe_moss_real_smoke)
    add_test(NAME transcribe_moss_real_smoke COMMAND transcribe_moss_real_smoke)
    set_tests_properties(transcribe_moss_real_smoke PROPERTIES SKIP_RETURN_CODE 77)

    # BPE encoder parity test (TRANSCRIBE_QWEN3_ASR_0_6B_GGUF gated).
    # Loads the real 0.6B tokenizer and compares Tokenizer::encode and
    # encode_language_prefix output against HF-generated expected ids
    # from tests/fixtures/qwen3_asr_bpe_parity.inc. That fixture is
    # hand-regenerated via scripts/tokenizer-parity-fixture.py when
    # the vocab or publisher language list moves.
    add_executable(transcribe_qwen3_asr_bpe_parity
        qwen3_asr_bpe_parity.cpp)
    target_link_libraries(transcribe_qwen3_asr_bpe_parity PRIVATE transcribe ggml)
    target_include_directories(transcribe_qwen3_asr_bpe_parity PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR})
    transcribe_apply_warnings(transcribe_qwen3_asr_bpe_parity)
    add_test(NAME transcribe_qwen3_asr_bpe_parity
        COMMAND transcribe_qwen3_asr_bpe_parity)
    set_tests_properties(transcribe_qwen3_asr_bpe_parity PROPERTIES
        SKIP_RETURN_CODE 77)

    # SentencePiece BPE encoder parity (canary2 transcript prefix),
    # gated on TRANSCRIBE_CANARY_1B_V2_GGUF / TRANSCRIBE_CANARY_FLASH_GGUF.
    # Expected ids come from the reference sentencepiece library via
    # scripts/gen_sentencepiece_bpe_fixture.py.
    add_executable(transcribe_sentencepiece_bpe_parity
        sentencepiece_bpe_parity.cpp)
    target_link_libraries(transcribe_sentencepiece_bpe_parity PRIVATE transcribe ggml)
    target_include_directories(transcribe_sentencepiece_bpe_parity PRIVATE
        ${CMAKE_SOURCE_DIR}/src)
    target_compile_definitions(transcribe_sentencepiece_bpe_parity PRIVATE
        "TRANSCRIBE_TEST_FIXTURES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
    transcribe_apply_warnings(transcribe_sentencepiece_bpe_parity)
    add_test(NAME transcribe_sentencepiece_bpe_parity
        COMMAND transcribe_sentencepiece_bpe_parity)
    set_tests_properties(transcribe_sentencepiece_bpe_parity PROPERTIES
        SKIP_RETURN_CODE 77)

    add_executable(transcribe_qwen3_asr_e2e_smoke
        qwen3_asr_e2e_smoke.cpp)

    target_link_libraries(transcribe_qwen3_asr_e2e_smoke
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_qwen3_asr_e2e_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_qwen3_asr_e2e_smoke)

    add_test(NAME transcribe_qwen3_asr_e2e_smoke
        COMMAND transcribe_qwen3_asr_e2e_smoke)
    set_tests_properties(transcribe_qwen3_asr_e2e_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # Sortformer on the DIARIZE role: golden segments per preset and pre-clear
    # rejection.
    # Gated by TRANSCRIBE_SORTFORMER_GGUF (RC 77 skip).
    add_executable(transcribe_sortformer_diarize_unit
        sortformer_diarize_unit.cpp)
    target_link_libraries(transcribe_sortformer_diarize_unit
        PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_sortformer_diarize_unit PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")
    transcribe_apply_warnings(transcribe_sortformer_diarize_unit)
    add_test(NAME transcribe_sortformer_diarize_unit
        COMMAND transcribe_sortformer_diarize_unit)
    set_tests_properties(transcribe_sortformer_diarize_unit PROPERTIES
        SKIP_RETURN_CODE 77)

    # Nemotron-3-Diarization on the DIARIZE role: golden segments, N3DD preset
    # ext vs env, pre-clear rejection, sub-hop input, abort.
    # Gated by TRANSCRIBE_NEMOTRON3_DIAR_GGUF (RC 77 skip).
    add_executable(transcribe_nemotron3_diar_diarize_unit
        nemotron3_diar_diarize_unit.cpp)
    target_link_libraries(transcribe_nemotron3_diar_diarize_unit
        PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_nemotron3_diar_diarize_unit PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")
    transcribe_apply_warnings(transcribe_nemotron3_diar_diarize_unit)
    add_test(NAME transcribe_nemotron3_diar_diarize_unit
        COMMAND transcribe_nemotron3_diar_diarize_unit)
    set_tests_properties(transcribe_nemotron3_diar_diarize_unit PROPERTIES
        SKIP_RETURN_CODE 77)

    # ecapa_tdnn on the LANGID role: label table, aliases, top-1 on the
    # committed FLEURS clips, the 30 s crop, and the GPU graph against the
    # CPU logits when a GPU backend loads. Gated by
    # TRANSCRIBE_ECAPA_TDNN_GGUF (RC 77 skip).
    add_executable(transcribe_ecapa_tdnn_real_smoke
        ecapa_tdnn_real_smoke.cpp)
    target_link_libraries(transcribe_ecapa_tdnn_real_smoke
        PRIVATE transcribe transcribe-common-example ggml)
    target_compile_definitions(transcribe_ecapa_tdnn_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")
    transcribe_apply_warnings(transcribe_ecapa_tdnn_real_smoke)
    add_test(NAME transcribe_ecapa_tdnn_real_smoke
        COMMAND transcribe_ecapa_tdnn_real_smoke)
    set_tests_properties(transcribe_ecapa_tdnn_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # silero_vad on the VAD role: reference segments of jfk.wav, no speech
    # in noise.wav and 20 ms streaming parity, on the CPU at 1 and 4
    # threads. Gated by TRANSCRIBE_SILERO_VAD_GGUF / _V5_BIN / _V6_BIN
    # (RC 77 skip).
    add_executable(transcribe_silero_vad_real_smoke
        silero_vad_real_smoke.cpp)
    target_link_libraries(transcribe_silero_vad_real_smoke
        PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_silero_vad_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")
    transcribe_apply_warnings(transcribe_silero_vad_real_smoke)
    add_test(NAME transcribe_silero_vad_real_smoke
        COMMAND transcribe_silero_vad_real_smoke)
    set_tests_properties(transcribe_silero_vad_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # sava on the TURN and VAD roles: the golden clip score, stream == run
    # bit for bit, the VAD speech track, feed_batch, for the F32, F16 and
    # Q8_0 GGUFs. Gated by TRANSCRIBE_SAVA_GGUF / _F16_GGUF / _Q8_0_GGUF,
    # else models/sava/ (RC 77 skip).
    add_executable(transcribe_sava_real_smoke
        sava_real_smoke.cpp)
    target_link_libraries(transcribe_sava_real_smoke
        PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_sava_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\""
        "TRANSCRIBE_SAVA_DEFAULT_GGUF=\"${CMAKE_SOURCE_DIR}/models/sava/sava-F32.gguf\""
        "TRANSCRIBE_SAVA_DEFAULT_F16_GGUF=\"${CMAKE_SOURCE_DIR}/models/sava/sava-F16.gguf\""
        "TRANSCRIBE_SAVA_DEFAULT_Q8_0_GGUF=\"${CMAKE_SOURCE_DIR}/models/sava/sava-Q8_0.gguf\"")
    transcribe_apply_warnings(transcribe_sava_real_smoke)
    add_test(NAME transcribe_sava_real_smoke
        COMMAND transcribe_sava_real_smoke)
    set_tests_properties(transcribe_sava_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)

    # smart_turn on the TURN role: clip scores against onnxruntime, decisions,
    # threshold override and the 8 s crop. Gated by TRANSCRIBE_SMART_TURN_GGUF,
    # else models/smart-turn-v3.2/ (RC 77 skip).
    add_executable(transcribe_smart_turn_real_smoke
        smart_turn_real_smoke.cpp)
    target_link_libraries(transcribe_smart_turn_real_smoke
        PRIVATE transcribe transcribe-common-example)
    target_compile_definitions(transcribe_smart_turn_real_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\""
        "TRANSCRIBE_SMART_TURN_DEFAULT_GGUF=\"${CMAKE_SOURCE_DIR}/models/smart-turn-v3.2/smart-turn-v3.2-F32.gguf\"")
    transcribe_apply_warnings(transcribe_smart_turn_real_smoke)
    add_test(NAME transcribe_smart_turn_real_smoke
        COMMAND transcribe_smart_turn_real_smoke)
    set_tests_properties(transcribe_smart_turn_real_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
endif()

# -----------------------------------------------------------------------------
# Debug tensor dumper round-trip unit
# -----------------------------------------------------------------------------
#
# Phase 4 step 2: per-stage tensor dumping infrastructure for the
# numerical accuracy harness. This unit test sets TRANSCRIBE_DUMP_DIR
# at runtime, builds a tiny CPU-backed ggml tensor with deterministic
# values, dumps it via transcribe::debug::dump_tensor, and verifies
# the .f32 file bytes round-trip exactly and the .json sidecar carries
# the right shape (slow-to-fast / numpy-style with trailing 1s
# dropped). Also exercises the negative paths (unsafe names + null
# tensor) to confirm dumping never propagates errors. CPU-only on
# purpose; the Metal path runs end-to-end via the encoder graph in
# step 3.

add_executable(transcribe_debug_dump_unit
    debug_dump_unit.cpp)

target_link_libraries(transcribe_debug_dump_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_debug_dump_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_debug_dump_unit)

add_test(NAME transcribe_debug_dump_unit
    COMMAND transcribe_debug_dump_unit)

# -----------------------------------------------------------------------------
# Mel frontend unit tests (precomputed window + filterbank)
# -----------------------------------------------------------------------------
#
# Validates the constructor outputs of transcribe::MelFrontend in
# isolation: the symmetric Hann window zero-padded to n_fft, and the
# librosa Slaney mel filterbank. Reference values are bit-precise
# constants captured from numpy / librosa 0.11; no Python dependency
# at test time. Catches off-by-one bugs in window/filterbank
# construction before they cascade through the full pipeline.

add_executable(transcribe_mel_unit
    mel_unit.cpp)

target_link_libraries(transcribe_mel_unit PRIVATE transcribe)

target_include_directories(transcribe_mel_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_mel_unit)

add_test(NAME transcribe_mel_unit COMMAND transcribe_mel_unit)

# -----------------------------------------------------------------------------
# GigaAM-v4 streaming geometry: feed arithmetic, band attention mask, cache roll
# -----------------------------------------------------------------------------

add_executable(transcribe_gigaam_stream_geometry_unit
    gigaam_stream_geometry_unit.cpp)

target_link_libraries(transcribe_gigaam_stream_geometry_unit PRIVATE transcribe)

target_include_directories(transcribe_gigaam_stream_geometry_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_gigaam_stream_geometry_unit)

add_test(NAME transcribe_gigaam_stream_geometry_unit COMMAND transcribe_gigaam_stream_geometry_unit)

# -----------------------------------------------------------------------------
# GigaAM-v4 streaming frontend: chunked feeds equal the offline causal frontend
# -----------------------------------------------------------------------------

add_executable(transcribe_gigaam_stream_frontend_unit
    gigaam_stream_frontend_unit.cpp)

target_link_libraries(transcribe_gigaam_stream_frontend_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_gigaam_stream_frontend_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_gigaam_stream_frontend_unit)

add_test(NAME transcribe_gigaam_stream_frontend_unit COMMAND transcribe_gigaam_stream_frontend_unit)

# -----------------------------------------------------------------------------
# GigaAM-v4 streaming encoder: one chunk equals the offline graph
# -----------------------------------------------------------------------------

add_executable(transcribe_gigaam_stream_encoder_unit
    gigaam_stream_encoder_unit.cpp)

target_link_libraries(transcribe_gigaam_stream_encoder_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_gigaam_stream_encoder_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_gigaam_stream_encoder_unit)

add_test(NAME transcribe_gigaam_stream_encoder_unit COMMAND transcribe_gigaam_stream_encoder_unit)

# -----------------------------------------------------------------------------
# GigaAM-Multilingual-v2 streaming encoder: swish, FiLM, late fusion and the
# ds=2 middle stage conv, against the offline graph and a host reference
# -----------------------------------------------------------------------------

add_executable(transcribe_gigaam_stream_ml2_encoder_unit
    gigaam_stream_ml2_encoder_unit.cpp)

target_link_libraries(transcribe_gigaam_stream_ml2_encoder_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_gigaam_stream_ml2_encoder_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_gigaam_stream_ml2_encoder_unit)

add_test(NAME transcribe_gigaam_stream_ml2_encoder_unit COMMAND transcribe_gigaam_stream_ml2_encoder_unit)

# -----------------------------------------------------------------------------
# GigaAM-Multilingual-v2 streaming end to end on a tiny random-weight model:
# tokens, frames and per-packet text equal the reference GigaAMStreaming at
# 160 / 320 / 640 ms (fixture: tests/fixtures/gigaam_ml2_tiny, see README.md)
# -----------------------------------------------------------------------------

if(TARGET transcribe-common-example)
    add_executable(transcribe_gigaam_ml2_stream_tiny
        gigaam_ml2_stream_tiny.cpp)

    target_link_libraries(transcribe_gigaam_ml2_stream_tiny
        PRIVATE transcribe transcribe-common-example)

    target_compile_definitions(transcribe_gigaam_ml2_stream_tiny PRIVATE
        "TRANSCRIBE_GIGAAM_ML2_TINY_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures/gigaam_ml2_tiny\"")

    target_compile_options(transcribe_gigaam_ml2_stream_tiny PRIVATE "$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")

    transcribe_apply_warnings(transcribe_gigaam_ml2_stream_tiny)

    add_test(NAME transcribe_gigaam_ml2_stream_tiny COMMAND transcribe_gigaam_ml2_stream_tiny)
endif()

# -----------------------------------------------------------------------------
# Tokenizer decode-only mode unit test
# -----------------------------------------------------------------------------
#
# Covers the in-memory load_decode_only_gpt2 / load_decode_only_raw_bytes
# constructors that the legacy whisper.cpp .bin adapter (PR3) will use.
# No fixtures: the test builds tiny in-memory vocabularies and asserts
# decode() picks the right strategy (byte-unicode inversion vs verbatim
# concatenation), encoder is reported absent, and DecodeOnlySpecials
# values are propagated.

add_executable(transcribe_tokenizer_decode_only_unit
    tokenizer_decode_only_unit.cpp)

target_link_libraries(transcribe_tokenizer_decode_only_unit PRIVATE transcribe)

target_include_directories(transcribe_tokenizer_decode_only_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_tokenizer_decode_only_unit)

add_test(NAME transcribe_tokenizer_decode_only_unit
    COMMAND transcribe_tokenizer_decode_only_unit)

# -----------------------------------------------------------------------------
# Whisper .bin synthesized suppression metadata
# -----------------------------------------------------------------------------

add_executable(transcribe_whisper_bin_suppress_unit
    whisper_bin_suppress_unit.cpp)

target_link_libraries(transcribe_whisper_bin_suppress_unit PRIVATE transcribe)

target_include_directories(transcribe_whisper_bin_suppress_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_whisper_bin_suppress_unit)

add_test(NAME transcribe_whisper_bin_suppress_unit
    COMMAND transcribe_whisper_bin_suppress_unit)

# -----------------------------------------------------------------------------
# Whisper .bin parser unit test
# -----------------------------------------------------------------------------
#
# Covers the legacy whisper.cpp `.bin` parser surfaces:
#   - missing path → ERR_FILE_NOT_FOUND
#   - non-Whisper `ggml`-magic file (Silero VAD) → ERR_UNSUPPORTED_ARCH
#     (gated by TRANSCRIBE_WHISPER_BIN_SILERO)
#   - truncated `for-tests-*.bin` → ERR_GGUF
#     (gated by TRANSCRIBE_WHISPER_BIN_TRUNCATED)
#   - real ggml-tiny-q8_0.bin parses to expected metadata
#     (gated by TRANSCRIBE_WHISPER_BIN_TINY_Q8_0)
#
# Always built; sub-tests skip when their gating env var is unset.

add_executable(transcribe_whisper_bin_parser_unit
    whisper_bin_parser_unit.cpp)

target_link_libraries(transcribe_whisper_bin_parser_unit PRIVATE transcribe ggml)

target_include_directories(transcribe_whisper_bin_parser_unit PRIVATE
    ${CMAKE_SOURCE_DIR}/src)

transcribe_apply_warnings(transcribe_whisper_bin_parser_unit)

add_test(NAME transcribe_whisper_bin_parser_unit
    COMMAND transcribe_whisper_bin_parser_unit)

# -----------------------------------------------------------------------------
# WAV loader unit smoke (example helper)
# -----------------------------------------------------------------------------
#
# The example WAV loader is in examples/common, not the core library, but
# we still cover it here so a regression at the example boundary trips
# the same gate as the public ABI tests. Only registered when examples
# are built (which is the default and the only configuration that builds
# transcribe-common-example).

if(TRANSCRIBE_BUILD_EXAMPLES)
    add_executable(transcribe_wav_loader_smoke
        wav_loader_smoke.cpp)

    target_link_libraries(transcribe_wav_loader_smoke
        PRIVATE transcribe-common-example)

    target_compile_definitions(transcribe_wav_loader_smoke PRIVATE
        "TRANSCRIBE_TEST_SAMPLES_DIR=\"${CMAKE_SOURCE_DIR}/samples\"")

    transcribe_apply_warnings(transcribe_wav_loader_smoke)

    add_test(NAME transcribe_wav_loader_smoke
        COMMAND transcribe_wav_loader_smoke)
endif()

# -----------------------------------------------------------------------------
# CLI smoke (end-to-end exit-0 + duration-line check)
# -----------------------------------------------------------------------------
#
# Closes the Phase 1 review gap: the example CLI itself was not exercised
# by ctest, so a regression that broke the WAV path or the example
# binary's exit-status handling could only be caught by manual smoke. We
# run the binary against the canonical jfk.wav fixture and assert it
# exits 0 with a "duration:" line on stdout. CTest's
# PASS_REGULAR_EXPRESSION combines both checks: the test fails unless
# the exit code is 0 AND the regex matches.

if(TRANSCRIBE_BUILD_EXAMPLES)
    add_test(NAME transcribe_cli_smoke
        COMMAND $<TARGET_FILE:transcribe-cli>
            ${CMAKE_SOURCE_DIR}/samples/jfk.wav)
    set_tests_properties(transcribe_cli_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "duration:")

    add_test(NAME transcribe_cli_output_smoke
        COMMAND ${CMAKE_COMMAND}
            -DCLI=$<TARGET_FILE:transcribe-cli>
            -DWAV=${CMAKE_SOURCE_DIR}/samples/jfk.wav
            -DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-output-smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_output_smoke.cmake)

    add_test(NAME transcribe_cli_device_arg_smoke
        COMMAND ${CMAKE_COMMAND}
            -DCLI=$<TARGET_FILE:transcribe-cli>
            -DWAV=${CMAKE_SOURCE_DIR}/samples/jfk.wav
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_device_arg_smoke.cmake)

    add_test(NAME transcribe_cli_diarize_smoke
        COMMAND ${CMAKE_COMMAND}
            -DCLI=$<TARGET_FILE:transcribe-cli>
            -DWAV=${CMAKE_SOURCE_DIR}/samples/sortformer-2spk-mix.wav
            -DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-diarize-smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_diarize_smoke.cmake)
    set_tests_properties(transcribe_cli_diarize_smoke PROPERTIES
        SKIP_REGULAR_EXPRESSION "SKIP:")

    if(TRANSCRIBE_UV)
        add_test(NAME transcribe_cli_langid_smoke
            COMMAND ${CMAKE_COMMAND}
                -DCLI=$<TARGET_FILE:transcribe-cli>
                -DMODEL=${CMAKE_CURRENT_SOURCE_DIR}/fixtures/arch_ecapa_tdnn_minimal.gguf
                -DWAV=${CMAKE_SOURCE_DIR}/samples/fleurs-en.wav
                -DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-langid-smoke
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_langid_smoke.cmake)
    endif()
endif()
