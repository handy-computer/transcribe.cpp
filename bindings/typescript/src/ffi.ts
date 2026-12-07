/**
 * The koffi engine adapter: load the library and hand-bind the C functions
 * with explicit in/out/inout direction (which a generic generator can't infer).
 * Struct *layouts* come from the generated `defineTypes`; the drift gate covers
 * signature changes via the pinned PUBLIC_HEADER_HASH.
 *
 * This is the one runtime-specific seam. A Bun/Deno adapter would re-implement
 * this file against the same generated types and the same public shape.
 */

import koffi from "koffi";
import { defineTypes } from "./_generated.js";

// Koffi defaults async FFI workers to a 128 KiB stack. That is too small for
// ggml Vulkan model initialization on Windows for AMD and Intel GPU's. 
// Raise it to 2MB.
const MIN_ASYNC_STACK_SIZE = 2 * 1024 * 1024;
const koffiConfig = koffi.config();
if ((koffiConfig.async_stack_size ?? 0) < MIN_ASYNC_STACK_SIZE) {
  koffi.config({ async_stack_size: MIN_ASYNC_STACK_SIZE });
}

export interface Bound {
  koffi: typeof koffi;
  lib: ReturnType<typeof koffi.load>;
  T: Record<string, any>;
  F: Record<string, any>;
}

export function bindLibrary(libraryPath: string): Bound {
  const lib = koffi.load(libraryPath);
  const T = defineTypes(koffi);

  const inp = (t: any) => koffi.pointer(t); // const X * (marshalled in)
  const outp = (t: any) => koffi.out(koffi.pointer(t)); // X * pure out (e.g. *_init)
  // Accessors read struct_size on input then fill the rest: copy in AND back.
  const iop = (t: any) => koffi.inout(koffi.pointer(t));
  const handleOut = koffi.out(koffi.pointer("void *")); // X ** out

  const F: Record<string, any> = {
    // identity / diagnostics
    version: lib.func("transcribe_version", "str", []),
    versionCommit: lib.func("transcribe_version_commit", "str", []),
    statusString: lib.func("transcribe_status_string", "str", ["int"]),
    abiStructSize: lib.func("transcribe_abi_struct_size", "uint64", ["int"]),
    abiStructAlign: lib.func("transcribe_abi_struct_align", "uint64", ["int"]),

    // backends
    initBackends: lib.func("transcribe_init_backends", "int", ["str"]),
    initBackendsDefault: lib.func("transcribe_init_backends_default", "int", []),
    deviceCount: lib.func("transcribe_device_count", "int", []),
    deviceGet: lib.func("transcribe_device_get", "void *", ["int"]),
    deviceInfoInit: lib.func("transcribe_device_info_init", "void", [
      outp(T.transcribe_device_info),
    ]),
    deviceGetInfo: lib.func("transcribe_device_get_info", "int", [
      "void *",
      iop(T.transcribe_device_info),
    ]),
    backendAvailable: lib.func("transcribe_backend_available", "bool", ["int"]),

    // logging (callback pointer comes from koffi.register -> passed as void*)
    logSet: lib.func("transcribe_log_set", "void", ["void *", "void *"]),

    // model
    modelLoadParamsInit: lib.func("transcribe_model_load_params_init", "void", [
      outp(T.transcribe_model_load_params),
    ]),
    modelLoadFile: lib.func("transcribe_model_load_file", "int", [
      "str",
      inp(T.transcribe_model_load_params),
      handleOut,
    ]),
    modelFree: lib.func("transcribe_model_free", "void", ["void *"]),
    modelArch: lib.func("transcribe_model_arch_string", "str", ["void *"]),
    modelVariant: lib.func("transcribe_model_variant_string", "str", ["void *"]),
    modelBackend: lib.func("transcribe_model_backend", "str", ["void *"]),
    modelDevice: lib.func("transcribe_model_device", "void *", ["void *"]),
    modelSupports: lib.func("transcribe_model_supports", "bool", ["void *", "int"]),
    modelRoles: lib.func("transcribe_model_roles", "uint32", ["void *"]),
    tokenize: lib.func("transcribe_tokenize", "int", ["void *", "str", "int32_t *", "size_t"]),
    capabilitiesInit: lib.func("transcribe_capabilities_init", "void", [
      outp(T.transcribe_capabilities),
    ]),
    modelGetCapabilities: lib.func("transcribe_model_get_capabilities", "int", [
      "void *",
      iop(T.transcribe_capabilities),
    ]),

    // session
    sessionParamsInit: lib.func("transcribe_session_params_init", "void", [
      outp(T.transcribe_session_params),
    ]),
    sessionInit: lib.func("transcribe_session_init", "int", [
      "void *",
      inp(T.transcribe_session_params),
      handleOut,
    ]),
    sessionFree: lib.func("transcribe_session_free", "void", ["void *"]),
    sessionLimitsInit: lib.func("transcribe_session_limits_init", "void", [
      outp(T.transcribe_session_limits),
    ]),
    sessionGetLimits: lib.func("transcribe_session_get_limits", "int", [
      "void *",
      iop(T.transcribe_session_limits),
    ]),
    setAbortCallback: lib.func("transcribe_set_abort_callback", "void", [
      "void *",
      "void *",
      "void *",
    ]),
    wasAborted: lib.func("transcribe_was_aborted", "bool", ["void *"]),
    wasTruncated: lib.func("transcribe_was_truncated", "bool", ["void *"]),

    // run (offline) + result accessors
    runParamsInit: lib.func("transcribe_run_params_init", "void", [
      outp(T.transcribe_run_params),
    ]),
    run: lib.func("transcribe_run", "int", [
      "void *",
      inp("float"),
      "int",
      inp(T.transcribe_run_params),
    ]),
    fullText: lib.func("transcribe_full_text", "str", ["void *"]),
    rawText: lib.func("transcribe_raw_text", "str", ["void *"]),
    detectedLanguage: lib.func("transcribe_detected_language", "str", ["void *"]),
    returnedTimestampKind: lib.func("transcribe_returned_timestamp_kind", "int", ["void *"]),
    nSegments: lib.func("transcribe_n_segments", "int", ["void *"]),
    nWords: lib.func("transcribe_n_words", "int", ["void *"]),
    nTokens: lib.func("transcribe_n_tokens", "int", ["void *"]),
    nSpeakerSegments: lib.func("transcribe_n_speaker_segments", "int", ["void *"]),
    segmentInit: lib.func("transcribe_segment_init", "void", [outp(T.transcribe_segment)]),
    wordInit: lib.func("transcribe_word_init", "void", [outp(T.transcribe_word)]),
    tokenInit: lib.func("transcribe_token_init", "void", [outp(T.transcribe_token)]),
    speakerSegmentInit: lib.func("transcribe_speaker_segment_init", "void", [
      outp(T.transcribe_speaker_segment),
    ]),
    getSegment: lib.func("transcribe_get_segment", "int", [
      "void *",
      "int",
      iop(T.transcribe_segment),
    ]),
    getWord: lib.func("transcribe_get_word", "int", ["void *", "int", iop(T.transcribe_word)]),
    getToken: lib.func("transcribe_get_token", "int", ["void *", "int", iop(T.transcribe_token)]),
    getSpeakerSegment: lib.func("transcribe_get_speaker_segment", "int", [
      "void *",
      "int",
      iop(T.transcribe_speaker_segment),
    ]),
    timingsInit: lib.func("transcribe_timings_init", "void", [outp(T.transcribe_timings)]),
    getTimings: lib.func("transcribe_get_timings", "int", ["void *", iop(T.transcribe_timings)]),

    // family extensions
    modelAcceptsExtKind: lib.func("transcribe_model_accepts_ext_kind", "bool", [
      "void *",
      "int",
      "uint32",
    ]),
    whisperRunExtInit: lib.func("transcribe_whisper_run_ext_init", "void", [
      outp(T.transcribe_whisper_run_ext),
    ]),
    moonshineStreamingStreamExtInit: lib.func(
      "transcribe_moonshine_streaming_stream_ext_init",
      "void",
      [outp(T.transcribe_moonshine_streaming_stream_ext)],
    ),
    parakeetStreamExtInit: lib.func("transcribe_parakeet_stream_ext_init", "void", [
      outp(T.transcribe_parakeet_stream_ext),
    ]),
    parakeetBufferedStreamExtInit: lib.func("transcribe_parakeet_buffered_stream_ext_init", "void", [
      outp(T.transcribe_parakeet_buffered_stream_ext),
    ]),
    voxtralRealtimeStreamExtInit: lib.func("transcribe_voxtral_realtime_stream_ext_init", "void", [
      outp(T.transcribe_voxtral_realtime_stream_ext),
    ]),
    sortformerDiarizeExtInit: lib.func("transcribe_sortformer_diarize_ext_init", "void", [
      outp(T.transcribe_sortformer_diarize_ext),
    ]),
    nemotron3DiarDiarizeExtInit: lib.func("transcribe_nemotron3_diar_diarize_ext_init", "void", [
      outp(T.transcribe_nemotron3_diar_diarize_ext),
    ]),

    // diarize role
    diarizeInfoInit: lib.func("transcribe_diarize_info_init", "void", [
      outp(T.transcribe_diarize_info),
    ]),
    diarizeGetInfo: lib.func("transcribe_diarize_get_info", "int", [
      "void *",
      iop(T.transcribe_diarize_info),
    ]),
    diarizeSessionParamsInit: lib.func("transcribe_diarize_session_params_init", "void", [
      outp(T.transcribe_diarize_session_params),
    ]),
    diarizeSessionInit: lib.func("transcribe_diarize_session_init", "int", [
      "void *",
      inp(T.transcribe_diarize_session_params),
      handleOut,
    ]),
    diarizeSessionFree: lib.func("transcribe_diarize_session_free", "void", ["void *"]),
    diarizeSetAbortCallback: lib.func("transcribe_diarize_set_abort_callback", "void", [
      "void *",
      "void *",
      "void *",
    ]),
    diarizeParamsInit: lib.func("transcribe_diarize_params_init", "void", [
      outp(T.transcribe_diarize_params),
    ]),
    diarizeRun: lib.func("transcribe_diarize_run", "int", [
      "void *",
      inp("float"),
      "int",
      inp(T.transcribe_diarize_params),
    ]),
    diarizeNSegments: lib.func("transcribe_diarize_n_segments", "int", ["void *"]),
    diarizeGetSegment: lib.func("transcribe_diarize_get_segment", "int", [
      "void *",
      "int",
      iop(T.transcribe_speaker_segment),
    ]),
    diarizeStreamBegin: lib.func("transcribe_diarize_stream_begin", "int", [
      "void *",
      inp(T.transcribe_diarize_params),
    ]),
    diarizeStreamFeed: lib.func("transcribe_diarize_stream_feed", "int", ["void *", inp("float"), "int"]),
    diarizeStreamFlush: lib.func("transcribe_diarize_stream_flush", "int", ["void *"]),
    diarizeStreamReset: lib.func("transcribe_diarize_stream_reset", "void", ["void *"]),
    diarizeResultInit: lib.func("transcribe_diarize_result_init", "void", [
      outp(T.transcribe_diarize_result),
    ]),
    diarizeGetResult: lib.func("transcribe_diarize_get_result", "int", [
      "void *",
      iop(T.transcribe_diarize_result),
    ]),
    diarizeGetTimings: lib.func("transcribe_diarize_get_timings", "int", [
      "void *",
      iop(T.transcribe_timings),
    ]),

    // langid role
    langidInfoInit: lib.func("transcribe_langid_info_init", "void", [
      outp(T.transcribe_langid_info),
    ]),
    langidGetInfo: lib.func("transcribe_langid_get_info", "int", [
      "void *",
      iop(T.transcribe_langid_info),
    ]),
    langidLabelCode: lib.func("transcribe_langid_label_code", "const char *", ["void *", "int32_t"]),
    langidLabelName: lib.func("transcribe_langid_label_name", "const char *", ["void *", "int32_t"]),
    langidLabelIndex: lib.func("transcribe_langid_label_index", "int32_t", ["void *", "const char *"]),
    langidSessionParamsInit: lib.func("transcribe_langid_session_params_init", "void", [
      outp(T.transcribe_langid_session_params),
    ]),
    langidSessionInit: lib.func("transcribe_langid_session_init", "int", [
      "void *",
      inp(T.transcribe_langid_session_params),
      handleOut,
    ]),
    langidSessionFree: lib.func("transcribe_langid_session_free", "void", ["void *"]),
    langidSetAbortCallback: lib.func("transcribe_langid_set_abort_callback", "void", [
      "void *",
      "void *",
      "void *",
    ]),
    langidParamsInit: lib.func("transcribe_langid_params_init", "void", [
      outp(T.transcribe_langid_params),
    ]),
    langidRun: lib.func("transcribe_langid_run", "int", [
      "void *",
      inp("float"),
      "int",
      inp(T.transcribe_langid_params),
    ]),
    langidResultInit: lib.func("transcribe_langid_result_init", "void", [
      outp(T.transcribe_langid_result),
    ]),
    langidGetResult: lib.func("transcribe_langid_get_result", "int", [
      "void *",
      iop(T.transcribe_langid_result),
    ]),
    langidCandidateInit: lib.func("transcribe_langid_candidate_init", "void", [
      outp(T.transcribe_langid_candidate),
    ]),
    langidGetCandidate: lib.func("transcribe_langid_get_candidate", "int", [
      "void *",
      "int",
      iop(T.transcribe_langid_candidate),
    ]),
    langidGetTimings: lib.func("transcribe_langid_get_timings", "int", [
      "void *",
      iop(T.transcribe_timings),
    ]),

    // vad role
    vadInfoInit: lib.func("transcribe_vad_info_init", "void", [outp(T.transcribe_vad_info)]),
    vadGetInfo: lib.func("transcribe_vad_get_info", "int", [
      "void *",
      iop(T.transcribe_vad_info),
    ]),
    vadSessionParamsInit: lib.func("transcribe_vad_session_params_init", "void", [
      outp(T.transcribe_vad_session_params),
    ]),
    vadSessionInit: lib.func("transcribe_vad_session_init", "int", [
      "void *",
      inp(T.transcribe_vad_session_params),
      handleOut,
    ]),
    vadSessionFree: lib.func("transcribe_vad_session_free", "void", ["void *"]),
    vadSetAbortCallback: lib.func("transcribe_vad_set_abort_callback", "void", [
      "void *",
      "void *",
      "void *",
    ]),
    vadParamsInit: lib.func("transcribe_vad_params_init", "void", [outp(T.transcribe_vad_params)]),
    vadRun: lib.func("transcribe_vad_run", "int", [
      "void *",
      inp("float"),
      "int",
      inp(T.transcribe_vad_params),
    ]),
    vadStreamFeed: lib.func("transcribe_vad_stream_feed", "int", ["void *", inp("float"), "int"]),
    vadStreamFlush: lib.func("transcribe_vad_stream_flush", "int", ["void *"]),
    vadStreamReset: lib.func("transcribe_vad_stream_reset", "void", ["void *"]),
    vadResultInit: lib.func("transcribe_vad_result_init", "void", [outp(T.transcribe_vad_result)]),
    vadGetResult: lib.func("transcribe_vad_get_result", "int", [
      "void *",
      iop(T.transcribe_vad_result),
    ]),
    // Session-owned; decoded (copied) before the compute lock is released.
    vadProbs: lib.func("transcribe_vad_probs", "void *", ["void *"]),
    vadSegmentInit: lib.func("transcribe_vad_segment_init", "void", [outp(T.transcribe_vad_segment)]),
    vadGetSegment: lib.func("transcribe_vad_get_segment", "int", [
      "void *",
      "int",
      iop(T.transcribe_vad_segment),
    ]),
    vadGetTimings: lib.func("transcribe_vad_get_timings", "int", [
      "void *",
      iop(T.transcribe_timings),
    ]),

    // turn role
    turnInfoInit: lib.func("transcribe_turn_info_init", "void", [outp(T.transcribe_turn_info)]),
    turnGetInfo: lib.func("transcribe_turn_get_info", "int", [
      "void *",
      iop(T.transcribe_turn_info),
    ]),
    turnSessionParamsInit: lib.func("transcribe_turn_session_params_init", "void", [
      outp(T.transcribe_turn_session_params),
    ]),
    turnSessionInit: lib.func("transcribe_turn_session_init", "int", [
      "void *",
      inp(T.transcribe_turn_session_params),
      handleOut,
    ]),
    turnSessionFree: lib.func("transcribe_turn_session_free", "void", ["void *"]),
    turnSetAbortCallback: lib.func("transcribe_turn_set_abort_callback", "void", [
      "void *",
      "void *",
      "void *",
    ]),
    turnParamsInit: lib.func("transcribe_turn_params_init", "void", [
      outp(T.transcribe_turn_params),
    ]),
    turnRun: lib.func("transcribe_turn_run", "int", [
      "void *",
      inp("float"),
      "int",
      inp(T.transcribe_turn_params),
    ]),
    turnStreamFeed: lib.func("transcribe_turn_stream_feed", "int", ["void *", inp("float"), "int"]),
    // sessions[] / pcm[] / n_samples[]: marshalled in for the call's duration.
    turnStreamFeedBatch: lib.func("transcribe_turn_stream_feed_batch", "int", [
      "void **",
      "float **",
      "int *",
      "int",
    ]),
    turnStreamFlush: lib.func("transcribe_turn_stream_flush", "int", ["void *"]),
    turnStreamReset: lib.func("transcribe_turn_stream_reset", "void", ["void *"]),
    turnResultInit: lib.func("transcribe_turn_result_init", "void", [
      outp(T.transcribe_turn_result),
    ]),
    turnGetResult: lib.func("transcribe_turn_get_result", "int", [
      "void *",
      iop(T.transcribe_turn_result),
    ]),
    // Session-owned; decoded (copied) before the compute lock is released.
    turnProbs: lib.func("transcribe_turn_probs", "void *", ["void *"]),
    turnSpeechProbs: lib.func("transcribe_turn_speech_probs", "void *", ["void *"]),
    turnGetTimings: lib.func("transcribe_turn_get_timings", "int", [
      "void *",
      iop(T.transcribe_timings),
    ]),

    // batch (offline)
    runBatch: lib.func("transcribe_run_batch", "int", [
      "void *",
      "float **",
      "int *",
      "int",
      inp(T.transcribe_run_params),
    ]),
    batchNResults: lib.func("transcribe_batch_n_results", "int", ["void *"]),
    batchStatus: lib.func("transcribe_batch_status", "int", ["void *", "int"]),
    batchNSegments: lib.func("transcribe_batch_n_segments", "int", ["void *", "int"]),
    batchGetSegment: lib.func("transcribe_batch_get_segment", "int", [
      "void *",
      "int",
      "int",
      iop(T.transcribe_segment),
    ]),
    batchNWords: lib.func("transcribe_batch_n_words", "int", ["void *", "int"]),
    batchGetWord: lib.func("transcribe_batch_get_word", "int", [
      "void *",
      "int",
      "int",
      iop(T.transcribe_word),
    ]),
    batchNTokens: lib.func("transcribe_batch_n_tokens", "int", ["void *", "int"]),
    batchNSpeakerSegments: lib.func("transcribe_batch_n_speaker_segments", "int", [
      "void *",
      "int",
    ]),
    batchGetToken: lib.func("transcribe_batch_get_token", "int", [
      "void *",
      "int",
      "int",
      iop(T.transcribe_token),
    ]),
    batchGetSpeakerSegment: lib.func("transcribe_batch_get_speaker_segment", "int", [
      "void *",
      "int",
      "int",
      iop(T.transcribe_speaker_segment),
    ]),
    batchFullText: lib.func("transcribe_batch_full_text", "str", ["void *", "int"]),
    batchRawText: lib.func("transcribe_batch_raw_text", "str", ["void *", "int"]),
    batchDetectedLanguage: lib.func("transcribe_batch_detected_language", "str", ["void *", "int"]),
    batchReturnedTimestampKind: lib.func("transcribe_batch_returned_timestamp_kind", "int", [
      "void *",
      "int",
    ]),
    batchGetTimings: lib.func("transcribe_batch_get_timings", "int", [
      "void *",
      "int",
      iop(T.transcribe_timings),
    ]),

    // streaming
    streamParamsInit: lib.func("transcribe_stream_params_init", "void", [
      outp(T.transcribe_stream_params),
    ]),
    streamUpdateInit: lib.func("transcribe_stream_update_init", "void", [
      outp(T.transcribe_stream_update),
    ]),
    streamTextInit: lib.func("transcribe_stream_text_init", "void", [outp(T.transcribe_stream_text)]),
    streamBegin: lib.func("transcribe_stream_begin", "int", [
      "void *",
      inp(T.transcribe_run_params),
      inp(T.transcribe_stream_params),
    ]),
    streamFeed: lib.func("transcribe_stream_feed", "int", [
      "void *",
      inp("float"),
      "int",
      iop(T.transcribe_stream_update),
    ]),
    streamFinalize: lib.func("transcribe_stream_finalize", "int", [
      "void *",
      iop(T.transcribe_stream_update),
    ]),
    streamGetText: lib.func("transcribe_stream_get_text", "int", [
      "void *",
      iop(T.transcribe_stream_text),
    ]),
    streamReset: lib.func("transcribe_stream_reset", "void", ["void *"]),
    streamGetState: lib.func("transcribe_stream_get_state", "int", ["void *"]),
    streamRevision: lib.func("transcribe_stream_revision", "int", ["void *"]),
    streamLastStatus: lib.func("transcribe_stream_last_status", "int", ["void *"]),
  };

  return { koffi, lib, T, F };
}

let abortProtoType: any = null;
let logProtoType: any = null;

/** koffi proto for the abort callback: `bool (void *userdata)`. */
export function abortProto(): any {
  return (abortProtoType ??= koffi.proto("bool TranscribeAbortCb(void *udata)"));
}

/** koffi proto for the log callback: `void (int level, const char *msg, void *ud)`. */
export function logProto(): any {
  return (logProtoType ??= koffi.proto("void TranscribeLogCb(int level, const char *msg, void *udata)"));
}
