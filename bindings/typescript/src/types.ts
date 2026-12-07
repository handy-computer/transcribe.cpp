/** Public value types for the transcribe.cpp TypeScript binding. */

import type { TranscribeError } from "./errors.js";

export type Backend = "auto" | "cpu" | "cpu_accel" | "cuda" | "rocm" | "vulkan" | "metal";
export type KvType = "auto" | "f32" | "f16";
/** "instruct": `prompt` replaces the task instruction and the output is free
 *  text ("instruct" feature; offline only). */
export type Task = "transcribe" | "translate" | "instruct";
export type TimestampKind = "none" | "auto" | "segment" | "word" | "token";
export type Pnc = "default" | "off" | "on";
export type Itn = "default" | "off" | "on";
export type Diarize = "default" | "off" | "on";
/** "verbatim" keeps fillers and repetitions, "clean" removes them
 *  ("transcript_style" feature). */
export type TranscriptStyle = "default" | "verbatim" | "clean";
export type Feature =
  | "initial_prompt"
  | "temperature_fallback"
  | "long_form"
  | "cancellation"
  | "pnc"
  | "itn"
  | "diarization"
  | "vocabulary"
  | "context_prompt"
  | "instruct"
  | "transcript_prefix"
  | "transcript_style";

/** Mono float32 PCM at the model's native sample rate (16 kHz for v1). */
export type PcmLike = Float32Array | number[] | ArrayBuffer | Buffer;

export interface Segment {
  text: string;
  t0Ms: number;
  t1Ms: number;
  firstWord: number;
  nWords: number;
  firstToken: number;
  nTokens: number;
  /** 1-based speaker id; 0 means no attribution. */
  speakerId: number;
}

export interface SpeakerSegment {
  t0Ms: number;
  t1Ms: number;
  speakerId: number;
  /** Family-specific confidence, or NaN when unavailable. */
  p: number;
}

export interface Word {
  text: string;
  t0Ms: number;
  t1Ms: number;
  segIndex: number;
  firstToken: number;
  nTokens: number;
}

export interface Token {
  text: string;
  id: number;
  p: number;
  t0Ms: number;
  t1Ms: number;
  segIndex: number;
  wordIndex: number;
}

export interface Timings {
  loadMs: number;
  melMs: number;
  encodeMs: number;
  decodeMs: number;
}

export interface Capabilities {
  nativeSampleRate: number;
  languages: string[];
  translateTargetLanguages: string[];
  maxTimestampKind: TimestampKind;
  supportsLanguageDetect: boolean;
  supportsTranslate: boolean;
  supportsStreaming: boolean;
  supportsSpecDecode: boolean;
  maxAudioMs: number;
}

export interface SessionLimits {
  effectiveNCtx: number;
  effectiveMaxAudioMs: number;
  maxKvBytes: number;
}

export interface Transcript {
  text: string;
  /** The model's decoded output before family post-processing (diarization
   *  markers, timestamp/special tokens, tag filtering, whitespace trims).
   *  Equal to `text` modulo whitespace for families that emit clean text. */
  rawText: string;
  /** Model-detected language, or an empty string when none applies. */
  language: string;
  timestampKind: TimestampKind;
  segments: Segment[];
  speakerSegments: SpeakerSegment[];
  words: Word[];
  tokens: Token[];
  timings: Timings;
}

/** An offline transcript plus terminal run status flags. */
export interface TranscriptionResult extends Transcript {
  aborted: boolean;
  truncated: boolean;
}

/** Vendor-agnostic device class, orthogonal to {@link BackendInfo.kind}.
 *  `"unknown"` is reported for a device-type value newer than this binding —
 *  distinguish such devices by {@link BackendInfo.deviceUuid} /
 *  {@link BackendInfo.deviceId} / name, not this axis. */
export type DeviceType = "cpu" | "gpu" | "igpu" | "accel" | "unknown";

export interface BackendInfo {
  name: string;
  description: string;
  kind: string;
  /** The CPU/GPU/IGPU/ACCEL axis, orthogonal to `kind`. */
  deviceType: DeviceType;
  /** Stable hardware id (PCI bus id) when the backend reports one, else null
   *  (e.g. Metal). */
  deviceId: string | null;
  /** Device UUID (lower-case 8-4-4-4-12 hex), else null (Vulkan and CUDA
   *  report one). Not guaranteed unique. */
  deviceUuid: string | null;
  /** Reported device memory capacity in bytes, or 0 if unreported. */
  memoryTotal: number;
  /** Available device memory in bytes — a snapshot at query time, or 0 if
   *  unreported. Re-query (via {@link getAvailableBackends} or `model.device`)
   *  to refresh; backend-defined and not comparable across device kinds. */
  memoryFree: number;
  /** Process-local registry index for display. Pass this object via
   *  {@link ModelOptions.device} for exact selection; persist `deviceUuid` or
   *  `deviceId`, not the index. */
  index: number | null;
}

export interface ModelOptions {
  /** "auto" (default), or an explicit backend. */
  backend?: Backend;
  /** Exact device returned by {@link getAvailableBackends}. Omit for the
   *  backend's automatic policy. Exact selection never falls back. */
  device?: BackendInfo;
  /** Copy the weights into memory instead of memory-mapping the model file.
   *  Default false: where the device can use host memory (CPU, Metal on Apple
   *  silicon) the weights are served from the file's page cache, which the OS
   *  can reclaim. Don't truncate or rewrite a mapped model file in place;
   *  write a new file and rename it over the old one. The
   *  `TRANSCRIBE_NO_MMAP=1` environment variable forces true. */
  noMmap?: boolean;
  /** Read only the GGUF header: info calls answer as after a full load;
   *  opening a session throws InvalidArgument. Default false. */
  metadataOnly?: boolean;
}

export interface SessionOptions {
  /** CPU threads for CPU-side ops; 0 = library default. */
  nThreads?: number;
  kvType?: KvType;
  /** Context-token cap; 0 = model default. */
  nCtx?: number;
}

export interface TranscribeOptions {
  task?: Task;
  language?: string;
  targetLanguage?: string;
  /** Default "auto" (richest the model supports, per-family). */
  timestamps?: TimestampKind;
  /** Punctuation and capitalization control; default preserves the family default. */
  pnc?: Pnc;
  /** Inverse text normalization control; default preserves the family default. */
  itn?: Itn;
  /** Default "default" (speaker attribution off for every family). */
  diarize?: Diarize;
  /** Verbatim or clean transcript ("transcript_style" feature; a non-default
   *  value logs a warning elsewhere and the model's default is used). */
  transcriptStyle?: TranscriptStyle;
  keepSpecialTags?: boolean;
  /** Speculative-decode draft count; -1 = family default. */
  specKDrafts?: number;
  /** Cancel the run cooperatively. */
  signal?: AbortSignal;
  /** A run-slot family extension (e.g. whisper). */
  family?: FamilyExtension;
  /** Custom terms in priority order, formatted per family ("vocabulary"
   *  feature; ignored with a warning elsewhere). */
  vocabulary?: readonly string[];
  /** Context text under transcribe/translate ("context_prompt" feature); the
   *  required instruction under task "instruct". */
  prompt?: string;
  /** Transcript text the model continues from ("transcript_prefix" feature;
   *  an error elsewhere, and in runBatch). `text` holds only the continuation;
   *  `rawText` leads with the prefix. */
  prefix?: string;
}

/** One result of a batch run: success carries the transcript, failure the error.
 *  On failure, `error.utteranceIndex` is set, and `error.partialResult` carries any
 *  recovered transcript when the failure was an abort/truncation. */
export type BatchItem =
  | { ok: true; result: TranscriptionResult }
  | { ok: false; error: TranscribeError };

// ---- streaming -------------------------------------------------------------

export type CommitPolicy = "auto" | "on_finalize" | "stable_prefix";
export type StreamState = "idle" | "active" | "finished" | "failed";
export type ExtSlot = "run" | "stream" | "diarize_run";

export interface StreamUpdate {
  resultChanged: boolean;
  isFinal: boolean;
  revision: number;
  inputReceivedMs: number;
  audioCommittedMs: number;
  bufferedMs: number;
  committedChanged: boolean;
  tentativeChanged: boolean;
}

export interface StreamText {
  /** Raw model hypothesis. */
  full: string;
  /** Append-only, stable prefix. */
  committed: string;
  /** Volatile suffix. */
  tentative: string;
}

export interface StreamOptions {
  task?: Task;
  language?: string;
  targetLanguage?: string;
  timestamps?: TimestampKind;
  pnc?: Pnc;
  itn?: Itn;
  diarize?: Diarize;
  /** Verbatim or clean transcript (see TranscribeOptions.transcriptStyle). */
  transcriptStyle?: TranscriptStyle;
  keepSpecialTags?: boolean;
  commitPolicy?: CommitPolicy;
  stablePrefixAgreementN?: number;
  /** Custom terms in priority order (see TranscribeOptions.vocabulary). */
  vocabulary?: readonly string[];
  /** Context text (see TranscribeOptions.prompt). */
  prompt?: string;
  /** A stream-slot family extension (moonshine, parakeet, voxtral). */
  family?: FamilyExtension;
}

// ---- family extensions (typed, discriminated by `kind`) --------------------

export interface WhisperRunOptions {
  initialPrompt?: string;
  conditionOnPrevTokens?: boolean;
  temperature?: number;
  temperatureInc?: number;
  compressionRatioThold?: number;
  logprobThold?: number;
  noSpeechThold?: number;
  maxPrevContextTokens?: number;
  seed?: number;
  maxInitialTimestamp?: number;
}
export interface MoonshineStreamingOptions {
  minDecodeIntervalMs?: number;
}
export interface ParakeetStreamOptions {
  attContextRight?: number;
}
export interface ParakeetBufferedStreamOptions {
  leftMs?: number;
  chunkMs?: number;
  rightMs?: number;
}
export interface VoxtralRealtimeStreamOptions {
  numDelayTokens?: number;
  minDecodeIntervalMs?: number;
}
/** Sortformer streaming operating point (latency / accuracy trade-off).
 *  "default" keeps the GGUF-shipped checkpoint configuration;
 *  "very_high_latency" (~30 s lookahead) is the offline-file operating
 *  point; "low_latency" (~1 s) is the real-time point. */
export type SortformerPreset =
  | "default"
  | "very_high_latency"
  | "high_latency"
  | "low_latency";
/** Sortformer options for {@link DiarizeOptions.family} (diarize_run slot). */
export interface SortformerDiarizeOptions {
  preset?: SortformerPreset;
}
/** Nemotron-3-Diarization streaming operating point. Latency = chunk +
 *  lookahead: "very_high_latency" 30.4 s (the offline point; also
 *  "default"), "low_latency" 1.04 s, "very_low_latency" 0.64 s,
 *  "ultra_low_latency" 0.32 s. Smaller chunks cost more compute. */
export type Nemotron3DiarPreset =
  | "default"
  | "very_high_latency"
  | "low_latency"
  | "very_low_latency"
  | "ultra_low_latency";
/** Nemotron-3-Diarization options for {@link DiarizeOptions.family}
 *  (diarize_run slot). */
export interface Nemotron3DiarDiarizeOptions {
  preset?: Nemotron3DiarPreset;
}

export type FamilyExtension =
  | ({ kind: "whisper" } & WhisperRunOptions)
  | ({ kind: "moonshine" } & MoonshineStreamingOptions)
  | ({ kind: "parakeet" } & ParakeetStreamOptions)
  | ({ kind: "parakeet_buffered" } & ParakeetBufferedStreamOptions)
  | ({ kind: "voxtral" } & VoxtralRealtimeStreamOptions)
  | ({ kind: "sortformer_diarize" } & SortformerDiarizeOptions)
  | ({ kind: "nemotron3_diar_diarize" } & Nemotron3DiarDiarizeOptions);

// ---- roles -----------------------------------------------------------------

/**
 * What a model serves: "asr" (transcription), "diarize" (speaker turns),
 * "langid" (language), "vad" (voice activity), "turn" (end of turn).
 */
export type Role = "asr" | "diarize" | "langid" | "vad" | "turn";

export interface DiarizeInfo {
  /** Input PCM rate. */
  sampleRate: number;
  /** Speaker ids are in [1, maxSpeakers]. */
  maxSpeakers: number;
  /** DiarizeSession.stream() is available. */
  supportsStreaming: boolean;
}

export interface DiarizeSessionOptions {
  /** CPU threads for CPU-side ops; 0 = library default. */
  nThreads?: number;
}

export interface DiarizeOptions {
  /** Cancel the run cooperatively. */
  signal?: AbortSignal;
  /** A diarize_run-slot family extension (e.g. sortformer_diarize). */
  family?: FamilyExtension;
}

export interface DiarizeFeedOptions {
  /** Cancel the call cooperatively. */
  signal?: AbortSignal;
}

/**
 * Every turn since a diarization stream began. A turn with t1Ms === processedMs
 * is still open; the rest are final. After flush all are closed and equal a run.
 */
export interface DiarizeUpdate {
  segments: SpeakerSegment[];
  processedMs: number;
}

export interface LangIdInfo {
  /** Input PCM rate. */
  sampleRate: number;
  /** Label indices are [0, nLabels). */
  nLabels: number;
  /** Shorter scored audio throws InputTooShort. */
  minAudioMs: number;
  /** Longer input is scored on its first maxAudioMs (30000). */
  maxAudioMs: number;
}

export interface LangIdSessionOptions {
  /** CPU threads for CPU-side ops; 0 = library default. */
  nThreads?: number;
}

export interface LangIdOptions {
  /** Cancel the run cooperatively. */
  signal?: AbortSignal;
  /**
   * Restrict the decision to these codes or aliases. Omitted (or undefined /
   * null) means every label; an empty array throws InvalidArgument; an
   * unknown code throws UnsupportedRequest.
   */
  allowed?: readonly string[] | null;
}

/** One ranked label; `code` is the model's own label ("en", "iw"). */
export interface LangIdCandidate {
  index: number;
  code: string;
  name: string;
  /** Softmax renormalized over the allowed set. */
  p: number;
  logit: number;
}

export interface LangIdResult {
  /**
   * Every allowed label (duplicates once; every label when unrestricted),
   * ranked by p, descending; ties keep label order.
   */
  candidates: LangIdCandidate[];
  /** The top candidate's code, or null with no candidates. */
  code: string | null;
  /** Unrestricted probability inside the allowed set (1 when unrestricted). */
  allowedMass: number;
}

export interface VadInfo {
  /** Input PCM rate (16000). */
  sampleRate: number;
  /** Samples per probability (512 = 32 ms for Silero). */
  frameSamples: number;
}

export interface VadSessionOptions {
  /** CPU threads; 0 = library default. */
  nThreads?: number;
}

/** Segmentation options for VadSession.run; omitted fields keep Silero's defaults. */
export interface VadOptions {
  /** Cancel the run cooperatively. */
  signal?: AbortSignal;
  /** A frame with p >= threshold is speech (default 0.5). */
  threshold?: number;
  /** Inside speech, p < negThreshold is silence; negative (default) = max(threshold - 0.15, 0.01). */
  negThreshold?: number;
  /** Shorter segments are dropped (default 250). */
  minSpeechMs?: number;
  /** Silence this long ends a segment (default 100). */
  minSilenceMs?: number;
  /** Padding added to each side of a segment (default 30). */
  speechPadMs?: number;
  /** Longer segments are split; 0 (default) = no limit. */
  maxSpeechMs?: number;
}

export interface VadFeedOptions {
  /** Cancel the feed cooperatively. */
  signal?: AbortSignal;
}

/** One speech segment, in samples of the run's input: [startSample, endSample). */
export interface VadSegment {
  startSample: number;
  endSample: number;
}

export interface VadResult {
  /** Per-frame speech probabilities produced by this call (copied). */
  probs: number[];
  /** Stream frame index of probs[0]: 0 after run; frames scored before a feed / flush. */
  firstFrame: number;
  /** Speech segments; run only, empty after a feed or flush. */
  segments: VadSegment[];
}

export interface TurnInfo {
  /** Input PCM rate (16000). */
  sampleRate: number;
  /** The longest audio run looks at; longer audio is scored on its end. 0 = no limit. */
  maxAudioMs: number;
  /** Samples per streamed frame; 0 = the model cannot stream (use run). */
  frameSamples: number;
  /** Whether the model also returns per-frame speech probabilities. */
  hasSpeech: boolean;
  /** The model's default cut-off: the turn has ended when p >= threshold. */
  threshold: number;
}

export interface TurnSessionOptions {
  /** CPU threads; 0 = library default. */
  nThreads?: number;
}

/** Options for TurnSession.run. */
export interface TurnOptions {
  /** Cancel the run cooperatively. */
  signal?: AbortSignal;
  /** Cut-off for `ended`, 0 to 1; omitted (or negative) = the model's TurnInfo.threshold. */
  threshold?: number;
}

export interface TurnFeedOptions {
  /** Cancel the feed / flush cooperatively (a batch feed: every session's stream resets). */
  signal?: AbortSignal;
}

/** Per-frame probabilities from a stream feed or flush (copied). */
export interface TurnStreamResult {
  /** Turn-end probability of each frame this call completed. */
  probs: number[];
  /** Stream frame index of probs[0] (0 after run). */
  firstFrame: number;
  /** Speech probability of each frame the model judged in this call; empty without hasSpeech. */
  speechProbs: number[];
  /** Stream frame index of speechProbs[0]; may trail firstFrame (speech is judged late). */
  speechFirstFrame: number;
}

/** A scored clip (copied). Streaming models also return every frame's probabilities. */
export interface TurnResult extends TurnStreamResult {
  /** Probability that the turn has ended at the end of the clip. */
  p: number;
  /** Whether p is at or above the threshold. */
  ended: boolean;
}
