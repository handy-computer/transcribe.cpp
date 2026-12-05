//! The plain data of the DIARIZE role: info, options and stream updates.
//! Results are [`SpeakerSegment`](crate::SpeakerSegment)s. The
//! `transcribe_cpp::DiarizeSession` handle stays in transcribe-cpp.

use crate::family::DiarizeExtension;
use crate::result::SpeakerSegment;

/// Static facts about a diarization model (`transcribe_cpp::Model::diarize_info`).
///
/// `Default` is all zeros; outside this crate (it is `#[non_exhaustive]`),
/// build one from `default()` and set the fields.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiarizeInfo {
    /// Input PCM rate (16000).
    pub sample_rate: i32,
    /// `speaker_id` is in `[1, max_speakers]`.
    pub max_speakers: i32,
    /// `transcribe_cpp::DiarizeSession::stream` is available.
    pub supports_streaming: bool,
}

/// Options for creating a diarization session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct DiarizeSessionOptions {
    /// CPU threads for ops that run on CPU; 0 = library default.
    pub n_threads: i32,
}

/// Per-run diarization parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct DiarizeOptions {
    /// Optional family-specific extension (e.g. the Sortformer preset).
    pub family: Option<DiarizeExtension>,
}

/// The state of a diarization stream after `transcribe_cpp::DiarizeStream::feed`
/// or `flush`: every speaker turn since the stream began.
///
/// `processed_ms` is the audio covered by final output. During a stream a
/// turn with `t1_ms == processed_ms` is still in progress and may extend on
/// later feeds; every other turn is final. After `flush` every turn is
/// closed, `processed_ms` is the clip length and `segments` equal a run over
/// the same audio.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct DiarizeUpdate {
    /// Grouped by speaker, time-ordered within a speaker.
    pub segments: Vec<SpeakerSegment>,
    /// Audio covered by final output, in milliseconds.
    pub processed_ms: i64,
}
