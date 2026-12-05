//! [`DiarizeSession`] — the DIARIZE role (who spoke when), from [`Model::diarize_session`].
//! Threading, lifetime, and compute-lock rules are those of [`Session`](crate::Session).

use std::os::raw::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use transcribe_cpp_sys as sys;
use transcribe_cpp_types::{
    DiarizeOptions, DiarizeSessionOptions, DiarizeUpdate, SpeakerSegment, Timings,
};

use crate::cancel::{abort_trampoline, CancelToken};
use crate::error::{check, Result};
use crate::family::Materialize;
use crate::model::{Model, ModelInner};
use crate::session::clamp_len;
use crate::types::FromRaw;

const BUSY_BEGIN: &str =
    "a stream is active on this model; finish or drop it before diarize stream()";
const BUSY_FEED: &str = "a stream is active on this model; finish or drop it before diarize feed()";
const BUSY_FLUSH: &str =
    "a stream is active on this model; finish or drop it before diarize flush()";

/// A diarization session.
pub struct DiarizeSession {
    ptr: *mut sys::transcribe_diarize_session,
    // Keeps the native model alive and carries the per-model compute lock.
    model: Arc<ModelInner>,
    // Keeps the abort callback's userdata alive while installed.
    cancel: Option<Arc<AtomicBool>>,
}

impl std::fmt::Debug for DiarizeSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiarizeSession").finish_non_exhaustive()
    }
}

// SAFETY: as for `Session` — `&mut self` on the mutating calls keeps use to
// one thread at a time; deliberately NOT Sync.
unsafe impl Send for DiarizeSession {}

impl Drop for DiarizeSession {
    fn drop(&mut self) {
        unsafe { sys::transcribe_diarize_session_free(self.ptr) };
    }
}

impl DiarizeSession {
    pub(crate) fn new(model: &Model, options: &DiarizeSessionOptions) -> Result<DiarizeSession> {
        let mut params: sys::transcribe_diarize_session_params = unsafe { std::mem::zeroed() };
        unsafe { sys::transcribe_diarize_session_params_init(&mut params) };
        params.n_threads = options.n_threads;

        let mut out: *mut sys::transcribe_diarize_session = std::ptr::null_mut();
        let status =
            unsafe { sys::transcribe_diarize_session_init(model.inner.ptr, &params, &mut out) };
        check(status, "diarize session init")?;
        debug_assert!(!out.is_null());

        Ok(DiarizeSession {
            ptr: out,
            model: Arc::clone(&model.inner),
            cancel: None,
        })
    }

    /// Install a [`CancelToken`] so an in-flight run, stream feed or flush can
    /// be aborted from another thread (the call then returns
    /// [`Error::Aborted`](crate::Error); an aborted feed or flush ends the
    /// stream). Replaces any previously installed token.
    pub fn set_cancel_token(&mut self, token: &CancelToken) {
        let flag = Arc::clone(&token.flag);
        let userdata = Arc::as_ptr(&flag) as *mut c_void;
        unsafe {
            sys::transcribe_diarize_set_abort_callback(self.ptr, Some(abort_trampoline), userdata)
        };
        self.cancel = Some(flag);
    }

    /// Remove any installed cancel token.
    pub fn clear_cancel_token(&mut self) {
        unsafe { sys::transcribe_diarize_set_abort_callback(self.ptr, None, std::ptr::null_mut()) };
        self.cancel = None;
    }

    /// Diarize one recording of 16 kHz mono float32 PCM. Returns the speaker
    /// segments, grouped by speaker and time-ordered within a speaker;
    /// segments of different speakers may overlap.
    pub fn run(&mut self, pcm: &[f32], options: &DiarizeOptions) -> Result<Vec<SpeakerSegment>> {
        let n = clamp_len(pcm.len())?;
        let family = options
            .family
            .as_ref()
            .map(Materialize::materialize)
            .transpose()?;
        let mut params: sys::transcribe_diarize_params = unsafe { std::mem::zeroed() };
        unsafe { sys::transcribe_diarize_params_init(&mut params) };
        params.family = family.as_ref().map_or(std::ptr::null(), |f| f.ext_ptr());

        let ptr = self.ptr;
        self.model.with_compute(
            Some("a stream is active on this model; finish or drop it before diarize run()"),
            |_| -> Result<Vec<SpeakerSegment>> {
                check(
                    unsafe { sys::transcribe_diarize_run(ptr, pcm.as_ptr(), n, &params) },
                    "diarize run",
                )?;
                Ok(copy_segments(ptr))
            },
        )?
    }

    /// Start a push-audio stream on this session (ending any stream already
    /// live on it). `options.family` picks the operating point as for
    /// [`run`](Self::run); the default preset is the model's offline one
    /// (Sortformer: ~30 s lag), so pass a low-latency preset for live use.
    ///
    /// Like a VAD stream this is session state, not an ASR stream lease: each
    /// begin / feed / flush takes the model's compute lock for that call and
    /// returns [`Error::Busy`](crate::Error) while an ASR stream holds the
    /// lease. Returns [`Error::NotImplemented`](crate::Error) when
    /// [`DiarizeInfo::supports_streaming`](crate::DiarizeInfo) is false.
    pub fn stream(&mut self, options: &DiarizeOptions) -> Result<DiarizeStream<'_>> {
        let family = options
            .family
            .as_ref()
            .map(Materialize::materialize)
            .transpose()?;
        let mut params: sys::transcribe_diarize_params = unsafe { std::mem::zeroed() };
        unsafe { sys::transcribe_diarize_params_init(&mut params) };
        params.family = family.as_ref().map_or(std::ptr::null(), |f| f.ext_ptr());
        let ptr = self.ptr;
        self.model.with_compute(Some(BUSY_BEGIN), |_| {
            check(
                unsafe { sys::transcribe_diarize_stream_begin(ptr, &params) },
                "diarize stream begin",
            )
        })??;
        Ok(DiarizeStream {
            session: self,
            live: true,
        })
    }

    /// Model load time plus the stage timings of the last run, stream begin,
    /// feed or flush (`decode_ms` is 0).
    pub fn timings(&self) -> Timings {
        let mut raw: sys::transcribe_timings = unsafe { std::mem::zeroed() };
        unsafe { sys::transcribe_timings_init(&mut raw) };
        let _ = unsafe { sys::transcribe_diarize_get_timings(self.ptr, &mut raw) };
        Timings::from_raw(&raw)
    }
}

fn copy_segments(ptr: *mut sys::transcribe_diarize_session) -> Vec<SpeakerSegment> {
    let count = unsafe { sys::transcribe_diarize_n_segments(ptr) };
    (0..count)
        .map(|i| {
            let mut raw: sys::transcribe_speaker_segment = unsafe { std::mem::zeroed() };
            unsafe { sys::transcribe_speaker_segment_init(&mut raw) };
            let _ = unsafe { sys::transcribe_diarize_get_segment(ptr, i, &mut raw) };
            SpeakerSegment::from_raw(&raw)
        })
        .collect()
}

fn copy_update(ptr: *mut sys::transcribe_diarize_session) -> Result<DiarizeUpdate> {
    let mut raw: sys::transcribe_diarize_result = unsafe { std::mem::zeroed() };
    unsafe { sys::transcribe_diarize_result_init(&mut raw) };
    check(
        unsafe { sys::transcribe_diarize_get_result(ptr, &mut raw) },
        "diarize get result",
    )?;
    let mut update = DiarizeUpdate::default();
    update.segments = copy_segments(ptr);
    debug_assert_eq!(update.segments.len(), raw.n_segments as usize);
    update.processed_ms = raw.processed_ms;
    Ok(update)
}

/// A live diarization stream from [`DiarizeSession::stream`]. Feed 16 kHz
/// mono float32 audio in pieces of any size; each call returns the whole
/// [`DiarizeUpdate`] so far. [`flush`](Self::flush) ends the stream with the
/// same turns as [`DiarizeSession::run`] on all fed audio. Dropping the
/// stream (or [`reset`](Self::reset)) ends it and discards pending audio.
/// After the stream ended (flush, reset, an abort or processing error),
/// `feed` / `flush` return [`Error::InvalidArgument`](crate::Error).
///
/// The stream borrows its session, so the session cannot run, start another
/// stream or be dropped while the stream is alive:
///
/// ```compile_fail,E0499
/// use transcribe_cpp::{DiarizeOptions, Model};
/// let model = Model::load("diarizer.gguf").unwrap();
/// let mut session = model.diarize_session().unwrap();
/// let mut stream = session.stream(&DiarizeOptions::default()).unwrap();
/// session.run(&[0.0; 160], &DiarizeOptions::default()).unwrap(); // error[E0499]
/// stream.feed(&[0.0; 160]).unwrap();
/// ```
pub struct DiarizeStream<'s> {
    session: &'s mut DiarizeSession,
    // False once the native stream ended (flush, reset, or a failed feed /
    // flush other than rejected input).
    live: bool,
}

impl std::fmt::Debug for DiarizeStream<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiarizeStream").finish_non_exhaustive()
    }
}

fn ended() -> crate::Error {
    crate::Error::InvalidArgument("this diarize stream has ended".to_string())
}

impl DiarizeStream<'_> {
    /// Append audio (possibly empty) and process every chunk whose window is
    /// complete. [`Error::InvalidArgument`](crate::Error) (e.g. NaN input)
    /// leaves the stream intact; an abort or processing error ends it.
    pub fn feed(&mut self, pcm: &[f32]) -> Result<DiarizeUpdate> {
        if !self.live {
            return Err(ended());
        }
        let n = clamp_len(pcm.len())?;
        let ptr = self.session.ptr;
        let result = self
            .session
            .model
            .with_compute(Some(BUSY_FEED), |_| -> Result<DiarizeUpdate> {
                check(
                    unsafe { sys::transcribe_diarize_stream_feed(ptr, pcm.as_ptr(), n) },
                    "diarize stream feed",
                )?;
                copy_update(ptr)
            })
            .and_then(|r| r);
        self.note_result(&result);
        result
    }

    /// Process the remaining audio, close every open turn and end the stream.
    pub fn flush(&mut self) -> Result<DiarizeUpdate> {
        if !self.live {
            return Err(ended());
        }
        let ptr = self.session.ptr;
        let result = self
            .session
            .model
            .with_compute(Some(BUSY_FLUSH), |_| -> Result<DiarizeUpdate> {
                check(
                    unsafe { sys::transcribe_diarize_stream_flush(ptr) },
                    "diarize stream flush",
                )?;
                copy_update(ptr)
            })
            .and_then(|r| r);
        if result.is_ok() {
            self.live = false;
        } else {
            self.note_result(&result);
        }
        result
    }

    /// End the stream and drop its pending audio. Idempotent.
    pub fn reset(&mut self) {
        if !self.live {
            return;
        }
        self.live = false;
        let ptr = self.session.ptr;
        let _ = self.session.model.with_compute(None, |_| unsafe {
            sys::transcribe_diarize_stream_reset(ptr)
        });
    }

    // The library ends the stream on every failure except rejected input
    // (InvalidArgument) and Busy (refused before the native call).
    fn note_result(&mut self, result: &Result<DiarizeUpdate>) {
        if let Err(e) = result {
            if !matches!(e, crate::Error::InvalidArgument(_) | crate::Error::Busy(_)) {
                self.live = false;
            }
        }
    }
}

impl Drop for DiarizeStream<'_> {
    fn drop(&mut self) {
        self.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use std::sync::Mutex;

    #[test]
    fn run_is_busy_while_a_stream_holds_the_lease() {
        // Null native handles (both frees are NULL no-ops): the Busy check runs
        // under the lock before any native call.
        let mut session = DiarizeSession {
            ptr: std::ptr::null_mut(),
            model: Arc::new(ModelInner {
                ptr: std::ptr::null_mut(),
                compute_lock: Mutex::new(true),
            }),
            cancel: None,
        };
        let err = session
            .run(&[0.0; 160], &DiarizeOptions::default())
            .unwrap_err();
        let Error::Busy(msg) = err else {
            panic!("expected Busy, got {err:?}");
        };
        assert_eq!(
            msg,
            "a stream is active on this model; finish or drop it before diarize run()"
        );
        let err = session.stream(&DiarizeOptions::default()).unwrap_err();
        let Error::Busy(msg) = err else {
            panic!("expected Busy, got {err:?}");
        };
        assert_eq!(msg, BUSY_BEGIN);
    }
}
