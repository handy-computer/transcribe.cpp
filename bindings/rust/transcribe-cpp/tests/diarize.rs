//! DIARIZE role on Sortformer (TRANSCRIBE_SMOKE_SORTFORMER_MODEL) and whisper
//! (TRANSCRIBE_SMOKE_MODEL); the Busy path is covered in `src/diarize.rs`.

mod common;

use transcribe_cpp::sys::TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE as SFDR;
use transcribe_cpp::{
    Backend, CancelToken, DiarizeExtension, DiarizeOptions, DiarizeUpdate, Error, ExtSlot, Model,
    ModelOptions, Role, SortformerDiarizeOptions, SortformerPreset,
};

#[test]
fn sortformer_is_diarize_only() {
    let Some((model_path, _)) = common::smoke_sortformer_fixtures("sortformer_is_diarize_only")
    else {
        return;
    };
    let model = Model::load(&model_path).unwrap();
    let roles = model.roles();
    assert!(!roles.contains(Role::Asr) && roles.contains(Role::Diarize));
    let info = model.diarize_info().unwrap();
    assert_eq!((info.sample_rate, info.max_speakers), (16000, 4));
    assert!(info.supports_streaming);
    assert!(model.accepts_ext(ExtSlot::DiarizeRun, SFDR));
    assert!(!model.accepts_ext(ExtSlot::Run, SFDR));
    assert!(matches!(
        model.capabilities(),
        Err(Error::UnsupportedRole(_))
    ));
    assert!(matches!(model.session(), Err(Error::UnsupportedRole(_))));
}

#[test]
fn diarize_run_returns_turns_and_applies_preset() {
    let Some((model_path, pcm)) =
        common::smoke_sortformer_fixtures("diarize_run_returns_turns_and_applies_preset")
    else {
        return;
    };
    // Exact segments are pinned in C (tests/sortformer_diarize_unit.cpp); here
    // the binding only has to return well-formed turns and pass the preset on.
    let cpu = ModelOptions {
        backend: Backend::Cpu,
        ..Default::default()
    };
    let model = Model::load_with(&model_path, &cpu).unwrap();
    let max_speakers = model.diarize_info().unwrap().max_speakers;
    let mut diarize = model.diarize_session().unwrap();
    let rows = |turns: Vec<transcribe_cpp::SpeakerSegment>| -> Vec<_> {
        turns
            .iter()
            .map(|s| (s.t0_ms, s.t1_ms, s.speaker_id))
            .collect()
    };

    let default = rows(diarize.run(&pcm, &DiarizeOptions::default()).unwrap());
    assert!(!default.is_empty());
    for &(t0, t1, speaker) in &default {
        assert!(t0 < t1, "{t0} >= {t1}");
        assert!((1..=max_speakers).contains(&speaker), "speaker {speaker}");
    }
    assert!(diarize.timings().encode_ms > 0.0);

    let low_latency = DiarizeOptions {
        family: Some(DiarizeExtension::Sortformer(SortformerDiarizeOptions {
            preset: Some(SortformerPreset::LowLatency),
        })),
    };
    assert_ne!(rows(diarize.run(&pcm, &low_latency).unwrap()), default);
}

#[test]
fn diarize_session_rejects_bad_input_and_cancels() {
    let Some((model_path, pcm)) =
        common::smoke_sortformer_fixtures("diarize_session_rejects_bad_input_and_cancels")
    else {
        return;
    };
    // The session keeps its model alive after the last Model handle drops.
    let mut diarize = Model::load(&model_path).unwrap().diarize_session().unwrap();
    let opts = DiarizeOptions::default();
    for bad in [&[][..], &[f32::NAN; 16][..]] {
        let err = diarize.run(bad, &opts).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "{err:?}");
    }
    let token = CancelToken::new();
    diarize.set_cancel_token(&token);
    token.cancel();
    let err = diarize.run(&pcm, &opts).unwrap_err();
    assert!(matches!(err, Error::Aborted { .. }), "{err:?}");
    diarize.clear_cancel_token();
    assert!(!diarize.run(&pcm, &opts).unwrap().is_empty());
}

#[test]
fn asr_only_model_refuses_diarize() {
    let Some(model_path) = common::smoke_model() else {
        eprintln!("skip asr_only_model_refuses_diarize: smoke model absent");
        return;
    };
    let model = Model::load(&model_path).unwrap();
    let roles = model.roles();
    assert!(roles.contains(Role::Asr) && !roles.contains(Role::Diarize));
    assert!(matches!(
        model.diarize_info(),
        Err(Error::UnsupportedRole(_))
    ));
    assert!(matches!(
        model.diarize_session(),
        Err(Error::UnsupportedRole(_))
    ));
    assert!(!model.accepts_ext(ExtSlot::DiarizeRun, SFDR));
}

fn low_latency() -> DiarizeOptions {
    DiarizeOptions {
        family: Some(DiarizeExtension::Sortformer(SortformerDiarizeOptions {
            preset: Some(SortformerPreset::LowLatency),
        })),
    }
}

fn turns(segments: &[transcribe_cpp::SpeakerSegment]) -> Vec<(i64, i64, i32)> {
    segments
        .iter()
        .map(|s| (s.t0_ms, s.t1_ms, s.speaker_id))
        .collect()
}

#[test]
fn diarize_stream_equals_run() {
    let Some((model_path, pcm)) = common::smoke_sortformer_fixtures("diarize_stream_equals_run")
    else {
        return;
    };
    // Exact flush == run per preset and piece size is pinned in C; here the
    // binding round trip: pieces in, open turns only grow, the run's turns out.
    let cpu = ModelOptions {
        backend: Backend::Cpu,
        ..Default::default()
    };
    let model = Model::load_with(&model_path, &cpu).unwrap();
    let mut diarize = model.diarize_session().unwrap();
    let reference = turns(&diarize.run(&pcm, &low_latency()).unwrap());

    let mut stream = diarize.stream(&low_latency()).unwrap();
    let mut prev = DiarizeUpdate::default();
    for piece in pcm.chunks(2768) {
        let update = stream.feed(piece).unwrap();
        assert!(update.processed_ms >= prev.processed_ms);
        let now = turns(&update.segments);
        for (t0, t1, spk) in turns(&prev.segments) {
            if t1 == prev.processed_ms {
                assert!(now.iter().any(|&(a, b, s)| s == spk && a == t0 && b >= t1));
            } else {
                assert!(now.contains(&(t0, t1, spk)));
            }
        }
        prev = update;
    }
    assert_eq!(stream.feed(&[]).unwrap().processed_ms, prev.processed_ms);
    let last = stream.flush().unwrap();
    assert_eq!(turns(&last.segments), reference);
    assert_eq!(last.processed_ms, pcm.len() as i64 * 1000 / 16000);
    assert!(matches!(
        stream.feed(&pcm[..160]),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn diarize_stream_drop_keeps_result() {
    let Some((model_path, pcm)) =
        common::smoke_sortformer_fixtures("diarize_stream_drop_keeps_result")
    else {
        return;
    };
    let model = Model::load(&model_path).unwrap();
    let mut diarize = model.diarize_session().unwrap();
    let mut stream = diarize.stream(&low_latency()).unwrap();
    let update = stream.feed(&pcm[..5 * 16000]).unwrap();
    assert!(!update.segments.is_empty() && update.processed_ms > 0);
    assert!(matches!(
        stream.feed(&[f32::NAN; 16]),
        Err(Error::InvalidArgument(_))
    ));
    let same = stream.feed(&[]).unwrap(); // the NaN feed changed nothing
    assert_eq!(
        (turns(&same.segments), same.processed_ms),
        (turns(&update.segments), update.processed_ms)
    );
    drop(stream);
    let mut again = diarize.stream(&low_latency()).unwrap();
    assert_eq!(again.feed(&[]).unwrap().processed_ms, 0);
}
