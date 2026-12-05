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

// The exact CPU flush == run checks (every preset, 1-sample to whole-file
// pieces) are in tests/sortformer_diarize_unit.cpp; these check the binding
// round trip on the cheap high_latency preset (one mid-stream chunk here).
fn preset(p: SortformerPreset) -> DiarizeOptions {
    DiarizeOptions {
        family: Some(DiarizeExtension::Sortformer(SortformerDiarizeOptions {
            preset: Some(p),
        })),
    }
}

fn turns(segments: &[transcribe_cpp::SpeakerSegment]) -> Vec<(i64, i64, i32)> {
    segments
        .iter()
        .map(|s| (s.t0_ms, s.t1_ms, s.speaker_id))
        .collect()
}

fn cpu_model(path: &std::path::Path) -> Model {
    let cpu = ModelOptions {
        backend: Backend::Cpu,
        ..Default::default()
    };
    Model::load_with(path, &cpu).unwrap()
}

fn assert_invalid<T: std::fmt::Debug>(r: transcribe_cpp::Result<T>) {
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
}

#[test]
fn diarize_stream_equals_run() {
    let Some((model_path, pcm)) = common::smoke_sortformer_fixtures("diarize_stream_equals_run")
    else {
        return;
    };
    let model = cpu_model(&model_path);
    let high = preset(SortformerPreset::HighLatency);
    let mut diarize = model.diarize_session().unwrap();
    let reference = turns(&diarize.run(&pcm, &high).unwrap());

    let mut stream = diarize.stream(&high).unwrap();
    let mut prev = DiarizeUpdate::default();
    // Empty, 1-sample, odd and regular pieces.
    let sizes = [0usize, 1, 2768, 4097, 0, 1, 16000];
    let (mut pos, mut i) = (0, 0);
    while pos < pcm.len() {
        let end = (pos + sizes[i % sizes.len()]).min(pcm.len());
        let update = stream.feed(&pcm[pos..end]).unwrap();
        (pos, i) = (end, i + 1);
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
    assert!(prev.processed_ms > 0);
    let last = stream.flush().unwrap();
    assert_eq!(turns(&last.segments), reference);
    assert_eq!(last.processed_ms, pcm.len() as i64 * 1000 / 16000);
    assert_invalid(stream.feed(&pcm[..160]));
    assert_invalid(stream.flush());
}

#[test]
fn diarize_stream_survives_rejected_input() {
    let Some((model_path, pcm)) =
        common::smoke_sortformer_fixtures("diarize_stream_survives_rejected_input")
    else {
        return;
    };
    let model = cpu_model(&model_path);
    let high = preset(SortformerPreset::HighLatency);
    let mut diarize = model.diarize_session().unwrap();
    let reference = turns(&diarize.run(&pcm, &high).unwrap());
    let mut stream = diarize.stream(&high).unwrap();
    let half = pcm.len() / 2;
    let update = stream.feed(&pcm[..half]).unwrap();
    assert_invalid(stream.feed(&[f32::NAN; 16]));
    assert_invalid(stream.feed(&[f32::INFINITY; 16]));
    assert_eq!(stream.feed(&[]).unwrap().processed_ms, update.processed_ms);
    stream.feed(&pcm[half..]).unwrap();
    assert_eq!(turns(&stream.flush().unwrap().segments), reference);
}

#[test]
fn diarize_stream_abort_and_drop_end_it() {
    let Some((model_path, pcm)) =
        common::smoke_sortformer_fixtures("diarize_stream_abort_and_drop_end_it")
    else {
        return;
    };
    let model = cpu_model(&model_path);
    let high = preset(SortformerPreset::HighLatency);
    let mut diarize = model.diarize_session().unwrap();
    let token = CancelToken::new();
    diarize.set_cancel_token(&token);
    {
        let mut stream = diarize.stream(&high).unwrap();
        stream.feed(&pcm[..16000]).unwrap();
        token.cancel();
        let err = stream.feed(&pcm[16000..32000]).unwrap_err();
        assert!(matches!(err, Error::Aborted { .. }), "{err:?}");
        assert_invalid(stream.feed(&pcm[..160]));
        assert_invalid(stream.flush());
    }
    diarize.clear_cancel_token();

    // Drop ends the stream; a new one starts from zero.
    let mut stream = diarize.stream(&high).unwrap();
    assert!(stream.feed(&pcm).unwrap().processed_ms > 0);
    drop(stream);
    let mut again = diarize.stream(&high).unwrap();
    assert_eq!(again.feed(&[]).unwrap().processed_ms, 0);
}
