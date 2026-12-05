//! diarize-stream — push a recording through a live diarization stream in
//! small pieces, print the turns as they grow, and check the final turns
//! against a whole-file run.
//!
//!     cargo run --example diarize-stream -- [sortformer.gguf] [audio.wav] [piece_ms]
//!
//! A turn whose end equals `processed_ms` is still in progress ("open"); every
//! other turn is final. Uses the low-latency preset (about 1 s behind the
//! audio). Skips cleanly when the model is absent.

#[path = "common/mod.rs"]
mod common;

use transcribe_cpp::{
    DiarizeExtension, DiarizeOptions, Model, SortformerDiarizeOptions, SortformerPreset,
    SpeakerSegment,
};

fn turns(segments: &[SpeakerSegment]) -> Vec<(i64, i64, i32)> {
    segments
        .iter()
        .map(|s| (s.t0_ms, s.t1_ms, s.speaker_id))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_arg = args.next();
    let audio_arg = args.next();
    let piece_ms: usize = args.next().map_or(Ok(100), |s| s.parse())?;
    let audio_path = audio_arg.map_or_else(
        || common::repo_root().join("samples/sortformer-2spk-mix.wav"),
        std::path::PathBuf::from,
    );
    let Some(model_path) = common::sortformer_model_path(model_arg.as_deref()) else {
        eprintln!(
            "skip diarize-stream: sortformer model not found \
             (set TRANSCRIBE_SMOKE_SORTFORMER_MODEL)"
        );
        return Ok(());
    };
    let pcm = common::load_wav(&audio_path);

    let model = Model::load(&model_path)?;
    if !model.diarize_info()?.supports_streaming {
        eprintln!("{} cannot stream", model.arch());
        return Ok(());
    }
    let options = DiarizeOptions {
        family: Some(DiarizeExtension::Sortformer(SortformerDiarizeOptions {
            preset: Some(SortformerPreset::LowLatency),
        })),
    };
    let mut session = model.diarize_session()?;

    let mut stream = session.stream(&options)?;
    let mut shown = Vec::new();
    for piece in pcm.chunks(piece_ms.max(1) * 16) {
        let update = stream.feed(piece)?;
        let now = turns(&update.segments);
        if now != shown {
            println!("processed {:.2} s", update.processed_ms as f64 / 1000.0);
            for &(t0, t1, spk) in &now {
                let open = if t1 == update.processed_ms {
                    " open"
                } else {
                    ""
                };
                println!(
                    "  [{:7.2} -> {:7.2}] S{spk}{open}",
                    t0 as f64 / 1000.0,
                    t1 as f64 / 1000.0
                );
            }
            shown = now;
        }
    }
    let streamed = turns(&stream.flush()?.segments);
    drop(stream);

    let ran = turns(&session.run(&pcm, &options)?);
    println!(
        "final: {} turns; stream == run: {}",
        streamed.len(),
        streamed == ran
    );
    if streamed != ran {
        return Err("streamed turns differ from the run".into());
    }
    Ok(())
}
