//! tinyasr-oracle: the tinyasr family's reference driver (transcribe.cpp Stage 2).
//!
//! Runs the pinned dkaraush/tinyasr runtime through its `oracle` module (scripts/envs/tinyasr/oracle.patch) and prints
//! JSON. Set TINYASR_KERNEL=f32 for the runtime's exact path (scripts/lib/tinyasr_oracle.py does).
//!
//!   tinyasr-oracle info    --model M.tzf
//!   tinyasr-oracle offline --model M.tzf --audio A.wav --lang en [--beam 4] [--phrases-file F] [--score S] [--dump DIR]
//!   tinyasr-oracle stream  --model M.tzf --audio A.wav --lang en [--push SAMPLES] [--dump DIR]
//!   tinyasr-oracle head    --model M.tzf --audio A.wav --lang en
//!   tinyasr-oracle phrases --model M.tzf --lang en --phrases-file F
//!   tinyasr-oracle batch   --model M.tzf --list L.jsonl --lang en [--beam 4]   (one JSON line per {"id","audio"} line)
//!
//! Audio: 16 kHz mono WAV, PCM16 (scaled by 1/32768, as soundfile reads it) or IEEE float32.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use tinyasr::oracle::{Oracle, Out, begin, end};

fn die(msg: &str) -> ! {
    eprintln!("tinyasr-oracle: {msg}");
    std::process::exit(2)
}

fn read_wav(path: &Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| die(&format!("{}: {e}", path.display())));
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        die(&format!("{}: not a RIFF/WAVE file", path.display()));
    }
    let (mut fmt, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut o = 12;
    while o + 8 <= b.len() {
        let id = &b[o..o + 4];
        let len = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()) as usize;
        let body = &b[o + 8..(o + 8 + len).min(b.len())];
        if id == b"fmt " {
            fmt = u16::from_le_bytes(body[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
            if fmt == 0xFFFE && body.len() >= 26 {
                fmt = u16::from_le_bytes(body[24..26].try_into().unwrap());
            }
        } else if id == b"data" {
            if channels != 1 || rate != 16000 {
                die(&format!("{}: need 16 kHz mono, got {channels} ch at {rate} Hz", path.display()));
            }
            return match (fmt, bits) {
                (1, 16) => body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
                (3, 32) => body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                _ => die(&format!("{}: unsupported WAV format {fmt}/{bits} bit", path.display())),
            };
        }
        o += 8 + len + (len & 1);
    }
    die(&format!("{}: no data chunk", path.display()))
}

fn out_json(o: &Out) -> Value {
    json!({
        "text": o.text,
        "tokens": o.tokens.iter().map(|t| t.id).collect::<Vec<_>>(),
        "token_frames": o.tokens.iter().map(|t| t.frame).collect::<Vec<_>>(),
        "token_logp": o.tokens.iter().map(|t| t.logp).collect::<Vec<_>>(),
        "words": o.words.iter().map(|w| json!({"text": w.text, "start": w.start, "end": w.end, "join": w.join})).collect::<Vec<_>>(),
    })
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first().cloned() else { die("usage: tinyasr-oracle <info|offline|stream|head|phrases|batch> ...") };
    let mut a: HashMap<String, String> = HashMap::new();
    let mut i = 1;
    while i < argv.len() {
        let k = argv[i].strip_prefix("--").unwrap_or_else(|| die(&format!("unexpected argument {}", argv[i])));
        let v = argv.get(i + 1).cloned().unwrap_or_else(|| die(&format!("--{k} needs a value")));
        a.insert(k.to_string(), v);
        i += 2;
    }
    let get = |k: &str| a.get(k).cloned();
    let req = |k: &str| a.get(k).cloned().unwrap_or_else(|| die(&format!("--{k} is required")));
    let num = |k: &str, d: usize| a.get(k).map_or(d, |v| v.parse().unwrap_or_else(|_| die(&format!("--{k}: not a number"))));

    let model_path = req("model");
    let bytes = std::fs::read(&model_path).unwrap_or_else(|e| die(&format!("{model_path}: {e}")));
    let m = Oracle::load(&bytes).unwrap_or_else(|e| die(&format!("{model_path}: {e}")));
    let kernel = std::env::var("TINYASR_KERNEL").unwrap_or_default();
    let lang = || m.lang(&req("lang")).unwrap_or_else(|e| die(&e));
    let phrases: Vec<String> = get("phrases-file")
        .map(|f| std::fs::read_to_string(&f).unwrap_or_else(|e| die(&format!("{f}: {e}"))))
        .map(|s| s.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect())
        .unwrap_or_default();
    let prefs: Vec<&str> = phrases.iter().map(String::as_str).collect();
    let score: f32 = get("score").map_or(0.0, |s| s.parse().unwrap_or_else(|_| die("--score: not a number")));
    let dump: Option<PathBuf> = get("dump").map(PathBuf::from);
    let joint_max = num("joint-max", 16);

    let stdout = std::io::stdout();
    let mut w = stdout.lock();
    match cmd.as_str() {
        "info" => {
            let langs = m.langs();
            let allowed: Vec<usize> = (0..langs.len()).map(|k| m.allowed_ids(k).len()).collect();
            let v = json!({"langs": langs, "allowed_ids_len": allowed, "vocab": m.pieces().len(), "chunk": m.chunk(),
                           "left": m.left(), "has_head": m.has_head(), "kernel": kernel});
            writeln!(w, "{v}").unwrap();
        }
        "offline" => {
            let l = lang();
            let audio = read_wav(Path::new(&req("audio")));
            begin(dump.as_deref(), joint_max);
            let o = m.offline(&audio, l, num("beam", 4), &prefs, score);
            end();
            let mut v = out_json(&o);
            v["lang"] = json!(m.langs()[l]);
            v["beam"] = json!(num("beam", 4));
            v["n_samples"] = json!(audio.len());
            v["kernel"] = json!(kernel);
            if !prefs.is_empty() {
                v["phrases"] = json!(prefs);
                v["phrase_seqs"] = json!(m.phrase_seqs(l, &prefs));
                v["score"] = json!(score);
            }
            writeln!(w, "{v}").unwrap();
        }
        "stream" => {
            let l = lang();
            let audio = read_wav(Path::new(&req("audio")));
            let push = num("push", 2 * m.chunk() * 160);
            let (o, enc) = m.stream(&audio, l, push);
            let mut v = out_json(&o);
            if let Some(d) = &dump {
                std::fs::create_dir_all(d).unwrap();
                let mut b = Vec::with_capacity(enc.len() * 4);
                enc.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
                std::fs::write(d.join("stream.enc.out.f32"), b).unwrap();
                v["stream_enc_values"] = json!(enc.len());
            }
            v["lang"] = json!(m.langs()[l]);
            v["push"] = json!(push);
            v["chunk"] = json!(m.chunk());
            v["left"] = json!(m.left());
            v["n_samples"] = json!(audio.len());
            v["kernel"] = json!(kernel);
            writeln!(w, "{v}").unwrap();
        }
        "head" => {
            let l = lang();
            let audio = read_wav(Path::new(&req("audio")));
            let (o, p) = m.head(&audio, l);
            let mut v = out_json(&o);
            v["p"] = json!(p);
            v["lang"] = json!(m.langs()[l]);
            v["n_samples"] = json!(audio.len());
            v["kernel"] = json!(kernel);
            writeln!(w, "{v}").unwrap();
        }
        "phrases" => {
            let l = lang();
            writeln!(w, "{}", json!({"lang": m.langs()[l], "phrases": prefs, "phrase_seqs": m.phrase_seqs(l, &prefs)})).unwrap();
        }
        "batch" => {
            let l = lang();
            let beam = num("beam", 4);
            let list = req("list");
            let f = std::fs::File::open(&list).unwrap_or_else(|e| die(&format!("{list}: {e}")));
            for line in std::io::BufReader::new(f).lines() {
                let line = line.unwrap();
                if line.trim().is_empty() {
                    continue;
                }
                let e: Value = serde_json::from_str(&line).unwrap_or_else(|e| die(&format!("{list}: {e}")));
                let id = e["id"].as_str().unwrap_or_default().to_string();
                let t0 = std::time::Instant::now();
                let audio = read_wav(Path::new(e["audio"].as_str().unwrap_or_default()));
                let o = m.offline(&audio, l, beam, &prefs, score);
                let mut v = out_json(&o);
                v["id"] = json!(id);
                v["ms"] = json!(t0.elapsed().as_secs_f64() * 1000.0);
                writeln!(w, "{v}").unwrap();
                w.flush().unwrap();
            }
        }
        _ => die(&format!("unknown command {cmd}")),
    }
}
