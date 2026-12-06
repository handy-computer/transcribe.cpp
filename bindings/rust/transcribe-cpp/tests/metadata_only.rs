//! `ModelOptions::metadata_only` on the toy fixtures the C++ build generates
//! under tests/fixtures/: the same introspection as a full load, from the
//! whole file and from its GGUF header alone, no backend, and no sessions.
//! The Sortformer check (DIARIZE role) needs TRANSCRIBE_SMOKE_SORTFORMER_MODEL.

mod common;

use std::path::{Path, PathBuf};

use transcribe_cpp::{Backend, Error, Model, ModelOptions, Role};

fn load(path: &Path, metadata_only: bool) -> transcribe_cpp::Result<Model> {
    let opts = ModelOptions {
        backend: Backend::Cpu,
        metadata_only,
        ..Default::default()
    };
    Model::load_with(path, &opts)
}

/// Where a GGUF's tensor data starts: the header (KVs + tensor infos) plus
/// its alignment padding. Walks the structure only.
fn gguf_data_offset(b: &[u8]) -> usize {
    let mut pos = 0usize;
    let mut take = |n: usize| {
        let s = &b[pos..pos + n];
        pos += n;
        s
    };
    fn u32_(s: &[u8]) -> u32 {
        u32::from_le_bytes(s.try_into().unwrap())
    }
    fn u64_(s: &[u8]) -> u64 {
        u64::from_le_bytes(s.try_into().unwrap())
    }
    // Fixed sizes of the scalar gguf_type values; 8 = string, 9 = array.
    fn size_of(kind: u32) -> usize {
        match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => panic!("unexpected gguf type {kind}"),
        }
    }
    assert_eq!(take(4), b"GGUF");
    let _version = u32_(take(4));
    let n_tensors = u64_(take(8));
    let n_kv = u64_(take(8));
    let mut alignment = 32usize;
    for _ in 0..n_kv {
        let key_len = u64_(take(8)) as usize;
        let key = take(key_len).to_vec();
        let kind = u32_(take(4));
        match kind {
            8 => {
                let n = u64_(take(8)) as usize;
                take(n);
            }
            9 => {
                let inner = u32_(take(4));
                let count = u64_(take(8)) as usize;
                for _ in 0..count {
                    if inner == 8 {
                        let n = u64_(take(8)) as usize;
                        take(n);
                    } else {
                        take(size_of(inner));
                    }
                }
            }
            _ => {
                let v = take(size_of(kind));
                if key == b"general.alignment" && kind == 4 {
                    alignment = u32_(v) as usize;
                }
            }
        }
    }
    for _ in 0..n_tensors {
        let name_len = u64_(take(8)) as usize;
        take(name_len);
        let n_dims = u32_(take(4)) as usize;
        take(8 * n_dims + 4 + 8);
    }
    pos.div_ceil(alignment) * alignment
}

/// The fixture cut at the start of its tensor data, in a temp file.
fn header_only(src: &Path, stem: &str) -> PathBuf {
    let bytes = std::fs::read(src).unwrap();
    let end = gguf_data_offset(&bytes);
    assert!(end < bytes.len());
    let dst = std::env::temp_dir().join(format!(
        "transcribe_rs_metadata_only_{stem}_{}.gguf",
        std::process::id()
    ));
    std::fs::write(&dst, &bytes[..end]).unwrap();
    dst
}

#[test]
fn asr_caps_match_full_load() {
    let Some(path) = common::toy_fixture("arch_qwen3_asr_minimal.gguf", "asr_caps_match_full_load")
    else {
        return;
    };
    let full = load(&path, false).unwrap();
    assert!(!full.backend().is_empty());
    let want = (
        full.arch(),
        full.variant(),
        full.roles(),
        full.capabilities().unwrap(),
    );

    let header = header_only(&path, "qwen3_asr");
    for p in [path.as_path(), header.as_path()] {
        let meta = load(p, true).unwrap();
        let got = (
            meta.arch(),
            meta.variant(),
            meta.roles(),
            meta.capabilities().unwrap(),
        );
        assert_eq!(got, want);
        assert!(meta.backend().is_empty());
        let e = meta.session().unwrap_err();
        assert!(matches!(e, Error::InvalidArgument(_)), "{e:?}");
    }
    // A full load needs the tensor data the header-only file lacks.
    assert!(load(&header, false).is_err());
    let _ = std::fs::remove_file(header);
}

#[test]
fn role_info_matches_full_load() {
    let (Some(vad), Some(langid)) = (
        common::vad_toy_model("role_info_matches_full_load"),
        common::langid_toy_model("role_info_matches_full_load"),
    ) else {
        return;
    };

    let full = load(&vad, false).unwrap();
    let header = header_only(&vad, "silero_vad");
    let meta = load(&header, true).unwrap();
    let _ = std::fs::remove_file(&header);
    assert!(meta.roles().contains(Role::Vad));
    assert_eq!(meta.vad_info().unwrap(), full.vad_info().unwrap());
    let e = meta.vad_session().unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e:?}");

    let full = load(&langid, false).unwrap();
    let meta = load(&langid, true).unwrap();
    assert_eq!(meta.langid_info().unwrap(), full.langid_info().unwrap());
    let e = meta.langid_session().unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e:?}");
}

#[test]
fn diarize_info_matches_full_load() {
    let Some((path, _pcm)) = common::smoke_sortformer_fixtures("diarize_info_matches_full_load")
    else {
        return;
    };
    let full = load(&path, false).unwrap();
    let header = header_only(&path, "sortformer");
    let meta = load(&header, true).unwrap();
    let _ = std::fs::remove_file(&header);
    assert!(meta.roles().contains(Role::Diarize));
    let info = meta.diarize_info().unwrap();
    assert_eq!(info, full.diarize_info().unwrap());
    assert!(info.supports_streaming);
    // No diarize session, so no diarize stream either.
    let e = meta.diarize_session().unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e:?}");
}
