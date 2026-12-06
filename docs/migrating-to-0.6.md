# Migrating to transcribe.cpp 0.6

Version 0.6 adds metadata-only model loads and diarize streaming
(`docs/diarize.md`). Nothing is removed. Rebuild native consumers against the
0.6 headers and upgrade each language package and native provider together:
the public ABI hash changed.

## New: metadata-only loads

`transcribe_model_load_params::metadata_only` loads a model from its GGUF
header alone: no tensor data is read, no backend is opened and no weight
memory is allocated. The model answers every introspection call
(`transcribe_model_get_capabilities` including `max_audio_ms`, roles,
features, the arch / variant / meta strings, tokenize, and the langid / turn /
vad / diarize info queries) exactly as a full load would, and a GGUF cut at
the start of its tensor data loads too, so a catalog or model picker can read
a model's limits from a range-fetched header before downloading it
(`docs/input-limits.md`). A whisper.cpp or Silero `.bin` has no separate
header: it must be complete, and its tensor table is still checked. A session
init for a role the model serves (including `transcribe_open`) returns
`TRANSCRIBE_ERR_INVALID_ARG`; one for a role it does not serve returns
`TRANSCRIBE_ERR_UNSUPPORTED_ROLE` as usual. `transcribe_model_backend()` is
`""` and `transcribe_model_device()` NULL.

| Binding | Option |
| --- | --- |
| C | `params.metadata_only = true` |
| Python | `Model(path, metadata_only=True)` |
| Rust | `ModelOptions { metadata_only: true, ..Default::default() }` |
| Swift | `ModelOptions(metadataOnly: true)` |
| TypeScript | `TranscribeModel.load(path, { metadataOnly: true })` |

### ABI note: the field reuses padding

`metadata_only` sits in a byte that was padding after `no_mmap`, so
`sizeof(struct transcribe_model_load_params)` and the `struct_size` that
`transcribe_model_load_params_init` stamps are unchanged. A struct prepared
with `transcribe_model_load_params_init` (the header's rule for every params
struct) reads `false`. A struct filled by hand must be zeroed first: stray
padding from 0.5 code that skipped the init function can now read as
`metadata_only = true`. A caller whose `struct_size` ends before the field
always gets a full load.

### Rust: `ModelOptions` gained a field

`transcribe_cpp::ModelOptions` has a new public field, `metadata_only`. A
struct literal that names every field no longer compiles; write the fields
you set and finish with `..Default::default()`, as the crate's examples do:

```rust
let opts = ModelOptions { backend: Backend::Cpu, ..Default::default() };
```

The Python, Swift and TypeScript options are additive (keyword argument,
defaulted initializer parameter, optional property).

## MOSS now reports its input limit

`moss` used to report `transcribe_capabilities::max_audio_ms == 0` ("no
practical limit") although `transcribe_run` rejects input whose prompt does
not fit its 131072-token decoder context. It now reports that bound (about
2.7 h, 9845840 ms for the published `moss-transcribe-diarize` GGUFs), and
`transcribe_session_get_limits` agrees with it at the default `n_ctx`. Code
that treated `0` as "unbounded" for MOSS should read the new value; the run
behavior is unchanged.

## Diarize streaming

Sortformer can now diarize live audio: `transcribe_diarize_stream_begin` /
`_feed` / `_flush` / `_reset` and `transcribe_diarize_get_result`, with
`transcribe_diarize_info::supports_streaming` to check for it. It is new API,
so nothing migrates; see `docs/diarize.md`.
