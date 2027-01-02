# Bench and smoke-test samples

Audio here is fixture, not test data: a published xRT figure is tied to the
exact file that produced it, so a clip named in `catalog/_benchmark_profiles.json`
must never be regenerated, re-encoded, or swapped for a different take. Add a
new file under a new name instead.

All files are 16 kHz mono 16-bit PCM WAV, the only format the CLI accepts.

## Per-language bench clips (FLEURS)

Pulled from the FLEURS test split already on disk under `samples/wer/`, two per
language: a short clip at the same 11 s as `jfk.wav`, and the longest available
utterance, to stand in for `dots.wav`. A single-language fine-tune decodes
English out of distribution and can loop until its position cap, so these exist
to give those variants a benchmark that measures transcription rather than a
repetition loop.

Source: [google/fleurs](https://huggingface.co/datasets/google/fleurs), test
split, licensed **CC-BY-4.0**. The FLEURS utterance id is the original filename
and is recorded here so each clip can be traced back.

| file | duration | config | FLEURS utterance id |
| --- | ---: | --- | --- |
| `ar-short.wav` | 11.00 s | `ar_eg` | 13811922940508003061 |
| `ar-long.wav` | 25.74 s | `ar_eg` | 12943222207631713208 |
| `ja-short.wav` | 10.98 s | `ja_jp` | 8296538110626558656 |
| `ja-long.wav` | 28.20 s | `ja_jp` | 9518252661993015549 |
| `ko-short.wav` | 10.98 s | `ko_kr` | 11859537746411417197 |
| `ko-long.wav` | 25.80 s | `ko_kr` | 15152963524414515048 |
| `ru-short.wav` | 10.98 s | `ru_ru` | 2668014690611039917 |
| `ru-long.wav` | 33.84 s | `ru_ru` | 10388523902227354213 |
| `ru-long-padded.wav` | 33.91 s | `ru_ru` | derived from `ru-long.wav` (10388523902227354213) + 1120 silent samples |
| `uk-short.wav` | 10.98 s | `uk_ua` | 7177130321767122387 |
| `uk-long.wav` | 28.92 s | `uk_ua` | 12340201221281017924 |
| `vi-short.wav` | 10.98 s | `vi_vn` | 9897090359729012443 |
| `vi-long.wav` | 25.10 s | `vi_vn` | 16802725889904809484 |
| `zh-short.wav` | 11.00 s | `cmn_hans_cn` | 17639585860488007329 |
| `zh-long.wav` | 31.12 s | `cmn_hans_cn` | 5655534691025010514 |

Regenerate the source pool, not the clips themselves, with
`uv run scripts/wer/ingest.py fleurs <lang>`.

## tinyasr reference clips (FLEURS)

Golden-manifest cases for `tinyasr-hu-fi-et` (`tests/golden/tinyasr/`). Rule:
the first utterance of 9-11 s, in `samples/wer/fleurs-<lang>.manifest.jsonl`
order, copied byte-for-byte (16 kHz mono PCM16 as `ingest.py` wrote it).

Source: [google/fleurs](https://huggingface.co/datasets/google/fleurs), test
split, licensed **CC-BY-4.0**.

| file | duration | config | FLEURS utterance id |
| --- | ---: | --- | --- |
| `hu-short.wav` | 10.14 s | `hu_hu` | 1002334602329362802 |
| `fi-short.wav` | 9.60 s | `fi_fi` | 10443399549998330739 |
| `et-short.wav` | 9.24 s | `et_ee` | 10055942360523460029 |

## Language ID clips (FLEURS)

Fixtures for the ecapa_tdnn (LANGID) family, carried over byte-for-byte from
langid.cpp (`handy-computer/langid.cpp@96af3a5`, `scripts/make_samples_fleurs.py`).
Rule for the eight
`fleurs-<code>` clips: the first test-split utterance of 4-12 s, in parquet
order, that the SpeechBrain reference (`speechbrain/lang-id-voxlingua107-ecapa`
@ `0253049a`) classifies as the expected VoxLingua107 code. They back
`tests/golden/ecapa_tdnn/`, `transcribe_ecapa_tdnn_real_smoke` and
`transcribe_cli_langid_smoke`.

Source: [google/fleurs](https://huggingface.co/datasets/google/fleurs), test
split, licensed **CC-BY-4.0**.

| file | duration | config | FLEURS id |
| --- | ---: | --- | --- |
| `fleurs-en.wav` | 10.56 s | `en_us` | 1904 |
| `fleurs-de.wav` | 11.16 s | `de_de` | 1738 |
| `fleurs-fr.wav` | 10.20 s | `fr_fr` | 1987 |
| `fleurs-es.wav` | 9.72 s | `es_419` | 1764 |
| `fleurs-ja.wav` | 10.44 s | `ja_jp` | 1828 |
| `fleurs-zh.wav` | 10.38 s | `cmn_hans_cn` | 1906 |
| `fleurs-ru.wav` | 7.92 s | `ru_ru` | 1917 |
| `fleurs-id.wav` | 8.58 s | `id_id` | 1909 |

## Turn detection clips (Smart Turn v3.2 test set)

Fixtures for the smart_turn (TURN) family's golden manifest
(`tests/golden/smart_turn/`). Human (non-synthetic) English recordings from
the v3.2 test set, written byte-for-byte from the 16-bit FLAC to 16-bit WAV.
`label` is the dataset's `endpoint_bool`. Picked from shard
`data/train-00000-of-00010.parquet` for a complete / incomplete pair shorter
than 8 s (left padding), an incomplete one longer than 8 s (crop) and one the
reference scores mid-range (p 0.27).

Source: [pipecat-ai/smart-turn-data-v3.2-test](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test)
@ `dfc17924`, licensed **CC-BY-4.0**.

| file | duration | dataset | label | id |
| --- | ---: | --- | --- | --- |
| `turn-complete-en.wav` | 3.64 s | `human_5` | complete | 04e498ae-93e5-4225-8908-68192e741a8b |
| `turn-incomplete-en.wav` | 6.10 s | `human_5` | incomplete | 05ecd804-d938-454e-80a9-9a607b6e5ef7 |
| `turn-incomplete-en-long.wav` | 11.97 s | `liva_1` | incomplete | 0d9b7d86-2b05-4638-81bd-cf0cc8558f5d |
| `turn-uncertain-en.wav` | 5.51 s | `human_convcollector_1` | incomplete | 0d5b073c-5acf-4934-9c68-bba53b9462e1 |

## SAVA clips

| file | duration | source |
| --- | ---: | --- |
| `sava-speech.wav` | 22.94 s | Inworld SAVA's golden fixture, byte-for-byte (`inworld-ai/sava@v1.0.0`, `tests/fixtures/speech.wav`): a speech clip provided by Inworld (Apache-2.0) mixed into a public-domain street recording ([aporee_40228_45942](https://archive.org/details/aporee_40228_45942)). Backs `tests/golden/sava/`. |
| `silence.wav` | 8.01 s | 128,160 zero samples (digital silence, partial last 640-sample frame), generated. |

## Everything else

These predate this file and arrived inside unrelated commits, so their source
and licence were never recorded. Treat the provenance column as a known gap to
resolve, not as a statement that the files are unencumbered.

| file | duration | first appeared in | source |
| --- | ---: | --- | --- |
| `jfk.wav` | 11.0 s | `785fe3e3` working parakeet impl | unrecorded |
| `dots.wav` | 35.3 s | `785fe3e3` working parakeet impl | unrecorded |
| `dots-full.wav` | 305.9 s | `f3d68a6b` add more reference audio | unrecorded |
| `german.wav` | 29.3 s | `d46b961d` init cohere support | unrecorded |
| `ja.wav` | 7.2 s | `3a8aa207` basic working sensevoice | unrecorded |
| `ko.wav` | 4.6 s | `3a8aa207` basic working sensevoice | unrecorded |
| `zh.wav` | 5.6 s | `3a8aa207` basic working sensevoice | unrecorded |
| `yue.wav` | 5.2 s | `3a8aa207` basic working sensevoice | unrecorded |
| `ru.wav` | 2.2 s | `c6a93377` working gigaam | unrecorded |
| `death.wav`, `love-loss.wav`, `whole-earth.wav`, `jobs-silence.wav`, `noise.wav` | 15 s - 233 s | `f3d68a6b` add more reference audio | unrecorded |
| `product-names.wav` | 56.1 s | `060e7afa` finish up parity with whisper | unrecorded |
| `cj-swimming-drop.wav` | 70.1 s | `98715301` add iOS example (#36) | unrecorded |
| `multitalker-2spk-mix.wav`, `sortformer-2spk-mix.wav`, `diar/` | various | diarization fixtures | unrecorded |

The bare `ja.wav`, `ko.wav`, `zh.wav`, `yue.wav` and `ru.wav` clips are
referenced by family-doc smoke tests and by gigaam's profile override; they stay
where they are. The `-short` / `-long` pairs above are the bench fixtures.

## Generated diarization fixtures

| file | duration | generator | sources |
| --- | ---: | --- | --- |
| `nemotron3-diar-8spk-mix.wav` | 92.0 s | `scripts/gen_nemotron3_diar_oracle_audio.py` (deterministic; RTTM in `tests/golden/nemotron3_diar/`) | `jfk.wav`, `product-names.wav` (provenance unrecorded, see above) and the FLEURS clips `zh-long`, `ru-long`, `ja-long`, `ko-long`, `vi-long`, `ar-long` (CC-BY-4.0, ids in the table above), each trimmed of leading/trailing silence and laid on an authored 8-speaker timeline |
| `nemotron3-diar-8spk-mix-trunc.wav` | 91.337 s | `scripts/gen_nemotron3_diar_oracle_audio.py` (first 1,461,392 samples of the mix above) | same as `nemotron3-diar-8spk-mix.wav`; a non-hop-aligned length (9133 mel frames) that exercises floor(n/160) framing and the partial final chunk |
