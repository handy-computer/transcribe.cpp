# FLEURS test, 25 languages: NeMo oracle vs C++ (F32, Q8_0), explicit language and auto

- Reference (`REF`): stock NeMo 3.1.0 (`nvidia/nemotron-labs-unified-asr-0.6b` @ 023ce907), offline full
  context, batch 16, MPS; `target_lang=<code>` (`@exp`) or `target_lang=auto` (`@auto`). Produced by
  nlu-base (`REF-nemo31-stock-<lang|auto>.fleurs-<lang>.jsonl`).
- C++: `handy-computer/nemotron-labs-unified-asr-0.6b-gguf` (native-style GGUF), merged tree 205af375,
  Modal L4 CUDA, batch 1. `@exp` passes the manifest language; `@auto` passes no hint
  (`run.py --language auto`, the auto prompt slot 127).
- Full FLEURS test splits (google/fleurs, see `scripts/wer/languages.py` for the configs; es = es_419,
  pt = pt_br), scored by `scripts/wer/score.py` (WER, BasicTextNormalizer except en).
- `*`: the 95% paired bootstrap CI (1000 resamples over utterances) of C++ minus REF excludes zero;
  the flags column gives the delta and CI. Table produced by `scripts/wer/paired_compare.py`.

Reading: F32 matches NeMo within 0.04 in every language and mode. Q8_0 explicit stays within noise
(two flags, both lower WER than NeMo). Q8_0 auto flags bg/el/uk: the model drops whole utterances to
empty output in auto mode (NeMo too: bg 6, el 20, ru 10, uk 4 empty; F32 reproduces those counts
exactly), and Q8_0 shifts which utterances drop (bg 9, el 19, ru 7, uk 7). el in auto mode is 45.5% vs
29.1% explicit in NeMo as well (output often in Latin script): pass the language for Greek.

| lang | REF@exp | F32@exp | Q8_0@exp | REF@auto | F32@auto | Q8_0@auto | flags |
|---|---|---|---|---|---|---|---|
| bg | 11.60 | 11.59 | 11.56 | 13.52 | 13.53 | 14.08* | Q8_0@auto +0.56 [+0.05,+1.17] |
| cs | 11.60 | 11.60 | 11.66 | 11.73 | 11.73 | 11.79 |  |
| da | 17.86 | 17.86 | 17.75* | 18.25 | 18.26 | 18.24 | Q8_0@exp -0.11 [-0.22,-0.01] |
| de | 5.28 | 5.27 | 5.33 | 5.40 | 5.40 | 5.42 |  |
| el | 29.06 | 29.05 | 29.00 | 45.54 | 45.51 | 45.05* | Q8_0@auto -0.49 [-0.91,-0.11] |
| en | 4.74 | 4.74 | 4.73 | 4.84 | 4.84 | 4.89 |  |
| es | 3.42 | 3.42 | 3.38* | 3.49 | 3.49 | 3.45 | Q8_0@exp -0.04 [-0.08,-0.00] |
| et | 16.65 | 16.63 | 16.63 | 16.90 | 16.90 | 16.88 |  |
| fi | 12.48 | 12.49 | 12.53 | 13.00 | 12.99 | 12.91 |  |
| fr | 6.14 | 6.16 | 6.17 | 6.53 | 6.53 | 6.60 |  |
| hr | 10.50 | 10.48 | 10.43 | 10.64 | 10.62 | 10.62 |  |
| hu | 17.01 | 17.01 | 16.98 | 17.39 | 17.36 | 17.42 |  |
| it | 3.24 | 3.25 | 3.26 | 3.34 | 3.33 | 3.33 |  |
| lt | 19.87 | 19.89 | 19.90 | 20.57 | 20.56 | 20.56 |  |
| lv | 21.20 | 21.19 | 21.13 | 21.80 | 21.76 | 21.86 |  |
| mt | 18.23 | 18.23 | 18.19 | 18.50 | 18.49 | 18.48 |  |
| nl | 7.75 | 7.74 | 7.74 | 8.23 | 8.23 | 8.15 |  |
| pl | 7.26 | 7.26 | 7.28 | 7.40 | 7.39 | 7.37 |  |
| pt | 4.82 | 4.82 | 4.84 | 4.90 | 4.90 | 4.91 |  |
| ro | 10.64 | 10.64 | 10.65 | 11.16 | 11.16 | 11.14 |  |
| ru | 7.14 | 7.14 | 7.14 | 8.48 | 8.47 | 8.23 |  |
| sk | 9.75 | 9.76 | 9.74 | 9.85 | 9.87 | 9.84 |  |
| sl | 22.72 | 22.71 | 22.66 | 23.03 | 23.03 | 23.05 |  |
| sv | 15.05 | 15.06 | 15.09 | 15.36 | 15.36 | 15.36 |  |
| uk | 9.30 | 9.30 | 9.32 | 11.09 | 11.06 | 11.48* | Q8_0@auto +0.40 [+0.10,+0.82] |
| **mean** | 12.13 | 12.13 | 12.12 | 13.24 | 13.23 | 13.24 | |
