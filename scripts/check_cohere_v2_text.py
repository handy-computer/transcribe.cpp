#!/usr/bin/env python3
"""
check_cohere_v2_text.py - parity of the cohere_v2 C++ text processing
(src/arch/cohere_v2/text.cpp, through the tests/cohere_v2_text_check driver)
with the REAL reference: HF tokenizers on the checkpoint's tokenizer.json and
the Transformers reference processor (processing_cohere_asr_v2).

    uv run --project scripts/envs/cohere_v2 --with pyarrow \\
        python scripts/check_cohere_v2_text.py --driver <cohere_v2_text_check>

(pyarrow only reads the FLEURS parquet files of the local HF cache; without it
FLEURS is skipped with a warning.)

Corpus: every text and word of the oracle dumps (build/validate/cohere_v2/
<variant>/*/ref/{transcript,alignment}.json), the checkpoint's
parity/samples.json (references, transcripts, NeMo transcripts, words), the
reference WER hypotheses and references (reports/wer/<variant>-REF*.jsonl),
FLEURS test transcriptions found in the local HF cache (read only, never
downloaded), every vocabulary piece decoded, random piece concatenations,
hand-written edge cases, and random strings built to stress the charsmap
(its keys enumerated from the darts-clone trie), grapheme clusters and NFKC.

Checks (100% equality required; the script exits 1 on any mismatch):
  enc     TextProcessor::encode        == tokenizers.Tokenizer.encode(t, add_special_tokens=False).ids
                                          (and == processor.tokenizer.tokenize -> ids)
  norm    TextProcessor::normalize     == tokenizer.normalizer.normalize_str
  dec     TextProcessor::decode        == processor.decode(ids, skip_special_tokens=True)
  t2s     TextProcessor::tokens_to_string == tokenizer.convert_tokens_to_string(pieces)
  ctc     normalize_ctc_text           == _normalize_ctc_text (keep_spaces x language)
  map     map_to_ctc_labels            == processor._map_to_ctc_labels(text, language, vocab)
  cjs     is_chinese_or_japanese_script == _is_chinese_or_japanese_script
  strip   py_strip                     == str.strip
  nfkc    detail::nfkc                 == unicodedata.normalize("NFKC")
  fold    detail::casefold             == str.casefold
  graph   detail::grapheme_boundaries  == GraphemeBreakTest-17.0.0.txt (the rules of the
                                          unicode-segmentation version tokenizers links)
  special TextProcessor::is_special    == id in tokenizer.all_special_ids (== the added tokens)
plus informational: graph vs the `regex` module's \\X, and the encode time of a
~600-token transcript.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VARIANT = "cohere-transcribe-2.0-nano"
LANGS_ALL = ["en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ko", "vi", "zh", "ja", "auto"]
LANGS_CORE = ["en", "zh", "ja", "auto"]
FLEURS_14 = ["ar_eg", "de_de", "el_gr", "en_us", "es_419", "fr_fr", "it_it", "ja_jp", "ko_kr", "nl_nl", "pl_pl",
             "pt_br", "vi_vn", "cmn_hans_cn"]
UCD_DIR = Path.home() / ".cache/transcribe-ucd/17.0.0"


def hx(s: str) -> str:
    return s.encode("utf-8").hex()


def unhex(h: str) -> str:
    return bytes.fromhex(h).decode("utf-8")


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

EDGE_CASES = [
    "", " ", "   ", "\t", "\n\n", " a ", "a  b", "  leading", "trailing  ",
    # full-width / half-width
    "ＡＢＣ ａｂｃ １２３．４５ ｱｲｳｴｵ ﾊﾟﾋﾟﾌﾟ ｶﾞｷﾞ ｳﾞ ﾃｷｽﾄ", "ｶﾞ", "＄１００，０００", "（括弧）！？",
    # combining marks, stacked marks
    "e\u0301", "a\u0308\u0301", "o\u0323\u0302", "q\u0307\u0323", "q\u0323\u0307", "\u0301abc", "\u0301",
    "Z\u0351\u036b\u0343\u036a\u0302\u036b\u033d\u034f\u0334\u0319\u0324\u031e\u0349\u035a\u032f\u031e\u0320\u034d",
    "a\u0300\u0301\u0302\u0303\u0304\u0305\u0306\u0307", "Å Å Å Å", "K K", "ﬀ\u0301", "Ａ\u0301", "ｶ\u3099",
    # Vietnamese precomposed and decomposed
    "Tiếng Việt có dấu: ắ ằ ẳ ẵ ặ ố ồ ổ ỗ ộ ư ơ đ",
    unicodedata.normalize("NFD", "Tiếng Việt có dấu: ắ ằ ẳ ẵ ặ ố ồ ổ ỗ ộ ư ơ đ"),
    # Arabic: harakat, presentation forms, decimal separator, Arabic-Indic digits
    "مَرْحَبًا بِكُمْ فِي الْعَالَمِ", "ﻣﺮﺣﺒﺎ ﷺ ﷽ ﻻ ﻵ", "٣٫١٤ و 3٫14 و ٣.١٤", "١٢٣.٤٥", "\u0600\u0661\u0662",
    "سعر ١٫٥ دولار", "3,5 % ٪ ؟ ، ؛",
    # Hangul: syllables, conjoining jamo, compatibility jamo, half-width
    "한국어 텍스트입니다", "\u1112\u1161\u11ab\u1100\u116e\u11a8", "\u1112\u1161\u11ab", "\u110b\u1175", "ㅎㅏㄴ ㄱㅜㄱ",
    "ﾡﾢ", "\uac00\u11a8", "\u1100\u1161\u11a8\u11a8",
    # CJK compatibility ideographs, radicals
    "\uf900\uf901\ufa0e\U0002f800 豈更", "⺀⼀⼆", "㍿㌀㍻",
    # ligatures, superscripts, fractions, roman numerals, enclosed
    "ﬁ ﬂ ﬀ ﬃ ﬄ ﬅ ﬆ ǆ ǅ Ǆ Ĳ ĳ", "x² H₂O ⁱ ⁿ ¹²³ ₁₂₃", "½ ¼ ¾ ⅓ ⅞ 1⁄2", "Ⅻ ⅻ Ⅳ ⅳ Ⅿ", "① ⑳ ㉑ ⑴ ⒜ ㈠ ㊀ Ⓐ ⓐ",
    "℡ ™ ℃ ℉ № ㎏ ㎞ ㏄", "…‥ ‼ ⁇",
    # Greek final sigma, German, Turkish
    "ΟΔΥΣΣΕΥΣ Σ σ ς ὈΔΥΣΣΕΎΣ ΐ ΰ", "Straße STRASSE ẞ ß", "İstanbul ıi I İ i̇ ǰ ŉ",
    # emoji
    "👍🏽 👨‍👩‍👧‍👦 🏳️‍🌈 🇺🇸🇫🇷 🇺 ❤️ #️⃣ 1️⃣ © ® 👩🏻‍🔬", "🇺🇸🇫", "a👍b", "\u200d👍", "👍\u200d", "👍\u200d\u200d👍",
    "🏴󠁧󠁢󠁳󠁣󠁴󠁿", "☺️☹ ✈️",
    # whitespace variants
    "a\u3000b\u00a0c\u2028d\te\nf\r\ng\u000bh\u000ci\u0085j\u2009k\u202fl\u205fm\u1680n\u180eo\u2029p\u001cq\u001fr",
    "\u3000\u3000", "\u00a0", "\u2028", "\r\n", "\r", "a\rb",
    # zero-width / format / control chars
    "a\u200bb\u200cc\u200dd\ufeffe\u2060f\u00adg", "\u200b", "\ufeff", "\x00", "a\x00b", "\x01\x1f\x7f\x80\x9f",
    "a\x1eb", "\x1c\x1d\x1e\x1f", "\u202e\u202d", "a\ufffcb\ufffd",
    # digits with '.'
    "3.14", "3. 14", ".5", "5.", "a.b", "1.2.3", "１．５", "3·14", "3,14", "v1.0", "...", "3..4", ".", "1.", ".1",
    "the value is 3.5. Next", "1.5km", "2.0.1-beta", "٣.١٤", "3.\u0301", "3\u0301.5",
    # added-token literals
    "hello <|en|> world", "<|en|><|fr|>", "<unk>", "<pad>x", "<|", "|>", "<|xx|>", "<|en|", "<<|en|>>",
    "<unk><unk>", "x<|endoftext|>y", "<|startoftranscript|>", "<|emo:happy|>", "<|en|>  <|en|>", " <|en|>",
    "<|en|> ", "<0x41>", "▁", "▁▁a", "a▁b", " ▁ ",
    # scripts and clusters
    "क्षत्रिय", "क्\u200dष", "नमस्ते दुनिया", "ক্ষ বাংলা", "தமிழ்", "ภาษาไทย ไม่", "ខ្មែរ", "မြန်မာ", "ᄀᄀᄀ",
    "\u0915\u094d\u0937", "\u0915\u094d\u094d\u0937", "\u0915\u093c\u094d\u0937", "\u0d15\u0d4d\u0d37",
    # Latin oddities
    "café naïve coöperate Ångström", "ǈ ǉ ǋ ǌ", "ſ ẛ", "ﬅ", "µ μ", "Ω Ω", "ϐ ϑ ϒ ϕ ϖ ϰ ϱ ϲ ϴ ϵ",
    "1,000,000 $3.50 50% C++ e-mail don't rock'n'roll ‘quotes’ “double” — – - … «»",
    # CJK
    "日本語のテキストです。", "ﾃｷｽﾄ ヴ ｳﾞ ゛ ゜", "中文文本，标点。１２３ ３．１４", "这是3.14米。", "안녕하세요 3.5",
    "混合 mixed 文本 text", "ー〜～",
]


def gather_corpus(args, rng) -> tuple[dict[str, list[str]], dict]:
    """Named groups of texts (deduplicated within a group) and info."""
    groups: dict[str, list[str]] = defaultdict(list)
    info = {}
    vdir = REPO / "build/validate/cohere_v2" / VARIANT
    n_cases = 0
    for case in sorted(vdir.glob("*/ref")):
        n_cases += 1
        for name in ("transcript.json", "alignment.json"):
            p = case / name
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            for key in ("text", "normalized_text", "text_aligned"):
                if isinstance(d.get(key), str):
                    groups["oracle"].append(d[key])
            for key in ("words", "words_boundary_head", "words_ctc", "words_ctc_80ms_debug_only"):
                for w in d.get(key) or []:
                    if isinstance(w, dict) and isinstance(w.get("text"), str):
                        groups["oracle_words"].append(w["text"])
            for c in d.get("chunks") or []:
                if isinstance(c, dict) and isinstance(c.get("text"), str):
                    groups["oracle"].append(c["text"])
    info["oracle_cases"] = n_cases

    samples = json.loads((args.model_dir / "parity/samples.json").read_text())["samples"]
    for s in samples:
        groups["parity"].append(s["reference"])
        for mode in s["outputs"].values():
            groups["parity"].append(mode["transcript"])
            groups["parity"].append(mode.get("nemo_transcript") or "")
            for w in (mode.get("words") or []) + (mode.get("ctc_words") or []):
                groups["parity_words"].append(w[0])

    for p in sorted((REPO / "reports/wer").glob(f"{VARIANT}-REF*.librispeech-test-clean.jsonl")):
        for line in p.read_text().splitlines():
            d = json.loads(line)
            if "hyp_text" in d:
                groups["librispeech"].append(d["hyp_text"])
                groups["librispeech"].append(d["ref_text"])

    fleurs_root = None
    for snap in sorted((Path.home() / ".cache/huggingface/hub/datasets--google--fleurs/snapshots").glob("*")):
        if (snap / "parquet-data").is_dir():
            fleurs_root = snap / "parquet-data"
    info["fleurs_found"], info["fleurs_missing"] = [], []
    if fleurs_root is not None:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            pq = None
            print("WARNING: pyarrow missing (run with `--with pyarrow`): FLEURS skipped", file=sys.stderr)
        if pq is not None:
            extra = sorted(p.name for p in fleurs_root.iterdir() if p.is_dir() and p.name not in FLEURS_14)
            for lang in FLEURS_14 + extra:
                f = fleurs_root / lang / "test-00000-of-00001.parquet"
                if not f.exists():
                    info["fleurs_missing"].append(lang)
                    continue
                t = pq.read_table(f, columns=["transcription", "raw_transcription"])
                group = "fleurs" if lang in FLEURS_14 else "fleurs_extra"
                rows = t.to_pylist()
                if group == "fleurs_extra":
                    rows = rows[: args.fleurs_extra_rows]
                for row in rows:
                    groups[group].append(row["raw_transcription"])
                    groups[group].append(row["transcription"])
                info["fleurs_found"].append(lang)
    else:
        info["fleurs_missing"] = FLEURS_14

    groups["edge"] = list(EDGE_CASES)
    # words of the real-text groups, one per text
    for g in ("parity", "librispeech", "fleurs", "fleurs_extra", "oracle"):
        for t in groups.get(g, []):
            groups[g + "_split_words"].extend(t.split())
    for g in list(groups):
        seen, out = set(), []
        for t in groups[g]:
            if t not in seen:
                seen.add(t)
                out.append(t)
        groups[g] = out
    return groups, info


def charsmap_keys(charsmap: bytes) -> list[str]:
    """All keys of the Precompiled charsmap's darts-clone trie (DFS)."""
    trie_size = int.from_bytes(charsmap[:4], "little")
    units = [int.from_bytes(charsmap[4 + 4 * i: 8 + 4 * i], "little") for i in range(trie_size // 4)]

    def offset(u):
        return (u >> 10) << ((u & (1 << 9)) >> 6)

    keys = []

    def walk(node_pos, prefix):
        base = node_pos ^ offset(units[node_pos])
        for c in range(1, 256):
            child = base ^ c
            if child >= len(units):
                continue
            u = units[child]
            if (u & ((1 << 31) | 0xFF)) != c:
                continue
            key = prefix + bytes([c])
            if (u >> 8) & 1:
                try:
                    keys.append(key.decode("utf-8"))
                except UnicodeDecodeError:
                    pass
            walk(child, key)

    sys.setrecursionlimit(10000)
    walk(0, b"")
    return keys


def grapheme_probes(rng, charsmap, args) -> list[str]:
    """Strings that make the grapheme boundary before a charsmap-mapped char
    observable through the Precompiled normalizer: context + head + U+0300.
    When the head starts a cluster, "head + U+0300" (< 6 bytes) is replaced
    WHOLE by the head's normalization (the mark is dropped); when it is joined
    to the previous cluster, the result differs. Heads: every mapped single
    code point of each grapheme category except Any (sampled), contexts: all
    sequences of up to 2 category representatives plus random longer ones."""
    sys.path.insert(0, str(REPO / "scripts"))
    import gen_cohere_v2_unicode_data as gen

    cat, incb_extend, incb_linker = gen.grapheme_tables(gen.load_ucd(UCD_DIR))
    keys = [k for k in charsmap_keys(charsmap) if len(k) == 1]
    by_cat = defaultdict(list)
    for k in keys:
        if len(k.encode("utf-8")) <= 3:
            by_cat[cat[ord(k)]].append(k)
    heads = []
    for c, ks in sorted(by_cat.items()):
        heads += ks if c != "Any" else rng.sample(ks, min(40, len(ks)))
    reps = ["a", "\u00e4", "\U0001F44D", "\u00a9", "\u0301", "\u093c", "\U0001F3FB", "\u200d", "\u0915", "\u0995",
            "\u094d", "\u09cd", "\u0903", "\u0600", "\U0001F1FA", "\U0001F1F8", "\u1100", "\u1161", "\u11a8",
            "\uac00", "\uac01", "\r", "\n", "\x01", "\u0958", "\u203c"]
    contexts = [""] + reps + [a + b for a in reps for b in reps]
    for _ in range(args.n_probe_contexts):
        contexts.append("".join(rng.choice(reps) for _ in range(rng.randint(3, 5))))
    probes = [ctx + h + "\u0300" for ctx in contexts for h in heads]
    print(f"grapheme probes: {len(heads)} heads ({', '.join(f'{c} {len(v)}' for c, v in sorted(by_cat.items()))}) x "
          f"{len(contexts)} contexts", file=sys.stderr)
    return probes


def synthetic(rng, tk, n_tokens, charsmap, args) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    # every vocabulary piece decoded (and its raw piece string)
    pieces = [tk.id_to_token(i) for i in range(n_tokens)]
    out["vocab_decoded"] = [tk.decode([i], skip_special_tokens=False) for i in range(n_tokens)]
    out["vocab_raw"] = [p for p in pieces if p is not None]
    # random concatenations of pieces (decoded), with byte tokens and specials
    conc = []
    for _ in range(args.n_random):
        k = rng.randint(1, 40)
        ids = [rng.randrange(n_tokens) for _ in range(k)]
        conc.append(tk.decode(ids, skip_special_tokens=rng.random() < 0.5))
        conc.append("".join(pieces[i] for i in ids))
    out["random_pieces"] = conc

    keys = charsmap_keys(charsmap)
    multi = [k for k in keys if len(k) > 1]
    single = [k for k in keys if len(k) == 1]
    marks = [chr(c) for c in range(0x300, 0x370)] + ["\u0951", "\u093c", "\u094d", "\u0e31", "\u3099", "\u309a",
                                                       "\u20dd", "\ufe0f", "\ufe0e", "\U0001f3fb", "\U000e0020"]
    specials = ["\u200d", "\u200c", "\u200b", "\r", "\n", "\x1e", "\x00", " ", "\u3000", "\u00a0", "\t"]
    ri = [chr(c) for c in range(0x1F1E6, 0x1F200)]
    emoji = ["👍", "❤", "👨", "👩", "👧", "🏳", "🌈", "☺", "✈", "©", "#", "1", "*"]
    jamo = ([chr(c) for c in range(0x1100, 0x1113)] + [chr(c) for c in range(0x1161, 0x1176)]
            + [chr(c) for c in range(0x11A8, 0x11C3)] + ["가", "각", "한", "ㄱ", "ㅏ"])
    indic = ["\u0915", "\u0937", "\u0924", "\u094d", "\u093e", "\u0940", "\u0903", "\u0600", "\u0d4e", "\u0915\u094d",
             "\u09cd", "\u0995", "\u0bcd", "\u0b95", "\u0e40", "\u0e33", "\u0e01", "\u1780", "\u17d2", "\U000110BD"]
    letters = list("abcxyzAEIOU.,;:!?-'\"()[]0123456789<>|") + ["<|en|>", "<unk>", "<|", "|>", "▁", "ß", "İ", "Σ"]
    pools = [multi, single, marks, specials, ri, emoji, jamo, indic, letters]
    fuzz = []
    for _ in range(args.n_fuzz):
        k = rng.randint(1, 16)
        s = []
        for _ in range(k):
            pool = rng.choice(pools)
            if pool:
                s.append(rng.choice(pool))
        fuzz.append("".join(s))
    # multi-char keys alone, with marks after, and their prefixes
    out["fuzz"] = fuzz
    keys_fuzz = []
    sample = multi if args.n_keys <= 0 or args.n_keys >= len(multi) else rng.sample(multi, args.n_keys)
    for k in sample:
        keys_fuzz.append(k)
        keys_fuzz.append(k + rng.choice(marks))
        keys_fuzz.append(k[:-1])
        keys_fuzz.append("a" + k + "b")
    out["charsmap_multi"] = keys_fuzz
    out["charsmap_single"] = single + [k + "\u0301" for k in single[:2000]]
    # random code point strings (any assigned code point)
    cps = []
    for _ in range(args.n_fuzz):
        k = rng.randint(1, 12)
        s = []
        while len(s) < k:
            c = rng.choice([rng.randrange(0x80), rng.randrange(0x3000), rng.randrange(0x10000), rng.randrange(0x30000)])
            if 0xD800 <= c <= 0xDFFF:
                continue
            s.append(chr(c))
        cps.append("".join(s))
    out["random_codepoints"] = cps
    return out


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------


class Checks:
    def __init__(self):
        self.reqs: list[str] = []
        self.meta: list[tuple[str, str, object, object]] = []  # (check, group, input, expected)

    def add(self, check: str, group: str, req: str, inp, expected) -> None:
        self.reqs.append(req)
        self.meta.append((check, group, inp, expected))


def parse_response(check: str, line: str):
    if check == "enc" or check == "graph":
        return [int(x) for x in line.split(",")] if line else []
    if check in ("norm", "dec", "t2s", "ctc", "strip", "nfkc", "fold"):
        return unhex(line)
    if check in ("cjs", "special"):
        return line == "1"
    if check in ("map", "mapw"):
        f = line.split("\t")
        err, n = f[0] == "1", int(f[1])
        words = []
        for w in f[2:2 + n]:
            text, labels = w.split(":", 1)
            words.append((unhex(text), [int(x) for x in labels.split(",")] if labels else []))
        if check == "mapw":
            return [w for w, labels in words if labels]
        return (words, err)
    raise ValueError(check)


def grapheme_test_cases() -> list[tuple[str, list[int]]]:
    """GraphemeBreakTest-17.0.0.txt: (string, boundary byte offsets)."""
    p = UCD_DIR / "GraphemeBreakTest.txt"
    if not p.exists():
        return []
    cases = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        s, offs, pos = "", [], 0
        for t in toks:
            if t == "÷":
                offs.append(pos)
            elif t == "×":
                pass
            else:
                ch = chr(int(t, 16))
                s += ch
                pos += len(ch.encode("utf-8"))
        cases.append((s, offs))
    return cases


def regex_graphemes(text: str) -> list[int] | None:
    try:
        import regex
    except ImportError:
        return None
    offs, pos = [0], 0
    for m in regex.finditer(r"\X", text):
        pos += len(m.group(0).encode("utf-8"))
        offs.append(pos)
    if not text:
        return [0]
    return offs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--driver", type=Path, required=True, help="built tests/cohere_v2_text_check")
    ap.add_argument("--gguf", type=Path, default=REPO / f"models/{VARIANT}/{VARIANT}-BF16.gguf")
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="checkpoint snapshot (default: the manifest's repo@revision from the local HF cache)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-random", type=int, default=3000)
    ap.add_argument("--n-fuzz", type=int, default=20000)
    ap.add_argument("--n-decode", type=int, default=20000)
    ap.add_argument("--n-keys", type=int, default=20000,
                    help="multi-char charsmap keys sampled for fuzzing (0 = all, ~220k)")
    ap.add_argument("--n-probe-contexts", type=int, default=2000,
                    help="random 3-5 char contexts of the grapheme probes (beyond all of length <= 2)")
    ap.add_argument("--fleurs-extra-rows", type=int, default=200)
    ap.add_argument("--all-langs-limit", type=int, default=4000,
                    help="texts per group mapped under all 15 languages (the rest: en zh ja auto)")
    ap.add_argument("--show", type=int, default=5, help="mismatches shown per check")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    if args.model_dir is None:
        from huggingface_hub import snapshot_download
        m = json.loads((REPO / f"tests/golden/cohere_v2/{VARIANT}.manifest.json").read_text())["source_model"]
        args.model_dir = Path(snapshot_download(m["hf_repo"], revision=m["hf_revision"], local_files_only=True))

    import tokenizers
    from transformers import AutoProcessor
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

    if unicodedata.unidata_version != "15.1.0":
        sys.exit(f"unicodedata {unicodedata.unidata_version}: run in the cohere_v2 reference env")
    tk = tokenizers.Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    proc = AutoProcessor.from_pretrained(str(args.model_dir))
    tok = proc.tokenizer
    vocab = proc._get_word_timestamp_vocab()
    n_tokens = tk.get_vocab_size(with_added_tokens=True)
    tj = json.loads((args.model_dir / "tokenizer.json").read_text())
    charsmap = base64.b64decode(tj["normalizer"]["normalizers"][0]["precompiled_charsmap"])
    rng = random.Random(args.seed)

    t0 = time.time()
    groups, info = gather_corpus(args, rng)
    groups.update(synthetic(rng, tk, n_tokens, charsmap, args))
    groups["grapheme_probes"] = grapheme_probes(rng, charsmap, args)
    print("corpus: " + ", ".join(f"{g} {len(v)}" for g, v in groups.items()), file=sys.stderr)
    print(f"oracle cases {info['oracle_cases']}; FLEURS found {info['fleurs_found']}; "
          f"FLEURS missing locally {info['fleurs_missing']}", file=sys.stderr)

    ch = Checks()
    light_groups = {"grapheme_probes"}  # enc + norm only
    real_groups = {"oracle", "oracle_words", "parity", "parity_words", "librispeech", "fleurs", "fleurs_extra", "edge",
                   "parity_split_words", "librispeech_split_words", "fleurs_split_words", "oracle_split_words"}
    special_ids = set(tok.all_special_ids)
    added_ids = set(tk.get_added_tokens_decoder())
    info["all_special_ids_eq_added"] = special_ids == added_ids
    ref_disagree = 0
    for g, texts in groups.items():
        for i, t in enumerate(texts):
            ids = tk.encode(t, add_special_tokens=False).ids
            ch.add("enc", g, f"enc\t{hx(t)}", t, ids)
            if g in real_groups or g in ("random_pieces",) or i % 4 == 0:
                if tok.convert_tokens_to_ids(tok.tokenize(t)) != ids:
                    ref_disagree += 1
            ch.add("norm", g, f"norm\t{hx(t)}", t, tk.normalizer.normalize_str(t))
            if g in light_groups:
                continue
            ch.add("strip", g, f"strip\t{hx(t)}", t, t.strip())
            ch.add("cjs", g, f"cjs\t{hx(t)}", t, P._is_chinese_or_japanese_script(t))
            ch.add("nfkc", g, f"nfkc\t{hx(t)}", t, unicodedata.normalize("NFKC", t))
            ch.add("fold", g, f"fold\t{hx(t)}", t, t.casefold())
            for keep in (True, False):
                for lang in ("en", "zh", "ja", "auto", None):
                    ch.add("ctc", g, f"ctc\t{int(keep)}\t{lang or ''}\t{hx(t)}", (t, keep, lang),
                           P._normalize_ctc_text(t, keep_spaces=keep, language=lang))
            langs = LANGS_ALL if (g in real_groups and i < args.all_langs_limit) or i < 300 else LANGS_CORE
            for lang in langs:
                words, err = proc._map_to_ctc_labels(t, lang, vocab)
                ch.add("map", g, f"map\t{lang}\t{hx(t)}", (t, lang), ([(w, list(l)) for w, l in words],
                                                                        err is not None))
    info["tokenize_vs_tokenizers_disagree"] = ref_disagree

    # the oracle dumps' own word labels (alignment.json details: _map_to_ctc_labels as the dumper ran it)
    n_oracle_labels = 0
    for case in sorted((REPO / "build/validate/cohere_v2" / VARIANT).glob("*/ref/alignment.json")):
        d = json.loads(case.read_text())
        det = d.get("details")
        if not det or not isinstance(d.get("text_aligned"), str):
            continue
        words = [(w["text"], list(w["labels"])) for w in det["words"]]
        err = bool(det.get("error")) and "outside the CTC vocabulary" in str(det.get("error"))
        ch.add("map", "oracle_alignment_dump", f"map\t{det['language']}\t{hx(d['text_aligned'])}",
               (d["text_aligned"], det["language"]), (words, err))
        n_oracle_labels += 1
    info["oracle_label_cases"] = n_oracle_labels
    # the checkpoint's parity/samples.json: the timed words of each transcript (words without labels are dropped)
    for s in json.loads((args.model_dir / "parity/samples.json").read_text())["samples"]:
        for mode in s["outputs"].values():
            for key, err_key in (("words", "alignment_error"), ("ctc_words", "ctc_alignment_error")):
                if mode.get(err_key) is None and mode.get(key) is not None:
                    ch.add("mapw", "parity_samples_words", f"map\t{s['language']}\t{hx(mode['transcript'])}",
                           (mode["transcript"], s["language"]), [w[0] for w in mode[key]])

    # decode / tokens_to_string on random id sequences
    byte_ids = [tk.token_to_id(f"<0x{b:02X}>") for b in range(256)]
    normal_ids = [i for i in range(n_tokens) if i not in added_ids and i not in byte_ids]
    for k in range(args.n_decode):
        n = rng.randint(0, 30)
        ids = []
        for _ in range(n):
            r = rng.random()
            if r < 0.4:
                ids.append(rng.choice(normal_ids))
            elif r < 0.55:
                ids.append(rng.choice(byte_ids))
            elif r < 0.65:
                # a valid multi-byte character as byte tokens
                c = chr(rng.choice([rng.randrange(0x80, 0x800), rng.randrange(0x800, 0xD800),
                                    rng.randrange(0x10000, 0x30000)]))
                ids.extend(byte_ids[b] for b in c.encode("utf-8"))
            elif r < 0.75:
                ids.append(rng.randrange(255))
            elif r < 0.9:
                ids.append(13764)
            elif r < 0.95:
                ids.append(rng.randrange(n_tokens))
            else:
                ids.append(rng.choice([n_tokens, n_tokens + 7, 99999]))
        in_range = [i for i in ids if i < n_tokens]
        ch.add("dec", "random_ids", f"dec\t{','.join(map(str, ids))}", ids, proc.decode(ids, skip_special_tokens=True))
        ch.add("t2s", "random_ids", f"t2s\t{','.join(map(str, in_range))}", in_range,
               tok.convert_tokens_to_string(tok.convert_ids_to_tokens(in_range)))
    # decode of the oracle's generated ids
    for case in sorted((REPO / "build/validate/cohere_v2" / VARIANT).glob("*/ref/transcript.json")):
        d = json.loads(case.read_text())
        for key in ("generated_ids", "token_ids"):
            ids = d.get(key)
            if isinstance(ids, list) and ids and isinstance(ids[0], int):
                ch.add("dec", "oracle_ids", f"dec\t{','.join(map(str, ids))}", ids,
                       proc.decode(ids, skip_special_tokens=True))
                ch.add("t2s", "oracle_ids", f"t2s\t{','.join(map(str, ids))}", ids,
                       tok.convert_tokens_to_string(tok.convert_ids_to_tokens(ids)))
    for i in range(n_tokens):
        ch.add("special", "ids", f"special\t{i}", i, i in special_ids)
        ch.add("dec", "single_id", f"dec\t{i}", [i], proc.decode([i], skip_special_tokens=True))
        ch.add("t2s", "single_id", f"t2s\t{i}", [i], tok.convert_tokens_to_string([tok.convert_ids_to_tokens(i)]))

    # NFKC / casefold of every code point
    for lo in range(0, 0x110000, 1):
        if 0xD800 <= lo <= 0xDFFF:
            continue
        c = chr(lo)
        n = unicodedata.normalize("NFKC", c)
        f = c.casefold()
        if n != c or unicodedata.combining(c) or lo % 97 == 0:
            ch.add("nfkc", "codepoints", f"nfkc\t{hx(c)}", c, n)
        if f != c or lo % 97 == 0:
            ch.add("fold", "codepoints", f"fold\t{hx(c)}", c, f)
    # graphemes: the UAX #29 test file of the crate's Unicode version
    gtests = grapheme_test_cases()
    for s, offs in gtests:
        ch.add("graph", "GraphemeBreakTest-17.0.0", f"graph\t{hx(s)}", s, offs)
    info["grapheme_tests"] = len(gtests)

    print(f"{len(ch.reqs)} requests built in {time.time() - t0:.1f} s", file=sys.stderr)

    # run the driver
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as f:
        f.write("\n".join(ch.reqs) + "\n")
        req_path = f.name
    t1 = time.time()
    r = subprocess.run([str(args.driver), str(args.gguf), req_path], capture_output=True, text=True,
                       encoding="utf-8")
    os.unlink(req_path)
    if r.returncode != 0:
        sys.exit(f"driver failed ({r.returncode}): {r.stderr}")
    lines = r.stdout.split("\n")[:-1]
    if len(lines) != len(ch.reqs):
        sys.exit(f"driver returned {len(lines)} lines for {len(ch.reqs)} requests")
    print(f"driver ran {len(lines)} requests in {time.time() - t1:.1f} s", file=sys.stderr)

    totals: Counter = Counter()
    fails: Counter = Counter()
    by_group: dict[str, Counter] = defaultdict(Counter)
    shown: Counter = Counter()
    for (check, group, inp, expected), line in zip(ch.meta, lines):
        got = parse_response(check, line)
        totals[check] += 1
        by_group[check][group] += 1
        if got != expected:
            fails[check] += 1
            if shown[check] < args.show:
                shown[check] += 1
                print(f"MISMATCH {check} [{group}] input={inp!r}\n  expected={expected!r}\n  got     ={got!r}",
                      file=sys.stderr)

    # informational: the regex module's \X (its own Unicode version) on edge cases and fuzz strings
    regex_total = regex_diff = 0
    regex_examples = []
    try:
        import regex  # noqa: F401
        reqs = [f"graph\t{hx(t)}" for t in groups["edge"] + groups["fuzz"][:5000]]
        texts = groups["edge"] + groups["fuzz"][:5000]
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as f:
            f.write("\n".join(reqs) + "\n")
            p2 = f.name
        r2 = subprocess.run([str(args.driver), str(args.gguf), p2], capture_output=True, text=True, encoding="utf-8")
        os.unlink(p2)
        for t, line in zip(texts, r2.stdout.split("\n")):
            got = [int(x) for x in line.split(",")] if line else []
            exp = regex_graphemes(t)
            regex_total += 1
            if got != exp:
                regex_diff += 1
                if len(regex_examples) < 3:
                    regex_examples.append((t, exp, got))
        import regex as _r
        info["regex_version"] = _r.__version__
    except ImportError:
        pass

    # performance: a ~600-token transcript
    long_texts = sorted(groups["oracle"], key=len, reverse=True)
    text = ""
    for t in long_texts * 4:
        if len(tk.encode(text, add_special_tokens=False).ids) >= 600:
            break
        text = (text + " " + t).strip()
    ids = tk.encode(text, add_special_tokens=False).ids
    rb = subprocess.run([str(args.driver), str(args.gguf)],
                        input=f"bench\t200\t{hx(text)}\nbenchmap\t50\ten\t{hx(text)}\n", capture_output=True, text=True)
    bench_lines = rb.stdout.strip().split("\n")
    n_ids, us = bench_lines[0].split("\t")
    n_words, map_us = bench_lines[1].split("\t")
    t2 = time.perf_counter()
    for _ in range(50):
        tk.encode(text, add_special_tokens=False)
    hf_us = (time.perf_counter() - t2) / 50 * 1e6

    print("\n== cohere_v2 text parity ==")
    for check in sorted(totals):
        groups_s = ", ".join(f"{g} {n}" for g, n in sorted(by_group[check].items()))
        print(f"{check:8s} {totals[check] - fails[check]:8d}/{totals[check]:<8d} equal   ({groups_s})")
    print(f"reference self-check: processor.tokenizer.tokenize vs tokenizers.encode disagreements: "
          f"{info['tokenize_vs_tokenizers_disagree']}; all_special_ids == added tokens: "
          f"{info['all_special_ids_eq_added']} ({len(special_ids)} ids)")
    print(f"GraphemeBreakTest-17.0.0 cases: {info['grapheme_tests']}; oracle alignment.json label cases: "
          f"{info['oracle_label_cases']}")
    if regex_total:
        print(f"informational: regex {info.get('regex_version')} \\X vs C++ graphemes on edge+fuzz: "
              f"{regex_total - regex_diff}/{regex_total} equal" + (f"; e.g. {regex_examples[:2]!r}" if regex_examples
                                                                    else ""))
    print(f"FLEURS languages found locally: {info['fleurs_found']}; missing: {info['fleurs_missing']}")
    print(f"performance: encode of a {len(text)}-char transcript -> {n_ids} tokens (HF {len(ids)}): "
          f"C++ {float(us):.1f} us/encode, HF tokenizers (Python call) {hf_us:.1f} us/encode; "
          f"map_to_ctc_labels (en, {n_words} words) C++ {float(map_us):.1f} us")
    n_fail = sum(fails.values())
    print("RESULT: " + ("PASS" if n_fail == 0 and int(n_ids) == len(ids) else f"FAIL ({n_fail} mismatches)"))
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
