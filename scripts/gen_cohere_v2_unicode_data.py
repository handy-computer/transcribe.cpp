#!/usr/bin/env python3
"""
gen_cohere_v2_unicode_data.py - generate src/arch/cohere_v2/unicode_data.inc,
the Unicode tables of the cohere_v2 text processing (src/arch/cohere_v2/text.cpp).

Run in the cohere_v2 reference environment, so that the tables come from the
same Unicode data as the reference:

    uv run --project scripts/envs/cohere_v2 python scripts/gen_cohere_v2_unicode_data.py

Two Unicode versions, on purpose (each reproduces one reference component):

  * Python `unicodedata` of the reference env (CPython 3.13, Unicode 15.1.0;
    asserted) for what the processor's Python does: NFKC (full compatibility
    decomposition, canonical combining classes, primary composites),
    `str.casefold`, the major class of `unicodedata.category`, `str.isspace`,
    `str.isdigit`. Every table is read back from Python itself (per code
    point), not derived from UCD files.

  * Unicode 17.0.0 for the extended grapheme clusters of HF tokenizers'
    Precompiled normalizer: tokenizers 0.23.3 (the reference env's wheel) links
    unicode-segmentation 1.13.3 (crate path strings in tokenizers.abi3.so),
    whose tables are Unicode 17.0.0 (`UNICODE_VERSION` in its tables.rs).
    Source files, read-only downloads from unicode.org (cached in --ucd-dir):
        https://www.unicode.org/Public/17.0.0/ucd/auxiliary/GraphemeBreakProperty.txt
        https://www.unicode.org/Public/17.0.0/ucd/emoji/emoji-data.txt
        https://www.unicode.org/Public/17.0.0/ucd/DerivedCoreProperties.txt  (InCB)
    With --crate-tables <unicode-segmentation-1.13.3/src/tables.rs> (e.g. from
    the local cargo registry cache) the generated grapheme categories, InCB
    Extend set and InCB linkers are checked code point by code point against
    the crate's own lookup (its interval-indexed binary search emulated), and
    the generator fails on any difference.

The output is deterministic; it is committed, the generator only reruns when
one of the sources changes.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

PY_UNICODE_VERSION = "15.1.0"
GRAPHEME_UNICODE_VERSION = "17.0.0"
UCD_URLS = {
    "GraphemeBreakProperty.txt": "https://www.unicode.org/Public/17.0.0/ucd/auxiliary/GraphemeBreakProperty.txt",
    "emoji-data.txt": "https://www.unicode.org/Public/17.0.0/ucd/emoji/emoji-data.txt",
    "DerivedCoreProperties.txt": "https://www.unicode.org/Public/17.0.0/ucd/DerivedCoreProperties.txt",
}
MAX_CP = 0x10FFFF
HANGUL_S_BASE, HANGUL_S_COUNT = 0xAC00, 11172

# Grapheme categories, in the order of the C++ enum (unicode-segmentation's
# GraphemeCat).
GCB_NAMES = [
    "Any", "CR", "Control", "Extend", "Extended_Pictographic", "InCB_Consonant", "L", "LF", "LV",
    "LVT", "Prepend", "Regional_Indicator", "SpacingMark", "T", "V", "ZWJ",
]
MAJOR_CLASSES = "LMNPSZC"


def die(msg: str) -> None:
    print(f"gen_cohere_v2_unicode_data: {msg}", file=sys.stderr)
    sys.exit(1)


def runs(values: list, default=None) -> list[tuple[int, int, object]]:
    """[(lo, hi, value)] over 0..MAX_CP, merging equal neighbours, skipping `default`."""
    out = []
    lo = 0
    for cp in range(1, MAX_CP + 2):
        if cp == MAX_CP + 1 or values[cp] != values[lo]:
            if values[lo] != default:
                out.append((lo, cp - 1, values[lo]))
            lo = cp
    return out


def parse_ucd_ranges(path: Path, wanted_field: int = 1) -> list[tuple[int, int, str]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [f.strip() for f in line.split(";")]
        cps = fields[0]
        lo, hi = (cps.split("..") + [cps])[:2] if ".." in cps else (cps, cps)
        value = ";".join(fields[wanted_field:])
        out.append((int(lo, 16), int(hi, 16), value))
    return out


def load_ucd(ucd_dir: Path) -> dict[str, Path]:
    ucd_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in UCD_URLS.items():
        p = ucd_dir / name
        if not p.exists():
            print(f"downloading {url}", file=sys.stderr)
            with urllib.request.urlopen(url) as r:
                p.write_bytes(r.read())
        head = p.read_text(encoding="utf-8")[:400]
        if name != "emoji-data.txt" and f"-{GRAPHEME_UNICODE_VERSION}.txt" not in head:
            die(f"{p} is not the {GRAPHEME_UNICODE_VERSION} file")
        paths[name] = p
    return paths


def grapheme_tables(paths: dict[str, Path]):
    gcb = ["Other"] * (MAX_CP + 1)
    for lo, hi, v in parse_ucd_ranges(paths["GraphemeBreakProperty.txt"]):
        for cp in range(lo, hi + 1):
            gcb[cp] = v
    ext_pict = [False] * (MAX_CP + 1)
    for lo, hi, v in parse_ucd_ranges(paths["emoji-data.txt"]):
        if v == "Extended_Pictographic":
            for cp in range(lo, hi + 1):
                ext_pict[cp] = True
    incb = [None] * (MAX_CP + 1)
    for lo, hi, v in parse_ucd_ranges(paths["DerivedCoreProperties.txt"]):
        if v.startswith("InCB;"):
            val = v.split(";")[1].strip()
            for cp in range(lo, hi + 1):
                incb[cp] = val
    cat = []
    for cp in range(MAX_CP + 1):
        g = gcb[cp]
        if g != "Other":
            if ext_pict[cp] or incb[cp] == "Consonant":
                die(f"U+{cp:04X}: GCB {g} and ExtPict/InCB=Consonant (priority undefined)")
            cat.append(g)
        elif ext_pict[cp]:
            if incb[cp] == "Consonant":
                die(f"U+{cp:04X}: ExtPict and InCB=Consonant")
            cat.append("Extended_Pictographic")
        elif incb[cp] == "Consonant":
            cat.append("InCB_Consonant")
        else:
            cat.append("Any")
    incb_extend = [incb[cp] == "Extend" for cp in range(MAX_CP + 1)]
    incb_linker = [cp for cp in range(MAX_CP + 1) if incb[cp] == "Linker"]
    return cat, incb_extend, incb_linker


def check_against_crate(tables_rs: Path, cat, incb_extend, incb_linker) -> None:
    src = tables_rs.read_text(encoding="utf-8")
    m = re.search(r"UNICODE_VERSION: \(u64, u64, u64\) = \((\d+), (\d+), (\d+)\)", src)
    if not m or ".".join(m.groups()) != GRAPHEME_UNICODE_VERSION:
        die(f"{tables_rs}: not Unicode {GRAPHEME_UNICODE_VERSION}")
    u = r"'\\u\{([0-9a-f]+)\}'"

    def block(name: str) -> str:
        b = re.search(rf"const {name}: &\[[^\]]*\] = &\[(.*?)\];", src, re.S)
        if not b:
            die(f"{tables_rs}: {name} not found")
        return b.group(1)

    table = [(int(a, 16), int(b, 16), c[3:])
             for a, b, c in re.findall(rf"\(\s*{u},\s*{u},\s*(GC_\w+)\s*\)", block("grapheme_cat_table"))]
    lookup = [int(x) for x in re.findall(r"\d+", block("grapheme_cat_lookup"))]
    fb = re.search(r"grapheme_cat_lookup\.get\(idx\.\.\(idx \+ 2\)\)\.map_or\(.*?(\d+)\.\.(\d+),", src, re.S)
    if not fb:
        die("crate fallback range not found")
    fallback = (int(fb.group(1)), int(fb.group(2)))

    def crate_cat(cp: int) -> str:
        if cp <= 0x7E:
            return "Any" if cp >= 0x20 else "LF" if cp == 0x0A else "CR" if cp == 0x0D else "Control"
        idx = cp // 0x80
        if idx + 2 <= len(lookup):
            lo, hi = lookup[idx], lookup[idx + 1] + 1
        else:
            lo, hi = fallback
        for a, b, c in table[lo:hi]:
            if a <= cp <= b:
                return c
        return "Any"

    bad = [cp for cp in range(MAX_CP + 1) if not (0xD800 <= cp <= 0xDFFF) and crate_cat(cp) != cat[cp]]
    if bad:
        die(f"grapheme categories differ from the crate at {len(bad)} code points, e.g. "
            + ", ".join(f"U+{cp:04X} ours {cat[cp]} crate {crate_cat(cp)}" for cp in bad[:8]))
    ext = [(int(a, 16), int(b, 16)) for a, b in re.findall(rf"\(\s*{u},\s*{u}\s*\)", block("InCB_Extend_table"))]
    crate_ext = [False] * (MAX_CP + 1)
    for a, b in ext:
        for cp in range(a, b + 1):
            crate_ext[cp] = True
    if crate_ext != incb_extend:
        die("InCB=Extend differs from the crate")
    lk = re.search(r"pub fn is_incb_linker\(c: char\) -> bool \{(.*?)\n\}", src, re.S)
    crate_linker = sorted(int(x, 16) for x in re.findall(r"'\\u\{([0-9A-Fa-f]+)\}'", lk.group(1)))
    if crate_linker != incb_linker:
        die("InCB=Linker differs from the crate")
    print(f"grapheme tables equal to {tables_rs} on all code points", file=sys.stderr)


def py_tables():
    if unicodedata.unidata_version != PY_UNICODE_VERSION:
        die(f"Python unicodedata is {unicodedata.unidata_version}, expected {PY_UNICODE_VERSION} "
            "(run in the cohere_v2 reference env)")
    chars = [chr(cp) for cp in range(MAX_CP + 1)]
    major = [unicodedata.category(c)[0] for c in chars]
    space = [cp for cp in range(MAX_CP + 1) if chars[cp].isspace()]
    digit = [chars[cp].isdigit() for cp in range(MAX_CP + 1)]
    ccc = [unicodedata.combining(c) for c in chars]
    decomp = {}
    for cp in range(MAX_CP + 1):
        if 0xD800 <= cp <= 0xDFFF or HANGUL_S_BASE <= cp < HANGUL_S_BASE + HANGUL_S_COUNT:
            continue
        d = unicodedata.normalize("NFKD", chars[cp])
        if d != chars[cp]:
            decomp[cp] = [ord(x) for x in d]
    compose = {}
    for cp in range(MAX_CP + 1):
        if 0xD800 <= cp <= 0xDFFF or HANGUL_S_BASE <= cp < HANGUL_S_BASE + HANGUL_S_COUNT:
            continue
        d = unicodedata.decomposition(chars[cp])
        if not d or d.startswith("<"):
            continue
        parts = [int(x, 16) for x in d.split()]
        if len(parts) != 2:
            continue
        # primary composite: canonical composition of the pair gives it back
        # (excludes composition exclusions and non-starter decompositions)
        if unicodedata.normalize("NFC", chr(parts[0]) + chr(parts[1])) == chars[cp]:
            key = (parts[0], parts[1])
            if key in compose:
                die(f"duplicate composition pair {key}")
            compose[key] = cp
    fold = {}
    for cp in range(MAX_CP + 1):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        f = chars[cp].casefold()
        if f != chars[cp]:
            fold[cp] = [ord(x) for x in f]
    return major, space, digit, ccc, decomp, compose, fold


def fmt_rows(items: list[str], per_line: int) -> str:
    lines = []
    for i in range(0, len(items), per_line):
        lines.append("    " + ", ".join(items[i:i + per_line]) + ",")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ucd-dir", type=Path, default=Path.home() / ".cache/transcribe-ucd" / GRAPHEME_UNICODE_VERSION,
                    help="cache of the Unicode 17.0.0 UCD files (downloaded from unicode.org when missing)")
    ap.add_argument("--crate-tables", type=Path, default=None,
                    help="unicode-segmentation-1.13.3/src/tables.rs to cross-check the grapheme tables against")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "src/arch/cohere_v2/unicode_data.inc")
    args = ap.parse_args()

    major, space, digit, ccc, decomp, compose, fold = py_tables()
    cat, incb_extend, incb_linker = grapheme_tables(load_ucd(args.ucd_dir))
    if args.crate_tables:
        check_against_crate(args.crate_tables, cat, incb_extend, incb_linker)

    o = []
    o.append("// GENERATED by scripts/gen_cohere_v2_unicode_data.py - do not edit.")
    o.append("//")
    o.append(f"// Python unicodedata {unicodedata.unidata_version} (CPython {sys.version.split()[0]}, the cohere_v2")
    o.append("// reference env): NFKC data, str.casefold, unicodedata.category major class,")
    o.append("// str.isspace, str.isdigit, read back from Python per code point.")
    o.append(f"// Unicode {GRAPHEME_UNICODE_VERSION} (unicode.org UCD: GraphemeBreakProperty.txt, emoji-data.txt,")
    o.append("// DerivedCoreProperties.txt InCB): the extended grapheme clusters of")
    o.append("// unicode-segmentation 1.13.3, which HF tokenizers 0.23.3 links.")
    o.append("//")
    o.append("// Included by src/arch/cohere_v2/text.cpp inside an anonymous namespace.")
    o.append("")
    o.append(f'constexpr const char * kPyUnicodeVersion       = "{unicodedata.unidata_version}";')
    o.append(f'constexpr const char * kGraphemeUnicodeVersion = "{GRAPHEME_UNICODE_VERSION}";')
    o.append("")

    # General category major class: run starts covering 0..0x10FFFF.
    cls_runs = runs(major)
    o.append("// unicodedata.category(c)[0] as a run-length table: kMajorStart[i] is the")
    o.append("// first code point of run i, kMajorClass[i] its class letter (L M N P S Z C).")
    o.append(f"constexpr uint32_t kMajorCount = {len(cls_runs)};")
    o.append("constexpr uint32_t kMajorStart[kMajorCount] = {")
    o.append(fmt_rows([f"0x{lo:X}" for lo, _, _ in cls_runs], 10))
    o.append("};")
    o.append("constexpr char kMajorClass[kMajorCount + 1] =")
    s = "".join(v for _, _, v in cls_runs)
    for i in range(0, len(s), 100):
        o.append(f'    "{s[i:i + 100]}"')
    o.append("    ;")
    o.append("")

    o.append("// Python str.isspace code points.")
    o.append(f"constexpr uint32_t kPySpace[{len(space)}] = {{")
    o.append(fmt_rows([f"0x{cp:X}" for cp in space], 10))
    o.append("};")
    o.append("")

    dr = runs(digit, default=False)
    o.append("// Python str.isdigit ranges [lo, hi].")
    o.append(f"constexpr uint32_t kPyDigit[{len(dr)}][2] = {{")
    o.append(fmt_rows([f"{{0x{lo:X}, 0x{hi:X}}}" for lo, hi, _ in dr], 6))
    o.append("};")
    o.append("")

    cr = runs(ccc, default=0)
    o.append("// Canonical combining class ranges [lo, hi, ccc] (ccc != 0).")
    o.append(f"constexpr uint32_t kCcc[{len(cr)}][3] = {{")
    o.append(fmt_rows([f"{{0x{lo:X}, 0x{hi:X}, {v}}}" for lo, hi, v in cr], 5))
    o.append("};")
    o.append("")

    def index_and_data(name: str, table: dict[int, list[int]], what: str) -> None:
        data, index = [], []
        for cp in sorted(table):
            seq = table[cp]
            if len(seq) > 255:
                die("sequence too long")
            index.append(f"{{0x{cp:X}, {len(data)}u << 8 | {len(seq)}u}}")
            data.extend(seq)
        o.append(f"// {what}: {{code point, offset << 8 | length}} into {name}Data, sorted.")
        o.append(f"constexpr uint32_t {name}Index[{len(index)}][2] = {{")
        o.append(fmt_rows(index, 4))
        o.append("};")
        o.append(f"constexpr uint32_t {name}Data[{len(data)}] = {{")
        o.append(fmt_rows([f"0x{x:X}" for x in data], 10))
        o.append("};")
        o.append("")

    index_and_data("kNfkd", decomp,
                   "Full compatibility decomposition (unicodedata.normalize('NFKD', c)) of every\n"
                   "// code point that changes, Hangul syllables excluded (algorithmic)")
    o.append("// Primary composites {first, second, composite}, sorted by (first, second);")
    o.append("// Hangul excluded (algorithmic).")
    o.append(f"constexpr uint32_t kCompose[{len(compose)}][3] = {{")
    o.append(fmt_rows([f"{{0x{a:X}, 0x{b:X}, 0x{c:X}}}" for (a, b), c in sorted(compose.items())], 4))
    o.append("};")
    o.append("")
    index_and_data("kFold", fold, "str.casefold of every code point that changes")

    gr = runs([GCB_NAMES.index(c) for c in cat], default=0)
    o.append("// Grapheme categories (unicode-segmentation GraphemeCat order).")
    o.append("enum GraphemeCat : uint8_t {")
    o.append("    " + ", ".join(f"GC_{n}" for n in GCB_NAMES) + ",")
    o.append("};")
    o.append("// Grapheme category ranges [lo, hi, cat]; code points outside are GC_Any.")
    o.append(f"constexpr uint32_t kGraphemeCat[{len(gr)}][3] = {{")
    o.append(fmt_rows([f"{{0x{lo:X}, 0x{hi:X}, GC_{GCB_NAMES[v]}}}" for lo, hi, v in gr], 4))
    o.append("};")
    o.append("")
    er = runs(incb_extend, default=False)
    o.append("// Indic_Conjunct_Break=Extend ranges [lo, hi].")
    o.append(f"constexpr uint32_t kInCBExtend[{len(er)}][2] = {{")
    o.append(fmt_rows([f"{{0x{lo:X}, 0x{hi:X}}}" for lo, hi, _ in er], 6))
    o.append("};")
    o.append("// Indic_Conjunct_Break=Linker code points.")
    o.append(f"constexpr uint32_t kInCBLinker[{len(incb_linker)}] = {{")
    o.append(fmt_rows([f"0x{cp:X}" for cp in incb_linker], 10))
    o.append("};")
    o.append("")

    args.out.write_text("\n".join(o), encoding="utf-8")
    print(f"wrote {args.out}: {len(cls_runs)} category runs, {len(space)} spaces, {len(dr)} digit ranges, "
          f"{len(cr)} ccc ranges, {len(decomp)} decompositions, {len(compose)} composites, {len(fold)} case folds, "
          f"{len(gr)} grapheme ranges, {len(er)} InCB Extend ranges, {len(incb_linker)} linkers", file=sys.stderr)


if __name__ == "__main__":
    main()
