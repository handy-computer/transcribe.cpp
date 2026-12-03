#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["langid>=1.1.6", "numpy<2"]
# ///
"""
compare_target_lang.py: explicit target_lang vs target_lang=auto, per language.

Reads the score.py outputs of a FLEURS sweep
(<prefix>-<lang>.fleurs-<lang>.score.json and <prefix>-auto.fleurs-<lang>.score.json)
and reports per language: WER explicit, WER auto, delta, and how many auto
hypotheses langid.py puts in a different language than the explicit ones
(restricted to the model's 25 languages), i.e. drift to the wrong
language (issue #250). Writes a JSON summary and prints a markdown table, with
a few example drifted utterances per language.

    uv run scripts/wer/compare_target_lang.py \\
        --prefix reports/wer/nemotron-labs-unified-asr-0.6b-REF-nemo31-stock
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import re

NATIVE = {"bg": "[\u0400-\u04ff]", "ru": "[\u0400-\u04ff]", "uk": "[\u0400-\u04ff]",
          "el": "[\u0370-\u03ff\u1f00-\u1fff]"}
LATIN = "[A-Za-z\u00c0-\u024f]"


def wrong_script(lang: str, text: str) -> bool:
    """Majority of letters outside the language's script (Latin for the rest)."""
    native = NATIVE.get(lang, LATIN)
    n_native = len(re.findall(native, text))
    n_letters = sum(ch.isalpha() for ch in text)
    return n_letters > 0 and n_native < n_letters / 2


LANGS = "bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--langs", default=" ".join(LANGS))
    ap.add_argument("--examples", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import langid
    # Maltese is not in langid.py's model; it is scored on WER only.
    ident = langid.langid.LanguageIdentifier.from_modelstring(langid.langid.model, norm_probs=True)
    supported = [l for l in LANGS if l in ident.nb_classes]
    ident.set_languages(supported)

    def lid(text: str) -> str:
        return ident.classify(text)[0] if len(text.split()) >= 3 else "?"

    rows, examples = [], {}
    for L in args.langs.split():
        fe = Path(f"{args.prefix}-{L}.fleurs-{L}.score.json")
        fa = Path(f"{args.prefix}-auto.fleurs-{L}.score.json")
        if not (fe.exists() and fa.exists()):
            continue
        e, a = json.loads(fe.read_text()), json.loads(fa.read_text())
        # raw hyps (with case/punctuation) for language ID
        raw = {}
        for tag in ("explicit", "auto"):
            src = fe if tag == "explicit" else fa
            jl = src.with_name(src.name.replace(".score.json", ".jsonl"))
            raw[tag] = {r["id"]: r.get("hyp_text", "") for r in
                        (json.loads(x) for x in jl.open()) if r.get("type") != "batch_header"}
        pe = {u["id"]: u for u in e["per_utterance"]}
        drift, worse, diff = [], 0, 0
        for u in a["per_utterance"]:
            ex = pe.get(u["id"])
            if ex is None:
                continue
            ha, he = raw["auto"].get(u["id"], ""), raw["explicit"].get(u["id"], "")
            if ha != he:
                diff += 1
            if u["wer"] > ex["wer"]:
                worse += 1
            if L in supported and ha != he:
                la, le = lid(ha), lid(he)
                if la not in ("?", L) and la != le:
                    drift.append({"id": u["id"], "lid_auto": la, "wer_auto": u["wer"],
                                  "wer_explicit": ex["wer"], "ref": u["ref"][:160],
                                  "auto": ha[:160], "explicit": he[:160]})
        empty = {t: sum(1 for h in raw[t].values() if not h.strip()) for t in raw}
        script = {t: sum(1 for h in raw[t].values() if wrong_script(L, h)) for t in raw}
        drift.sort(key=lambda d: d["wer_auto"] - d["wer_explicit"], reverse=True)
        examples[L] = drift[: args.examples]
        rows.append({"lang": L, "n": e["n"], "metric": e["metric"],
                     "explicit": e["error_rate_pct"], "auto": a["error_rate_pct"],
                     "delta": round(a["error_rate_pct"] - e["error_rate_pct"], 2),
                     "hyps_differ": diff, "auto_worse_utts": worse,
                     "auto_other_language": len(drift),
                     "empty_explicit": empty["explicit"], "empty_auto": empty["auto"],
                     "wrong_script_explicit": script["explicit"], "wrong_script_auto": script["auto"],
                     "auto_other_language_by": {k: sum(1 for d in drift if d["lid_auto"] == k)
                                                for k in sorted({d["lid_auto"] for d in drift})}})

    print("| lang | n | explicit % | auto % | Δ pp | hyps differ | auto worse | empty e/a | wrong script e/a | auto other lang (langid) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        by = ", ".join(f"{k}:{v}" for k, v in sorted(r["auto_other_language_by"].items(),
                                                     key=lambda kv: -kv[1]))
        print(f"| {r['lang']} | {r['n']} | {r['explicit']:.2f} | {r['auto']:.2f} | {r['delta']:+.2f} "
              f"| {r['hyps_differ']} | {r['auto_worse_utts']} | {r['empty_explicit']}/{r['empty_auto']} "
              f"| {r['wrong_script_explicit']}/{r['wrong_script_auto']} | {r['auto_other_language']} {('(' + by + ')') if by else ''} |")
    if rows:
        me = sum(r["explicit"] for r in rows) / len(rows)
        ma = sum(r["auto"] for r in rows) / len(rows)
        print(f"| **mean** | | {me:.2f} | {ma:.2f} | {ma - me:+.2f} | | | | | |")
    out = args.out or Path(f"{args.prefix}.fleurs-target-lang-compare.json")
    out.write_text(json.dumps({"rows": rows, "examples": examples}, indent=1, ensure_ascii=False) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
