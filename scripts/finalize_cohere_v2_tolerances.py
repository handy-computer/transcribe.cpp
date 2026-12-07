#!/usr/bin/env python3
"""
finalize_cohere_v2_tolerances.py - Stage 4 tolerance finalization for cohere_v2,
from measured evidence. Rewrites the variant's tolerance file
(--variant cohere-transcribe-2.0-nano -> tests/tolerances/cohere_v2.json,
--variant cohere-transcribe-2.0 -> tests/tolerances/cohere-transcribe-2.0.json).

Inputs (scripts/analyze_cohere_v2_drift.py outputs):
  --drift         C++ (production regime: CPU, 1 thread, C++ mel) vs the fp32
                  reference, with the float64 evaluation on the reference mel
  --drift-cppmel  the same C++ dumps vs the fp32 / float64 reference both
                  evaluated on the C++ mel (separates the frontend mechanism)

Per tensor (skill recipe, plus two localization-robust keys):
  max_abs        = max(provisional max_abs, 1.5 * observed max)
  mean_abs       = max(provisional mean_abs, 1.5 * observed mean)
  p99_abs        = max(provisional max_abs, 1.5 * observed p99)
  row_median_abs = max(provisional mean_abs, 1.5 * observed worst-row median)
Pure GGUF reads / class ids are pinned to exact 0. Every entry whose budget
grew records its mechanism and evidence; the script fails if a widened budget
exceeds 3x the fp32 reference's own error (|ref32 - ref64|), i.e. if the
widening is not explained by the reference's rounding.

With --drift-exact (default: <evidence dir>/drift.exact.json when it exists;
the 2B has it, nano does not): the drift of the reference and of the C++
against an EXACT evaluation (float64 model on a float64 frontend's mel,
scripts/cohere_v2_mel64.py). The bound then also admits 3x the reference's own
total error vs that exact evaluation (its frontend rounding included), and the
evidence records both sides' total error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXACT = {"dec.token_emb", "ctc.align.labels"}
NANO = "cohere-transcribe-2.0-nano"
TOL_FILE = {NANO: "tests/tolerances/cohere_v2.json", "cohere-transcribe-2.0": "tests/tolerances/cohere-transcribe-2.0.json"}


def evid_dir(variant: str) -> str:
    return f"reports/porting/cohere_v2/{variant}/tolerances"


EVID = evid_dir(NANO)


def sig(x: float) -> float:
    return float(f"{x:.3g}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=NANO, choices=sorted(TOL_FILE))
    ap.add_argument("--tolerances", default=None, help="file to write (default: the variant's tolerance file)")
    ap.add_argument("--provisional", default=None,
                    help="the Stage 2 provisional budgets (snapshot; never the finalized file; default "
                         "<evidence dir>/<tolerance file stem>.stage2-provisional.json)")
    ap.add_argument("--drift", default=None, help="default <evidence dir>/drift.cpu-t1.json")
    ap.add_argument("--drift-cppmel", default=None, help="default <evidence dir>/drift.cpu-t1.cppmel.json")
    ap.add_argument("--drift-exact", default=None,
                    help="default <evidence dir>/drift.exact.json if it exists: C++ and reference vs the exact "
                         "evaluation (float64 model on the float64 frontend's mel)")
    ap.add_argument("--drift-frontend", default=None,
                    help="default <evidence dir>/drift.frontend.json if it exists: the float64 model on the C++ mel "
                         "vs on the torch mel (obs), and each vs the exact evaluation")
    ap.add_argument("--frontend-effect", default=None,
                    help="max |ref64(C++ mel) - ref64(reference mel)| per tensor: the exact model's response "
                         "to the frontend difference (default <evidence dir>/frontend_effect.f64.json)")
    ap.add_argument("--frontend-ref-err", type=float, default=2.708e-4,
                    help="max |torch f32 frontend - float64 frontend| over the clips (frontend_mel_vs_f64.txt)")
    ap.add_argument("--k-bound", type=float, default=3.0)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    ev_dir = evid_dir(args.variant)
    tol_rel = TOL_FILE[args.variant]
    args.tolerances = args.tolerances or tol_rel
    args.provisional = args.provisional or f"{ev_dir}/{Path(tol_rel).stem}.stage2-provisional.json"
    args.drift = args.drift or f"{ev_dir}/drift.cpu-t1.json"
    args.drift_cppmel = args.drift_cppmel or f"{ev_dir}/drift.cpu-t1.cppmel.json"
    args.frontend_effect = args.frontend_effect or f"{ev_dir}/frontend_effect.f64.json"
    if args.drift_exact is None and (REPO / ev_dir / "drift.exact.json").exists():
        args.drift_exact = f"{ev_dir}/drift.exact.json"
    if args.drift_frontend is None and (REPO / ev_dir / "drift.frontend.json").exists():
        args.drift_frontend = f"{ev_dir}/drift.frontend.json"
    if args.variant != NANO:
        return finalize_2b(args)

    tol_path = REPO / args.tolerances
    old = json.loads((REPO / args.provisional).read_text())
    if not any(isinstance(v, dict) and v.get("_provisional") for v in old.values()):
        raise SystemExit(f"error: {args.provisional} has no _provisional entries; pass the Stage 2 snapshot")
    drift = json.loads((REPO / args.drift).read_text())["summary"]
    cmel = json.loads((REPO / args.drift_cppmel).read_text())["summary"]
    fe_eff = json.loads((REPO / args.frontend_effect).read_text())

    out: dict = {}
    widened, problems = [], []
    for name, entry in old.items():
        if name.startswith("_"):
            continue
        prov_max, prov_mean = float(entry["max_abs"]), float(entry["mean_abs"])
        new = {k: v for k, v in entry.items() if k not in ("_provisional", "max_abs", "mean_abs")}
        s = drift.get(name)
        if name in EXACT:
            if s and (s["obs"]["max_abs"] != 0.0):
                problems.append(f"{name}: expected exact, observed {s['obs']['max_abs']}")
            out[name] = {"max_abs": 0.0, "mean_abs": 0.0, **{k: v for k, v in new.items() if k == "_note"}}
            out[name]["_note"] = (entry.get("_note", "") + " Exact by construction (pure GGUF read / class ids);"
                                  " observed exactly 0 on every case.").strip()
            continue
        if not s:
            problems.append(f"{name}: no observation")
            continue
        o = s["obs"]
        fin = {
            "max_abs": max(prov_max, sig(1.5 * o["max_abs"])),
            "mean_abs": max(prov_mean, sig(1.5 * o["mean_abs"])),
            "p99_abs": max(prov_max, sig(1.5 * o["p99"])),
            "row_median_abs": max(prov_mean, sig(1.5 * o["row_median_max"])),
            "col_median_abs": max(prov_mean, sig(1.5 * o["col_median_max"])),
        }
        res = {**fin}
        grew = [k for k, prov in (("max_abs", prov_max), ("mean_abs", prov_mean)) if fin[k] > prov]
        re_c = s.get("ref_err") or {}
        re_m = (cmel.get(name) or {}).get("ref_err") or {}
        ce_m = (cmel.get(name) or {}).get("cpp_err") or {}

        is_mel = name.endswith("enc.mel.in")
        fe = args.frontend_ref_err if is_mel else (fe_eff.get(name) or {}).get("max_abs", 0.0)

        def ref_err(stat: str) -> float:
            if is_mel:
                return args.frontend_ref_err
            return max(re_c.get(stat, 0.0), re_m.get(stat, 0.0))

        if grew:
            frontend = is_mel or fe >= 0.5 * o["max_abs"]
            mech = ("fp32 rounding of the reference (the reference's own error |ref32 - ref64| vs a float64 "
                    "evaluation is the same size; the C++ is closer to float64 than the reference), concentrated "
                    "in the outlier residual channels (|x| up to ~880 encoder / ~560 decoder) and in a few "
                    "ill-conditioned frames where the FFN gating amplifies last-bit differences")
            if frontend:
                mech += ("; plus the frontend: the C++ mel (fp64 STFT) differs from torch's f32 feature extractor "
                         "by <= 3.2e-4 and is closer to a float64 frontend; evaluated on the C++ mel the "
                         "reference's own error again bounds the C++'s")
            ev = {
                "observed": {k: sig(o[k]) for k in ("max_abs", "mean_abs", "p99", "row_median_max",
                                                    "col_median_max")},
                "observed_at": f"{o['case_max']}@{o['argmax']}",
                "ref_err_max": sig(ref_err("max_abs")) if (re_c or re_m) else None,
            }
            if fe and not is_mel:
                ev["frontend_effect_f64_max"] = sig(fe)
            if is_mel:
                ev["torch_f32_frontend_vs_f64_max"] = sig(args.frontend_ref_err)
            if ce_m:
                ev["cpp_err_on_cpp_mel_max"] = sig(ce_m["max_abs"])
                ev["ref_err_on_cpp_mel_max"] = sig(re_m.get("max_abs", 0.0))
            if "noise" in s:
                ev["ref_noise_M1_vs_M4_max"] = sig(s["noise"]["max_abs"])
            res["_mechanism"] = mech
            res["_evidence"] = ev
            widened.append(name)
            # Every widened statistic must be explained by the reference's own
            # error in the same statistic plus the exact model's response to the
            # frontend difference (measured as a max; a conservative addend).
            for key, stat, floor in (("max_abs", "max_abs", prov_max), ("mean_abs", "mean_abs", prov_mean),
                                     ("p99_abs", "p99", prov_max), ("row_median_abs", "row_median_max", prov_mean),
                                     ("col_median_abs", "col_median_max", prov_mean)):
                if not (re_c or re_m or is_mel) or fin[key] <= floor:
                    continue
                bound = args.k_bound * (ref_err(stat) + (0.0 if is_mel else fe))
                if fin[key] > bound:
                    problems.append(f"{name}: {key} {fin[key]:.3g} > {args.k_bound} x (ref_err {stat} "
                                    f"{ref_err(stat):.3g} + frontend effect {fe:.3g})")
        for k, v in new.items():
            if k.startswith("_") and k not in res:
                res[k] = v
        out[name] = res

    comment = nano_comment(args, widened)
    final = {"_comment": comment, **out}
    print(f"widened: {len(widened)}; problems: {len(problems)}")
    for p in problems:
        print("  PROBLEM:", p)
    if args.write and not problems:
        tol_path.write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {tol_path}")
    return 1 if problems else 0


def nano_comment(args, widened: list[str]) -> list[str]:
    return [
        "cohere_v2 per-tensor tolerances for compare_tensors.py - FINALIZED at Stage 4 (nano).",
        "Correctness regime: reference-dtype GGUF (BF16; every BF16 weight promoted to F32 at load, exact), "
        "f32 activations, manual f32 attention, f32 convs, F32 KV cache, the production C++ mel frontend "
        "(no injection), --backend cpu --threads 1 (threads 8 bit-identical). Reference: the fp32 Transformers "
        "reference (BF16 weights upcast, dither 0) oracle packet "
        "(build/validate/cohere_v2/cohere-transcribe-2.0-nano/<case>/ref).",
        "BUILD REGIME (added at the 2B Stage 4): finalized on build/ (GGML_NATIVE=ON: i8mm "
        "compiles tinyBLAS out, F32 matmuls on ggml_vec_dot_f32) and verified unchanged on the shipped project "
        "default build (build-default/, GGML_NATIVE=OFF, no OpenMP: F32 matmuls on tinyBLAS / llamafile_sgemm): "
        "validate.py all exit 0 on both (CPU, threads 1), batch-parity golden identical on both. Against a float64 "
        "'exact' evaluation (float64 model on a float64 frontend's mel) both builds are no further than the fp32 "
        "reference in mean and p99 on every tensor; the default build exceeds it only at single extreme "
        "elements/frames of the amplified clip fleurs-cmn_hans_cn-1972 (max 1.57x). Re-measure for x86 / GPU.",
        "Recipe: max_abs = max(provisional, 1.5 x observed max); mean_abs = max(provisional, 1.5 x observed "
        "mean); p99_abs = max(provisional max_abs, 1.5 x observed p99); row_median_abs / col_median_abs = "
        "max(provisional mean_abs, 1.5 x observed worst-row / worst-column median). Provisional = the Stage 2 formula (max_abs = 1e-4 x "
        "p99|ref|, mean_abs = 1e-5 x rms). Observed = max over every non-diagnostic case.",
        "Scale-aware treatment: p99_abs holds 99% of the elements to (mostly) the magnitude formula, and "
        "row_median_abs bounds the worst frame/token's median over channels and col_median_abs the worst "
        "channel's median over frames, so the wider max_abs (outlier channels, ill-conditioned frames) cannot "
        "hide a corrupted frame, a corrupted channel or a broad regression.",
        "Dominant drift source (root cause, measured): fp32 rounding in the REFERENCE. A float64 evaluation of "
        "the same model on the same inputs (scripts/run_cohere_v2_f64_oracle.py) shows |ref32 - ref64| is "
        "about the size of |cpp - ref32| for every tensor, while |cpp - ref64| is 0.11-0.44x of it (on the C++ "
        "mel) - the C++ is closer to float64 than the reference. It concentrates in the outlier residual "
        "channels (|x| ~880 encoder, ~560 decoder vs p99 ~1.3, which the p99-based formula ignores) and in a "
        "few ill-conditioned frames (FFN gating in blocks 12-23 amplifies last-bit differences; the "
        "reference's own error peaks at the same frames). Second source: the C++ mel (fp64 STFT) vs torch's "
        "f32 frontend, <= 3.2e-4 on enc.mel.in, closer to a float64 frontend on all 31 clips.",
        "Widened vs provisional (each entry carries _mechanism and _evidence): " + ", ".join(widened) + ".",
        "Exact: dec.token_emb (GGUF read), ctc.align.labels (class ids). Entries where 1.5 x observed stays "
        "below the provisional budget keep the provisional budget.",
        "GPU backends are NOT this regime (Stage 6/7): ggml Metal's mul_mm computes F32 x F32 with half "
        "threadgroup tiles (activations and weights rounded to f16 inside the matmul); Metal tensor drift is "
        "~10^3 x CPU in late encoder blocks while transcripts stay identical (LibriSpeech 2620/2620 equal to "
        "the fp32 reference).",
        f"Bound check: every widened max_abs <= "
        f"max(provisional, {args.k_bound} x (the reference's own error + the exact model's response to the "
        f"frontend difference)).",
    ]


# ---------------------------------------------------------------------------
# 2B (cohere-transcribe-2.0). Same recipe as nano plus what the 2B review
# asked for: an exact evaluation (float64 model on a float64 frontend's mel),
# a per-entry source label from the reference-mel injection run, a
# statistic-matched bound, a "C++ no further from exact than the reference"
# check, a scale-relative per-row key (row_median_rel), and BOTH CPU builds:
# `native` (build/, GGML_NATIVE=ON: F32 matmul = ggml_vec_dot_f32) and
# `default` (build-default/, the shipped project default GGML_NATIVE=OFF:
# F32 matmul = tinyBLAS / llamafile_sgemm). Observed = max over the builds.
# Nano keeps the code above unchanged (its file is reproduced byte for byte).
# ---------------------------------------------------------------------------

STATS_2B = (("max_abs", "max_abs"), ("mean_abs", "mean_abs"), ("p99_abs", "p99"),
            ("row_median_abs", "row_median_max"), ("col_median_abs", "col_median_max"),
            ("row_median_rel", "row_median_rel_max"))
REL_FLOOR = 1e-5  # the formula level of the relative statistics (mean_abs = 1e-5 x rms)
BUILDS_2B = ("native", "default")
AGGREGATE = ("mean_abs", "p99")  # must be <= the reference's total error vs exact, every build
# Extreme statistics (one element / the worst frame / the worst channel) may exceed the reference's
# total error by at most this factor (measured, investigated: tolerances README "Per-build").
K_EXTREME = 1.6

MECH_2B = ("fp32 rounding of the reference. Against an exact evaluation (float64 model on a float64 frontend's mel) "
           "both C++ builds are no further than the fp32 reference in the aggregate statistics (mean, p99; checked "
           "per build) and within {kx}x of it at single extreme elements/frames (_evidence.cpp_total_err_vs_exact "
           "vs ref_total_err_vs_exact), so |cpp - ref32| is the reference's own error.")
MECH_2B_NOEXACT = ("fp32 rounding of the reference (no exact evaluation for this entry).")
KERNELS_2B = (" Matmul kernels (probes/gemm_kernels.txt, rel-rms at K=1280/3840): the reference's Accelerate sgemm "
              "6.4e-7/1.1e-6 (a sequential f32 sum), the shipped default build's tinyBLAS 3.2e-7/5.6e-7 (4-lane FMA "
              "accumulators), the native build's ggml_vec_dot_f32 1.7e-7/2.8e-7 (16 partial sums).")
SRC_2B = {
    "graph": (" Source: the reference's GRAPH rounding (injecting the reference mel into the default-build C++ leaves "
              "the drift at {r:.2f}x): its f32 Linear layers, amplified at a few ill-conditioned frames "
              "(fleurs-ja_jp-1744 frames 102-108: computing only the Linear layers in float64 removes 80% of the "
              "reference's error there; pt_br-1829 frame 161: 95%); largest in the outlier residual channels "
              "(encoder |x| up to ~7,000 in channel 1276, decoder ~1,200 in channels 930/648)."),
    "frontend": (" Source: the FRONTEND (with the reference mel injected the drift falls to {r:.2f}x): torch's f32 "
                 "feature extractor rounds the mel by up to 2.7e-4 (the C++ fp64-STFT mel is closer to a float64 "
                 "frontend on 31/31 clips), and the 2B amplifies input perturbations at a few frames, chiefly "
                 "through encoder layer 45's first FFN (SwiGLU channel 3395, |silu(gate) x up| ~17-25k) writing "
                 "into residual channel 756 (|x| ~800-2,200 there)."),
    "both": (" Source: BOTH the reference's graph rounding (f32 Linear, ill-conditioned frames) and its f32 frontend "
             "amplified by encoder layer 45's FFN channel 3395 (with the reference mel injected the drift is "
             "{r:.2f}x)."),
    "unmeasured": (" Source not labelled (long-form chunk: no reference-mel injection run); the chunk's exact "
                   "evaluation re-runs it as one piece (probes/chunk_exact.py). The f32 RoPE tables, which the C++ "
                   "mirrors on purpose, are a component shared with the reference at high positions "
                   "(probes/rope32_chunks.txt)."),
}

SRC_DEFAULT = (" The shipped DEFAULT build sets this budget ({keys}; budget_raised_by_default_build): its tinyBLAS F32 "
               "matmuls accumulate in 4 FMA lanes and round ~2x more than the native build's 16-partial-sum "
               "ggml_vec_dot_f32 (still ~2x less than the reference's sgemm), so its draws at the amplified "
               "frames are larger; against the exact evaluation it stays no further than the reference in mean "
               "and p99.")


def finalize_2b(args) -> int:
    import statistics

    ev_dir = evid_dir(args.variant)

    def jl(path: str, key: str = "summary") -> dict:
        p = REPO / path
        if not p.exists():
            return {}
        d = json.loads(p.read_text())
        return d[key] if key else d

    old = jl(args.provisional, key="")
    if not any(isinstance(v, dict) and v.get("_provisional") for v in old.values()):
        raise SystemExit(f"error: {args.provisional} has no _provisional entries; pass the Stage 2 snapshot")
    drift = {b: jl(f"{ev_dir}/drift.cpu-t1.{b}.json", key="") for b in BUILDS_2B}
    cmel = {b: jl(f"{ev_dir}/drift.cpu-t1.cppmel.{b}.json") for b in BUILDS_2B}
    exact = {b: jl(f"{ev_dir}/drift.exact.{b}.json") for b in BUILDS_2B}
    for b in BUILDS_2B:
        if not drift[b] or not exact[b]:
            raise SystemExit(f"error: missing evidence for build {b} in {ev_dir}")
    fresp = jl(f"{ev_dir}/drift.frontend.json")
    melref = jl(f"{ev_dir}/drift.cpu-melref.default.json")

    out: dict = {}
    widened, problems, labels, excess = [], [], {}, []
    for name, entry in old.items():
        if name.startswith("_"):
            continue
        prov_max, prov_mean = float(entry["max_abs"]), float(entry["mean_abs"])
        sb = {b: drift[b]["summary"].get(name) for b in BUILDS_2B}
        if name in EXACT:
            for b in BUILDS_2B:
                if sb[b] and sb[b]["obs"]["max_abs"] != 0.0:
                    problems.append(f"{name}: expected exact, observed {sb[b]['obs']['max_abs']} ({b})")
            out[name] = {"max_abs": 0.0, "mean_abs": 0.0,
                         "_note": (entry.get("_note", "") + " Exact by construction (pure GGUF read / class ids);"
                                   " observed exactly 0 on every case, both builds.").strip()}
            continue
        if not all(sb.values()):
            problems.append(f"{name}: no observation for " + ", ".join(b for b in BUILDS_2B if not sb[b]))
            continue
        ob = {b: sb[b]["obs"] for b in BUILDS_2B}
        o = {st: max(ob[b][st] for b in BUILDS_2B) for _, st in STATS_2B}
        set_by = {st: max(BUILDS_2B, key=lambda b: ob[b][st]) for _, st in STATS_2B}
        floors = {"max_abs": prov_max, "mean_abs": prov_mean, "p99_abs": prov_max, "row_median_abs": prov_mean,
                  "col_median_abs": prov_mean, "row_median_rel": REL_FLOOR}
        fin = {key: max(floors[key], sig(1.5 * o[stat])) for key, stat in STATS_2B}
        fin_native = {key: max(floors[key], sig(1.5 * ob["native"][stat])) for key, stat in STATS_2B}
        raised = {key: sig(ob["default"][stat] / ob["native"][stat]) if ob["native"][stat] else None
                  for key, stat in STATS_2B if fin[key] > fin_native[key]}
        res = dict(fin)
        # The reference's own errors are build-independent (same reference, same mels).
        re_c = sb["native"].get("ref_err") or {}
        re_m = (cmel["native"].get(name) or {}).get("ref_err") or {}
        ex_ref = (exact["native"].get(name) or {}).get("ref_err") or {}
        ex_cpp = {b: (exact[b].get(name) or {}).get("cpp_err") or {} for b in BUILDS_2B}
        fr_obs = (fresp.get(name) or {}).get("obs") or {}
        mr = (melref.get(name) or {}).get("obs")

        def ref_graph(stat: str) -> float:
            return max(re_c.get(stat, 0.0), re_m.get(stat, 0.0))

        grew = [k for k in ("max_abs", "mean_abs") if fin[k] > floors[k]]
        if grew:
            if name.endswith("enc.mel.in"):
                label, ratio = "frontend", 0.0
            elif mr:
                ratio = mr["max_abs"] / ob["default"]["max_abs"] if ob["default"]["max_abs"] else 1.0
                label = "frontend" if ratio <= 0.5 else "graph" if ratio >= 0.8 else "both"
            else:
                label, ratio = "unmeasured", float("nan")
            labels[name] = label
            if name.endswith("enc.mel.in"):
                mech = ("the frontend itself: torch's f32 feature extractor vs the C++ fp64-STFT mel (identical in both "
                        "builds); against a float64 frontend the C++ mel is closer on 31/31 clips and on every "
                        "long-form chunk (ref_total_err_vs_exact = |torch mel - float64 mel|, cpp_total_err_vs_exact "
                        "= |C++ mel - float64 mel|).")
            elif ex_ref:
                mech = MECH_2B.format(kx=K_EXTREME) + KERNELS_2B + SRC_2B[label].format(r=ratio)
            else:
                mech = MECH_2B_NOEXACT
            if raised:
                mech += SRC_DEFAULT.format(keys=", ".join(raised))
            ev = {
                "observed": {st: sig(o[st]) for _, st in STATS_2B},
                "observed_by_build": {b: {st: sig(ob[b][st]) for st in ("max_abs", "mean_abs", "row_median_max",
                                                                        "row_median_rel_max")}
                                      for b in BUILDS_2B},
                "observed_at": {b: f"{ob[b]['case_max']}@{ob[b]['argmax']}" for b in BUILDS_2B},
                "max_abs_set_by_build": set_by["max_abs"],
                "source_label": label,
            }
            if raised:
                ev["budget_raised_by_default_build"] = {k: {"default_over_native_observed": v,
                                                            "native_only_budget": fin_native[k]}
                                                        for k, v in raised.items()}
            for b in BUILDS_2B:
                cases = drift[b]["per_case"][name]["cases"]
                obs_max = sorted(e["obs"]["max_abs"] for e in cases.values())
                ev.setdefault("cases_above_provisional_max_abs", {})[b] = \
                    f"{sum(v > prov_max for v in obs_max)}/{len(obs_max)}"
                ev.setdefault("median_case_observed_max_abs", {})[b] = sig(statistics.median(obs_max))
            if mr:
                ev["observed_with_reference_mel_default_build"] = {
                    "max_abs": sig(mr["max_abs"]), "mean_abs": sig(mr["mean_abs"]),
                    "row_median_max": sig(mr["row_median_max"]), "ratio_max_abs": sig(ratio)}
            if re_c or re_m:
                ev["ref_graph_err_max"] = sig(ref_graph("max_abs"))
            if ex_ref:
                ev["ref_total_err_vs_exact"] = {st: sig(ex_ref[st]) for _, st in STATS_2B}
                ev["cpp_total_err_vs_exact"] = {b: {st: sig(ex_cpp[b][st]) for _, st in STATS_2B}
                                                for b in BUILDS_2B if ex_cpp[b]}
            fr = fresp.get(name) or {}
            if fr.get("ref_err") and fr.get("cpp_err"):
                ev["frontend_response_torch_mel_max"] = sig(fr["ref_err"]["max_abs"])
                ev["frontend_response_cpp_mel_max"] = sig(fr["cpp_err"]["max_abs"])
            res["_mechanism"] = mech
            res["_evidence"] = ev
            widened.append(name)
        # Bound every statistic above its floor (widened or not): k x max(the reference's own graph error +
        # the exact model's response to the frontend difference in the SAME statistic, the reference's own
        # total error vs the exact evaluation). And the root-cause claim, per build: the C++ is no further
        # from the exact evaluation than the reference in the aggregate statistics, and within K_EXTREME x
        # at single extreme elements / frames / channels.
        for key, stat in STATS_2B:
            if fin[key] <= floors[key]:
                continue
            bound = args.k_bound * max(ref_graph(stat) + fr_obs.get(stat, 0.0), ex_ref.get(stat, 0.0))
            if fin[key] > bound:
                problems.append(f"{name}: {key} {fin[key]:.3g} > {args.k_bound} x max(ref graph {ref_graph(stat):.3g}"
                                f" + frontend {fr_obs.get(stat, 0.0):.3g}, ref total {ex_ref.get(stat, 0.0):.3g})")
            if not ex_ref:
                continue
            for b in BUILDS_2B:
                c, r = ex_cpp[b].get(stat), ex_ref.get(stat)
                if c is None or r is None or c <= r:
                    continue
                lim = 1.0 if stat in AGGREGATE else K_EXTREME
                excess.append((round(c / r, 3), name, stat, b))
                if c > lim * r:
                    problems.append(f"{name}: {stat} C++ ({b}) total error vs exact {c:.3g} > {lim} x the "
                                    f"reference's {r:.3g}")
        for k, v in entry.items():
            if k.startswith("_") and k != "_provisional" and k not in res:
                res[k] = v
        out[name] = res

    final = {"_comment": comment_2b(args, widened, labels, excess), **out}
    print(f"widened: {len(widened)}; labels: " + ", ".join(f"{k} {list(labels.values()).count(k)}"
                                                          for k in ("graph", "frontend", "both", "unmeasured"))
          + f"; checked statistics where a C++ build is further from exact than the reference: {len(excess)}"
          + (f" (max {max(excess)[0]}x)" if excess else "") + f"; problems: {len(problems)}")
    for e in sorted(excess, reverse=True)[:12]:
        print("  excess:", e)
    for p in problems:
        print("  PROBLEM:", p)
    if args.write and not problems:
        (REPO / args.tolerances).write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n")
        (REPO / ev_dir / "finalize_excess.json").write_text(
            json.dumps(sorted(excess, reverse=True), indent=0) + "\n")
        print(f"wrote {REPO / args.tolerances}")
    return 1 if problems else 0


def comment_2b(args, widened: list[str], labels: dict, excess: list) -> list[str]:
    by = {k: [n for n in widened if labels.get(n) == k] for k in ("graph", "frontend", "both", "unmeasured")}
    ex_max = max((e[0] for e in excess), default=0.0)
    return [
        "cohere_v2 cohere-transcribe-2.0 (2B) per-tensor tolerances for compare_tensors.py - FINALIZED at Stage 4. Per-variant "
        "file (the 2B manifest's tolerance_file); tests/tolerances/cohere_v2.json is nano's.",
        "Correctness regime: reference-dtype GGUF (BF16; every BF16 weight promoted to F32 at load, exact), "
        "f32 activations, manual f32 attention, f32 convs, F32 KV cache, the production C++ mel frontend "
        "(no injection), --backend cpu (strict CPU, no BLAS backend) --threads 1, aarch64. Reference: "
        "the fp32 Transformers reference (BF16 weights upcast, SDPA, dither 0, torch CPU BLAS = Accelerate) oracle "
        "packet (build/validate/cohere_v2/cohere-transcribe-2.0/<case>/ref).",
        "BUILD REGIME: valid for BOTH CPU builds, measured separately; observed = max over the two. (1) default = "
        "the shipped project default on Apple Silicon (GGML_NATIVE=OFF, no OpenMP; wheel / XCFramework / Rust "
        "crate; tree build-default/): batched F32 matmuls run on tinyBLAS (llamafile_sgemm). (2) native = build/ "
        "(GGML_NATIVE=ON: i8mm compiles tinyBLAS out, F32 matmuls run on ggml_vec_dot_f32). Measured kernel "
        "rounding (rel-rms, K=1280/3840): native 1.7e-7/2.8e-7 < default 3.2e-7/5.6e-7 < the reference's "
        "Accelerate sgemm 6.4e-7/1.1e-6. Re-measure before reusing these budgets for x86, GPU or a reference "
        "regenerated on another BLAS.",
        "Recipe (nano's, scripts/finalize_cohere_v2_tolerances.py --variant cohere-transcribe-2.0): max_abs = "
        "max(provisional, 1.5 x observed max); mean_abs = max(provisional, 1.5 x observed mean); p99_abs = "
        "max(provisional max_abs, 1.5 x observed p99); row_median_abs / col_median_abs = max(provisional mean_abs, "
        "1.5 x observed worst-row / worst-column median); NEW row_median_rel = max(1e-5, 1.5 x observed). "
        "Provisional = the Stage 2 formula (max_abs = 1e-4 x p99|ref|, mean_abs = 1e-5 x rms). Observed = max "
        "over every non-diagnostic case and both builds.",
        "Detection power (honest): the absolute statistics are set by ~8 ill-conditioned clips of 31 "
        "(ja_jp-1744, pt_br-1829, ja_jp-1961, de_de-1919, ko_kr-1670/1679, es_419-1729, it_it-1694) plus the "
        "long-form zh-long chunk, whose worst frames are also unusually LOUD (ja_jp-1744 frame 102: row median "
        "|x| 13 vs ~0.08 typical), so row_median_abs is far above the formula on the late-encoder tensors and "
        "alone would not catch an additively corrupted ordinary frame. row_median_rel closes that: every "
        "frame/token's median |diff| relative to that frame's own median |ref|. p99_abs keeps 99% of the "
        "elements near the formula; col_median_abs every channel. On well-conditioned clips the observed drift "
        "is 10^3-10^4 x below the budgets (per-case budgets / a tight canary set are possible follow-ups).",
        "Root cause (measured; evidence README): the REFERENCE's fp32 rounding. Against an exact evaluation "
        "(float64 model on a float64 frontend's mel) both C++ builds are no further from it than the fp32 "
        "reference in mean and p99 on every tensor (the script enforces it per build); at single extreme "
        f"elements / frames / channels the default build exceeds the reference's total error on a few checked "
        f"statistics (max {ex_max:.2f}x; the script allows {K_EXTREME}x and lists them in finalize_excess.json): "
        "random draws of two f32 summation orders at amplified frames, investigated in the README. Two sources, "
        "labelled per entry from the default build's reference-mel injection run (_evidence.source_label): (a) "
        "the reference's GRAPH rounding - its f32 Linear layers (Accelerate sgemm, ~2x tinyBLAS and ~4x vec_dot "
        "rounding) amplified at ill-conditioned frames (ja_jp-1744 frame 102, pt_br-1829 frame 161); (b) its f32 "
        "FRONTEND (mel rounding <= 2.7e-4; the C++ mel is closer to a float64 frontend on 31/31 clips) amplified "
        "by encoder layer 45's first FFN (SwiGLU channel 3395, |silu(gate) x up| ~17-25k) into residual channel "
        "756. Why the 2B differs from nano: that layer-45 channel (nano's largest SwiGLU product is 2.4k) and "
        "twice the depth.",
        "Widened vs provisional (" + str(len(widened)) + "; each entry carries _mechanism and _evidence incl. "
        "per-build observations): graph-dominated: " + ", ".join(by["graph"]) + "; frontend-dominated: "
        + ", ".join(by["frontend"]) + "; both: " + ", ".join(by["both"]) + "; source not labelled (long-form "
        "chunks: no reference-mel injection run; exact evaluation per chunk, probes/chunk_exact.py): "
        + ", ".join(by["unmeasured"]) + ".",
        "Exact: dec.token_emb (GGUF read), ctc.align.labels (class ids). Entries where 1.5 x observed stays "
        "below the provisional budget keep the provisional budget.",
        "GPU backends are NOT this regime (Stage 6/7): ggml Metal's mul_mm computes F32 x F32 with half "
        "threadgroup tiles.",
        f"Bound check (script fails otherwise), for every statistic above its floor: <= {args.k_bound} x max(the "
        f"reference's own graph error + the exact model's response to the frontend difference, both in the same "
        f"statistic; the reference's own total error vs the exact evaluation); and per build C++ total error vs "
        f"exact <= the reference's (mean, p99) / <= {K_EXTREME} x (extreme statistics).",
    ]


if __name__ == "__main__":
    raise SystemExit(main())
