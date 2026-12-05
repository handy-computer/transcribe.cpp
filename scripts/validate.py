#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///
"""
validate.py - convention-driven numerical validation for transcribe.cpp.

Orchestrates the full validation flow: generate reference dumps, generate
C++ dumps, and compare tensors. All paths are derived from convention;
the only required input is the family name.

Usage:
    uv run scripts/validate.py ref     --family cohere
    uv run scripts/validate.py cpp     --family cohere
    uv run scripts/validate.py compare --family cohere
    uv run scripts/validate.py all     --family cohere

    # Override model source (local path instead of HF download)
    uv run scripts/validate.py all --family cohere --model /local/path

    # Override GGUF path
    uv run scripts/validate.py cpp --family cohere --gguf models/cohere-transcribe-03-2026/cohere-transcribe-03-2026-BF16.gguf

Conventions:
    Manifest:    tests/golden/{family}/*.manifest.json
    Dump script: manifest reference.entrypoint
    Python env:  scripts/envs/{family}/
    Tolerances:  tests/tolerances/{family}.json
    Audio:       samples/jfk.wav
    GGUF:        models/{slug}/ where slug starts with {family}
                 (prefers *-BF16.gguf > *-F32.gguf > *-F16.gguf > first match)
    Ref output:  build/validate/{family}/{variant}/{case}/ref/
    C++ output:  build/validate/{family}/{variant}/{case}/cpp/
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def normalize_text_for_compare(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]+", " ", text.lower()).split())


def find_repo_root(start: Path) -> Path:
    p = start.resolve()
    while p != p.parent:
        if (p / "CMakeLists.txt").exists() and (p / "scripts").is_dir():
            return p
        p = p.parent
    raise SystemExit("error: cannot locate transcribe.cpp repo root")


def load_manifest(
    repo: Path, family: str, variant: str | None = None
) -> dict[str, Any]:
    manifest_dir = repo / "tests" / "golden" / family
    if variant:
        path = manifest_dir / f"{variant}.manifest.json"
        if not path.exists():
            raise SystemExit(f"error: manifest not found: {path}")
        return json.loads(path.read_text())

    pattern = manifest_dir / "*.manifest.json"
    matches = sorted(glob.glob(str(pattern)))
    if not matches:
        raise SystemExit(
            f"error: no manifest found for family '{family}' "
            f"(looked in tests/golden/{family}/)"
        )
    if len(matches) > 1:
        names = [Path(m).stem.replace(".manifest", "") for m in matches]
        raise SystemExit(
            f"error: multiple manifests for '{family}': {names}\n"
            f"  Use --variant to pick one"
        )
    return json.loads(Path(matches[0]).read_text())


def manifest_source_model(manifest: dict[str, Any]) -> str:
    source_model = manifest.get("source_model")
    if not isinstance(source_model, dict):
        raise SystemExit("error: manifest missing source_model object")
    hf_repo = source_model.get("hf_repo")
    if not hf_repo:
        raise SystemExit("error: manifest missing source_model.hf_repo")
    return str(hf_repo)


def manifest_reference(manifest: dict[str, Any]) -> dict[str, Any]:
    reference = manifest.get("reference")
    if not isinstance(reference, dict):
        raise SystemExit("error: manifest missing reference object")
    if not reference.get("kind"):
        raise SystemExit("error: manifest missing reference.kind")
    if not reference.get("source"):
        raise SystemExit("error: manifest missing reference.source")
    if not reference.get("entrypoint"):
        raise SystemExit("error: manifest missing reference.entrypoint")
    return reference


def manifest_dump_script(repo: Path, manifest: dict[str, Any]) -> Path:
    reference = manifest_reference(manifest)
    script = repo / str(reference["entrypoint"])
    if not script.exists():
        raise SystemExit(f"error: reference entrypoint not found: {script}")
    return script


def case_audio(case) -> str:
    """A case is either a bare string (legacy) or a dict with at least
    {audio: <stem>}. Returns the audio stem."""
    if isinstance(case, str):
        return case
    if isinstance(case, dict) and "audio" in case:
        return str(case["audio"])
    raise SystemExit(f"error: malformed case in manifest: {case!r}")


def case_language(case) -> str | None:
    """Per-case language code.

    Legacy bare-string cases and dict cases that omit the field keep the
    historical default of "en". Dict cases may set language to "auto",
    "detect", or null to exercise the model's native language-detection path;
    callers should omit the language flag in that case.
    """
    if isinstance(case, dict):
        value = case.get("language", "en")
        if value is None:
            return None
        language = str(value)
        if language == "" or language.lower() in {"auto", "detect"}:
            return None
        return language
    return "en"


def case_stages(case, default: list[str]) -> list[str]:
    """Per-case dumper subcommands. Dict cases may set `stages` (e.g. a
    `longform` path instead of whole-clip encoder/decode)."""
    if isinstance(case, dict) and "stages" in case:
        stages = case["stages"]
        if not isinstance(stages, list) or not all(isinstance(s, str) for s in stages):
            raise SystemExit(f"error: case stages must be a list of strings: {case!r}")
        return list(stages)
    return list(default)


def manifest_env_dir(repo: Path, manifest: dict[str, Any], family: str) -> Path:
    """Reference env: scripts/envs/<reference.env>, else scripts/envs/<family>.
    A variant whose reference framework differs from the family's names its own."""
    env = (manifest.get("reference") or {}).get("env") or family
    return repo / "scripts" / "envs" / str(env)


def case_transcript_compare(manifest: dict[str, Any], case) -> str:
    value = manifest.get("transcript_compare", "exact")
    if isinstance(case, dict) and "transcript_compare" in case:
        value = case["transcript_compare"]
    if value is None:
        value = "exact"
    mode = str(value).lower()
    if mode not in {"exact", "normalized", "dediarized"}:
        raise SystemExit(
            f"error: unsupported transcript_compare={value!r}; "
            "expected 'exact', 'normalized', or 'dediarized'"
        )
    return mode


def dediarize_text(text: str) -> str:
    """Strip inline [start]/[Sxx]/[end] bracket spans from an emergent-diarization
    transcript, then normalize. Retained for historical validation artifacts and
    reference raw-text fields; current C++ `full_text` is already marker-free.
    Mirrors the WER harness de-diarization."""
    stripped = re.sub(r"\[[^\]]*\]", " ", text)
    return normalize_text_for_compare(stripped)


def find_gguf(repo: Path, family: str, slug: str | None = None,
              variant: str | None = None) -> Path:
    """Find a GGUF under models/.

    Discovery order:
      1. If `variant` is provided and `models/<variant>/<variant>-<Q>.gguf`
         exists, prefer it. This disambiguates families like gigaam where
         multiple manifest variants share a single hf_repo (and therefore
         a single hf-derived slug) but ship as separate per-variant GGUF
         directories.
      2. If `slug` is provided (derived from the manifest's
         source_model.hf_repo, e.g. "Qwen3-ASR-0.6B" from
         "Qwen/Qwen3-ASR-0.6B"), look for
         models/<slug>/<slug>-<QUANT>.gguf directly. This is the
         converter's output convention and is case-accurate — which
         matters for families whose HF slug does not case-fold to the
         family key (e.g. family="qwen3_asr", slug="Qwen3-ASR-0.6B").
      3. Legacy fallback: scan models/*/ for any GGUF whose stem
         starts with `family`. Kept so older manifests (or manual
         layouts) still work.

    Preferred quant order: BF16 > F32 > F16 > first match. If multiple
    variants match the fallback, the first sort-order wins; use
    --gguf to pick explicitly.
    """
    model_root = repo / "models"
    if not model_root.is_dir():
        raise SystemExit(f"error: model root not found: {model_root}")

    preferred_quants = ["BF16", "F32", "F16"]

    def lookup_in(name: str) -> Path | None:
        variant_dir = model_root / name
        if not variant_dir.is_dir():
            return None
        for quant in preferred_quants:
            candidate = variant_dir / f"{name}-{quant}.gguf"
            if candidate.exists():
                return candidate
        matches = sorted(variant_dir.glob(f"{name}-*.gguf"))
        return matches[0] if matches else None

    # 1. Manifest-variant-driven lookup (handles multi-variant families
    # sharing a single hf_repo, e.g. gigaam).
    if variant:
        found = lookup_in(variant)
        if found is not None:
            return found

    # 2. Manifest-slug-driven lookup.
    if slug:
        found = lookup_in(slug)
        if found is not None:
            return found

    # 2. Legacy family-prefix fallback.
    def for_family(paths: list[Path]) -> list[Path]:
        return [p for p in paths if p.stem.startswith(family)]

    for quant in preferred_quants:
        matches = for_family(sorted(model_root.glob(f"*/*-{quant}.gguf")))
        if matches:
            return matches[0]
    matches = for_family(sorted(model_root.glob("*/*.gguf")))
    if matches:
        return matches[0]

    hint = f" (manifest slug '{slug}' also matched nothing)" if slug else ""
    raise SystemExit(
        f"error: no GGUF files found under {model_root} for family "
        f"'{family}'{hint}.\n"
        f"  Convert a GGUF first or set --gguf."
    )


def find_cli(repo: Path) -> Path:
    for candidate in [
        repo / "build" / "bin" / "transcribe-cli",
        repo / "build" / "transcribe-cli",
        repo / "build" / "bin" / "Release" / "transcribe-cli.exe",
        repo / "build" / "bin" / "transcribe-cli.exe",
    ]:
        if candidate.exists():
            return candidate
    raise SystemExit(
        "error: transcribe-cli not found in build/bin/\n"
        "  Run: cmake --build build --target transcribe-cli\n"
        "  For --mel-from-ref and per-layer dumps, configure with\n"
        "  -DTRANSCRIBE_ENABLE_VALIDATION_HOOKS=ON (or: cmake --preset validation)."
    )


def validation_hooks_enabled(repo: Path) -> bool:
    """True if build/ was configured with the validation hooks compiled in.

    Reads build/CMakeCache.txt next to the CLI that find_cli() runs. Used to
    hard-fail --mel-from-ref against a build that would otherwise silently
    ignore it (the hook code is compiled out unless the flag is ON).
    """
    cache = repo / "build" / "CMakeCache.txt"
    try:
        for line in cache.read_text().splitlines():
            if line.startswith("TRANSCRIBE_ENABLE_VALIDATION_HOOKS:"):
                return line.rstrip().endswith("=ON")
    except OSError:
        pass
    return False


def run_cmd(cmd: list[str], repo: Path, label: str) -> None:
    print(f"\n{'=' * 60}", file=sys.stderr)
    print(f"  {label}", file=sys.stderr)
    print(f"  {' '.join(cmd)}", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)

    env = os.environ.copy()
    # Prevent uv from inheriting an active venv.
    if len(cmd) >= 2 and cmd[0] == "uv" and cmd[1] == "run":
        env.pop("VIRTUAL_ENV", None)

    result = subprocess.run(cmd, cwd=repo, env=env)
    if result.returncode != 0:
        raise SystemExit(
            f"error: {label} failed with exit code {result.returncode}"
        )


def parse_cli_transcript(output: str) -> str | None:
    for line in reversed(output.splitlines()):
        if line.startswith("text: "):
            return line[len("text: "):]
    return None


def parse_cli_language(output: str) -> dict[str, Any] | None:
    """The LANGID CLI's `language: <code> index=<i> p=<p>` line."""
    for line in output.splitlines():
        if line.startswith("language: "):
            parts = line[len("language: "):].split()
            fields = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
            return {"code": parts[0], "label_index": int(fields["index"]), "p": float(fields["p"])}
    return None


def parse_cli_segments(output: str) -> list[dict[str, int]]:
    """The VAD CLI's `segment: <i> start=<sample> end=<sample> ...` lines."""
    return [{"start": int(m[1]), "end": int(m[2])}
            for m in re.finditer(r"^\s*segment: \d+ start=(\d+) end=(\d+)", output, re.M)]


def parse_cli_turn(output: str) -> dict[str, Any] | None:
    """The TURN CLI's `turn: p=<p> ended=<0|1> threshold=<t>` line."""
    m = re.search(r"^turn: p=(\S+) ended=([01]) threshold=(\S+)", output, re.M)
    if m is None:
        return None
    return {"p": float(m[1]), "ended": m[2] == "1", "threshold": float(m[3])}


def write_cpp_transcript(
    out_dir: Path,
    *,
    family: str,
    variant: str,
    case: str,
    gguf: Path,
    backend: str,
    text: str,
) -> None:
    path = out_dir / "transcript.json"
    payload = {
        "schema": "transcribe-cpp-transcript-v1",
        "family": family,
        "variant": variant,
        "case": case,
        "text": text,
        "normalized_text": normalize_text(text),
        "source": {
            "kind": "transcribe.cpp",
            "gguf": str(gguf),
            "backend": backend,
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"  wrote {path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# nemotron3_diar: per-stage oracle layout.
#
# The diarizer's oracle is organised per stage rather than as one flat
# <case>/ref directory (see the manifest's diarization.stage_dirs):
#   <case>/encoder/{ref,cpp}          first streaming step at the default
#                                     preset (+ full-clip mel)
#   <case>/diarize/{ref,cpp}          diar.probs at the default preset
#   <case>/diarize-<preset>/{ref,cpp} diar.probs at each other preset
# One C++ run per stage; the preset is pinned on both sides (dumper
# --preset, C++ TRANSCRIBE_NEMOTRON3_DIAR_PRESET). VALIDATE_NEMOTRON3_DIAR_PRESETS
# (comma list) restricts the preset set; default = every manifest preset.
#
# VALIDATE_NEMOTRON3_DIAR_STREAM_CHUNK_MS=N adds a C++-only
# <case>/stream-<preset>/cpp per preset: the file pushed through
# transcribe_diarize_stream_* in N ms pieces, gated against that preset's ref.
#
# Forced picks (default; VALIDATE_NEMOTRON3_DIAR_FORCE_PICKS=0 disables): the
# diarize / stream C++ runs take each speaker-cache compression's selected
# frames from the reference's compress/ dumps
# (TRANSCRIBE_NEMOTRON3_DIAR_COMPRESS_FROM_REF), like reference-mel injection:
# the top-k selection is discontinuous, so fp32 GEMM noise can flip a
# near-tied pick. diar.probs then gates the graph + bookkeeping tightly; the
# unforced selection is gated by scripts/diar/check_nemotron3_diar_compress.py
# and end to end by DER/JER.
# ---------------------------------------------------------------------------

N3D_FAMILY = "nemotron3_diar"


def n3d_stages(manifest: dict[str, Any]) -> list[tuple[str, str | None]]:
    """[(stage_dir, preset)]; the encoder stage has preset None (default)."""
    diar = manifest.get("diarization") or {}
    presets = list((diar.get("presets") or {}).keys())
    default = diar.get("default_preset", "very_high_latency")
    only = os.environ.get("VALIDATE_NEMOTRON3_DIAR_PRESETS")
    if only:
        wanted = [x.strip() for x in only.split(",") if x.strip()]
        unknown = [x for x in wanted if x not in presets]
        if unknown:
            raise SystemExit(f"error: VALIDATE_NEMOTRON3_DIAR_PRESETS has unknown preset(s) {unknown}")
        presets = [x for x in presets if x in wanted]
    stages: list[tuple[str, str | None]] = [("encoder", None)]
    for pr in presets:
        stages.append(("diarize" if pr == default else f"diarize-{pr}", pr))
    return stages


def n3d_stream_stages(manifest: dict[str, Any]) -> list[tuple[str, str, str]]:
    """[(stream_stage_dir, preset, run_stage_dir)]; empty unless the env is set."""
    if not os.environ.get("VALIDATE_NEMOTRON3_DIAR_STREAM_CHUNK_MS"):
        return []
    return [(f"stream-{preset}", preset, stage) for stage, preset in n3d_stages(manifest) if preset is not None]


def n3d_force_picks(env: dict[str, str], ref_compress: Path) -> None:
    if os.environ.get("VALIDATE_NEMOTRON3_DIAR_FORCE_PICKS", "1") == "0":
        return
    if not ref_compress.is_dir():
        raise SystemExit(f"error: forced picks need the reference compress dumps at {ref_compress} "
                         "(run `validate.py ref`, or set VALIDATE_NEMOTRON3_DIAR_FORCE_PICKS=0)")
    env["TRANSCRIBE_NEMOTRON3_DIAR_COMPRESS_FROM_REF"] = str(ref_compress)


def n3d_cmd_ref(repo: Path, manifest: dict[str, Any], base_args: list[str], common_args: list[str],
                case_dir: Path, label: str) -> None:
    for stage, preset in n3d_stages(manifest):
        out_dir = case_dir / stage / "ref"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        args = list(common_args)
        args[args.index("--out") + 1] = str(out_dir)
        if preset is None:
            cmd = base_args + ["encoder"] + args
        else:
            comp = case_dir / stage / "compress"
            if comp.exists():
                shutil.rmtree(comp)
            cmd = base_args + ["diarize", "--preset", preset, "--dump-compress", str(comp)] + args
        run_cmd(cmd, repo, f"ref {stage} [{label}]")


def n3d_cmd_cpp(repo: Path, manifest: dict[str, Any], base_cmd: list[str], audio: Path,
                case_dir: Path, label: str) -> str:
    """Run one C++ pass per stage; returns the last CLI transcript line."""
    transcript = ""
    for stage, preset in n3d_stages(manifest):
        out_dir = case_dir / stage / "cpp"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        env = os.environ.copy()
        env["TRANSCRIBE_DUMP_DIR"] = str(out_dir)
        if preset is None:
            env["TRANSCRIBE_NEMOTRON3_DIAR_ENCODER_DUMP"] = "1"
        else:
            env["TRANSCRIBE_NEMOTRON3_DIAR_PRESET"] = preset
            n3d_force_picks(env, case_dir / stage / "compress")
        cmd = base_cmd + [str(audio)]
        print(f"\n  cpp {stage} [{label}] TRANSCRIBE_DUMP_DIR={out_dir}", file=sys.stderr)
        result = subprocess.run(cmd, cwd=repo, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        if result.returncode != 0:
            print(result.stdout or "", end="")
            raise SystemExit(f"error: cpp {stage} [{label}] failed with exit code {result.returncode}")
        # The encoder stage gates the first streaming step (+ mel); diar.probs
        # belongs to the diarize stages. Drop each stage's out-of-scope dumps
        # so they are not reported as missing on the reference side.
        for pat in (["diar.probs.*"] if preset is None else ["enc.mel.in.*"]):
            for f in out_dir.glob(pat):
                f.unlink()
        transcript = parse_cli_transcript(result.stdout or "") or transcript
    stream_ms = os.environ.get("VALIDATE_NEMOTRON3_DIAR_STREAM_CHUNK_MS", "")
    for stage, preset, run_stage in n3d_stream_stages(manifest):
        out_dir = case_dir / stage / "cpp"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        env = os.environ.copy()
        env["TRANSCRIBE_DUMP_DIR"] = str(out_dir)
        env["TRANSCRIBE_NEMOTRON3_DIAR_PRESET"] = preset
        n3d_force_picks(env, case_dir / run_stage / "compress")
        cmd = base_cmd + ["--stream-chunk-ms", stream_ms, str(audio)]
        print(f"\n  cpp {stage} [{label}] {stream_ms} ms pieces", file=sys.stderr)
        result = subprocess.run(cmd, cwd=repo, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        if result.returncode != 0:
            print(result.stdout or "", end="")
            raise SystemExit(f"error: cpp {stage} [{label}] failed with exit code {result.returncode}")
    return transcript


def n3d_compare_pairs(repo: Path, family: str, variant: str, case_name: str,
                      manifest: dict[str, Any]) -> list[tuple[str, Path, Path]]:
    case_dir = repo / "build" / "validate" / family / variant / case_name
    pairs = [(f"{case_name}/{stage}", case_dir / stage / "cpp", case_dir / stage / "ref")
             for stage, _ in n3d_stages(manifest)]
    pairs += [(f"{case_name}/{stage}", case_dir / stage / "cpp", case_dir / run_stage / "ref")
              for stage, _, run_stage in n3d_stream_stages(manifest)]
    return pairs


def cmd_ref(args: argparse.Namespace) -> int:
    repo = find_repo_root(Path(__file__).parent)
    manifest = load_manifest(repo, args.family, getattr(args, "variant", None))
    variant = manifest["variant"]
    reference = manifest_reference(manifest)
    model = args.model or manifest_source_model(manifest)
    if not model:
        raise SystemExit("error: no model specified and none in manifest")

    dump_script = manifest_dump_script(repo, manifest)
    env_dir = manifest_env_dir(repo, manifest, args.family)

    cases = manifest.get("cases", ["jfk"])
    for case in cases:
        case_name = case_audio(case)
        language = case_language(case)
        audio = repo / "samples" / f"{case_name}.wav"
        if not audio.exists():
            raise SystemExit(f"error: audio not found: {audio}")

        out_dir = repo / "build" / "validate" / args.family / variant / case_name / "ref"
        if args.family != N3D_FAMILY:
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True)

        base_args = [
            "uv", "run", "--project", str(env_dir),
            str(dump_script),
        ]
        common_args = [
            "--model", str(model),
            "--audio", str(audio),
            "--out", str(out_dir),
            "--torch-threads", "1",
        ]
        if language is not None:
            common_args += ["--language", language]

        # Pin the HF revision when the manifest declares one and the
        # family's dumper accepts --revision. The dumper itself ignores
        # --revision when --model resolves to a local directory. The gigaam
        # dumper loads its own pinned commit and refuses a different one.
        hf_revision = (manifest.get("source_model") or {}).get("hf_revision")
        if hf_revision and args.family in ("qwen3_asr", "granite_nar", "granite5_ctc", "ecapa_tdnn", "gigaam",
                                          "smart_turn"):
            common_args += ["--revision", str(hf_revision)]

        # Forward any manifest-declared dumper args verbatim. Used today
        # for parakeet-unified-en-0.6b, which needs --offline-only to
        # force att_context_style='regular' (its v1 C++ port targets
        # offline / full-context mode). Cache-aware streaming variants
        # like nemotron-speech-streaming-en-0.6b deliberately omit this
        # so their native chunked_limited style is preserved.
        extra_dump_args = reference.get("dump_args") or []
        if not isinstance(extra_dump_args, list) or not all(
            isinstance(a, str) for a in extra_dump_args
        ):
            raise SystemExit(
                f"error: manifest reference.dump_args must be a list of strings; "
                f"got {extra_dump_args!r}"
            )
        common_args += list(extra_dump_args)

        # Run both encoder and decode subcommands. Some families dump
        # everything from decode (cohere); others split encoder and
        # decoder intermediates across subcommands (parakeet). Running
        # both is safe — if a tensor is dumped by both, the decode
        # pass overwrites the encoder pass (same values).
        #
        # Sortformer is an encoder-diarizer: the offline forward (encoder
        # subcommand) emits the offline gate tensors; the streaming `diarize`
        # subcommand emits diar.probs (AOSC/FIFO path). VALIDATE_SORTFORMER_PRESET
        # selects a matching streaming operating point on both the reference
        # (--preset) and the C++ side (TRANSCRIBE_SORTFORMER_STREAM_PRESET in
        # cmd_cpp); unset -> the checkpoint-shipped cfg (single chunk on the
        # short oracle, i.e. diar.probs == diar.preds_offline).
        # VALIDATE_SORTFORMER_STREAM_CHUNK_MS=N: cmd_cpp gates a stream's
        # diar.probs (N ms pieces) instead of the run's.
        #
        # ecapa_tdnn (language ID) is one forward pass: the `encoder`
        # subcommand dumps the front end, encoder, classifier and
        # prediction.json from a single classify_batch call. smart_turn (TURN)
        # is one forward pass too: `encoder` dumps every stage and turn.json.
        if args.family == N3D_FAMILY:
            n3d_cmd_ref(repo, manifest, base_args, common_args, out_dir.parent,
                        f"{args.family}/{variant}/{case_name}/{reference['kind']}")
            continue
        if args.family == "sortformer":
            stages = ["encoder", "diarize"]
        elif args.family in ("ecapa_tdnn", "silero_vad", "smart_turn"):
            stages = ["encoder"]
        else:
            stages = case_stages(case, ["encoder", "decode"])
        sf_preset = os.environ.get("VALIDATE_SORTFORMER_PRESET")
        for stage in stages:
            stage_args = list(common_args)
            if args.family == "sortformer" and stage == "diarize" and sf_preset:
                stage_args += ["--preset", sf_preset]
            cmd = base_args + [stage] + stage_args
            run_cmd(
                cmd,
                repo,
                f"ref {stage} [{args.family}/{variant}/{case_name}/{reference['kind']}]",
            )

    return 0


def cmd_cpp(args: argparse.Namespace) -> int:
    repo = find_repo_root(Path(__file__).parent)
    manifest = load_manifest(repo, args.family, getattr(args, "variant", None))
    variant = manifest["variant"]
    cli = find_cli(repo)
    slug = manifest_source_model(manifest).split("/", 1)[-1]
    gguf = Path(args.gguf) if args.gguf else find_gguf(
        repo, args.family, slug, variant=variant)

    cases = manifest.get("cases", ["jfk"])
    for case in cases:
        case_name = case_audio(case)
        language = case_language(case)
        audio = repo / "samples" / f"{case_name}.wav"
        if not audio.exists():
            raise SystemExit(f"error: audio not found: {audio}")

        if args.family == N3D_FAMILY:
            base_cmd = [str(cli), "--backend", args.backend,
                        "--threads", os.environ.get("VALIDATE_CPP_THREADS", "1"), "-m", str(gguf)]
            case_dir = repo / "build" / "validate" / args.family / variant / case_name
            n3d_cmd_cpp(repo, manifest, base_cmd, audio, case_dir, f"{args.family}/{case_name}")
            continue

        out_dir = repo / "build" / "validate" / args.family / variant / case_name / "cpp"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        env = os.environ.copy()
        env["TRANSCRIBE_DUMP_DIR"] = str(out_dir)
        # Manifest-declared C++ env for the correctness regime (e.g. NO_FLASH).
        for key, value in (manifest.get("cpp_env") or {}).items():
            env[str(key)] = str(value)

        # Sortformer: keep the C++ streaming operating point in lockstep with
        # the reference `diarize --preset` (see cmd_ref) so the diar.probs
        # tensors are comparable. Also enable the offline full-context forward
        # so the enc.* / diar.preds_offline parity tensors are dumped (it is
        # gated off by default because it is O(T^2) over the whole clip and
        # would OOM on long DER audio).
        if args.family == "sortformer":
            env["TRANSCRIBE_SORTFORMER_OFFLINE_DUMP"] = "1"
            sf_preset = os.environ.get("VALIDATE_SORTFORMER_PRESET")
            if sf_preset:
                env["TRANSCRIBE_SORTFORMER_STREAM_PRESET"] = sf_preset

        # Whisper: by default, exercise the production C++ MelFrontend so
        # the per-tensor compare covers the full mel→encoder→decoder
        # pipeline. The env-var ref-mel injection is preserved as an
        # opt-in debug knob (--mel-from-ref): when a regression fires,
        # re-running with --mel-from-ref isolates whether the drift
        # originates in the C++ mel or downstream in the graph. Defaulting
        # to ref-mel hid a base.en regression once (the mel-precision
        # change in 4613129); we don't want that blind spot back.
        if args.family == "whisper" and getattr(args, "mel_from_ref", False):
            if not validation_hooks_enabled(repo):
                raise SystemExit(
                    "error: --mel-from-ref requires validation hooks compiled "
                    "in, but build/ has TRANSCRIBE_ENABLE_VALIDATION_HOOKS=OFF "
                    "(the hook is compiled out and would be silently ignored).\n"
                    "  Reconfigure: cmake --preset validation && "
                    "cmake --build build --target transcribe-cli"
                )
            ref_dir = repo / "build" / "validate" / args.family / variant / case_name / "ref"
            env["TRANSCRIBE_MEL_FROM_REF"] = str(ref_dir)

        cmd = [
            str(cli),
            "--backend", args.backend,
            # Default 1 thread for the documented reproducible gate; ggml CPU
            # parallelizes over independent output rows (full per-element
            # reductions), so VALIDATE_CPP_THREADS>1 only speeds the dump up —
            # the compared tensors are bit-identical.
            "--threads", os.environ.get("VALIDATE_CPP_THREADS", "1"),
            "-m", str(gguf),
        ]
        if language is not None:
            cmd += ["--language", language]
        if args.family == "whisper":
            cmd += ["--timestamps", "none"]
        if args.family in ("sensevoice", "parakeet"):
            # The reference dumper emits the raw token stream including
            # control / language tags (sensevoice: language / event /
            # emotion / itn; multilingual parakeet: the <xx-XX> language
            # tag from auto language detection). The production C++ path
            # strips these by default, so the validate dump must pass
            # --raw-tokens to keep them and match the reference exactly.
            cmd += ["--raw-tokens"]
        if args.family in ("sensevoice", "funasr_nano"):
            # Pin ITN off rather than inheriting the run-time default, which
            # is per-variant and can change (sensevoice and
            # fun-asr-mlt-nano-2512 default to ITN *on* so an unconfigured
            # caller gets readable text). The reference dumpers always run
            # `itn=False`, and ITN is not cosmetic on either side: sensevoice
            # selects a different textnorm prefix *embedding* prepended to
            # the encoder input, and funasr_nano changes the prompt token
            # sequence. Inheriting the default would compare C++ ITN-on
            # tensors against ITN-off reference tensors and fail the gate for
            # a reason that has nothing to do with numerics. Explicit for both
            # families so the run-time default cannot silently break the
            # gate. scripts/wer/run.py pins per variant instead, since MLT's
            # published WER is measured with ITN on.
            cmd += ["--no-itn"]
        cmd.append(str(audio))

        print(f"\n{'=' * 60}", file=sys.stderr)
        print(f"  cpp dump [{args.family}/{case_name}]", file=sys.stderr)
        print(f"  TRANSCRIBE_DUMP_DIR={out_dir}", file=sys.stderr)
        print(f"  {' '.join(cmd)}", file=sys.stderr)
        print(f"{'=' * 60}", file=sys.stderr)

        result = subprocess.run(
            cmd,
            cwd=repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.stdout:
            print(result.stdout, end="")
        if result.returncode != 0:
            raise SystemExit(
                f"error: cpp dump [{args.family}/{case_name}] failed "
                f"with exit code {result.returncode}"
            )
        stream_ms = os.environ.get("VALIDATE_SORTFORMER_STREAM_CHUNK_MS")
        if args.family == "sortformer" and stream_ms:
            # Stream stage: the streamed diar.probs replace the run's dump.
            stream_dir = out_dir.parent / "cpp-stream"
            if stream_dir.exists():
                shutil.rmtree(stream_dir)
            stream_dir.mkdir(parents=True)
            stream_env = dict(env)
            stream_env["TRANSCRIBE_DUMP_DIR"] = str(stream_dir)
            stream_env.pop("TRANSCRIBE_SORTFORMER_OFFLINE_DUMP", None)
            stream_cmd = cmd[:-1] + ["--stream-chunk-ms", stream_ms, cmd[-1]]
            print(f"  stream [{args.family}/{case_name}]: {' '.join(stream_cmd)}", file=sys.stderr)
            sres = subprocess.run(stream_cmd, cwd=repo, env=stream_env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            if sres.returncode != 0:
                print(sres.stdout or "", end="")
                raise SystemExit(f"error: cpp stream dump [{args.family}/{case_name}] failed "
                                 f"with exit code {sres.returncode}")
            for suffix in (".f32", ".json"):
                shutil.copyfile(stream_dir / f"diar.probs{suffix}", out_dir / f"diar.probs{suffix}")
            print(f"  diar.probs <- streamed ({stream_ms} ms pieces)", file=sys.stderr)
        if manifest.get("role") == "vad":
            # A VAD model: its behavioural artifact is the speech segments,
            # compared against the reference's segments.json.
            segments = parse_cli_segments(result.stdout or "")
            (out_dir / "segments.json").write_text(json.dumps({"segments": segments}, indent=2) + "\n")
            print(f"  wrote {out_dir / 'segments.json'}", file=sys.stderr)
            continue
        if manifest.get("role") == "turn":
            # A turn model: its behavioural artifacts are the clip score and
            # the decision, compared against the reference's turn.json.
            turn = parse_cli_turn(result.stdout or "")
            if turn is None:
                raise SystemExit(f"error: cpp dump [{args.family}/{case_name}] did not emit a turn line")
            (out_dir / "turn.json").write_text(json.dumps(turn, indent=2) + "\n")
            print(f"  wrote {out_dir / 'turn.json'}", file=sys.stderr)
            continue
        transcript = parse_cli_transcript(result.stdout or "")
        if transcript is None and "speaker segments:" in (result.stdout or ""):
            continue  # a diarizer has no transcript
        prediction = parse_cli_language(result.stdout or "") if transcript is None else None
        if prediction is not None:
            # A language ID model: its behavioural artifact is the top-1
            # label, compared against the reference's prediction.json.
            (out_dir / "prediction.json").write_text(json.dumps(prediction, indent=2) + "\n")
            print(f"  wrote {out_dir / 'prediction.json'}", file=sys.stderr)
            continue
        if transcript is None:
            raise SystemExit(
                f"error: cpp dump [{args.family}/{case_name}] did not emit a transcript line"
            )
        write_cpp_transcript(
            out_dir,
            family=args.family,
            variant=variant,
            case=case_name,
            gguf=gguf,
            backend=args.backend,
            text=transcript,
        )

    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    repo = find_repo_root(Path(__file__).parent)
    manifest = load_manifest(repo, args.family, getattr(args, "variant", None))
    variant = manifest["variant"]

    # Prefer per-variant tolerances declared in the manifest; fall
    # back to the family default. This lets larger variants (e.g.
    # Qwen3-ASR-1.7B vs 0.6B) carry scaled limits without stomping on
    # the family file.
    manifest_tol = manifest.get("tolerance_file")
    if manifest_tol:
        tolerances = repo / manifest_tol
    else:
        tolerances = repo / "tests" / "tolerances" / f"{args.family}.json"
    if not tolerances.exists():
        print(
            f"warning: no tolerance file at {tolerances}, using defaults",
            file=sys.stderr,
        )
        tolerances = None

    compare_script = repo / "scripts" / "compare_tensors.py"
    report_mode = getattr(args, "report", False)

    cases = manifest.get("cases", ["jfk"])
    all_passed = True
    compare_outputs: list[dict[str, Any]] = []
    transcript_results: list[dict[str, Any]] = []
    cmd_log: list[dict[str, Any]] = []

    pairs: list[tuple[Any, str, Path, Path]] = []
    for case in cases:
        case_name = case_audio(case)
        if args.family == N3D_FAMILY:
            for label, cdir, rdir in n3d_compare_pairs(repo, args.family, variant, case_name, manifest):
                pairs.append((case, label, cdir, rdir))
        else:
            base = repo / "build" / "validate" / args.family / variant / case_name
            pairs.append((case, case_name, base / "cpp", base / "ref"))

    for case, case_name, cpp_dir, ref_dir in pairs:

        if not cpp_dir.exists():
            print(f"SKIP {case_name}: no C++ dumps at {cpp_dir}", file=sys.stderr)
            all_passed = False
            continue
        if not ref_dir.exists():
            print(f"SKIP {case_name}: no reference dumps at {ref_dir}", file=sys.stderr)
            all_passed = False
            continue

        cmd = [
            "uv", "run", str(compare_script),
            str(cpp_dir), str(ref_dir),
        ]
        if tolerances:
            cmd += ["--tolerances", str(tolerances)]

        print(f"\n{'=' * 60}", file=sys.stderr)
        print(f"  compare [{args.family}/{case_name}]", file=sys.stderr)
        print(f"{'=' * 60}", file=sys.stderr)

        if report_mode:
            result = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr, file=sys.stderr)
            compare_outputs.append({
                "case": case_name,
                "returncode": result.returncode,
                "stdout": result.stdout or "",
                "stderr": result.stderr or "",
            })
        else:
            result = subprocess.run(cmd, cwd=repo)
        cmd_log.append({"case": case_name, "cmd": cmd, "returncode": result.returncode})
        if result.returncode != 0:
            all_passed = False

        # Transcript comparison: if the reference produced a transcript.json,
        # verify the C++ transcript. Manifests can opt into normalized compare
        # for models whose generation differs only in punctuation/casing.
        #
        # Sortformer is a diarizer: it has no text transcript (the C++ CLI
        # emits speaker segments, not `text`). Its behavioral artifact is the
        # diar.probs tensor, gated above; the `diarize` stage's segment lines
        # are informational only, so skip the text-transcript comparison.
        # Language ID: the gate is the top-1 label index, C++ vs reference.
        # The case's expected_language is informational (the reference itself
        # may miss it); it is reported, never gated.
        ref_prediction = ref_dir / "prediction.json"
        if ref_prediction.exists():
            ref_pred = json.loads(ref_prediction.read_text())
            cpp_prediction = cpp_dir / "prediction.json"
            cpp_pred = (json.loads(cpp_prediction.read_text()) if cpp_prediction.exists()
                        else {"code": "<missing prediction.json>"})
            match = cpp_pred.get("label_index") == ref_pred["label_index"]
            all_passed = all_passed and match
            transcript_results.append({"case": case_name, "match": match, "mode": "label",
                                       "reference": ref_pred["code"], "cpp": cpp_pred["code"]})
            expected = case.get("expected_language") if isinstance(case, dict) else None
            print(f"\n  Prediction: {'ok' if match else 'FAIL'} c++ {cpp_pred['code']!r}, "
                  f"reference {ref_pred['code']!r}, expected {expected!r}")

        # VAD: the gate is exact speech-segment parity (sample positions).
        # A missing artifact on either side is a failure, not a skip.
        if manifest.get("role") == "vad":
            ref_segs, cpp_segs = ((json.loads(f.read_text())["segments"] if f.exists() else None)
                                  for f in (ref_dir / "segments.json", cpp_dir / "segments.json"))
            match = ref_segs is not None and cpp_segs == ref_segs
            all_passed = all_passed and match
            transcript_results.append({"case": case_name, "match": match, "mode": "segments",
                                       "reference": ref_segs, "cpp": cpp_segs})
            if match:
                print(f"\n  Segments: ok ({len(ref_segs)} identical)")
            else:
                print(f"\n  Segments: FAIL\n    reference: {ref_segs}\n    c++:       {cpp_segs}")

        # TURN: the gate is the clip score within the manifest's p tolerance,
        # the same threshold and decision (per-frame tracks are tensors above). A
        # missing artifact on either side is a failure.
        if manifest.get("role") == "turn":
            ref_turn, cpp_turn = ((json.loads(f.read_text()) if f.exists() else None)
                                  for f in (ref_dir / "turn.json", cpp_dir / "turn.json"))
            p_tol = float((manifest.get("turn") or {}).get("p_abs_tolerance", 1e-4))
            ok = ref_turn is not None and cpp_turn is not None
            dp = abs(cpp_turn["p"] - ref_turn["p"]) if ok else float("inf")
            ok = (ok and dp <= p_tol and cpp_turn["ended"] == ref_turn["ended"]
                  and cpp_turn["threshold"] == ref_turn.get("threshold"))
            all_passed = all_passed and ok
            transcript_results.append({"case": case_name, "match": ok, "mode": "turn",
                                       "reference": ref_turn, "cpp": cpp_turn, "p_abs_diff": dp})
            if ok:
                print(f"\n  Turn: ok (p {cpp_turn['p']:.6f}, |dp| {dp:.2e} <= {p_tol:.0e}, "
                      f"ended {cpp_turn['ended']})")
            else:
                print(f"\n  Turn: FAIL\n    reference: {ref_turn and {k: ref_turn.get(k) for k in ('p', 'ended', 'threshold')}}"
                      f"\n    c++:       {cpp_turn and {k: cpp_turn.get(k) for k in ('p', 'ended', 'threshold')}}")

        ref_transcript = ref_dir / "transcript.json"
        if ref_transcript.exists() and args.family not in ("sortformer", N3D_FAMILY):
            transcript_compare = case_transcript_compare(manifest, case)
            ref_data = json.loads(ref_transcript.read_text())
            ref_text = str(ref_data.get("text", ""))
            cpp_transcript = cpp_dir / "transcript.json"
            if not cpp_transcript.exists():
                print(
                    f"FAIL transcript: missing C++ transcript artifact: {cpp_transcript}",
                    file=sys.stderr,
                )
                all_passed = False
                transcript_results.append({
                    "case": case_name, "match": False,
                    "reason": "missing C++ transcript artifact",
                })
                continue

            cpp_data = json.loads(cpp_transcript.read_text())
            cpp_text = str(cpp_data.get("text", ""))
            if transcript_compare == "exact":
                ref_compare = ref_text
                cpp_compare = cpp_text
            elif transcript_compare == "dediarized":
                ref_compare = dediarize_text(ref_text)
                cpp_compare = dediarize_text(cpp_text)
            else:
                ref_compare = normalize_text_for_compare(ref_text)
                cpp_compare = normalize_text_for_compare(cpp_text)
            match = cpp_compare == ref_compare
            transcript_results.append({
                "case": case_name, "match": match,
                "reference": ref_text, "cpp": cpp_text,
                "mode": transcript_compare,
            })
            if not match:
                print(f"\nFAIL transcript mismatch ({transcript_compare})")
                print(f"  reference: {ref_text!r}")
                print(f"  c++:       {cpp_text!r}")
                if transcript_compare != "exact":
                    print(f"  reference normalized: {ref_compare!r}")
                    print(f"  c++ normalized:       {cpp_compare!r}")
                all_passed = False
            else:
                print(f"\n  Transcript: ok ({transcript_compare}) {cpp_text!r}")

    if report_mode:
        write_report_bundle(
            repo=repo,
            family=args.family,
            variant=variant,
            compare_outputs=compare_outputs,
            transcript_results=transcript_results,
            cmd_log=cmd_log,
            overall_passed=all_passed,
        )

    return 0 if all_passed else 1


def cmd_mel(args: argparse.Namespace) -> int:
    repo = find_repo_root(Path(__file__).parent)
    manifest = load_manifest(repo, args.family, getattr(args, "variant", None))
    variant = manifest["variant"]
    if args.family != "whisper":
        print("mel parity is currently only defined for whisper", file=sys.stderr)
        return 0

    cli = find_cli(repo)
    slug = manifest_source_model(manifest).split("/", 1)[-1]
    gguf = Path(args.gguf) if getattr(args, "gguf", None) else find_gguf(
        repo, args.family, slug, variant=variant)
    compare_script = repo / "scripts" / "compare_tensors.py"
    cases = manifest.get("cases", ["jfk"])
    all_passed = True

    for case in cases:
        case_name = case_audio(case)
        language = case_language(case)
        audio = repo / "samples" / f"{case_name}.wav"
        if not audio.exists():
            raise SystemExit(f"error: audio not found: {audio}")

        out_dir = repo / "build" / "validate" / args.family / variant / case_name / "mel_cpp"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        env = os.environ.copy()
        env["TRANSCRIBE_DUMP_DIR"] = str(out_dir)
        # Manifest-declared C++ env for the correctness regime (e.g. NO_FLASH).
        for key, value in (manifest.get("cpp_env") or {}).items():
            env[str(key)] = str(value)
        env.pop("TRANSCRIBE_MEL_FROM_REF", None)

        cmd = [
            str(cli),
            "--backend", getattr(args, "backend", "cpu"),
            "--threads", "1",
            "-m", str(gguf),
            "--timestamps", "none",
            str(audio),
        ]
        if language is not None:
            cmd[-1:-1] = ["--language", language]

        print(f"\n{'=' * 60}", file=sys.stderr)
        print(f"  mel parity cpp dump [{args.family}/{case_name}]", file=sys.stderr)
        print(f"  TRANSCRIBE_DUMP_DIR={out_dir}", file=sys.stderr)
        print(f"  {' '.join(cmd)}", file=sys.stderr)
        print(f"{'=' * 60}", file=sys.stderr)

        result = subprocess.run(
            cmd, cwd=repo, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if result.stdout:
            print(result.stdout, end="")
        if result.returncode != 0:
            all_passed = False
            continue

        ref_dir = repo / "build" / "validate" / args.family / variant / case_name / "ref"
        with tempfile.TemporaryDirectory() as td:
            tol = Path(td) / "mel-tolerances.json"
            # fp32 STFT path: worst observed drift on librispeech-style
            # speech is 3.4e-4 max_abs (german) at peak signal ~1.4 →
            # ~2.5e-4 relative. 5e-4 leaves headroom for new clips
            # without crossing into territory that would shift WER.
            tol.write_text(json.dumps({
                "enc.mel.in": {"max_abs": 5e-4, "mean_abs": 5e-6},
            }) + "\n")
            cmp_cmd = [
                "uv", "run", str(compare_script),
                str(out_dir), str(ref_dir),
                "--max-abs", "1e9",
                "--mean-abs", "1e9",
                "--tolerances", str(tol),
                "--quiet",
            ]
            print(f"\n{'=' * 60}", file=sys.stderr)
            print(f"  mel parity compare [{args.family}/{case_name}]", file=sys.stderr)
            print(f"{'=' * 60}", file=sys.stderr)
            cmp = subprocess.run(cmp_cmd, cwd=repo)
            if cmp.returncode != 0:
                all_passed = False

    return 0 if all_passed else 1


def git_head_sha(repo: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo, capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write_report_bundle(
    *,
    repo: Path,
    family: str,
    variant: str,
    compare_outputs: list[dict[str, Any]],
    transcript_results: list[dict[str, Any]],
    cmd_log: list[dict[str, Any]],
    overall_passed: bool,
) -> Path:
    """Write an ephemeral validation report bundle.

    The bundle captures what's not reproducible from git alone: the compare
    stdout, exact command invocations, and transcript comparison at this
    moment. The manifest, tolerance file, and compare_tensors.py live in the
    repo — pin them via `validated_at_sha` (the git HEAD at bundle time)
    rather than duplicating them here.
    """
    now = dt.datetime.now(dt.UTC)
    ts = now.strftime("%Y%m%dT%H%M%SZ")
    sha = git_head_sha(repo)
    bundle_id = f"{ts}-{sha[:7]}" if sha != "unknown" else ts

    bundle_dir = repo / "reports" / "porting" / family / variant / bundle_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    (bundle_dir / "commands.json").write_text(
        json.dumps({"validated_at_sha": sha, "commands": cmd_log}, indent=2) + "\n"
    )

    summary = [
        f"# Validation Report — {family}/{variant}",
        "",
        f"- Generated: {now.isoformat().replace('+00:00', 'Z')}",
        f"- Repo SHA: `{sha}`",
        f"- Overall: **{'PASS' if overall_passed else 'FAIL'}**",
        "",
    ]
    for co in compare_outputs:
        summary += [
            f"## compare_tensors — {co['case']}",
            "",
            f"Exit code: `{co['returncode']}`",
            "",
            "```",
            co["stdout"].rstrip() or "(no stdout)",
            "```",
            "",
        ]
    if transcript_results:
        summary += ["## Transcript comparison", ""]
        for tr in transcript_results:
            summary.append(f"### {tr['case']}")
            summary.append("")
            if tr["match"]:
                summary.append(f"- Match: **yes**")
                summary.append(f"- Mode: `{tr.get('mode', 'exact')}`")
                summary.append(f"- text: `{tr.get('cpp', '')!r}`")
            else:
                summary.append(f"- Match: **no**")
                summary.append(f"- Mode: `{tr.get('mode', 'exact')}`")
                if "reason" in tr:
                    summary.append(f"- Reason: {tr['reason']}")
                else:
                    summary.append(f"- reference: `{tr.get('reference', '')!r}`")
                    summary.append(f"- c++:       `{tr.get('cpp', '')!r}`")
            summary.append("")
    (bundle_dir / "summary.md").write_text("\n".join(summary))

    repro = f"""# Reproducing this validation run

Check out repo at SHA `{sha}`, then run:

```bash
uv run scripts/validate.py all --family {family} --variant {variant}
```

Or step by step:

```bash
uv run scripts/validate.py ref     --family {family} --variant {variant}
uv run scripts/validate.py cpp     --family {family} --variant {variant}
uv run scripts/validate.py compare --family {family} --variant {variant}
```

Inputs (all version-controlled; pinned by `validated_at_sha` in commands.json):

- Golden manifest: `tests/golden/{family}/{variant}.manifest.json`
- Tolerance file: `tests/tolerances/{family}.json`
- Comparator: `scripts/compare_tensors.py`

Bundle contents are ephemeral evidence — the compare stdout and transcript
check at validation time. The validated commit SHA is authoritative;
snapshots of repo-tracked files are intentionally omitted.
"""
    (bundle_dir / "reproduce.md").write_text(repro)

    print(f"\nReport bundle: {bundle_dir.relative_to(repo)}", file=sys.stderr)
    return bundle_dir


def cmd_all(args: argparse.Namespace) -> int:
    rc = cmd_ref(args)
    if rc != 0:
        return rc
    if args.family == "whisper":
        rc = cmd_mel(args)
        if rc != 0:
            return rc
    rc = cmd_cpp(args)
    if rc != 0:
        return rc
    return cmd_compare(args)


def main() -> int:
    p = argparse.ArgumentParser(
        description="Convention-driven numerical validation for transcribe.cpp.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # Shared arguments.
    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--family", required=True,
            help="Model family (e.g. parakeet, cohere)",
        )
        sp.add_argument(
            "--variant",
            help="Model variant (e.g. cohere-transcribe-03-2026). "
                 "Required when the family has multiple manifests.",
        )

    # ref
    sp_ref = sub.add_parser("ref", help="Generate reference dumps")
    add_common(sp_ref)
    sp_ref.add_argument(
        "--model",
        help="HF model ID or local path (overrides manifest default)",
    )
    sp_ref.set_defaults(func=cmd_ref)

    # cpp
    sp_cpp = sub.add_parser("cpp", help="Generate C++ dumps")
    add_common(sp_cpp)
    sp_cpp.add_argument("--gguf", help="GGUF path (overrides auto-detection)")
    sp_cpp.add_argument(
        "--backend", default="cpu",
        choices=["auto", "cpu", "cpu_accel", "metal", "vulkan"],
        help="Compute backend (default: cpu)",
    )
    sp_cpp.add_argument(
        "--mel-from-ref", action="store_true",
        help="Whisper-only validation hook: inject the reference mel via "
             "TRANSCRIBE_MEL_FROM_REF so enc.mel.in is bit-"
             "identical to HF's WhisperFeatureExtractor. Use to isolate "
             "graph drift from frontend drift when a regression fires. "
             "Requires a build with -DTRANSCRIBE_ENABLE_VALIDATION_HOOKS=ON. "
             "Default is the production C++ MelFrontend.",
    )
    sp_cpp.set_defaults(func=cmd_cpp)

    # mel
    sp_mel = sub.add_parser("mel", help="Compare production C++ mel vs reference mel")
    add_common(sp_mel)
    sp_mel.add_argument("--gguf", help="GGUF path (overrides auto-detection)")
    sp_mel.add_argument(
        "--backend", default="cpu",
        choices=["auto", "cpu", "cpu_accel", "metal", "vulkan"],
        help="Compute backend (default: cpu)",
    )
    sp_mel.set_defaults(func=cmd_mel)

    # compare
    sp_cmp = sub.add_parser("compare", help="Compare C++ vs reference dumps")
    add_common(sp_cmp)
    sp_cmp.add_argument(
        "--report", action="store_true",
        help="Emit a report bundle under reports/porting/<family>/<variant>/<ts>-<sha>/",
    )
    sp_cmp.set_defaults(func=cmd_compare)

    # all
    sp_all = sub.add_parser("all", help="Run ref + cpp + compare")
    add_common(sp_all)
    sp_all.add_argument("--model", help="HF model ID or local path")
    sp_all.add_argument("--gguf", help="GGUF path")
    sp_all.add_argument("--backend", default="cpu", choices=["auto", "cpu", "cpu_accel", "metal", "vulkan"])
    sp_all.add_argument(
        "--report", action="store_true",
        help="Emit a report bundle after compare completes.",
    )
    sp_all.add_argument(
        "--mel-from-ref", action="store_true",
        help="Whisper-only validation hook: inject the reference mel via "
             "TRANSCRIBE_MEL_FROM_REF for the cpp dump. Requires a build with "
             "-DTRANSCRIBE_ENABLE_VALIDATION_HOOKS=ON. Default is the "
             "production C++ MelFrontend.",
    )
    sp_all.set_defaults(func=cmd_all)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
