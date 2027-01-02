#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf>=0.17.1"]
# ///
"""
run.py — transcribe-cli driver for WER evaluation.

Reads a manifest.jsonl, invokes transcribe-cli in --batch mode (model
loads once, processes all utterances in a single process), and writes
hypotheses + per-utterance timings to a report JSONL file.

Usage:
    # Existing flow: explicit manifest
    uv run scripts/wer/run.py \\
        --model models/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2-F32.gguf \\
        --manifest samples/wer/test-clean.manifest.jsonl

    # New: dataset shorthand. Resolves the manifest path and runs
    # ingest.py to fetch the data on first use. Auto-sets --language.
    uv run scripts/wer/run.py \\
        --model models/Fun-ASR-MLT-Nano-2512/Fun-ASR-MLT-Nano-2512-F16.gguf \\
        --dataset fleurs:es

    # --language CODE applies the language hint to every utterance in the
    # batch. transcribe-cli only supports one language per batch run, so a
    # manifest with mixed languages must be split before scoring.
    uv run scripts/wer/run.py \\
        --model ...gguf --manifest samples/wer/fleurs-zh.manifest.jsonl \\
        --language zh

  Options:
    --out PATH      output report file (default: auto-derived from model,
                    manifest, and timestamp mode)
    --cli PATH      transcribe-cli binary (default: build/bin/transcribe-cli)
    --dataset SPEC  shorthand for ingest + manifest. Supported forms:
                      fleurs:<code>        -> samples/wer/fleurs-<code>.manifest.jsonl
                      librispeech:<split>  -> samples/wer/librispeech-<split>.manifest.jsonl
                      eka-medical-asr:<code>
                                            -> samples/wer/eka-medical-asr-<code>.manifest.jsonl
                    Runs ingest.py if the manifest is missing. Overrides
                    --manifest. Auto-sets --language when applicable.
    --language CODE BCP-47 hint passed through to transcribe-cli. If the
                    manifest's entries declare a language and it disagrees
                    with this flag, run.py fails loud. If --language is
                    omitted and the manifest has a single consistent
                    language, it is inferred automatically.
                    --language auto runs language-agnostic: no hint reaches
                    transcribe-cli (a null hint, the model's auto mode), while
                    the manifest/dataset language is still stamped on the
                    report header so score.py routes the normalizer/metric
                    for the audio's real language.
    --itn MODE      off | on | default. Unset resolves per variant from the
                    GGUF's stt.variant (ITN_ON_VARIANTS): 'on' for
                    fun-asr-mlt-nano-2512, whose library default is ITN on and
                    whose published WER is measured that way; 'off' for
                    everything else, so hypotheses stay in spoken form and
                    remain comparable with the ITN-off reference runs. The
                    resolved mode is always passed explicitly and stamped into
                    the batch_header recipe. Only 'default' defers to the
                    library.

Output JSONL:
    - First line (batch header):
        {"type": "batch_header", "load_ms": ...}
      Augmented with the language and decode recipe. score.py preserves
      the recipe, including GGUF metadata and the streaming chunk size.
    - Remaining lines (one per utterance):
        {"id": "...", "ref_text": "...", "hyp_text": "...", "mel_ms": ...,
         "encode_ms": ..., "decode_ms": ...}
      With --diarize, timed DER inputs are also retained:
        {"duration_ms": ..., "ref_speaker_segments": [...],
         "hyp_speaker_segments": [...]}
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

REMOTE_HELPERS = Path(__file__).resolve().parent / "remote"
if REMOTE_HELPERS.is_dir() and str(REMOTE_HELPERS) not in sys.path:
    sys.path.insert(0, str(REMOTE_HELPERS))

from dataset_specs import (  # noqa: E402

    default_language_for,
    ingest_args_for,
    local_manifest_path_for,
    parse_dataset_spec,
)
from languages import LANGUAGE_ALIASES  # noqa: E402


def read_stderr_tail(path: str, max_lines: int = 50, max_bytes: int = 65536) -> str:
    """Return the last ``max_lines`` lines of a captured stderr file.

    Bounded read (only the trailing ``max_bytes``) so a chatty run can't blow
    up memory. Used to surface a native crash (e.g. a CUDA ``GGML_ASSERT``) on
    a non-zero CLI exit — see the capture in ``run_one``.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return ""
    lines = data.decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]).strip()


def find_repo_root(start: Path) -> Path:
    p = start.resolve()
    while p != p.parent:
        if (p / "CMakeLists.txt").exists() and (p / "scripts").is_dir():
            return p
        p = p.parent
    raise FileNotFoundError("cannot locate repo root")


def derive_out_path(
    repo: Path, model: Path, manifest: Path, timestamps: str, diarize: bool
) -> Path:
    model_stem = model.stem
    dataset = manifest.stem.replace(".manifest", "")
    dataset = f"{dataset}-timestamps_{timestamps}"
    if diarize:
        dataset += "-diarize"
    return repo / "reports" / "wer" / f"{model_stem}.{dataset}.jsonl"


def audio_duration_ms(path: str) -> int:
    """Read PCM WAV duration for the DER evaluation region."""
    try:
        with wave.open(path, "rb") as wav:
            return round(wav.getnframes() * 1000 / wav.getframerate())
    except (OSError, EOFError, wave.Error, ZeroDivisionError):
        return 0


def resolve_dataset(repo: Path, spec: str) -> tuple[Path, str | None]:
    """Parse --dataset SPEC, run ingest.py if needed, return manifest path
    and the default BCP-47 language for the dataset.

    Supported specs:
      fleurs:<code>        e.g. fleurs:es, fleurs:zh
      librispeech:<split>  e.g. librispeech:test-clean
      eka-medical-asr:<code>

    Adding a new protocol means adding it to the shared dataset spec helper
    plus a matching adapter in ingest.py.
    """
    try:
        parse_dataset_spec(spec)
        manifest = local_manifest_path_for(repo, spec)
        ingest_args = ingest_args_for(spec)
        default_lang = default_language_for(spec)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from e

    if not manifest.exists():
        print(f"manifest missing; running scripts/wer/ingest.py {' '.join(ingest_args)}")
        r = subprocess.run(
            ["uv", "run", str(repo / "scripts/wer/ingest.py"), *ingest_args],
            check=False,
        )
        if r.returncode != 0:
            raise SystemExit(
                f"error: ingest.py {' '.join(ingest_args)} exited {r.returncode}"
            )
        if not manifest.exists():
            raise SystemExit(
                f"error: ingest.py succeeded but {manifest} was not created"
            )
    return manifest, default_lang


# Variants whose published WER is measured with ITN on, because that is the
# library default for them (src/arch/funasr_nano/model.cpp resolve_use_itn)
# and their reference runs pass --use-itn. Every other ITN-aware variant
# (sensevoice-small, fun-asr-nano-2512) is measured with ITN off. Keyed on
# the GGUF's stt.variant, the same field the library branches on, so a
# renamed file cannot measure a different mode than the library ships.
ITN_ON_VARIANTS = {"fun-asr-mlt-nano-2512"}


def gguf_metadata(model: Path) -> dict:
    """Identify the input independently of the model and report filenames."""
    from gguf import GGUFReader

    fields = GGUFReader(model).fields
    keys = ("general.architecture", "stt.variant", "general.file_type")
    return {key: fields[key].contents() for key in keys if key in fields}


def engine_sha() -> str | None:
    """Short SHA of the checkout that built transcribe-cli, if it is a repo.

    TRANSCRIBE_ENGINE_SHA overrides the lookup, for a runner that has the
    binary but not the checkout: a Modal container is handed a source tree
    with no .git, so `git rev-parse` there finds nothing and every remote
    sweep would land an unattributable row. The dispatcher passes the sha of
    the tree it built from instead.
    """
    override = os.environ.get("TRANSCRIBE_ENGINE_SHA", "").strip()
    if override:
        return override
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5,
                             cwd=Path(__file__).resolve().parents[2])
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    repo = find_repo_root(Path(__file__).parent)

    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True,
                   help="GGUF model file")
    p.add_argument("--manifest", type=Path, default=None,
                   help="Input manifest (default: "
                        "samples/wer/test-clean.manifest.jsonl). "
                        "Overridden by --dataset.")
    p.add_argument("--dataset", default=None,
                   help="Dataset shorthand: fleurs:<code>, "
                        "librispeech:<split>, or eka-medical-asr:<code>. "
                        "Runs ingest.py on first use; auto-sets --language.")
    p.add_argument("--language", default=None,
                   help="BCP-47 code passed to transcribe-cli --language. "
                        "Auto-set from --dataset when applicable. "
                        "If a manifest entry's language disagrees, fail loud. "
                        "'auto' sends no hint (the model's auto mode) and "
                        "still scores in the manifest's language.")
    p.add_argument("--cli", type=Path,
                   default=repo / "build/bin/transcribe-cli",
                   help="transcribe-cli binary")
    p.add_argument("--out", type=Path, default=None,
                   help="Output report file (default: auto-derived)")
    p.add_argument("--batch-size", type=int, default=0,
                   help="Group N utterances per transcribe_run_batch call "
                        "(offline batched encoder). 0/1 = per-file serial. "
                        "Pair with --sort-by-length for efficiency.")
    p.add_argument("--sort-by-length", action="store_true",
                   help="Sort the manifest by audio duration before batching "
                        "so each batch groups similar-length clips (the "
                        "batched encoder pads to the group max). Output is "
                        "keyed by file, so id mapping is preserved.")
    p.add_argument("--backend",
                   choices=("auto", "cpu", "cpu_accel", "metal", "vulkan", "cuda"),
                   default=None,
                   help="Compute backend (default: transcribe-cli default)")
    p.add_argument("--kv-type",
                   choices=("auto", "f32", "f16"),
                   default=None,
                   help="Flash-attn KV cache type passthrough")
    p.add_argument("--timestamps",
                   choices=("auto", "none", "segment", "word", "token"),
                   default=None,
                   help="Timestamp granularity passthrough (default: none "
                        "for WER, auto with --diarize)")
    p.add_argument("--diarize", action="store_true",
                   help="Request diarization and retain timed speaker "
                        "intervals for scripts/wer/der.py")
    p.add_argument("--publication-profile", default="",
                   help="publication profile that selected this run; normally "
                        "set by the profile-aware local or Modal dispatcher")
    p.add_argument("--itn", choices=("off", "on", "default"), default=None,
                   help="Inverse text normalization for ITN-aware families "
                        "(sensevoice, funasr_nano). Unset resolves per "
                        "variant: 'on' for the variants in ITN_ON_VARIANTS "
                        "(fun-asr-mlt-nano-2512), 'off' otherwise, so "
                        "hypotheses match the reference runs they are scored "
                        "against. Do not change the resolution to refresh a "
                        "published table without re-running the reference "
                        "side to match. See docs/tools/wer.md.")
    p.add_argument("--stream-chunk-ms", type=int, default=0,
                   help="When > 0, drive each utterance through the "
                        "streaming API in N-ms chunks. Requires a model "
                        "that advertises supports_streaming.")
    p.add_argument("--stream-att-right", type=int, default=None,
                   help="Parakeet streaming: pick a right-context "
                        "(lookahead) setting from the model's training "
                        "menu. Ignored unless --stream-chunk-ms > 0.")
    p.add_argument("--stream-buf-left-ms", type=int, default=None,
                   help="Parakeet-unified buffered streaming: override "
                        "the left-context size in ms. Ignored unless "
                        "--stream-chunk-ms > 0 and the model is "
                        "buffered-streaming capable.")
    p.add_argument("--stream-buf-chunk-ms", type=int, default=None,
                   help="Parakeet-unified buffered streaming: override "
                        "the chunk size in ms. Ignored unless "
                        "--stream-chunk-ms > 0.")
    p.add_argument("--stream-buf-right-ms", type=int, default=None,
                   help="Parakeet-unified buffered streaming: override "
                        "the right-context (lookahead) size in ms. "
                        "Ignored unless --stream-chunk-ms > 0.")
    args = p.parse_args()
    if args.timestamps is None:
        args.timestamps = "auto" if args.diarize else "none"

    # Resolve --dataset first (may run ingest.py). --dataset takes
    # precedence over --manifest; if neither is set fall back to the
    # historical default for backward compat.
    # --language auto: language-agnostic run. The hint stays null; the
    # scoring language is resolved below exactly as an explicit run would.
    auto_language = (args.language or "").lower() == "auto"
    if auto_language:
        args.language = None
    if args.dataset:
        if args.manifest:
            print(f"warning: --dataset overrides --manifest", file=sys.stderr)
        args.manifest, default_lang = resolve_dataset(repo, args.dataset)
        if args.language is None:
            args.language = default_lang
    elif args.manifest is None:
        args.manifest = repo / "samples/wer/test-clean.manifest.jsonl"

    for path in (args.model, args.manifest, args.cli):
        if not path.exists():
            print(f"error: {path} does not exist", file=sys.stderr)
            return 2

    gguf = gguf_metadata(args.model)
    if args.itn is None:
        args.itn = "on" if gguf.get("stt.variant") in ITN_ON_VARIANTS else "off"

    out_path = args.out or derive_out_path(
        repo, args.model, args.manifest, args.timestamps, args.diarize
    )
    if auto_language and args.out is None:
        out_path = out_path.with_name(out_path.stem + ".lang-auto.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load manifest and build id→ref_text lookup.
    with open(args.manifest) as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    total = len(manifest)

    # Cross-check / infer --language against the manifest's language
    # field. transcribe-cli batch mode applies one language per run, so a
    # mixed-language manifest is a user error here. Comparison is BCP-47
    # primary-tag-aware: "en" / "en-US" / "en-GB" are mutually compatible
    # (same primary subtag), so a manifest written as "en" still satisfies
    # a runtime hint of "en-US" — which prompt-conditioned multilingual
    # models like nemotron-3.5-asr-streaming-0.6b require because their
    # caps.languages list carries only the BCP-47 long forms.
    def _primary(tag: str) -> str:
        if not tag:
            return tag
        primary = tag.split("-", 1)[0].lower()
        return LANGUAGE_ALIASES.get(tag.lower(), LANGUAGE_ALIASES.get(primary, primary))
    manifest_langs = {
        e["language"] for e in manifest if e.get("language")
    }
    manifest_primaries = {_primary(t) for t in manifest_langs}
    if args.language is None and len(manifest_langs) == 1:
        args.language = next(iter(manifest_langs))
        print(f"language: inferred {args.language!r} from manifest")
    elif (args.language and manifest_langs and
          manifest_primaries != {_primary(args.language)}):
        bad = sorted(manifest_langs - {args.language})
        print(
            f"error: --language {args.language!r} disagrees with manifest "
            f"entries (also seen: {bad}). transcribe-cli batch mode applies "
            f"one language per run; split the manifest by language first.",
            file=sys.stderr,
        )
        return 2
    elif args.language is None and len(manifest_langs) > 1:
        print(
            f"error: manifest has mixed languages {sorted(manifest_langs)}; "
            f"pass --language to pick one (and split the manifest by "
            f"language if you want every language scored).",
            file=sys.stderr,
        )
        return 2

    # Build audio→entry lookup keyed on audio path.
    audio_to_entry: dict[str, dict] = {}
    for e in manifest:
        audio_to_entry[e["audio"]] = e

    # Optional length-sort for efficient batching. The batched encoder pads
    # every utterance in a group to the group's longest clip, so grouping
    # similar-length clips avoids wasted compute. Output is keyed by audio
    # path (audio_to_entry), so reordering the batch list is safe.
    batch_order = manifest
    if args.sort_by_length and args.batch_size and args.batch_size > 1:
        def _dur(e: dict) -> float:
            try:
                with wave.open(e["audio"]) as w:
                    return w.getnframes() / float(w.getframerate())
            except Exception:
                return 0.0

        batch_order = sorted(manifest, key=_dur)

    bs = args.batch_size if args.batch_size and args.batch_size > 1 else 1
    print(f"model:    {args.model}")
    print(f"manifest: {args.manifest} ({total} utterances)")
    # The language scored against (stamped on the report header) vs the hint
    # sent to the model (none in auto mode).
    score_language = args.language
    hint_language = None if auto_language else args.language
    print(f"language: {score_language or '(default)'}"
          f"{' (auto mode: no hint sent)' if auto_language else ''}")
    print(f"itn:      {args.itn}")
    print(f"output:   {out_path}")
    print(f"mode:     batch (single process, model loads once); "
          f"batch_size={bs}"
          f"{' length-sorted' if (bs > 1 and args.sort_by_length) else ''}")

    # Write the batch file list (one wav path per line).
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".list", delete=False
    ) as tf:
        batch_path = tf.name
        for e in batch_order:
            tf.write(e["audio"] + "\n")

    # Invoke transcribe-cli in batch mode.
    cmd = [
        str(args.cli), "-q",
        "-m", str(args.model),
        "--batch", batch_path,
        "--batch-jsonl",
    ]
    if args.batch_size and args.batch_size > 1:
        cmd += ["--batch-size", str(args.batch_size)]
    if args.backend:
        cmd += ["--backend", args.backend]
    if args.kv_type:
        cmd += ["--kv-type", args.kv_type]
    if hint_language:
        cmd += ["--language", hint_language]
    cmd += ["--timestamps", args.timestamps]
    if args.diarize:
        cmd += ["--diarize"]
    # Always explicit, never inherited. The library's per-variant ITN default
    # is a product decision that can change; the benchmark recipe must not
    # move with it, or a published WER silently starts describing different
    # text. ITN_ON_VARIANTS mirrors today's defaults deliberately, alongside
    # the reference runs. Families without an ITN toggle ignore the flag (the
    # library logs an advisory WARN, suppressed here by -q).
    if args.itn == "off":
        cmd += ["--no-itn"]
    elif args.itn == "on":
        cmd += ["--itn"]
    if args.stream_chunk_ms > 0:
        cmd += ["--stream-chunk-ms", str(args.stream_chunk_ms)]
        if args.stream_att_right is not None:
            cmd += ["--stream-att-right", str(args.stream_att_right)]
        if args.stream_buf_left_ms is not None:
            cmd += ["--stream-buf-left-ms", str(args.stream_buf_left_ms)]
        if args.stream_buf_chunk_ms is not None:
            cmd += ["--stream-buf-chunk-ms", str(args.stream_buf_chunk_ms)]
        if args.stream_buf_right_ms is not None:
            cmd += ["--stream-buf-right-ms", str(args.stream_buf_right_ms)]
    print(f"  $ {' '.join(cmd[:6])} ...")

    t_start = time.monotonic()
    # Capture the CLI's stderr to a temp file (always on) so a non-zero exit —
    # a native crash like a CUDA GGML_ASSERT, an OOM, or a truncation WARN — is
    # diagnosable straight from this run's log instead of being discarded.
    # Surfaced only on failure (see below), so successful runs stay quiet. A
    # file (not a PIPE) can't deadlock against the stdout read loop below.
    stderr_cap = tempfile.NamedTemporaryFile(
        mode="w+b", suffix=".stderr", delete=False
    )
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_cap,
            text=True,
            errors="replace",
        )
    except Exception as e:
        stderr_cap.close()
        Path(stderr_cap.name).unlink(missing_ok=True)
        print(f"error: failed to start transcribe-cli: {e}", file=sys.stderr)
        return 1

    n_done = 0
    n_errors = 0
    sum_mel = sum_encode = sum_decode = 0.0

    with open(out_path, "w") as fout:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                continue

            # CLI emits a one-shot batch_header before any per-file line.
            # Persist it as the first record in the output JSONL, augmented
            # with the run-level language so score.py can auto-route the
            # metric/normalizer without the caller repeating --language.
            #
            # Also stamp the decode recipe so every hyp artifact is
            # self-describing: WER is only comparable across runs when the
            # recipe matches, and the canonical methodology lives in
            # docs/tools/wer.md. The library-default knobs not exposed as CLI
            # flags (temperature ladder 0.0..1.0 step 0.2, compression/logprob/
            # no-speech thresholds, condition_on_prev=off) are documented there
            # and recorded here as "decode": "greedy+default-fallback".
            if result.get("type") == "batch_header":
                if score_language:
                    result["language"] = score_language
                result["recipe"] = {
                    "gguf": gguf,
                    "stream_chunk_ms": max(0, args.stream_chunk_ms),
                    "timestamps": args.timestamps,
                    "diarize": args.diarize,
                    "itn": args.itn,
                    "language": hint_language or "auto-detect",
                    "batch_size": bs,
                    "backend": args.backend or "default",
                    "kv_type": args.kv_type or "default",
                    "decode": "greedy+default-fallback",
                    # The build that produced the hypotheses. A score with no
                    # engine behind it cannot be reproduced or superseded, and
                    # the catalog refuses to publish one.
                    "engine_sha": engine_sha(),
                    "publication_profile": args.publication_profile or None,
                }
                fout.write(json.dumps(result) + "\n")
                fout.flush()
                continue

            audio_path = result.get("file", "")
            entry = audio_to_entry.get(audio_path, {})

            out_entry = {
                "id": entry.get("id", Path(audio_path).stem),
                "ref_text": entry.get("ref_text", ""),
                "hyp_text": result.get("text", ""),
                "mel_ms": result.get("mel_ms", 0),
                "encode_ms": result.get("encode_ms", 0),
                "decode_ms": result.get("decode_ms", 0),
                "error": result.get("error", ""),
            }
            if args.diarize:
                out_entry["duration_ms"] = (
                    entry.get("duration_ms") or audio_duration_ms(audio_path)
                )
                out_entry["ref_speaker_segments"] = entry.get(
                    "ref_speaker_segments", []
                )
                out_entry["hyp_speaker_segments"] = result.get("speakers", [])
            # Compute total latency for backwards compat with score.py.
            out_entry["latency_ms"] = round(
                out_entry["mel_ms"] + out_entry["encode_ms"] +
                out_entry["decode_ms"], 1
            )
            if out_entry.get("error"):
                n_errors += 1
            sum_mel += out_entry["mel_ms"]
            sum_encode += out_entry["encode_ms"]
            sum_decode += out_entry["decode_ms"]

            fout.write(json.dumps(out_entry) + "\n")
            fout.flush()
            n_done += 1

            if n_done % 200 == 0 or n_done == total:
                elapsed = time.monotonic() - t_start
                rate = n_done / elapsed if elapsed > 0 else 0
                eta = (total - n_done) / rate if rate > 0 else 0
                print(f"  [{n_done}/{total}] "
                      f"{rate:.1f} utt/s, ETA {eta:.0f}s, "
                      f"errors={n_errors}")

    proc.wait()
    stderr_cap.close()
    wall = time.monotonic() - t_start

    # Clean up temp file.
    Path(batch_path).unlink(missing_ok=True)

    print(f"\ndone. {n_done} utterances in {wall:.1f}s "
          f"({n_done/wall:.1f} utt/s), {n_errors} errors")
    # Stage breakdown. encode is the (amortized) GPU encoder; decode is the
    # host-side search. With batching, encode/utt shrinks while decode/utt
    # stays flat, so this shows where the wall actually goes as B grows.
    stage_total = sum_mel + sum_encode + sum_decode
    if stage_total > 0:
        print(f"stage totals (sum of per-utt): "
              f"mel {sum_mel/1000:.2f}s  encode {sum_encode/1000:.2f}s  "
              f"decode {sum_decode/1000:.2f}s  "
              f"(encode {100*sum_encode/stage_total:.0f}% / "
              f"decode {100*sum_decode/stage_total:.0f}%)")
    print(f"report: {out_path}")

    # Always-on, failure-only diagnostics: on a non-zero CLI exit, surface a
    # bounded tail of its stderr so the failure is diagnosable from this log
    # alone (and so modal_sweep's "stderr tail" carries the real error — e.g. a
    # CUDA GGML_ASSERT — instead of an empty string). Quiet on success.
    if proc.returncode != 0:
        tail = read_stderr_tail(stderr_cap.name)
        if tail:
            print(f"--- transcribe-cli stderr (tail, exit {proc.returncode}) ---",
                  file=sys.stderr)
            print(tail, file=sys.stderr)
    Path(stderr_cap.name).unlink(missing_ok=True)
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
