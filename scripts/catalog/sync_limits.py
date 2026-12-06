#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub", "requests"]
# ///
"""Fill each record's `max_audio_s` from the library's own answer.

`max_audio_s` mirrors transcribe_capabilities::max_audio_ms. That number is
not a GGUF KV: each family computes it in its load() from hparams
(`m->caps.max_audio_ms = <family>_max_audio_ms(m->hparams)`), so the only
source that cannot drift from the C++ is the C++ itself. This loads each
record's GGUF with the built library and reads the value back, the way
sync_capabilities.py reads the capability block back out of the file. Never
re-derive it in Python and never hand-write it.

The weights are not needed. The load is metadata_only
(transcribe_model_load_params::metadata_only: header only, no backend), and a
published file is read as its range-fetched GGUF header, the bytes before its
tensor data (a few MB at most).

The value per role:

  asr      transcribe_capabilities::max_audio_ms
  langid   transcribe_langid_info::max_audio_ms (input past it is cropped)
  turn     transcribe_turn_info::max_audio_ms (scores the last window)
  vad, diarize
           no limit field; reported as 0

0 is "no practical limit" and is written as null, but only on a record whose
long_form_strategy is chunked-unbounded. A family that reports 0 while its
record says hard-cap or soft-window has not set max_audio_ms; that is a
library gap, listed here and left out of the record rather than recorded as
unbounded.

Every Hub request is anonymous. Records whose published repo is not
visible to an anonymous caller (private, or not there yet) are counted, not
named, and left untouched, even when a maintainer's token could read them or
a local copy exists.

Needs the shared library: build it with -DTRANSCRIBE_BUILD_SHARED=ON (the
bindings find build-shared/ or build/), or point TRANSCRIBE_LIBRARY at one.
The value is the library's, so build the commit whose numbers you publish.

    uv run scripts/catalog/sync_limits.py --dry-run
    uv run scripts/catalog/sync_limits.py
    uv run scripts/catalog/sync_limits.py --check   # exit 1 on any disagreement
    uv run scripts/catalog/sync_limits.py --check --models <variant>
                                # ship gate: every quant loads and agrees
    uv run scripts/catalog/sync_limits.py --check --models <variant> --verify-full
                                # also download each file and compare a full
                                # load's report with the metadata-only one
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402
import sync_capabilities  # noqa: E402

BINDINGS = common.REPO / "bindings" / "python" / "src"
PROBE_TIMEOUT_S = 600
FIRST_FETCH = 1 << 20
MAX_FETCH = 256 << 20


class Unavailable(Exception):
    """The record's repo is not public: skipped, counted, never named."""


class FetchError(RuntimeError):
    """A public repo could not be read (transport, rate limit, missing file):
    a failure, so --check exits non-zero."""


class VisibilityError(FetchError):
    """The repo's visibility could not be read. Cached per repo, and reported
    once for the record rather than once per file."""


# Published means public. huggingface_hub sends a maintainer's cached token
# by default, which would let this read, and then commit values from, a repo
# that is not public. Every Hub request here is anonymous (token=False) so a
# token on the machine cannot change what counts as published.
ANONYMOUS = False

_public: dict[str, bool | VisibilityError] = {}


def is_public(repo: str | None) -> bool:
    """Whether anonymous callers can see `repo`. Only an answer that says so
    (not found, gated, 401/403/404, or private) means not public; a
    transport error or rate limit raises FetchError instead of hiding a
    public repo as a skip. The verdict, error included, is cached per repo."""
    if not repo:
        return False
    if repo not in _public:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

        try:
            _public[repo] = not HfApi().model_info(repo, token=ANONYMOUS).private
        except (RepositoryNotFoundError, GatedRepoError):
            _public[repo] = False
        except HfHubHTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            _public[repo] = (False if status in (401, 403, 404) else
                             VisibilityError(f"repo visibility: HTTP {status}"))
        except Exception as exc:  # noqa: BLE001 - transport: a failure, not a skip
            _public[repo] = VisibilityError(f"repo visibility: {type(exc).__name__}")
    verdict = _public[repo]
    if isinstance(verdict, VisibilityError):
        raise verdict
    return verdict


# ---------------------------------------------------------------------------
# File access
# ---------------------------------------------------------------------------

# GGUF value types (gguf.h enum gguf_type) -> fixed byte size; 8 = string,
# 9 = array.
_GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_data_offset(buf: bytes) -> int | None:
    """Where a GGUF's tensor data starts (header plus alignment padding), or
    None when `buf` ends before the header does. Walks only the structure,
    so a 150k-token vocab costs nothing."""
    import struct

    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(buf):
            raise IndexError
        pos += n
        return buf[pos - n:pos]

    def u32() -> int:
        return struct.unpack("<I", take(4))[0]

    def u64() -> int:
        return struct.unpack("<Q", take(8))[0]

    def string() -> bytes:
        return take(u64())

    def skip_value(kind: int) -> None:
        if kind == 8:
            string()
        elif kind == 9:
            inner, count = u32(), u64()
            if inner in _GGUF_SIZES:
                take(_GGUF_SIZES[inner] * count)
            else:
                for _ in range(count):
                    skip_value(inner)
        else:
            take(_GGUF_SIZES[kind])

    try:
        if take(4) != b"GGUF" or u32() < 2:
            raise ValueError("not a GGUF v2+ file")
        n_tensors, n_kv = u64(), u64()
        alignment = 32
        for _ in range(n_kv):
            key, kind = string(), u32()
            if key == b"general.alignment" and kind == 4:
                alignment = u32()
            else:
                skip_value(kind)
        for _ in range(n_tensors):
            string()
            take(8 * u32() + 4 + 8)  # dims, type, offset
    except IndexError:
        return None
    return (pos + alignment - 1) // alignment * alignment if n_tensors else pos


def _header_bytes(url: str, total: int) -> bytes:
    """The file's GGUF header: its bytes up to the start of the tensor data.
    Grows the fetched range until the header ends inside it."""
    import requests
    from huggingface_hub.utils import build_hf_headers

    size = min(FIRST_FETCH, total)
    while True:
        headers = build_hf_headers(token=ANONYMOUS)
        headers["Range"] = f"bytes=0-{size - 1}"
        response = requests.get(url, headers=headers, timeout=120)
        response.raise_for_status()
        prefix = response.content
        end = gguf_data_offset(prefix)
        if end is not None and end <= len(prefix):
            return prefix[:end]
        if size >= total or size >= MAX_FETCH:
            raise ValueError(f"GGUF header not complete within {size} bytes")
        size = min(size * 4, total)


@contextlib.contextmanager
def materialize(record: dict, filename: str, local_only: bool):
    """A path the library can load metadata-only: the local file, or the
    published file's header alone in a temp file."""
    # Checked first, even for a local copy: nothing read from a model whose
    # repo is not public may land in a record.
    if not is_public(record.get("published_repo")):
        raise Unavailable("published repo not public")
    path = sync_capabilities.local_path(filename)
    if path:
        yield path, "local"
        return
    if local_only:
        raise Unavailable(f"{filename} not on disk")
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    try:
        url = hf_hub_url(record["published_repo"], filename)
        total = get_hf_file_metadata(url, token=ANONYMOUS).size
        prefix = _header_bytes(url, total)
    except Exception as exc:  # noqa: BLE001 - the repo is public, so this is a failure
        raise FetchError(f"header fetch: {type(exc).__name__}: {str(exc)[:70]}") from exc
    with tempfile.TemporaryDirectory(prefix="tc-limits-") as tmp:
        header = pathlib.Path(tmp) / filename
        header.write_bytes(prefix)
        yield header, "hub"


def full_file(record: dict, filename: str) -> pathlib.Path:
    """The whole file, for --verify-full: local, else downloaded to the HF cache."""
    path = sync_capabilities.local_path(filename)
    if path:
        return path
    from huggingface_hub import hf_hub_download

    return pathlib.Path(hf_hub_download(record["published_repo"], filename, token=ANONYMOUS))


# ---------------------------------------------------------------------------
# Probe: one load per child process, so a crash in one family cannot take
# the sweep down.
# ---------------------------------------------------------------------------

def probe(path: pathlib.Path, full: bool = False) -> dict:
    """Everything the loaded model reports without running. Runs in a child
    process. `full` loads the weights too (the --verify-full reference)."""
    sys.path.insert(0, str(BINDINGS))
    import transcribe_cpp as t

    t.set_log_callback(lambda level, msg: None)
    out: dict = {}
    with t.Model(str(path), backend="cpu", metadata_only=not full) as model:
        roles = model.roles
        out["arch"] = model.arch
        out["variant"] = model.variant
        out["roles"] = sorted(r.name.lower() for r in roles)
        out["features"] = sorted(f for f in t._FEATURES if model.supports(f))
        if t.Role.ASR in roles:
            out["capabilities"] = dataclasses.asdict(model.capabilities)
            out["tokenize"] = _tokenize(model)
        if t.Role.LANGID in roles:
            out["langid"] = dataclasses.asdict(model.langid_info)
            out["langid_labels"] = [code for code, _name in model.langid_labels]
        if t.Role.TURN in roles:
            out["turn"] = dataclasses.asdict(model.turn_info)
        if t.Role.DIARIZE in roles:
            out["diarize"] = dataclasses.asdict(model.diarize_info)
        if t.Role.VAD in roles:
            out["vad"] = dataclasses.asdict(model.vad_info)
    return out


def _tokenize(model) -> list[int] | None:
    try:
        return model.tokenize("hello world")
    except Exception:  # noqa: BLE001 - families without an encode path
        return None


def run_probe(path: pathlib.Path, full: bool = False) -> dict:
    proc = subprocess.run([sys.executable, __file__, "--probe", str(path)] + (["--full"] if full else []),
                          capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr.strip().splitlines() or ["(no output)"])[-1]
        raise RuntimeError(f"load failed (exit {proc.returncode}): {tail[:160]}")
    return json.loads(proc.stdout)


def max_audio_ms(report: dict) -> int:
    """The record's limit from a probe report, by role."""
    if "capabilities" in report:
        return int(report["capabilities"]["max_audio_ms"])
    for role in ("langid", "turn"):
        if role in report:
            return int(report[role]["max_audio_ms"])
    return 0


def target(record: dict, ms: int) -> tuple[bool, float | None]:
    """(writable, max_audio_s). 0 only becomes null on a chunked-unbounded
    record: anywhere else it is a family that never set the field."""
    if ms > 0:
        return True, ms / 1000
    return record.get("long_form_strategy") == "chunked-unbounded", None


def with_limit(record: dict, value: float | None) -> dict:
    """The record with max_audio_s set, placed after long_form_strategy."""
    out = {}
    for key, val in record.items():
        if key == "max_audio_s":
            continue
        out[key] = val
        if key == "long_form_strategy":
            out["max_audio_s"] = value
    if "max_audio_s" not in out:
        out["max_audio_s"] = value
    return out


def fmt(value) -> str:
    return "absent" if value is ... else ("null" if value is None else f"{value:g} s")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=pathlib.Path, help=argparse.SUPPRESS)
    parser.add_argument("--full", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-only", action="store_true",
                        help="read only files on disk, skipping the header "
                             "fetch. The anonymous public-repo check still "
                             "needs the Hub, so offline every record fails "
                             "(exit 1): nothing may be written for a model "
                             "whose repo is not known to be public")
    parser.add_argument("--models", default="",
                        help="comma-separated variants; every published quant "
                             "of each is loaded (default: all variants, one "
                             "file each)")
    parser.add_argument("--check", action="store_true",
                        help="write nothing; exit 1 if any record disagrees "
                             "with the library. With --models, an unreadable "
                             "file or quants that disagree also fail.")
    parser.add_argument("--verify-full", action="store_true",
                        help="also download each file and require a full load "
                             "to report exactly what the metadata-only load did")
    parser.add_argument("--json", type=pathlib.Path,
                        help="also write every probe report here")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe, args.full)))
        return 0
    args.dry_run = args.dry_run or args.check

    records = common.load_records()
    selected = {item.strip() for item in args.models.split(",") if item.strip()}
    unknown = selected - records.keys()
    if unknown:
        print(f"unknown catalog variant(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    strict = args.check and bool(selected)

    changed, gaps, failed, disagree, mismatched, reports = [], [], [], [], [], {}
    loaded = unavailable = 0
    for variant, record in records.items():
        if selected and variant not in selected:
            continue
        filenames = ([item["filename"] for item in record["downloads"]] if selected
                     else [sync_capabilities.default_filename(record)])
        by_file = {}
        for filename in filenames:
            try:
                with materialize(record, filename, args.local_only) as (path, _source):
                    report = run_probe(path)
                if args.verify_full and run_probe(full_file(record, filename), full=True) != report:
                    mismatched.append((variant, filename))
            except Unavailable:
                unavailable += 1
                continue
            except VisibilityError as exc:
                failed.append((variant, "*", str(exc)))
                break  # every file of the record shares the verdict
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                failed.append((variant, filename, str(exc)))
                continue
            loaded += 1
            reports.setdefault(variant, {})[filename] = report
            by_file[filename] = max_audio_ms(report)
        if not by_file:
            continue
        if len(set(by_file.values())) > 1:
            disagree.append((variant, by_file))
            continue
        ms = next(iter(by_file.values()))
        writable, value = target(record, ms)
        if not writable:
            gaps.append((variant, record["family"], record.get("long_form_strategy")))
            continue
        before = record.get("max_audio_s", ...)
        if before == value:
            continue
        changed.append((variant, before, value))
        if not args.dry_run:
            common.write_record(common.CATALOG_DIR / f"{variant}.json", with_limit(record, value))

    if args.json:
        args.json.write_text(json.dumps(reports, indent=1, sort_keys=True) + "\n")
    print(f"loaded {loaded} GGUF header(s)")
    print(f"{len(changed)} record(s) corrected\n")
    for variant, before, after in changed:
        print(f"  {variant:42s} {fmt(before)} -> {fmt(after)}")
    if gaps:
        print(f"\n{len(gaps)} record(s) whose family reports no limit (0) against a "
              f"bounded long_form_strategy (left without max_audio_s; the family "
              f"should set max_audio_ms):")
        for variant, family, strategy in gaps:
            print(f"  {variant:42s} {family} / {strategy}")
    if disagree:
        print(f"\n{len(disagree)} record(s) whose quants disagree with each other "
              f"(not updated):")
        for variant, by_file in disagree:
            print(f"  {variant:42s} " + ", ".join(f"{f}={ms}" for f, ms in sorted(by_file.items())))
    if mismatched:
        print(f"\n{len(mismatched)} file(s) whose full load reports differ from the "
              f"metadata-only load:")
        for variant, filename in mismatched:
            print(f"  {variant}/{filename}")
    if failed:
        print(f"\n{len(failed)} load failure(s) (variant/file, or variant/* for the whole repo):")
        for variant, filename, error in failed:
            print(f"  {variant}/{filename}: {error}")
    if unavailable:
        # Counted, not named: a repo that is not public stays unnamed here.
        print(f"\n{unavailable} file(s) skipped: published repo not public"
              + (" or file not on disk" if args.local_only else ""))
    if args.dry_run:
        print("\ndry run: nothing written")
    bad = bool(failed or mismatched)
    if args.check:
        bad = bad or bool(changed or disagree)
    if strict and unavailable:
        bad = True
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
