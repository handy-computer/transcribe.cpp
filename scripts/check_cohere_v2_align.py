#!/usr/bin/env python3
"""Checks the cohere_v2 word-timestamp numerics against the reference.

The C++ side is src/arch/cohere_v2/align.cpp, run through the standalone
driver tests/cohere_v2_align_check.cpp (built here with clang++, not CMake).
The reference is Transformers'
`CohereAsrV2Processor.align_word_timestamps(..., timestamp_mode="boundary_head")`
(processing_cohere_asr_v2.py: torch log_softmax, torchaudio forced_align and
merge_tokens, torch logsigmoid, `_place_word_boundaries`), run in the
cohere_v2 reference env:

    uv run --project scripts/envs/cohere_v2 python scripts/check_cohere_v2_align.py all

Subcommands:
  cases     every oracle case with ctc.logits + wbh.logits + alignment.json:
            the reference words and labels (alignment.json details.words) and
            the dumped logits go to the C++; frame labels, frame scores, token
            spans, anchors, boundaries and the final words are compared with
            the dumps. jfk-bf16 (BF16 diagnostic) is reported separately.
  longform  whole-earth, dots, zh-long: per-chunk alignment from the batch-1
            chunk dumps, C++ vs the reference processor on the same inputs,
            plus whether the joined per-chunk words equal the reference words
            (which come from the processor's padded batch).
  random    randomized differential tests, all bit-exact: forced_align
            (paths and scores, rejections) vs torchaudio; log_softmax,
            logsigmoid and the SLEEF expf / logf / log1pf ports vs torch
            (random values, real logits, strided sweeps over every f32 bit
            pattern); boundary placement vs `_place_word_boundaries`; whole
            rows vs the reference `align_word_timestamps` (labels injected).
  all       all of the above.

torch's results are those of the reference machine (aarch64, NEON: 4-lane
log-softmax sums, SLEEF u10 functions); on x86 the random log-softmax check
allows 4 ulp (AVX2 sums 8 lanes). Exit status 1 on any mismatch. Nothing here
is written outside --work.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ORACLE = REPO / "build/validate/cohere_v2/cohere-transcribe-2.0-nano"
SNAPSHOT = Path(
    "~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/"
    "f99c59783033a47d6258fc658ed64b6e5be9c2de"
).expanduser()
DEFAULT_WORK = REPO / "build/cohere_v2_align_check"
LONGFORM_CASES = ("whole-earth", "dots", "zh-long")
DIAGNOSTIC_CASES = ("jfk-bf16",)


# --------------------------------------------------------------------------
# Driver (binary request/response protocol, see tests/cohere_v2_align_check.cpp)


def build_driver(work: Path, cxx: str) -> Path:
    exe = work / "align_check"
    srcs = [REPO / "tests/cohere_v2_align_check.cpp", REPO / "src/arch/cohere_v2/align.cpp"]
    deps = srcs + [REPO / "src/arch/cohere_v2/align.h"]
    if exe.exists() and all(exe.stat().st_mtime > p.stat().st_mtime for p in deps):
        return exe
    work.mkdir(parents=True, exist_ok=True)
    cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(REPO / "src"), *map(str, srcs), "-o", str(exe)]
    print("build:", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    return exe


class Reader:
    def __init__(self, data: bytes):
        self.r = io.BytesIO(data)

    def i32(self, n: int | None = None):
        if n is None:
            return struct.unpack("<i", self.r.read(4))[0]
        return np.frombuffer(self.r.read(4 * n), dtype="<i4").astype(np.int64)

    def f32(self, n: int) -> np.ndarray:
        return np.frombuffer(self.r.read(4 * n), dtype="<f4").copy()

    def str(self) -> str:
        n = self.i32()
        return self.r.read(n).decode("utf-8")


class Batch:
    """Requests for one driver run; run() returns the parsed responses in order."""

    def __init__(self):
        self.buf = io.BytesIO()
        self.parsers = []

    def _i32(self, *vals):
        self.buf.write(struct.pack(f"<{len(vals)}i", *[int(v) for v in vals]))

    def _f64(self, v):
        self.buf.write(struct.pack("<d", float(v)))

    def _arr(self, a, dtype):
        self.buf.write(np.ascontiguousarray(a, dtype=dtype).tobytes())

    def _bytes(self, b: bytes):
        self._i32(len(b))
        self.buf.write(b)

    def forced_align(self, logp: np.ndarray, targets, blank: int):
        T, C = logp.shape
        self._i32(1, T, C, len(targets), blank)
        self._arr(targets, "<i4")
        self._arr(logp, "<f4")

        def parse(r: Reader):
            if r.i32() == 0:
                return None
            return r.i32(T), r.f32(T)

        self.parsers.append(parse)

    def log_softmax(self, x: np.ndarray):
        rows, cols = x.shape
        self._i32(2, rows, cols)
        self._arr(x, "<f4")
        self.parsers.append(lambda r: r.f32(rows * cols).reshape(rows, cols))

    def log_sigmoid(self, x: np.ndarray):
        n = x.size
        self._i32(3, n)
        self._arr(x, "<f4")
        self.parsers.append(lambda r: r.f32(n))

    def sleef(self, op: int, x: np.ndarray):
        n = x.size
        self._i32(6, op, n)
        self._arr(x, "<f4")
        self.parsers.append(lambda r: r.f32(n))

    def place(self, start, end, anchors, window, penalty, min_duration):
        n_pos, n_words = len(start), len(anchors)
        self._i32(4, n_pos, n_words, window, min_duration)
        self._f64(penalty)
        self._arr(start, "<f8")
        self._arr(end, "<f8")
        self._arr(np.array(anchors, dtype=np.int64).reshape(-1), "<i4")

        def parse(r: Reader):
            if r.i32() == 0:
                return None
            b = r.i32(2 * n_words)
            return [(int(b[2 * i]), int(b[2 * i + 1])) for i in range(n_words)]

        self.parsers.append(parse)

    def row(self, words, label_error, ctc, n_ctc_total, n_classes, blank, wbh, n_mel_valid, params):
        """ctc / wbh: a Path (raw f32 file) or an array."""
        self._i32(5, n_ctc_total, n_classes, blank, n_mel_valid, params["subsampling_factor"],
                  params["window_frames"], params["min_duration_frames"], 1 if label_error else 0)
        self._f64(params["penalty"])
        self._i32(len(words))
        for text, labels in words:
            self._bytes(text.encode("utf-8"))
            self._i32(len(labels))
            self._arr(labels, "<i4")
        for src in (ctc, wbh):
            if isinstance(src, Path):
                self._bytes(str(src).encode("utf-8"))
            else:
                self._i32(0)
                self._arr(src, "<f4")

        def parse(r: Reader):
            out = {"error": r.str()}
            n = r.i32()
            out["frame_labels"] = r.i32(n)
            out["frame_scores"] = r.f32(n)
            n = r.i32()
            s = r.i32(3 * n)
            out["token_spans"] = [(int(s[3 * i]), int(s[3 * i + 1]), int(s[3 * i + 2])) for i in range(n)]
            n = r.i32()
            a = r.i32(2 * n)
            out["anchors"] = [(int(a[2 * i]), int(a[2 * i + 1])) for i in range(n)]
            n = r.i32()
            ws = []
            for _ in range(n):
                t = r.str()
                ws.append((t, r.i32(), r.i32()))
            out["words"] = ws
            return out

        self.parsers.append(parse)

    def run(self, exe: Path, work: Path) -> list:
        if not self.parsers:
            return []
        with tempfile.TemporaryDirectory(dir=work) as td:
            req, resp = Path(td) / "req.bin", Path(td) / "resp.bin"
            req.write_bytes(self.buf.getvalue())
            p = subprocess.run([str(exe), str(req), str(resp)], capture_output=True, text=True)
            if p.returncode != 0:
                raise SystemExit(f"driver failed ({p.returncode}): {p.stderr}")
            self.stderr = p.stderr.strip()
            r = Reader(resp.read_bytes())
            out = [parse(r) for parse in self.parsers]
            assert r.r.read() == b"", "trailing response bytes"
            return out


# --------------------------------------------------------------------------
# Reference


def load_processor():
    from transformers import AutoProcessor

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return AutoProcessor.from_pretrained(str(SNAPSHOT), local_files_only=True)


def ref_forced_align(logp: np.ndarray, targets, blank: int):
    """torchaudio forced_align on one row, or None where it raises."""
    import torch
    from torchaudio.functional import forced_align

    try:
        path, scores = forced_align(torch.from_numpy(logp)[None], torch.tensor([list(targets)], dtype=torch.int64),
                                    blank=blank)
    except Exception:  # noqa: BLE001 - every rejection counts as "no alignment"
        return None
    return path[0].numpy().astype(np.int64), scores[0].numpy()


def ref_row_details(P, words, label_error, ctc, wbh, n_mel_valid, params, blank):
    """Replays align_word_timestamps for one row (processing_cohere_asr_v2.py), keeping every intermediate."""
    import torch
    from torchaudio.functional import forced_align, merge_tokens

    sub = params["subsampling_factor"]
    n_frames = -(-n_mel_valid // sub)
    labels = [lab for _, wl in words for lab in wl]
    repeats = sum(a == b for a, b in zip(labels, labels[1:]))
    out = {"error": label_error, "frame_labels": None, "frame_scores": None, "token_spans": [], "anchors": [],
           "boundaries": None}
    if not label_error and n_frames < max(1, len(labels) + repeats):
        out["error"] = True
    if out["error"] or not labels:
        return out
    log_probs = torch.from_numpy(np.ascontiguousarray(ctc[:n_frames])).float().log_softmax(-1)
    fl, fs = forced_align(log_probs[None], torch.tensor([labels]), blank=blank)
    out["frame_labels"] = fl[0].numpy().astype(np.int64)
    out["frame_scores"] = fs[0].numpy()
    spans = list(merge_tokens(fl[0], fs[0], blank=blank))
    out["token_spans"] = [(int(s.token), int(s.start), int(s.end)) for s in spans]
    it = iter(spans)
    word_spans = []
    for _, wl in words:
        ls = [next(it) for _ in wl]
        if ls:
            word_spans.append((ls[0].start, ls[-1].end))
    anchors = [(s * sub, e * sub) for s, e in word_spans]
    out["anchors"] = [(int(a), int(b)) for a, b in anchors]
    scores = torch.nn.functional.logsigmoid(torch.from_numpy(np.ascontiguousarray(wbh[:n_mel_valid])).float())
    scores = scores.numpy().astype(np.float64)
    scores = np.concatenate([scores, scores[-1:]])
    b = P._place_word_boundaries(scores[:, 0], scores[:, 1], anchors, window=params["window_frames"],
                                 penalty=params["penalty"], min_duration=params["min_duration_frames"])
    out["boundaries"] = None if b is None else [(int(x), int(y)) for x, y in b]
    if b is None:
        out["error"] = True
    return out


def ord32(x: np.ndarray) -> np.ndarray:
    i = np.asarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.where(i < 0, -(i & 0x7FFFFFFF), i)


def ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(ord32(a) - ord32(b))


def seconds(frame: int, hop: float) -> float:
    return round(frame * hop, 2)


class Tally:
    def __init__(self):
        self.failures: list[str] = []

    def fail(self, msg: str):
        self.failures.append(msg)
        print("  FAIL:", msg, file=sys.stderr)


def compare_row(tag: str, cpp: dict, ref: dict, tally: Tally) -> bool:
    """Exact comparison of the C++ row output with the replayed reference intermediates."""
    ok = True

    def bad(what):
        nonlocal ok
        ok = False
        tally.fail(f"{tag}: {what}")

    if bool(cpp["error"]) != bool(ref["error"]):
        bad(f"error cpp={cpp['error']!r} ref={ref['error']}")
    if ref["frame_labels"] is None:
        if len(cpp["frame_labels"]):
            bad("C++ aligned where the reference did not")
        return ok
    if not np.array_equal(cpp["frame_labels"], ref["frame_labels"]):
        bad("frame labels differ")
    elif not np.array_equal(cpp["frame_scores"].view(np.int32), ref["frame_scores"].view(np.int32)):
        bad(f"frame scores differ (max abs {np.max(np.abs(cpp['frame_scores'] - ref['frame_scores']))})")
    if cpp["token_spans"] != ref["token_spans"]:
        bad("token spans differ")
    if cpp["anchors"] != ref["anchors"]:
        bad("anchors differ")
    if ref["boundaries"] is not None:
        got = [(s, e) for _, s, e in cpp["words"]]
        if got != ref["boundaries"]:
            bad("boundaries differ")
    elif cpp["words"]:
        bad("C++ placed words where the reference placement is infeasible")
    return ok


# --------------------------------------------------------------------------
# cases


def read_tensor(case_ref: Path, name: str) -> tuple[Path, list[int]]:
    meta = json.loads((case_ref / f"{name}.json").read_text())
    assert meta["dtype"] == "f32" and meta["layout"] == "row-major", meta
    return case_ref / f"{name}.f32", meta["shape"]


def run_cases(exe: Path, work: Path, tally: Tally) -> dict:
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

    params_default = {"subsampling_factor": 8, "window_frames": 48, "penalty": 0.05, "min_duration_frames": 6}
    cases = []
    for d in sorted(ORACLE.iterdir()):
        ref = d / "ref"
        if all((ref / f).exists() for f in ("ctc.logits.f32", "wbh.logits.f32", "alignment.json")):
            cases.append(d.name)
    batch = Batch()
    inputs = []
    for case in cases:
        ref = ORACLE / case / "ref"
        al = json.loads((ref / "alignment.json").read_text())
        tr = json.loads((ref / "transcript.json").read_text())
        det = al["details"]
        params = dict(params_default)
        dp = det.get("dp_params") or {}
        params.update({k: dp[k] for k in ("window_frames", "penalty", "min_duration_frames") if k in dp})
        words = [(w["text"], w["labels"]) for w in det["words"]]
        label_error = det["error"] is not None and det["error"] != "too few frames"
        ctc_path, ctc_shape = read_tensor(ref, "ctc.logits")
        wbh_path, wbh_shape = read_tensor(ref, "wbh.logits")
        n_mel = det["n_mel_frames_valid"]
        assert wbh_shape == [n_mel, 2], (case, wbh_shape, n_mel)
        assert ctc_shape[1] == det["blank_id"] + 1, (case, ctc_shape)
        batch.row(words, label_error, ctc_path, ctc_shape[0], ctc_shape[1], det["blank_id"], wbh_path, n_mel, params)
        inputs.append((case, ref, al, tr, det, params, ctc_path, ctc_shape, wbh_path, n_mel, words, label_error))
    results = batch.run(exe, work)
    print(f"  driver: {batch.stderr}", file=sys.stderr)

    summary = {"cases": 0, "diagnostic": {}, "pass": 0, "with_ctc_align_dumps": 0, "max_abs_frame_score_diff": 0.0,
               "words_compared": 0}
    for (case, ref, al, tr, det, params, ctc_path, ctc_shape, wbh_path, n_mel, words, label_error), cpp in zip(
            inputs, results):
        diagnostic = case in DIAGNOSTIC_CASES
        n_fail0 = len(tally.failures)
        ok = True
        # Dumped intermediates.
        if bool(cpp["error"]) != (al["alignment_error"] is not None):
            ok = False
            tally.fail(f"{case}: error cpp={cpp['error']!r} ref={al['alignment_error']!r}")
        labels_ref = np.fromfile(ref / "ctc.align.labels.f32", dtype="<f4") if (
            ref / "ctc.align.labels.f32").exists() else None
        scores_ref = np.fromfile(ref / "ctc.align.scores.f32", dtype="<f4") if (
            ref / "ctc.align.scores.f32").exists() else None
        max_abs = None
        if labels_ref is not None:
            if not np.array_equal(cpp["frame_labels"], labels_ref.astype(np.int64)):
                ok = False
                tally.fail(f"{case}: frame labels != ctc.align.labels")
            else:
                max_abs = float(np.max(np.abs(cpp["frame_scores"].astype(np.float64) - scores_ref)))
                if not diagnostic:
                    summary["max_abs_frame_score_diff"] = max(summary["max_abs_frame_score_diff"], max_abs)
                if max_abs != 0.0:
                    ok = False
                    tally.fail(f"{case}: frame scores differ from ctc.align.scores, max abs {max_abs}")
        ts_ref = [(s["label"], s["start"], s["end"]) for s in det.get("token_spans", [])]
        if cpp["token_spans"] != ts_ref:
            ok = False
            tally.fail(f"{case}: token spans != details.token_spans")
        an_ref = [tuple(a) for a in det.get("anchors_mel_frames", [])]
        if cpp["anchors"] != an_ref:
            ok = False
            tally.fail(f"{case}: anchors != details.anchors_mel_frames")
        bd_ref = det.get("boundaries_mel_frames")
        if bd_ref is not None and [(s, e) for _, s, e in cpp["words"]] != [tuple(b) for b in bd_ref]:
            ok = False
            tally.fail(f"{case}: boundaries != details.boundaries_mel_frames")
        ws_ref = [tuple(w[1:]) for w in det.get("word_spans_ctc_frames", [])]
        sub = params["subsampling_factor"]
        if [(a // sub, b // sub) for a, b in cpp["anchors"]] != ws_ref:
            ok = False
            tally.fail(f"{case}: word spans != details.word_spans_ctc_frames")
        # Final words (transcript.json), seconds = frame * hop / sr rounded to 2 decimals.
        hop = 160 / 16000
        got = [{"text": t, "start": seconds(s, hop), "end": seconds(e, hop)} for t, s, e in cpp["words"]]
        if got != tr["words"]:
            ok = False
            tally.fail(f"{case}: words != transcript.json words")
        # Independent replay with the reference functions on the same inputs (also covers log_softmax/logsigmoid).
        ctc = np.fromfile(ctc_path, dtype="<f4").reshape(ctc_shape)
        wbh = np.fromfile(wbh_path, dtype="<f4").reshape(n_mel, 2)
        rep = ref_row_details(P, words, label_error, ctc, wbh, n_mel, params, det["blank_id"])
        ok = compare_row(f"{case} (replay)", cpp, rep, tally) and ok
        if diagnostic:
            summary["diagnostic"][case] = {"pass": ok, "frame_score_max_abs": max_abs,
                                           "failures": tally.failures[n_fail0:]}
            # A diagnostic case does not gate.
            del tally.failures[n_fail0:]
            continue
        summary["cases"] += 1
        summary["with_ctc_align_dumps"] += labels_ref is not None
        summary["words_compared"] += len(tr["words"])
        summary["pass"] += ok
        print(f"  {case}: {'ok' if ok else 'FAIL'} ({len(cpp['words'])} words, {len(cpp['frame_labels'])} CTC "
              f"frames, frame score max abs {max_abs})", file=sys.stderr)
    return summary


# --------------------------------------------------------------------------
# longform


def run_longform(exe: Path, work: Path, tally: Tally, processor) -> dict:
    import torch
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

    vocab = processor._get_word_timestamp_vocab()
    blank = len(vocab)
    params = {"subsampling_factor": processor.subsampling_factor,
              "window_frames": processor.word_boundary_window_frames,
              "penalty": processor.word_boundary_penalty,
              "min_duration_frames": processor.word_boundary_min_duration_frames}
    hop = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
    summary = {}
    for case in LONGFORM_CASES:
        ref = ORACLE / case / "ref"
        if not (ref / "transcript.json").exists():
            continue
        tr = json.loads((ref / "transcript.json").read_text())
        language = tr["language"]
        batch, chunk_inputs = Batch(), []
        for c in tr["chunks"]:
            i = c["index"]
            ctc_path, ctc_shape = read_tensor(ref, f"chunk.{i}.ctc.logits")
            wbh_path, wbh_shape = read_tensor(ref, f"chunk.{i}.wbh.logits")
            n_mel = c["n_mel_frames_valid"]
            # The chunk's spectrogram has one more (masked) frame than n_mel_frames_valid when the samples are a
            # multiple of the hop; the CTC head then carries ceil(n_frames_total / 8) frames, possibly one more
            # than the ceil(n_mel_valid / 8) the alignment uses.
            n_mel_total = read_tensor(ref, f"chunk.{i}.enc.mel.in")[1][1]
            sub = params["subsampling_factor"]
            assert wbh_shape == [n_mel, 2] and ctc_shape == [-(-n_mel_total // sub), blank + 1], (
                case, i, ctc_shape, wbh_shape, n_mel, n_mel_total)
            text = c["text"]
            row_words, error = processor._map_to_ctc_labels(text, language, vocab)
            words = [(w, list(wl)) for w, wl in row_words]
            batch.row(words, error is not None, ctc_path, ctc_shape[0], ctc_shape[1], blank, wbh_path, n_mel, params)
            chunk_inputs.append((i, text, words, error, ctc_path, ctc_shape, wbh_path, n_mel, n_mel_total))
        results = batch.run(exe, work)
        print(f"  {case} driver: {batch.stderr}", file=sys.stderr)
        joined, offset, ok_case = [], 0.0, True
        per_chunk = []
        for (i, text, words, error, ctc_path, ctc_shape, wbh_path, n_mel, n_mel_total), cpp in zip(
                chunk_inputs, results):
            ctc = np.fromfile(ctc_path, dtype="<f4").reshape(ctc_shape)
            wbh = np.fromfile(wbh_path, dtype="<f4").reshape(n_mel, 2)
            rep = ref_row_details(P, words, error is not None, ctc, wbh, n_mel, params, blank)
            ok = compare_row(f"{case} chunk {i} (replay)", cpp, rep, tally)
            # The reference processor itself on this chunk alone (batch 1), with the chunk's full mask; the
            # boundary logits of the masked frame are never read (zeros here).
            mask = torch.zeros(1, n_mel_total, dtype=torch.long)
            mask[0, :n_mel] = 1
            wbh_full = np.zeros((n_mel_total, 2), np.float32)
            wbh_full[:n_mel] = wbh
            res = processor.align_word_timestamps(
                text, torch.from_numpy(ctc)[None], mask, language,
                word_boundary_logits=torch.from_numpy(wbh_full)[None])
            want = [(w["text"], tuple(w["timestamp"])) for w in res["chunks"]]
            got = [(t, (seconds(s, hop), seconds(e, hop))) for t, s, e in cpp["words"]]
            if got != want or bool(cpp["error"]) != (res["alignment_error"] is not None):
                ok = False
                tally.fail(f"{case} chunk {i}: words != reference align_word_timestamps on the chunk dumps")
            ok_case &= ok
            per_chunk.append({"chunk": i, "words": len(cpp["words"]), "n_mel_frames_valid": n_mel,
                              "ctc_frames_total": ctc_shape[0], "ctc_frames_used": len(cpp["frame_labels"]),
                              "pass": ok})
            for t, s, e in cpp["words"]:
                joined.append({"text": t, "start": round(offset + s * hop, 2), "end": round(offset + e * hop, 2)})
            offset += n_mel * hop
        equal_final = joined == tr["words"]
        n_diff = sum(a != b for a, b in zip(joined, tr["words"])) + abs(len(joined) - len(tr["words"]))
        max_delta = max((max(abs(a["start"] - b["start"]), abs(a["end"] - b["end"]))
                         for a, b in zip(joined, tr["words"]) if a["text"] == b["text"]), default=0.0)
        summary[case] = {"chunks": per_chunk, "pass": ok_case, "joined_equals_reference_words": equal_final,
                         "joined_words": len(joined), "reference_words": len(tr["words"]),
                         "words_differing": n_diff, "max_abs_delta_s_same_text": round(max_delta, 4)}
        print(f"  {case}: per-chunk {'ok' if ok_case else 'FAIL'}; joined == reference words: {equal_final} "
              f"({n_diff} differ, max delta {max_delta:.2f} s)", file=sys.stderr)
    return summary


# --------------------------------------------------------------------------
# random


def rand_targets(rng, L, n_label_classes, repeat_p):
    t = []
    for _ in range(L):
        if t and rng.random() < repeat_p:
            t.append(t[-1])
        else:
            t.append(int(rng.integers(0, n_label_classes)))
    return t


def random_forced_align(exe, work, tally, rng, trials) -> dict:
    """forced_align vs torchaudio: paths and scores identical, rejections identical."""
    import torch

    stats = {"trials": 0, "aligned": 0, "t_eq_l_plus_r": 0, "with_exact_ties": 0, "large_t": 0, "blank_not_last": 0,
             "rejected_both": {"empty_targets_S1": 0, "blank_in_targets": 0, "too_few_frames": 0}}
    done = 0
    while done < trials:
        n = min(500, trials - done)
        batch, cases = Batch(), []
        for _ in range(n):
            C = int(rng.choice([2, 3, 4, 5, 8, 16, 64]))
            blank = int(rng.choice([0, C - 1, int(rng.integers(0, C))]))
            labels_pool = [c for c in range(C) if c != blank]
            large = rng.random() < 0.05
            T = int(rng.integers(300, 700)) if large else int(rng.integers(1, 40))
            mode = rng.choice(["randn", "quant", "const", "mixed", "logsoftmax"])
            repeat_p = float(rng.choice([0.0, 0.3, 0.7, 1.0]))
            edge = rng.random()
            # Targets: usually feasible, sometimes exactly T == L + R, sometimes infeasible or invalid.
            L = int(rng.integers(1, max(2, T + 1)))
            tg = [labels_pool[i] for i in rand_targets(rng, L, len(labels_pool), repeat_p)]
            if edge < 0.25:  # shrink until T >= L + R, then grow T... keep T == L + R
                while tg and len(tg) + sum(a == b for a, b in zip(tg, tg[1:])) > T:
                    tg.pop()
                if tg:
                    T = len(tg) + sum(a == b for a, b in zip(tg, tg[1:]))
            elif edge < 0.85:
                while tg and len(tg) + sum(a == b for a, b in zip(tg, tg[1:])) > T:
                    tg.pop()
            elif edge < 0.90:
                tg = [blank] + tg[:3]  # blank in targets: rejected
            elif edge < 0.92:
                tg = []  # empty targets (S == 1): rejected by torchaudio
            # else: possibly infeasible (T < L + R)
            if mode == "randn":
                lp = rng.standard_normal((T, C)).astype(np.float32) * np.float32(rng.choice([0.1, 1, 10, 300]))
            elif mode == "quant":
                lp = (-rng.integers(0, int(rng.choice([2, 3, 5])), size=(T, C))).astype(np.float32)
            elif mode == "const":
                lp = np.full((T, C), np.float32(rng.choice([0.0, -1.0, -0.5])), dtype=np.float32)
            elif mode == "mixed":
                lp = (-rng.integers(0, 3, size=(T, C))).astype(np.float32) * np.float32(0.25)
                mask = rng.random((T, C)) < 0.3
                lp[mask] = (rng.standard_normal(mask.sum()) * 0.1).astype(np.float32)
            else:
                lp = torch.from_numpy(rng.standard_normal((T, C)).astype(np.float32) * 3).log_softmax(-1).numpy()
            lp = np.ascontiguousarray(lp, dtype=np.float32)
            batch.forced_align(lp, tg, blank)
            cases.append((lp, tg, blank, T, mode, large))
        results = batch.run(exe, work)
        for (lp, tg, blank, T, mode, large), got in zip(cases, results):
            want = ref_forced_align(lp, tg, blank)
            stats["trials"] += 1
            R = sum(a == b for a, b in zip(tg, tg[1:]))
            if want is None or got is None:
                if (want is None) != (got is None):
                    tally.fail(f"forced_align T={T} targets={tg} blank={blank} mode={mode}: "
                               f"rejection differs (ref {'raised' if want is None else 'aligned'})")
                elif not tg:
                    stats["rejected_both"]["empty_targets_S1"] += 1
                elif blank in tg:
                    stats["rejected_both"]["blank_in_targets"] += 1
                else:
                    stats["rejected_both"]["too_few_frames"] += 1
                continue
            stats["aligned"] += 1
            stats["blank_not_last"] += blank != lp.shape[1] - 1
            stats["t_eq_l_plus_r"] += T == len(tg) + R
            stats["with_exact_ties"] += mode in ("quant", "const", "mixed")
            stats["large_t"] += large
            if not np.array_equal(got[0], want[0]):
                tally.fail(f"forced_align T={T} L={len(tg)} R={R} blank={blank} mode={mode}: paths differ")
            elif not np.array_equal(got[1].view(np.int32), want[1].view(np.int32)):
                tally.fail(f"forced_align T={T} L={len(tg)} mode={mode}: scores differ")
        done += n
    return stats


def random_log_softmax(exe, work, tally, rng, trials, real_rows) -> dict:
    """log_softmax vs torch (f32): ulp statistics. Real CTC rows must be exact."""
    import torch

    batch, xs = Batch(), []
    for _ in range(trials):
        cols = int(rng.choice([1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100, 1001, 14965]))
        rows = int(rng.integers(1, 4 if cols > 1000 else 20))
        scale = float(rng.choice([0.01, 1, 10, 100, 1000]))
        x = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        if rng.random() < 0.2:  # an outlier class, as the CTC head has
            x[:, int(rng.integers(0, cols))] += np.float32(rng.choice([50, 600, 1000]))
        batch.log_softmax(x)
        xs.append(x)
    for x in real_rows:
        batch.log_softmax(x)
        xs.append(x)
    results = batch.run(exe, work)
    n_rand = trials
    st = {"random_arrays": n_rand, "random_values": 0, "random_exact": 0, "random_max_ulp": 0,
          "random_max_abs": 0.0, "real_rows": 0, "real_values": 0, "real_exact": 0, "real_max_ulp": 0}
    for k, (x, got) in enumerate(zip(xs, results)):
        want = torch.from_numpy(x).float().log_softmax(-1).numpy()
        u = ulp_diff(got, want)
        if k < n_rand:
            st["random_values"] += u.size
            st["random_exact"] += int((u == 0).sum())
            st["random_max_ulp"] = max(st["random_max_ulp"], int(u.max()))
            st["random_max_abs"] = max(st["random_max_abs"], float(np.max(np.abs(got - want))))
        else:
            st["real_rows"] += x.shape[0]
            st["real_values"] += u.size
            st["real_exact"] += int((u == 0).sum())
            st["real_max_ulp"] = max(st["real_max_ulp"], int(u.max()))
    allowed = 0 if platform.machine() in ("arm64", "aarch64") else 4
    if st["random_max_ulp"] > allowed:
        tally.fail(f"log_softmax: {st['random_max_ulp']} ulp from torch on random rows (> {allowed})")
    if st["real_exact"] != st["real_values"]:
        tally.fail(f"log_softmax: real CTC rows not exact ({st['real_values'] - st['real_exact']} values differ)")
    return st


def random_log_sigmoid(exe, work, tally, rng, real_values, sweep_stride) -> dict:
    """logsigmoid vs torch (f32), bit-exact: random values, specials, every `sweep_stride`-th f32 bit pattern."""
    import torch

    parts = [
        (rng.standard_normal(200000) * 8).astype(np.float32),
        (rng.standard_normal(100000) * 40).astype(np.float32),
        rng.uniform(-120, 120, 100000).astype(np.float32),
        np.array([0.0, -0.0, 1e-30, -1e-30, 1e-45, -1e-45, 87.0, 88.8, 89.0, 104.0, 1e4, -1e4, 3.4e38, -3.4e38,
                  np.inf, -np.inf, np.nan], np.float32),
        # every float in a dense band around 0 and around the curve's knee
        np.arange(-4.0, 4.0, 1 / 4096, dtype=np.float32),
    ]
    x = np.concatenate(parts)
    sets = [("random", x), ("real_wbh", real_values)]
    if sweep_stride:
        # every sweep_stride-th bit pattern of all 2^32 (both signs, denormals, inf, NaN payloads)
        bits = np.arange(0, 1 << 32, sweep_stride, dtype=np.uint64).astype(np.uint32)
        sets.append((f"bit_sweep_stride_{sweep_stride}", bits.view(np.float32)))
    batch = Batch()
    for _, xx in sets:
        batch.log_sigmoid(xx)
    outs = batch.run(exe, work)
    st = {}
    for (name, xx), got in zip(sets, outs):
        want = torch.nn.functional.logsigmoid(torch.from_numpy(xx)).numpy()
        u = ulp_diff(got, want)
        same = (u == 0) | (np.isnan(got) & np.isnan(want))
        st[name] = {"values": int(u.size), "exact": int(same.sum()),
                    "max_ulp": int(u[~(np.isnan(got) & np.isnan(want))].max()) if u.size else 0}
        if st[name]["exact"] != st[name]["values"]:
            bad = np.flatnonzero(~same)[:5]
            tally.fail(f"log_sigmoid ({name}): {u.size - st[name]['exact']} values differ from torch, e.g. "
                       f"x={xx[bad].tolist()} cpp={got[bad].tolist()} torch={want[bad].tolist()}")
    return st


def sweep_sleef(exe, work, tally, stride) -> dict:
    """SLEEF expf / logf / log1pf ports vs torch.exp / torch.log / torch.log1p (their vectorized path) on every
    stride-th f32 bit pattern, plus dense sweeps of the ranges the alignment uses: exp on [-104, 0] (log-softmax
    terms, exp(-|x|)), log on [1, 16384] (log of the softmax sum), log1p on [0, 1]."""
    import torch

    bits = np.arange(0, 1 << 32, stride, dtype=np.uint64).astype(np.uint32).view(np.float32)

    def band(lo, hi, step):
        a, b = np.float32(lo).view(np.int32), np.float32(hi).view(np.int32)
        if a > b:
            a, b = b, a
        return np.arange(a, b + 1, step, dtype=np.int64).astype(np.int32).view(np.float32)

    sets = [
        ("expf", 0, torch.exp, np.concatenate([bits, -band(0.0, 104.0, max(1, stride // 16))])),
        ("logf", 1, torch.log, np.concatenate([bits, band(1.0, 16384.0, max(1, stride // 32))])),
        ("log1pf", 2, torch.log1p, np.concatenate([bits, band(0.0, 1.0, max(1, stride // 16))])),
    ]
    batch = Batch()
    for i, (_, op, _, x) in enumerate(sets):
        # torch's unary kernels use the vector function for whole vectors only: pad to a multiple of 8.
        x = np.concatenate([x, np.zeros((-x.size) % 8, np.float32)])
        sets[i] = sets[i][:3] + (x,)
        batch.sleef(op, x)
    outs = batch.run(exe, work)
    st = {}
    for (name, _, fn, x), got in zip(sets, outs):
        want = fn(torch.from_numpy(x)).numpy()
        same = (got.view(np.int32) == want.view(np.int32)) | (np.isnan(got) & np.isnan(want))
        st[name] = {"values": int(x.size), "exact": int(same.sum())}
        if not same.all():
            bad = np.flatnonzero(~same)[:5]
            tally.fail(f"sleef {name}: {int((~same).sum())} values differ from torch, e.g. x={x[bad].tolist()} "
                       f"cpp={got[bad].tolist()} torch={want[bad].tolist()}")
    return st


def random_scores(rng, n, mode):
    import torch

    if mode == "randn":
        return rng.standard_normal(n) * 3 - 3
    if mode == "quant":
        return -rng.integers(0, 3, n).astype(np.float64) * 0.5
    if mode == "const":
        return np.zeros(n)
    x = rng.choice(np.array([-20, -8, -2, 0, 2, 8], np.float32), n)
    return torch.nn.functional.logsigmoid(torch.from_numpy(x)).numpy().astype(np.float64)


def random_place(exe, work, tally, rng, trials, P) -> dict:
    st = {"trials": 0, "placed": 0, "infeasible_both": 0, "empty": 0}
    batch, cases = Batch(), []
    for _ in range(trials):
        n_pos = int(rng.integers(1, 400))
        n_words = int(rng.choice([0, 1, 2, 3, 5, 8, 12]))
        mode = str(rng.choice(["randn", "quant", "const", "logsig"]))
        start, end = random_scores(rng, n_pos, mode), random_scores(rng, n_pos, mode)
        pts = np.sort(rng.integers(0, n_pos + 12, 2 * n_words)).tolist()
        if rng.random() < 0.15:
            rng.shuffle(pts)
        anchors = [(int(pts[2 * i]), int(pts[2 * i + 1])) for i in range(n_words)]
        window = int(rng.choice([48, 48, 0, 1, 3, 10, 100]))
        min_dur = int(rng.choice([6, 6, 0, 1, 3, 12]))
        penalty = float(rng.choice([0.05, 0.05, 0.0, 0.01, 0.5, 2.0]))
        batch.place(start, end, anchors, window, penalty, min_dur)
        cases.append((start, end, anchors, window, penalty, min_dur, mode))
    results = batch.run(exe, work)
    for (start, end, anchors, window, penalty, min_dur, mode), got in zip(cases, results):
        want = P._place_word_boundaries(start, end, anchors, window=window, penalty=penalty, min_duration=min_dur)
        want = None if want is None else [(int(a), int(b)) for a, b in want]
        st["trials"] += 1
        if want != got:
            tally.fail(f"place_word_boundaries n_pos={len(start)} anchors={anchors} window={window} "
                       f"penalty={penalty} min_dur={min_dur} mode={mode}: cpp={got} ref={want}")
        elif want is None:
            st["infeasible_both"] += 1
        elif not want:
            st["empty"] += 1
        else:
            st["placed"] += 1
    return st


def planted_path(rng, labels, n_frames, blank):
    """A random valid CTC frame labelling of `labels` over n_frames frames."""
    R = sum(a == b for a, b in zip(labels, labels[1:]))
    need = len(labels) + R
    slack = n_frames - need
    # One frame per label, a blank between repeats, the slack spread over labels and gaps.
    units = []
    for k, lab in enumerate(labels):
        if k and labels[k - 1] == lab:
            units.append([blank, 1])
        units.append([lab, 1])
    gaps = [[blank, 0] for _ in range(len(units) + 1)]
    seq = []
    for k in range(len(units)):
        seq.append(gaps[k])
        seq.append(units[k])
    seq.append(gaps[-1])
    for _ in range(slack):
        seq[int(rng.integers(0, len(seq)))][1] += 1
    path = []
    for lab, n in seq:
        path += [lab] * n
    assert len(path) == n_frames
    return path


def random_rows(exe, work, tally, rng, trials, processor, P) -> dict:
    """Whole rows: C++ align_row vs the reference align_word_timestamps (labels injected) and the replay."""
    import torch

    st = {"trials": 0, "timed": 0, "no_labels": 0, "error_both": 0, "label_error": 0, "too_few_frames": 0,
          "infeasible_placement": 0, "large_t": 0, "padded_ctc_rows": 0}
    done = 0
    hop = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
    while done < trials:
        n = min(200, trials - done)
        batch, cases = Batch(), []
        for _ in range(n):
            sub = int(rng.choice([8, 8, 8, 8, 1, 2, 4, 5]))
            C = int(rng.choice([3, 5, 8, 17, 40, 200]))
            blank = C - 1
            large = rng.random() < 0.05
            n_mel_total = int(rng.integers(1500, 3600)) if large else int(rng.integers(1, 400))
            n_mel_valid = n_mel_total - int(rng.integers(0, min(n_mel_total, 3 * sub) + 1))
            if rng.random() < 0.02:
                n_mel_valid = 0
            T_total = -(-n_mel_total // sub)
            n_frames = -(-n_mel_valid // sub)
            budget = max(1, int(n_frames * rng.choice([0.2, 0.5, 0.9, 1.0, 1.3])))
            W = int(rng.integers(0, 12))
            words, labels = [], []
            repeat_p = float(rng.choice([0.0, 0.2, 0.5]))
            for w in range(W):
                nl = int(rng.choice([0, 1, 1, 2, 3, 4]))
                wl = []
                for _ in range(nl):
                    if len(labels) >= budget:
                        break
                    if labels and rng.random() < repeat_p:
                        lab = labels[-1]
                    else:
                        lab = int(rng.integers(0, C - 1))
                    wl.append(lab)
                    labels.append(lab)
                words.append((f"w{w}·é", wl))
            label_error = bool(rng.random() < 0.04)
            mode = str(rng.choice(["randn", "planted", "outlier", "quant"]))
            ctc = (rng.standard_normal((T_total, C)) * 2).astype(np.float32)
            R = sum(a == b for a, b in zip(labels, labels[1:]))
            feasible = labels and n_frames >= len(labels) + R
            if mode in ("planted", "outlier") and feasible:
                path = planted_path(rng, labels, n_frames, blank)
                ctc[np.arange(n_frames), path] += np.float32(rng.choice([2.0, 6.0]))
            if mode == "outlier":
                ctc *= np.float32(100.0)
                ctc[:, int(rng.integers(0, C))] += np.float32(900.0)
            if mode == "quant":
                ctc = rng.integers(-2, 1, size=(T_total, C)).astype(np.float32)
            wmode = str(rng.choice(["randn", "quant", "peaks"]))
            if wmode == "randn":
                wbh = (rng.standard_normal((n_mel_total, 2)) * 5 - 6).astype(np.float32)
            elif wmode == "quant":
                wbh = rng.choice(np.array([-20, -8, -2, 0, 2], np.float32), (n_mel_total, 2))
            else:
                wbh = np.full((n_mel_total, 2), -12, np.float32) + rng.standard_normal((n_mel_total, 2)).astype(
                    np.float32)
                peaks = rng.integers(0, n_mel_total, (max(1, n_mel_total // 20), 2))
                wbh[peaks[:, 0], 0] = 3
                wbh[peaks[:, 1], 1] = 3
            params = {"subsampling_factor": sub, "window_frames": int(rng.choice([48, 48, 48, 0, 3, 10])),
                      "penalty": float(rng.choice([0.05, 0.05, 0.05, 0.0, 0.5])),
                      "min_duration_frames": int(rng.choice([6, 6, 6, 0, 2, 15]))}
            batch.row(words, label_error, ctc, T_total, C, blank, wbh[:n_mel_valid], n_mel_valid, params)
            cases.append((words, label_error, ctc, wbh, n_mel_total, n_mel_valid, params, C, blank, large))
        results = batch.run(exe, work)
        for (words, label_error, ctc, wbh, n_mel_total, n_mel_valid, params, C, blank, large), cpp in zip(
                cases, results):
            st["trials"] += 1
            tag = (f"row sub={params['subsampling_factor']} C={C} n_mel={n_mel_valid}/{n_mel_total} "
                   f"words={len(words)} params={params}")
            rep = ref_row_details(P, words, label_error, ctc, wbh, n_mel_valid, params, blank)
            ok = compare_row(tag + " (replay)", cpp, rep, tally)
            # The reference method itself, with this row's labels and a C-class vocabulary injected.
            proc = copy.copy(processor)
            proc._word_timestamp_vocab = {f"p{i}": i for i in range(C - 1)}
            proc._map_to_ctc_labels = (
                lambda text, language, vocab, _w=words, _e=label_error: (_w, "injected label error" if _e else None))
            proc.subsampling_factor = params["subsampling_factor"]
            proc.word_boundary_window_frames = params["window_frames"]
            proc.word_boundary_penalty = params["penalty"]
            proc.word_boundary_min_duration_frames = params["min_duration_frames"]
            mask = torch.zeros(1, n_mel_total, dtype=torch.long)
            mask[0, :n_mel_valid] = 1
            res = proc.align_word_timestamps(["x"], torch.from_numpy(ctc)[None], mask, "en",
                                             word_boundary_logits=torch.from_numpy(wbh)[None])[0]
            want = [(w["text"], tuple(w["timestamp"])) for w in res["chunks"]]
            got = [(t, (seconds(s, hop), seconds(e, hop))) for t, s, e in cpp["words"]]
            if got != want or bool(cpp["error"]) != (res["alignment_error"] is not None):
                ok = False
                tally.fail(f"{tag}: words/error differ from align_word_timestamps "
                           f"(cpp error {cpp['error']!r}, ref {res['alignment_error']!r})")
            labels = [lab for _, wl in words for lab in wl]
            if res["alignment_error"] is not None:
                st["error_both"] += ok
                if label_error:
                    st["label_error"] += 1
                elif rep["frame_labels"] is None:
                    st["too_few_frames"] += 1
                else:
                    st["infeasible_placement"] += 1
            elif not labels:
                st["no_labels"] += 1
            else:
                st["timed"] += 1
            st["large_t"] += large
            st["padded_ctc_rows"] += -(-n_mel_total // params["subsampling_factor"]) > -(
                -n_mel_valid // params["subsampling_factor"])
        done += n
    return st


# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=["all", "cases", "longform", "random"])
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK, help="driver binary and scratch files")
    ap.add_argument("--cxx", default=os.environ.get("CXX", "clang++"))
    ap.add_argument("--exe", type=Path, help="use this prebuilt driver instead of building one (mutation tests)")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--fa-trials", type=int, default=20000)
    ap.add_argument("--place-trials", type=int, default=5000)
    ap.add_argument("--row-trials", type=int, default=2000)
    ap.add_argument("--lsm-trials", type=int, default=400)
    ap.add_argument("--sweep-stride", type=int, default=1021,
                    help="logsigmoid: every N-th f32 bit pattern (0 = off; 61 = 70M values)")
    ap.add_argument("--json", type=Path, help="write the summary here")
    args = ap.parse_args()

    import torch

    torch.set_num_threads(1)
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

    exe = args.exe if args.exe else build_driver(args.work, args.cxx)
    tally = Tally()
    summary = {}
    processor = None
    if args.what in ("all", "longform", "random"):
        processor = load_processor()
    if args.what in ("all", "cases"):
        print("== cases", file=sys.stderr)
        summary["cases"] = run_cases(exe, args.work, tally)
    if args.what in ("all", "longform"):
        print("== longform", file=sys.stderr)
        summary["longform"] = run_longform(exe, args.work, tally, processor)
    if args.what in ("all", "random"):
        rng = np.random.default_rng(args.seed)
        print("== random: forced_align", file=sys.stderr)
        summary["forced_align"] = random_forced_align(exe, args.work, tally, rng, args.fa_trials)
        print("== random: log_softmax", file=sys.stderr)
        real_rows, real_wbh = [], []
        for d in sorted(ORACLE.iterdir()):
            ref = d / "ref"
            if (ref / "ctc.logits.f32").exists() and d.name not in DIAGNOSTIC_CASES:
                _, shape = read_tensor(ref, "ctc.logits")
                real_rows.append(np.fromfile(ref / "ctc.logits.f32", dtype="<f4").reshape(shape))
                real_wbh.append(np.fromfile(ref / "wbh.logits.f32", dtype="<f4"))
        summary["log_softmax"] = random_log_softmax(exe, args.work, tally, rng, args.lsm_trials, real_rows)
        print("== random: log_sigmoid", file=sys.stderr)
        summary["log_sigmoid"] = random_log_sigmoid(exe, args.work, tally, rng, np.concatenate(real_wbh),
                                                    args.sweep_stride)
        print("== random: sleef", file=sys.stderr)
        summary["sleef"] = sweep_sleef(exe, args.work, tally, max(1, args.sweep_stride))
        print("== random: place_word_boundaries", file=sys.stderr)
        summary["place_word_boundaries"] = random_place(exe, args.work, tally, rng, args.place_trials, P)
        print("== random: rows", file=sys.stderr)
        summary["rows"] = random_rows(exe, args.work, tally, rng, args.row_trials, processor, P)
    summary["failures"] = len(tally.failures)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")
    if tally.failures:
        print(f"FAILED: {len(tally.failures)} mismatches", file=sys.stderr)
        return 1
    print("OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
