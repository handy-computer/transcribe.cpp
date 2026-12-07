#!/usr/bin/env python3
"""
cohere_v2_mel64.py - float64 evaluation of the cohere_v2 frontend
(CohereAsrFeatureExtractor: pre-emphasis 0.97, Hann(400, symmetric) STFT
n_fft 512 hop 160 centered with zero padding, power spectrum, slaney mel
filterbank (the f32 filterbank both sides use, as a parameter), log(x + 2^-24),
per-feature normalization over the valid frames (std n-1, + 1e-5), frames past
len//160 zeroed), as Stage 4 tolerance EVIDENCE (never a gate).

For every single-piece manifest case that dumps tensors it writes

    build/validate/<family>/<variant>.mel64/<case>/cpp/enc.mel.in.f64 (+ .json)

(raw float64, [n_mels, T]; feed it to the reference with
`run_cohere_v2_f64_oracle.py --features-root <that tree> --features-name
enc.mel.in.f64`), and prints, per clip, max/mean |torch f32 frontend - mel64|
and |C++ mel - mel64| (the C++ mel read from <variant>/<case>/cpp, when
present).

    uv run --project scripts/envs/cohere_v2 scripts/cohere_v2_mel64.py --variant cohere-transcribe-2.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate as V  # noqa: E402


def mel64(pcm: np.ndarray, fb: "np.ndarray") -> np.ndarray:
    import torch

    x = torch.from_numpy(pcm.astype(np.float64))
    n = x.shape[0]
    x = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
    w = torch.hann_window(400, periodic=False, dtype=torch.float64)
    st = torch.stft(x, 512, hop_length=160, win_length=400, window=w, return_complex=True, pad_mode="constant")
    p = st.real ** 2 + st.imag ** 2
    m = torch.log(torch.from_numpy(fb) @ p + 2.0 ** -24)  # [128, F]
    L = n // 160
    v = m[:, :L]
    mean = v.mean(1, keepdim=True)
    std = torch.sqrt(((v - mean) ** 2).sum(1, keepdim=True) / (L - 1))
    out = (m - mean) / (std + 1e-5)
    out[:, L:] = 0
    return out.numpy()


def load(d: Path, n: str):
    p = d / f"{n}.f32"
    if not p.exists():
        return None
    sh = json.loads((d / f"{n}.json").read_text())["shape"]
    return np.fromfile(p, dtype="<f4").reshape(sh).astype(np.float64)


def main() -> int:
    import soundfile as sf
    from transformers.audio_utils import mel_filter_bank

    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="cohere_v2")
    ap.add_argument("--variant", default="cohere-transcribe-2.0-nano")
    ap.add_argument("--out", default=None, help="per-clip report (text)")
    args = ap.parse_args()

    repo = V.find_repo_root(Path(__file__).parent)
    man = V.load_manifest(repo, args.family, args.variant)
    root = repo / "build" / "validate" / args.family / man["variant"]
    out_root = repo / "build" / "validate" / args.family / f"{man['variant']}.mel64"
    fb32 = mel_filter_bank(num_frequency_bins=257, num_mel_filters=128, min_frequency=0.0, max_frequency=8000,
                           sampling_rate=16000, norm="slaney", mel_scale="slaney", dtype=np.float32)
    fb = np.ascontiguousarray(fb32.T).astype(np.float64)

    lines, rows = [], []
    for case in man["cases"]:
        cid = V.case_id(case)
        if isinstance(case, dict) and case.get("diagnostic"):
            continue
        if "longform" in V.case_stages(case, ["decode"]):
            continue
        r32 = load(root / cid / "ref", "enc.mel.in")
        if r32 is None:
            continue
        pcm, sr = sf.read(str(V.case_audio_path(repo, man, case)), dtype="float32")
        assert sr == 16000 and pcm.ndim == 1, (cid, sr, pcm.shape)
        m = mel64(pcm, fb)
        if m.shape != r32.shape:
            raise SystemExit(f"error: {cid}: mel64 {m.shape} vs reference {r32.shape}")
        d = out_root / cid / "cpp"
        d.mkdir(parents=True, exist_ok=True)
        m.astype("<f8").tofile(d / "enc.mel.in.f64")
        (d / "enc.mel.in.json").write_text(json.dumps({"shape": list(m.shape), "dtype": "f64",
                                                       "source": "scripts/cohere_v2_mel64.py"}) + "\n")
        c = load(root / cid / "cpp", "enc.mel.in")
        row = [cid, np.abs(r32 - m).max(), np.abs(r32 - m).mean()]
        row += [np.abs(c - m).max(), np.abs(c - m).mean(), np.abs(c - r32).max()] if c is not None else [np.nan] * 3
        rows.append(row)
        lines.append(f"{cid:<30} torch32-64 max {row[1]:.3e} mean {row[2]:.3e}   cpp-64 max {row[3]:.3e} "
                     f"mean {row[4]:.3e}   cpp-torch32 max {row[5]:.3e}")
    a = np.array([r[1:] for r in rows], dtype=np.float64)
    lines.append(f"MAX over {len(rows)} clips: torch32-64 {np.nanmax(a[:, 0]):.4e} (mean {np.nanmax(a[:, 1]):.3e})  "
                 f"cpp-64 {np.nanmax(a[:, 2]):.4e} (mean {np.nanmax(a[:, 3]):.3e})  cpp-torch32 {np.nanmax(a[:, 4]):.4e}")
    lines.append(f"clips where the C++ mel is closer to mel64 than torch's (max): {int((a[:, 2] < a[:, 0]).sum())}/"
                 f"{len(rows)}; (mean): {int((a[:, 3] < a[:, 1]).sum())}/{len(rows)}")
    print("\n".join(lines))
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"-> {out_root}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
