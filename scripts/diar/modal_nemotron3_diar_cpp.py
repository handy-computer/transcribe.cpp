#!/usr/bin/env python3
"""
modal_nemotron3_diar_cpp.py - C++ Nemotron-3-Diarization over a diarization
manifest on Modal CUDA, one container per meeting. Writes each meeting's
diar.probs to <pred-dir>/<uri>.probs.npy; run_cpp_nemotron3_diar.py
--reuse-probs then post-processes them exactly as a local run.

Volume `n3d-diar` holds /models/<gguf> and /audio/<basename of manifest audio>:

    modal volume create n3d-diar
    modal volume put n3d-diar models/Nemotron-3-Diarization/Nemotron-3-Diarization-Q8_0.gguf /models/
    modal volume put n3d-diar samples/diar/ami-ihm-test /audio

    uv run --with modal modal run scripts/diar/modal_nemotron3_diar_cpp.py \\
        --manifest samples/diar/ami-ihm-test-fa.manifest.jsonl \\
        --gguf Nemotron-3-Diarization-Q8_0.gguf --preset low_latency \\
        --pred-dir reports/diar/pred/Nemotron-3-Diarization-Q8_0-cuda-ami-ihm-test-fa-low_latency

Speed cells (scripts/diar/bench.py on the GPU; report lands in reports/perf/modal-<gpu>/):

    uv run --with modal modal run scripts/diar/modal_nemotron3_diar_cpp.py::bench \\
        --quants BF16,Q8_0 --samples jfk,dots,nemotron3-diar-8spk-mix@low_latency-100ms
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent.parent
GPU = os.environ.get("N3D_MODAL_GPU", "L40S")

app = modal.App("transcribe-nemotron3-diar-cpp")
vol = modal.Volume.from_name("n3d-diar")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "git", "ninja-build")
    .pip_install("cmake", "numpy")
    .add_local_file(REPO / "CMakeLists.txt", "/repo/CMakeLists.txt", copy=True)
    .add_local_dir(REPO / "include", "/repo/include", copy=True)
    .add_local_dir(REPO / "cmake", "/repo/cmake", copy=True)
    .add_local_dir(REPO / "ggml", "/repo/ggml", copy=True)
    .add_local_dir(REPO / "src", "/repo/src", copy=True)
    .add_local_dir(REPO / "examples", "/repo/examples", copy=True)
    .add_local_dir(REPO / "tools", "/repo/tools", copy=True)
    .run_commands(
        "cmake -S /repo -B /repo/build -G Ninja -DCMAKE_BUILD_TYPE=Release "
        "-DTRANSCRIBE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 "
        "-DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=ON",
        "cmake --build /repo/build -j 16 --target transcribe-cli",
    )
)
bench_image = (
    image.run_commands(
        "cmake -S /repo -B /repo/build-shared -G Ninja -DCMAKE_BUILD_TYPE=Release "
        "-DTRANSCRIBE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DTRANSCRIBE_BUILD_SHARED=ON "
        "-DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=OFF",
        "cmake --build /repo/build-shared -j 16",
    )
    .pip_install("soundfile")
    .add_local_dir(REPO / "bindings" / "python", "/repo/bindings/python")
    .add_local_dir(REPO / "scripts", "/repo/scripts", ignore=["**/.venv", "**/__pycache__"])
    .add_local_dir(REPO / "catalog", "/repo/catalog")
    .add_local_file(REPO / "samples" / "jfk.wav", "/repo/samples/jfk.wav")
    .add_local_file(REPO / "samples" / "dots.wav", "/repo/samples/dots.wav")
    .add_local_file(REPO / "samples" / "nemotron3-diar-8spk-mix.wav", "/repo/samples/nemotron3-diar-8spk-mix.wav")
)


@app.function(image=image, gpu=GPU, volumes={"/data": vol}, timeout=3 * 3600)
def run_meeting(uri: str, wav: str, gguf: str, preset: str) -> dict:
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, TRANSCRIBE_DUMP_DIR=tmp)
        cmd = ["/repo/build/bin/transcribe-cli", "--backend", "cuda", "-m", f"/data/models/{gguf}",
               "--diar-preset", preset, f"/data/audio/{wav}"]
        t0 = time.time()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", check=False)
        dt = time.time() - t0
        if res.returncode != 0:
            return {"id": uri, "error": f"exit {res.returncode}: {(res.stdout + res.stderr)[-2000:]}"}
        meta = json.loads((Path(tmp) / "diar.probs.json").read_text())
        probs = np.fromfile(Path(tmp) / "diar.probs.f32", dtype="<f4").reshape([int(x) for x in meta["shape"]])
    buf = io.BytesIO()
    np.save(buf, probs)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False).stdout.strip()
    return {"id": uri, "npy": buf.getvalue(), "wall_s": dt, "gpu": gpu}


@app.function(image=bench_image, gpu=GPU, volumes={"/data": vol}, timeout=3600)
def bench_cells(quants: str, samples: str, iters: int, warmup: int, name: str) -> dict:
    variant = "Nemotron-3-Diarization"
    mdir = Path("/repo/models") / variant
    mdir.mkdir(parents=True, exist_ok=True)
    for q in quants.split(","):
        (mdir / f"{variant}-{q}.gguf").symlink_to(f"/data/models/{variant}-{q}.gguf")
    lib = next(Path("/repo/build-shared").rglob("libtranscribe.so"))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False).stdout.strip()
    res = subprocess.run(["python", "/repo/scripts/diar/bench.py", "--variant", variant, "--library", str(lib),
                          "--quants", quants, "--backends", "cuda", "--samples", samples,
                          "--iters", str(iters), "--warmup", str(warmup), "--name", name],
                         cwd="/repo", capture_output=True, text=True, check=False)
    reports = {str(p.relative_to("/repo")): p.read_text() for p in Path("/repo/reports/perf").rglob("*.json")}
    return {"log": res.stdout[-6000:] + res.stderr[-3000:], "reports": reports, "gpu": gpu}


@app.local_entrypoint()
def bench(quants: str = "BF16,F16,Q8_0", samples: str = "jfk,dots", iters: int = 3, warmup: int = 1,
          name: str = "n3d-cuda"):
    r = bench_cells.remote(quants, samples, iters, warmup, name)
    print(r["log"])
    for rel, text in r["reports"].items():
        out = REPO / "reports" / "perf" / f"modal-{r['gpu'].lower().replace(' ', '-')}" / Path(rel).name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out.relative_to(REPO)}")


@app.local_entrypoint()
def main(manifest: str, gguf: str, preset: str, pred_dir: str, limit: int = 0):
    entries = [json.loads(l) for l in (REPO / manifest).read_text().splitlines() if l.strip()]
    if limit:
        entries = entries[:limit]
    out = REPO / pred_dir
    out.mkdir(parents=True, exist_ok=True)
    cells = [(e["id"], Path(e["audio"]).name, gguf, preset) for e in entries
             if not (out / f"{e['id']}.probs.npy").exists()]
    timing = {}
    tpath = out / "modal_timing.json"
    if tpath.exists():
        timing = json.loads(tpath.read_text())
    fails = 0
    for r in run_meeting.starmap(cells, order_outputs=False):
        if r.get("error"):
            fails += 1
            print(f"FAIL {r['id']}: {r['error']}")
            continue
        (out / f"{r['id']}.probs.npy").write_bytes(r["npy"])
        timing[r["id"]] = {"wall_s": round(r["wall_s"], 2), "gpu": r["gpu"]}
        print(f"ok   {r['id']} {r['wall_s']:.1f}s [{r['gpu']}]", flush=True)
    tpath.write_text(json.dumps(timing, indent=1) + "\n")
    print(f"{len(cells) - fails}/{len(cells)} meetings ok")
