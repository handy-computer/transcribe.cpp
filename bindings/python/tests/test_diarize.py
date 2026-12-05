"""DIARIZE role against real models: roles, diarize info, DiarizeSession.run
and its Sortformer preset extension. The locking / Busy / close / cancel
rules are pinned model-free in test_compute_lock.py."""

from __future__ import annotations

import gc
import math

import pytest

import transcribe_cpp as t
from conftest import SAMPLES, load_wav


@pytest.fixture(scope="module")
def mix_pcm():
    return load_wav(SAMPLES / "sortformer-2spk-mix.wav")


def _turns(rows):
    return [(r.t0_ms, r.t1_ms, r.speaker_id) for r in rows]


def test_sortformer_roles_and_info(sortformer_model_path):
    with t.Model(sortformer_model_path) as model:
        assert model.roles == {t.Role.DIARIZE}
        assert model.diarize_info == t.DiarizeInfo(sample_rate=16000, max_speakers=4,
                                                   supports_streaming=True)


def test_sortformer_rejects_asr(sortformer_model_path):
    with t.Model(sortformer_model_path) as model:
        with pytest.raises(t.UnsupportedRole):
            model.capabilities
        with pytest.raises(t.UnsupportedRole):
            model.session()
        with model.diarize_session():  # the DIARIZE role still opens
            pass


def test_asr_only_model_rejects_diarize(model_path):
    with t.Model(model_path) as model:
        assert model.roles == {t.Role.ASR}
        with pytest.raises(t.UnsupportedRole):
            model.diarize_info
        with pytest.raises(t.UnsupportedRole):
            model.diarize_session()


def test_diarize_run_returns_turns_per_preset(sortformer_model_path, mix_pcm):
    # Exact segments are pinned in C (tests/sortformer_diarize_unit.cpp); here
    # only that rows come back well-formed and the preset reaches the run.
    with t.Model(sortformer_model_path, backend="cpu") as model:
        with model.diarize_session() as d:
            default = d.run(mix_pcm)
            low = d.run(mix_pcm, family=t.SortformerDiarizeOptions(preset="low_latency"))
            timings = d.timings
    assert default
    for r in default:
        assert 1 <= r.speaker_id <= 4 and r.t0_ms < r.t1_ms and math.isnan(r.p)
    assert _turns(low) != _turns(default)
    assert timings.encode_ms > 0


def test_bad_preset_rejected(sortformer_model_path, mix_pcm):
    class OutOfRange(t.SortformerDiarizeOptions):
        _presets = {**t.SortformerDiarizeOptions._presets, "bogus": 99}

    with t.Model(sortformer_model_path) as model, model.diarize_session() as d:
        with pytest.raises(t.InvalidArgument):
            d.run(mix_pcm, family=OutOfRange(preset="bogus"))  # type: ignore[arg-type]
        with pytest.raises(t.InvalidArgument, match="slot"):
            d.run(mix_pcm, family=t.WhisperRunOptions())
        assert d.run(mix_pcm)  # still usable


def test_diarize_session_keeps_model_alive(sortformer_model_path, mix_pcm):
    d = t.Model(sortformer_model_path).diarize_session()
    gc.collect()
    assert d.run(mix_pcm)
    d.close()
    with pytest.raises(t.TranscribeError, match="closed"):
        d.run(mix_pcm)


# The exact CPU flush == run checks (every preset, 1-sample to whole-file
# pieces) are in tests/sortformer_diarize_unit.cpp; these check the binding
# round trip on the cheap high_latency preset (one mid-stream chunk on the clip).
HIGH = t.SortformerDiarizeOptions(preset="high_latency")


def _pieces(pcm):
    """Empty, 1-sample, odd and regular sizes, covering the whole clip."""
    sizes = [0, 1, 2768, 4097, 0, 1, 16000]
    pos, i = 0, 0
    while pos < len(pcm):
        n = sizes[i % len(sizes)]
        yield pcm[pos:pos + n]
        pos += n
        i += 1


def test_diarize_stream_equals_run(sortformer_model_path, mix_pcm):
    with t.Model(sortformer_model_path, backend="cpu") as model:
        with model.diarize_session() as d:
            ref = d.run(mix_pcm, family=HIGH)
            with d.stream(family=HIGH) as stream:
                prev = t.DiarizeUpdate(segments=(), processed_ms=0)
                for piece in _pieces(mix_pcm):
                    up = stream.feed(piece)
                    assert up.processed_ms >= prev.processed_ms
                    for old in _turns(prev.segments):
                        if old[1] == prev.processed_ms:  # was open: same start, may extend
                            assert any(r[2] == old[2] and r[0] == old[0] and r[1] >= old[1]
                                       for r in _turns(up.segments))
                        else:  # final
                            assert old in _turns(up.segments)
                    prev = up
                assert prev.processed_ms > 0
                final = stream.flush()
                for call in (lambda: stream.feed(mix_pcm[:160]), stream.flush):
                    with pytest.raises(t.InvalidArgument):
                        call()
    assert _turns(final.segments) == _turns(ref)
    assert final.processed_ms == len(mix_pcm) * 1000 // 16000


def test_diarize_stream_survives_rejected_input(sortformer_model_path, mix_pcm):
    # NaN / Inf feeds and a rejected run() leave the live stream untouched.
    with t.Model(sortformer_model_path, backend="cpu") as model, model.diarize_session() as d:
        ref = _turns(d.run(mix_pcm, family=HIGH))
        stream = d.stream(family=HIGH)
        half = len(mix_pcm) // 2
        up = stream.feed(mix_pcm[:half])
        for bad in ([float("nan")] * 16, [float("inf")] * 16):
            with pytest.raises(t.InvalidArgument):
                stream.feed(bad)
        with pytest.raises(t.InvalidArgument):
            d.run([float("nan")] * 1600, family=HIGH)
        assert stream.feed([]).processed_ms == up.processed_ms
        stream.feed(mix_pcm[half:])
        assert _turns(stream.flush().segments) == ref


def test_diarize_stream_abort_ends_it(sortformer_model_path, mix_pcm):
    import threading
    low = t.SortformerDiarizeOptions(preset="low_latency")  # many chunks: an early abort is caught
    with t.Model(sortformer_model_path, backend="cpu") as model, model.diarize_session() as d:
        stream = d.stream(family=low)
        timer = threading.Timer(0.05, d.cancel)
        timer.start()
        with pytest.raises(t.Aborted):
            stream.feed(mix_pcm)
        timer.join()
        with pytest.raises(t.InvalidArgument):
            stream.feed(mix_pcm[:160])


def test_diarize_stream_reset_ends_stream(sortformer_model_path, mix_pcm):
    with t.Model(sortformer_model_path, backend="cpu") as model, model.diarize_session() as d:
        stream = d.stream(family=HIGH)
        up = stream.feed(mix_pcm)
        assert up.segments and up.processed_ms > 0
        stream.reset()
        stream.reset()  # idempotent
        with pytest.raises(t.InvalidArgument):
            stream.flush()
        with pytest.raises(t.InvalidArgument):
            d.stream(family=t.WhisperRunOptions())
