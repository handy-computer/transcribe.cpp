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


@pytest.mark.parametrize("preset", ["very_high_latency", "low_latency"])
def test_diarize_stream_equals_run(sortformer_model_path, mix_pcm, preset):
    # Exact flush == run per preset and piece size is pinned in C; here the
    # binding round trip: pieces in, the same turns out, open turns only grow.
    opts = t.SortformerDiarizeOptions(preset=preset)
    with t.Model(sortformer_model_path, backend="cpu") as model:
        with model.diarize_session() as d:
            ref = d.run(mix_pcm, family=opts)
            with d.stream(family=opts) as stream:
                prev = t.DiarizeUpdate(segments=(), processed_ms=0)
                for pos in range(0, len(mix_pcm), 2768):  # 173 ms
                    up = stream.feed(mix_pcm[pos:pos + 2768])
                    assert up.processed_ms >= prev.processed_ms
                    for old in prev.segments:
                        if old.t1_ms == prev.processed_ms:  # was open
                            assert any(r.speaker_id == old.speaker_id and r.t0_ms == old.t0_ms
                                       and r.t1_ms >= old.t1_ms for r in up.segments)
                        else:  # final (compare without p, which is NaN)
                            assert _turns([old])[0] in _turns(up.segments)
                    prev = up
                assert stream.feed([]).processed_ms == prev.processed_ms
                final = stream.flush()
                with pytest.raises(t.InvalidArgument):
                    stream.feed(mix_pcm[:160])
    assert _turns(final.segments) == _turns(ref)
    assert final.processed_ms == len(mix_pcm) * 1000 // 16000


def test_diarize_stream_reset_keeps_result(sortformer_model_path, mix_pcm):
    opts = t.SortformerDiarizeOptions(preset="low_latency")
    with t.Model(sortformer_model_path, backend="cpu") as model, model.diarize_session() as d:
        stream = d.stream(family=opts)
        up = stream.feed(mix_pcm[:5 * 16000])
        assert up.segments and up.processed_ms > 0
        stream.reset()
        with pytest.raises(t.InvalidArgument):
            stream.flush()
        with pytest.raises(t.InvalidArgument):
            d.stream(family=t.WhisperRunOptions())
