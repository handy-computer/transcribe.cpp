"""metadata_only: info as after a full load, and no sessions (toy fixtures)."""

from __future__ import annotations

import pytest

import transcribe_cpp as t


def test_vad_metadata_only(vad_toy_model_path):
    with t.Model(vad_toy_model_path, backend="cpu") as full:
        want = (full.arch, full.variant, full.roles, full.vad_info)
    with t.Model(vad_toy_model_path, metadata_only=True) as model:
        assert (model.arch, model.variant, model.roles, model.vad_info) == want
        assert model.backend == ""
        with pytest.raises(t.InvalidArgument):
            model.vad_session()


def test_langid_metadata_only(langid_toy_model_path):
    with t.Model(langid_toy_model_path, backend="cpu") as full:
        want = (full.roles, full.langid_info, full.langid_labels)
    with t.Model(langid_toy_model_path, metadata_only=True) as model:
        assert (model.roles, model.langid_info, model.langid_labels) == want
        with pytest.raises(t.InvalidArgument):
            model.langid_session()


def test_diarize_metadata_only(sortformer_model_path):
    """Sortformer; skips without TRANSCRIBE_SMOKE_SORTFORMER_MODEL."""
    with t.Model(sortformer_model_path, backend="cpu") as full:
        want = (full.roles, full.diarize_info)
    with t.Model(sortformer_model_path, metadata_only=True) as model:
        assert (model.roles, model.diarize_info) == want
        assert model.diarize_info.supports_streaming
        with pytest.raises(t.InvalidArgument):
            model.diarize_session()
