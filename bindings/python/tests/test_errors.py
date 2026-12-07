"""Error-mapping coverage: status codes → exception classes, end to end.

Two layers, both model-free:

  - **Unit**: ``raise_for_status`` / ``exception_for_status`` map every
    ``transcribe_status`` to its documented exception subclass with
    ``.status`` set, and unknown codes degrade to the base class instead of
    KeyError.
  - **Integration**: real native calls produce the mapped exceptions
    (missing file → ModelFileNotFound, junk bytes → ModelLoadError) — the
    paths a user actually hits first.
"""

from __future__ import annotations

import inspect

import pytest

import transcribe_cpp as t
from transcribe_cpp import errors


def test_every_status_maps_to_documented_subclass():
    expected = {
        errors.ERR_INVALID_ARG: t.InvalidArgument,
        errors.ERR_NOT_IMPLEMENTED: t.NotImplementedByModel,
        errors.ERR_FILE_NOT_FOUND: t.ModelFileNotFound,
        errors.ERR_GGUF: t.ModelLoadError,
        errors.ERR_UNSUPPORTED_ARCH: t.ModelLoadError,
        errors.ERR_UNSUPPORTED_VARIANT: t.ModelLoadError,
        errors.ERR_OOM: t.OutOfMemory,
        errors.ERR_BACKEND: t.BackendError,
        errors.ERR_SAMPLE_RATE: t.InvalidArgument,
        errors.ERR_UNSUPPORTED_LANGUAGE: t.UnsupportedRequest,
        errors.ERR_UNSUPPORTED_TASK: t.UnsupportedRequest,
        errors.ERR_UNSUPPORTED_TIMESTAMPS: t.UnsupportedRequest,
        errors.ERR_ABORTED: t.Aborted,
        errors.ERR_BAD_STRUCT_SIZE: t.AbiError,
        errors.ERR_UNSUPPORTED_PNC: t.UnsupportedRequest,
        errors.ERR_UNSUPPORTED_ITN: t.UnsupportedRequest,
        errors.ERR_INPUT_TOO_LONG: t.InputTooLong,
        errors.ERR_OUTPUT_TRUNCATED: t.OutputTruncated,
        errors.ERR_OUTPUT_REPETITION: t.OutputRepetition,
        errors.ERR_UNSUPPORTED_ROLE: t.UnsupportedRole,
        errors.ERR_INPUT_TOO_SHORT: t.InputTooShort,
    }
    # The mapping table covers every non-OK status the header defines, and
    # nothing else (a new C status must be mapped deliberately, not by
    # accident).
    assert set(errors._STATUS_TO_EXC) == set(expected)
    for status, exc_type in expected.items():
        with pytest.raises(exc_type) as ei:
            errors.raise_for_status(status, "synthetic", "ctx")
        assert ei.value.status == status
        assert isinstance(ei.value, t.TranscribeError)
        assert "ctx: synthetic" in str(ei.value)


def test_ok_does_not_raise():
    assert errors.raise_for_status(errors.OK, "ok") is None


def test_unknown_status_degrades_to_base_class():
    exc = errors.exception_for_status(999, "mystery")
    assert type(exc) is t.TranscribeError
    assert exc.status == 999


def test_output_repetition_is_an_output_truncated():
    # A handler that keeps the partial of an incomplete transcript catches both.
    exc = errors.exception_for_status(errors.ERR_OUTPUT_REPETITION, "looped", "run")
    assert isinstance(exc, t.OutputRepetition)
    assert isinstance(exc, t.OutputTruncated)
    assert exc.partial_result is None


def test_unsupported_role_is_its_own_type():
    # A role mismatch is a property of the loaded model, not of a run option:
    # it must not be caught by an UnsupportedRequest handler.
    assert not issubclass(t.UnsupportedRole, t.UnsupportedRequest)


def test_exception_for_status_builds_without_raising():
    exc = errors.exception_for_status(errors.ERR_ABORTED, "aborted", "run")
    assert isinstance(exc, t.Aborted)
    assert exc.partial_result is None      # default until a caller attaches one
    assert exc.utterance_index is None


def test_status_constants_come_from_generated_layer():
    # errors.py aliases the generated constants instead of hand-mirroring
    # ints; this pins the alias so a regeneration cannot drift from it.
    from transcribe_cpp import _generated

    assert errors.ERR_ABORTED == _generated.TRANSCRIBE_ERR_ABORTED
    assert errors.ERR_OUTPUT_TRUNCATED == _generated.TRANSCRIBE_ERR_OUTPUT_TRUNCATED
    assert errors.OK == _generated.TRANSCRIBE_OK


# --- integration: real native calls raise the mapped classes ----------------


def test_missing_model_file_raises_model_file_not_found(tmp_path):
    with pytest.raises(t.ModelFileNotFound) as ei:
        t.Model(tmp_path / "definitely-missing.gguf")
    assert ei.value.status == errors.ERR_FILE_NOT_FOUND


def test_junk_model_file_raises_model_load_error(tmp_path):
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"this is not a gguf file" * 64)
    with pytest.raises(t.ModelLoadError):
        t.Model(junk)


def test_invalid_spec_k_drafts_rejected_before_native_call():
    from transcribe_cpp import _build_run_params

    with pytest.raises(t.InvalidArgument, match="spec_k_drafts"):
        _build_run_params("transcribe", None, None, "none", False, -2)
    with pytest.raises(t.InvalidArgument, match="spec_k_drafts"):
        _build_run_params("transcribe", None, None, "none", False, "many")


def test_pnc_and_itn_modes_map_to_native_run_params():
    from transcribe_cpp import _build_run_params, _generated

    modes = {
        "default": (
            _generated.TRANSCRIBE_PNC_MODE_DEFAULT,
            _generated.TRANSCRIBE_ITN_MODE_DEFAULT,
        ),
        "off": (
            _generated.TRANSCRIBE_PNC_MODE_OFF,
            _generated.TRANSCRIBE_ITN_MODE_OFF,
        ),
        "on": (
            _generated.TRANSCRIBE_PNC_MODE_ON,
            _generated.TRANSCRIBE_ITN_MODE_ON,
        ),
    }
    for mode, (pnc, itn) in modes.items():
        params = _build_run_params(
            "transcribe", None, None, "none", False, -1, pnc=mode, itn=mode
        )
        assert params.pnc == pnc
        assert params.itn == itn

    for name in ("pnc", "itn"):
        with pytest.raises(t.InvalidArgument, match=name):
            _build_run_params(
                "transcribe", None, None, "none", False, -1, **{name: "maybe"}
            )


def test_transcript_style_maps_to_native_run_params():
    from transcribe_cpp import _build_run_params, _generated

    styles = {
        "default": _generated.TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT,
        "verbatim": _generated.TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM,
        "clean": _generated.TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN,
    }
    assert list(styles.values()) == [0, 1, 2]
    assert _generated.TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE == 11
    # Omitted means DEFAULT, the value transcribe_run_params_init() stamps.
    params = _build_run_params("transcribe", None, None, "none", False, -1)
    assert params.transcript_style == _generated.TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT
    for style, raw in styles.items():
        params = _build_run_params(
            "transcribe", None, None, "none", False, -1, transcript_style=style
        )
        assert params.transcript_style == raw

    for bad in ("maybe", "on", "VERBATIM"):
        with pytest.raises(t.InvalidArgument, match="transcript_style"):
            _build_run_params(
                "transcribe", None, None, "none", False, -1, transcript_style=bad
            )


def test_public_run_surfaces_cover_every_generic_option():
    common = {
        "task", "language", "target_language", "timestamps", "pnc", "itn",
        "diarize", "transcript_style", "keep_special_tags", "family",
    }
    expected = {
        t.Session.run: common | {"spec_k_drafts"},
        t.Session.run_batch: common | {"spec_k_drafts"},
        # Speculative decoding is explicitly offline-only.
        t.Session.stream: common,
        t.transcribe: common | {"spec_k_drafts"},
    }
    for callable_, required in expected.items():
        parameters = inspect.signature(callable_).parameters
        assert required <= parameters.keys()
    assert "Pnc" in t.__all__
    assert "Itn" in t.__all__
    assert "TranscriptStyle" in t.__all__
