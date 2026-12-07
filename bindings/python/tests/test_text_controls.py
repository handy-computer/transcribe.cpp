"""Model-gated generic punctuation/capitalization, ITN and transcript-style
controls."""

import pytest

import transcribe_cpp as t


def test_pnc_changes_canary_prompt(pnc_model_path, audio_pcm):
    with t.Model(pnc_model_path, backend="cpu") as model, model.session() as session:
        assert model.supports("pnc")
        default = session.run(audio_pcm, language="en", pnc="default").text
        enabled = session.run(audio_pcm, language="en", pnc="on").text
        disabled = session.run(audio_pcm, language="en", pnc="off").text

    assert default == enabled
    assert disabled != enabled
    assert disabled == disabled.lower()


def test_itn_changes_sensevoice_text_normalization(itn_model_path, audio_pcm):
    with t.Model(itn_model_path, backend="cpu") as model, model.session() as session:
        assert model.supports("itn")
        default = session.run(audio_pcm, language="en", itn="default")
        disabled = session.run(audio_pcm, language="en", itn="off")
        enabled = session.run(audio_pcm, language="en", itn="on")

    # DEFAULT resolves to ON for sensevoice: the textnorm prefix is the
    # family's only source of casing and punctuation, so the out-of-the-box
    # transcript is the readable one. --no-itn / itn="off" recovers upstream's
    # spoken-form output.
    assert (default.text, default.raw_text) == (enabled.text, enabled.raw_text)
    assert enabled.text != disabled.text
    assert disabled.text == disabled.text.lower()
    assert "<|woitn|>" in disabled.raw_text
    assert "<|withitn|>" in enabled.raw_text


def test_transcript_style_unsupported_model_warns_and_proceeds(model_path, audio_pcm):
    received = []
    t.set_log_callback(lambda level, msg: received.append((level, msg)))
    try:
        with t.Model(model_path, backend="cpu") as model, model.session() as session:
            if model.supports("transcript_style"):
                pytest.skip("smoke model supports transcript_style")
            default = session.run(audio_pcm, timestamps="none")
            assert not [m for _, m in received if "transcript_style" in m]
            clean = session.run(audio_pcm, timestamps="none", transcript_style="clean")
    finally:
        t.set_log_callback(None)

    # Advisory, like pnc/itn: the run proceeds with the model's default output.
    assert clean.text == default.text
    warns = [m for level, m in received if level == 2 and "transcript_style=CLEAN" in m]
    assert warns, received


def test_transcript_style_selects_cohere_v2_prompt(style_model_path, audio_pcm):
    with t.Model(style_model_path, backend="cpu") as model, model.session() as session:
        assert model.supports("transcript_style")
        default = session.run(audio_pcm, language="en", transcript_style="default")
        verbatim = session.run(audio_pcm, language="en", transcript_style="verbatim")
        clean = session.run(audio_pcm, language="en", transcript_style="clean")

    # DEFAULT resolves to VERBATIM for cohere_v2 (its reference default).
    assert (default.text, default.raw_text) == (verbatim.text, verbatim.raw_text)
    assert clean.text.strip()
