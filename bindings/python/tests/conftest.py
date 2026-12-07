"""Shared fixtures for the transcribe_cpp pytest suite.

Two tiers of tests:

  - **No-model tests** (test_abi.py) need only an importable package, which
    means a loadable native library. Importing ``transcribe_cpp`` already runs
    the loader, the ABI layout check, and the version gate; these tests pin that
    surface explicitly. They always run in CI's shared-build lane.

  - **Model tests** (test_transcribe.py, test_streaming.py) need a real GGUF and
    audio on disk. They ``skip`` (never fail) when the asset is absent, so the
    suite is honest on a machine without the multi-GB checkpoints.

Asset resolution mirrors the old stdlib smoke runner: a default
whisper-tiny.en + samples/jfk.wav in the repo, each overridable by
``TRANSCRIBE_SMOKE_MODEL`` / ``TRANSCRIBE_SMOKE_AUDIO``.
"""

from __future__ import annotations

import array
import os
import sys
import wave
from pathlib import Path

import pytest

# tests/ -> python/ -> bindings/ -> repo root.
REPO = Path(__file__).resolve().parents[3]
SAMPLES = REPO / "samples"

DEFAULT_MODEL = REPO / "models/whisper-tiny.en/whisper-tiny.en-Q5_K_M.gguf"
DEFAULT_AUDIO = SAMPLES / "jfk.wav"
STREAMING_MODEL = (
    REPO / "models/moonshine-streaming-tiny/moonshine-streaming-tiny-Q8_0.gguf"
)
# A streaming model with a language-prompt dictionary: its C++ implementation
# re-reads run_params.language on every feed, which is what the params
# copy-out regression tests exercise.
PROMPTED_STREAMING_MODEL = (
    REPO
    / "models/nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
)
# Per-family streaming-extension canaries. These exercise the parakeet/voxtral
# stream-extension happy path (materialize -> accept -> begin -> feed). Not in
# the CI fetch-canary set (parakeet is added once the canary repos exist;
# voxtral is local-only — ~2.5 GB Q4_K_M is too heavy for CI), so each gates on
# its own env var / in-repo GGUF and skips cleanly when absent.
PARAKEET_STREAM_MODEL = (
    REPO
    / "models/nemotron-speech-streaming-en-0.6b"
    / "nemotron-speech-streaming-en-0.6b-Q8_0.gguf"
)
PARAKEET_BUFFERED_MODEL = (
    REPO / "models/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-Q8_0.gguf"
)
VOXTRAL_MODEL = (
    REPO
    / "models/Voxtral-Mini-4B-Realtime-2602/Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf"
)
SORTFORMER_MODEL = (
    REPO
    / "models/diar_streaming_sortformer_4spk-v2.1"
    / "diar_streaming_sortformer_4spk-v2.1-F32.gguf"
)
LANGID_MODEL = (
    REPO / "models/lang-id-voxlingua107-ecapa/lang-id-voxlingua107-ecapa-Q8_0.gguf"
)
PNC_MODEL = REPO / "models/canary-180m-flash/canary-180m-flash-Q8_0.gguf"
ITN_MODEL = REPO / "models/SenseVoiceSmall/SenseVoiceSmall-Q8_0.gguf"
SMART_TURN_MODEL = REPO / "models/smart-turn-v3.2/smart-turn-v3.2-Q8_0.gguf"
SAVA_MODEL = REPO / "models/sava/sava-Q8_0.gguf"
STYLE_MODEL = (
    REPO
    / "models/cohere-transcribe-2.0-nano/cohere-transcribe-2.0-nano-BF16.gguf"
)


def load_wav(path: Path) -> "array.array":
    """Read a 16 kHz mono 16-bit WAV into a float32 ``array`` in [-1, 1)."""
    with wave.open(str(path), "rb") as w:
        assert (
            w.getsampwidth() == 2
            and w.getframerate() == 16000
            and w.getnchannels() == 1
        ), f"{path} must be 16 kHz 16-bit mono"
        pcm16 = array.array("h")
        pcm16.frombytes(w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        pcm16.byteswap()
    return array.array("f", (s / 32768.0 for s in pcm16))


@pytest.fixture(scope="session")
def transcribe_cpp():
    """The imported package (importing it exercises load + ABI + version gate)."""
    import transcribe_cpp

    return transcribe_cpp


@pytest.fixture(scope="session")
def model_path() -> Path:
    override = os.environ.get("TRANSCRIBE_SMOKE_MODEL")
    path = Path(override) if override else DEFAULT_MODEL
    if not path.is_file():
        pytest.skip(f"model not present: {path} (set TRANSCRIBE_SMOKE_MODEL)")
    return path


@pytest.fixture(scope="session")
def audio_path() -> Path:
    override = os.environ.get("TRANSCRIBE_SMOKE_AUDIO")
    path = Path(override) if override else DEFAULT_AUDIO
    if not path.is_file():
        pytest.skip(f"audio not present: {path} (set TRANSCRIBE_SMOKE_AUDIO)")
    return path


@pytest.fixture(scope="session")
def audio_pcm(audio_path: Path) -> "array.array":
    return load_wav(audio_path)


@pytest.fixture(scope="session")
def streaming_model_path() -> Path:
    override = os.environ.get("TRANSCRIBE_SMOKE_STREAMING_MODEL")
    path = Path(override) if override else STREAMING_MODEL
    if not path.is_file():
        pytest.skip(
            f"streaming model not present: {path} "
            "(set TRANSCRIBE_SMOKE_STREAMING_MODEL)"
        )
    return path


@pytest.fixture(scope="session")
def prompted_streaming_model_path() -> Path:
    override = os.environ.get("TRANSCRIBE_SMOKE_PROMPTED_MODEL")
    path = Path(override) if override else PROMPTED_STREAMING_MODEL
    if not path.is_file():
        pytest.skip(
            f"prompted streaming model not present: {path} "
            "(set TRANSCRIBE_SMOKE_PROMPTED_MODEL)"
        )
    return path


def _family_model(env_var: str, default: Path) -> Path:
    override = os.environ.get(env_var)
    path = Path(override) if override else default
    if not path.is_file():
        pytest.skip(f"model not present: {path} (set {env_var})")
    return path


@pytest.fixture(scope="session")
def parakeet_stream_model_path() -> Path:
    """Cache-aware parakeet streaming canary (accepts PARAKEET_STREAM)."""
    return _family_model("TRANSCRIBE_SMOKE_PARAKEET_STREAM_MODEL", PARAKEET_STREAM_MODEL)


@pytest.fixture(scope="session")
def parakeet_buffered_model_path() -> Path:
    """Chunked/buffered parakeet streaming canary (accepts PARAKEET_BUFFERED_STREAM)."""
    return _family_model(
        "TRANSCRIBE_SMOKE_PARAKEET_BUFFERED_MODEL", PARAKEET_BUFFERED_MODEL
    )


@pytest.fixture(scope="session")
def voxtral_model_path() -> Path:
    """Voxtral realtime streaming canary (accepts VOXTRAL_REALTIME_STREAM)."""
    return _family_model("TRANSCRIBE_SMOKE_VOXTRAL_MODEL", VOXTRAL_MODEL)


@pytest.fixture(scope="session")
def sortformer_model_path() -> Path:
    """Sortformer diarizer (serves only the DIARIZE role)."""
    return _family_model("TRANSCRIBE_SMOKE_SORTFORMER_MODEL", SORTFORMER_MODEL)


@pytest.fixture(scope="session")
def langid_model_path() -> Path:
    """VoxLingua107 ECAPA-TDNN (serves only the LANGID role)."""
    return _family_model("TRANSCRIBE_SMOKE_LANGID_MODEL", LANGID_MODEL)


def _gguf_fixtures():
    """tests/fixtures/make_gguf_fixtures.py, loaded as a module. The
    generator is dependency-free, so toy fixtures built from it always run;
    their results are structural only (random weights)."""
    import importlib.util

    gen = REPO / "tests/fixtures/make_gguf_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_gguf_fixtures", gen)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def langid_toy_model_path(tmp_path_factory) -> Path:
    """The toy ecapa_tdnn GGUF (5 labels aa..ee, alias xx=aa)."""
    mod = _gguf_fixtures()
    path = tmp_path_factory.mktemp("langid") / "ecapa_tdnn_toy.gguf"
    path.write_bytes(mod._ecapa_tdnn_gguf(mod.ECAPA_LABEL_CODES, mod.ECAPA_LABEL_NAMES, ["xx=aa"]))
    return path


@pytest.fixture(scope="session")
def vad_toy_model_path(tmp_path_factory) -> Path:
    """The toy silero_vad GGUF (512-sample frames)."""
    path = tmp_path_factory.mktemp("vad") / "silero_vad_toy.gguf"
    path.write_bytes(_gguf_fixtures()._silero_vad_gguf())
    return path


@pytest.fixture(scope="session")
def smart_turn_toy_model_path(tmp_path_factory) -> Path:
    """The toy smart_turn GGUF (TURN clip model: 0.2 s window, no stream)."""
    path = tmp_path_factory.mktemp("turn") / "smart_turn_toy.gguf"
    path.write_bytes(_gguf_fixtures()._smart_turn_gguf())
    return path


@pytest.fixture(scope="session")
def sava_toy_model_path(tmp_path_factory) -> Path:
    """The toy sava GGUF (VAD + TURN, streams 640-sample frames)."""
    path = tmp_path_factory.mktemp("sava") / "sava_toy.gguf"
    path.write_bytes(_gguf_fixtures()._sava_gguf())
    return path


@pytest.fixture(scope="session")
def smart_turn_model_path() -> Path:
    """Smart Turn v3.2 (serves only the TURN role, clip only)."""
    return _family_model("TRANSCRIBE_SMOKE_SMART_TURN_MODEL", SMART_TURN_MODEL)


@pytest.fixture(scope="session")
def sava_model_path() -> Path:
    """SAVA (VAD + TURN, streaming)."""
    return _family_model("TRANSCRIBE_SMOKE_SAVA_MODEL", SAVA_MODEL)


@pytest.fixture(scope="session")
def pnc_model_path() -> Path:
    """Canary model whose generic PNC run parameter changes the prompt."""
    return _family_model("TRANSCRIBE_SMOKE_PNC_MODEL", PNC_MODEL)


@pytest.fixture(scope="session")
def itn_model_path() -> Path:
    """SenseVoice model whose generic ITN parameter changes text normalization."""
    return _family_model("TRANSCRIBE_SMOKE_ITN_MODEL", ITN_MODEL)


@pytest.fixture(scope="session")
def style_model_path() -> Path:
    """Cohere Transcribe 2 model whose generic transcript_style parameter
    selects the verbatim or clean prompt."""
    return _family_model("TRANSCRIBE_SMOKE_STYLE_MODEL", STYLE_MODEL)
