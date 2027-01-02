#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf>=0.17.1"]
# ///
"""Regression tests for TinyASR WER reports, without model or audio files."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

from gguf import LlamaFileType

load_score = runpy.run_path(str(Path(__file__).with_name("check-tinyasr-quants.py")))["load_score"]


class TinyASRScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.recipe = {
            "backend": "cpu", "engine_sha": "abc123", "language": "ru", "stream_chunk_ms": 0,
            "gguf": {"general.architecture": "tinyasr", "stt.variant": "tinyasr-en-ru-uk",
                     "general.file_type": LlamaFileType.MOSTLY_Q8_0},
        }

    def read_as_q8(self):
        stem = "tinyasr-en-ru-uk-Q8_0.fleurs-ru"
        data = {
            "report_file": f"{stem}.jsonl", "recipe": self.recipe,
            "metric": "wer", "language": "ru", "dediarized": False, "n": 775, "n_errors": 0,
            "substitutions": 0, "deletions": 0, "insertions": 0, "error_rate": 0,
            "per_utterance": [{"id": f"fleurs-ru-{i}", "ref": "word"} for i in range(775)],
        }
        (self.directory / f"{stem}.score.json").write_text(json.dumps(data), encoding="utf-8")
        return load_score(self.directory, "Q8_0")

    def test_offline_q8(self):
        _, _, rate = self.read_as_q8()
        self.assertEqual(rate, 0)

    def test_f32_run_with_q8_output_name(self):
        self.recipe["gguf"]["general.file_type"] = LlamaFileType.ALL_F32
        with self.assertRaisesRegex(ValueError, "expected .* Q8_0 GGUF"):
            self.read_as_q8()

    def test_streaming_run(self):
        self.recipe["stream_chunk_ms"] = 80
        with self.assertRaisesRegex(ValueError, "offline"):
            self.read_as_q8()

    def test_legacy_report(self):
        del self.recipe["gguf"]
        with self.assertRaisesRegex(ValueError, "rerun"):
            self.read_as_q8()


if __name__ == "__main__":
    unittest.main()
