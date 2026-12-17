#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "gguf>=0.10",
#   "huggingface-hub>=0.30",
#   "numpy",
#   "safetensors",
#   "sentencepiece",
# ]
# ///
"""Unit tests for the GigaAM-v4 source pin, converter and reference dumper.

Covers the parts that need neither torch nor the weights: the pin against
the golden manifest, the revision refusal, the snapshot fetch through
hf_source, the converter's and the dumper's refusal of another source, and
the converter's refusal of encoder configs the Zapformer graph does not
implement.

Run standalone (exit-code driven):   uv run scripts/test_gigaam_v4.py
Or under pytest:                      pytest scripts/test_gigaam_v4.py
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

_SCRIPTS = Path(__file__).resolve().parent
_GOLDEN = _SCRIPTS.parent / "tests" / "golden" / "gigaam"
sys.path.insert(0, str(_SCRIPTS))

from lib import gigaam_v4_hf  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert_v4 = _load("convert_gigaam_v4", "convert-gigaam-v4.py")
dumper_v4 = _load("dump_reference_gigaam_v4_hf", "dump_reference_gigaam_v4_hf.py")

_OTHER = "2f8a57144e6ec3adfd32fe0484d9ea9913305bc8"

# cfg of ai-sage/GigaAM-v4 config.json at the pin, trimmed to what
# check_supported_config reads.
_V4_CFG = {
    "encoder": {
        "_target_": "gigaam.encoder.ZapformerEncoder",
        "activation": "SiLU",
        "causal_frontend": True,
        "chunk_size": [-1, 4, 8, 16],
        "conv_params": "5,0,5",
        "downsampling_factor": "1,2,1",
        "dual_mode": True,
        "encoder_dim": "768,1024,768",
        "feedforward_multiple": "4,4,4",
        "frontend_channels": "16,32,64",
        "in_channels": 64,
        "num_encoder_layers": "4,11,4",
        "num_heads": "12,16,12",
        "query_head_dim": "32,32,32",
        "value_head_dim": "32,32,32",
        "window_size": [[-1, -1], [32, 0], [32, 0], [32, 0]],
    },
}


class PinTest(unittest.TestCase):
    def test_the_v4_manifest_names_the_pinned_repo_and_commit(self):
        m = json.loads((_GOLDEN / "gigaam-v4-e2e-rnnt.manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            (m["source_model"]["hf_repo"], m["source_model"]["hf_revision"], m["reference"]["revision"],
             m["reference"]["variant_key"]),
            (gigaam_v4_hf.REPO_ID, gigaam_v4_hf.REVISION, gigaam_v4_hf.REVISION, "v4_e2e_rnnt"),
        )
        self.assertIn(m["reference"]["variant_key"], dumper_v4.VARIANT_HEADS)

    def test_multilingual_manifest_and_dumper_use_the_same_pin(self):
        m = json.loads((_GOLDEN / "gigaam-multilingual-v2-e2e-rnnt.manifest.json").read_text(encoding="utf-8"))
        source = m["source_model"]
        self.assertEqual(source["hf_repo"], gigaam_v4_hf.MULTILINGUAL_REPO)
        self.assertEqual(source["hf_revision"], gigaam_v4_hf.SOURCE_PINS[source["hf_repo"]])
        self.assertEqual(m["reference"]["revision"], source["hf_revision"])
        self.assertIn(m["reference"]["variant_key"], dumper_v4.VARIANT_HEADS)

    def test_the_pinned_revision_and_none_are_accepted(self):
        gigaam_v4_hf.check_revision(gigaam_v4_hf.REVISION)
        gigaam_v4_hf.check_revision(None)

    def test_a_revision_other_than_the_pin_is_refused(self):
        with self.assertRaisesRegex(ValueError, f"{_OTHER} differs from .* {gigaam_v4_hf.REVISION}"):
            gigaam_v4_hf.check_revision(_OTHER)

    def test_the_snapshot_is_fetched_at_the_pin_through_hf_source(self):
        with mock.patch("lib.hf_source.download_snapshot", return_value=Path("/snap")) as dl:
            self.assertEqual(gigaam_v4_hf.snapshot_dir(), Path("/snap"))
        dl.assert_called_once_with(gigaam_v4_hf.REPO_ID, gigaam_v4_hf.REVISION,
                                   allow_patterns=gigaam_v4_hf.SNAPSHOT_FILES)

    def test_another_revision_stops_before_the_download(self):
        with mock.patch("lib.hf_source.download_snapshot") as dl, self.assertRaises(ValueError):
            gigaam_v4_hf.snapshot_dir(_OTHER)
        dl.assert_not_called()


class ConverterMainTest(unittest.TestCase):
    def run_main(self, model: str) -> tuple[int, str, int]:
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as d, redirect_stderr(err), \
                mock.patch.object(convert_v4, "convert") as convert, \
                mock.patch.object(convert_v4, "snapshot_dir", return_value=Path(d)):
            code = convert_v4.main(["convert-gigaam-v4.py", model, str(Path(d) / "out.gguf")])
        return code, err.getvalue().strip(), convert.call_count

    def test_the_pinned_repo_is_converted(self):
        self.assertEqual(self.run_main(gigaam_v4_hf.REPO_ID), (0, "", 1))

    def test_another_repo_id_is_refused_before_converting(self):
        code, err, calls = self.run_main("ai-sage/GigaAM-v3")
        self.assertEqual((code, calls), (2, 0))
        self.assertIn(gigaam_v4_hf.REPO_ID, err)


class _Loaded(Exception):
    pass


class DumperSourceTest(unittest.TestCase):
    def decode(self, revision=None, model=None) -> None:
        """Run cmd_decode with the load replaced; reaching it raises _Loaded."""
        args = argparse.Namespace(variant="v4_e2e_rnnt", revision=revision, model=model, torch_threads=1,
                                  device="cpu")
        # cmd_decode imports soundfile and torch before the load; neither is
        # needed to reach it.
        with mock.patch.dict(sys.modules, {"soundfile": mock.MagicMock(), "torch": mock.MagicMock()}), \
                mock.patch.object(dumper_v4, "load_model", side_effect=_Loaded), \
                mock.patch.object(dumper_v4, "snapshot_dir", return_value=Path("/snap")), \
                mock.patch.object(dumper_v4, "configure_torch"):
            dumper_v4.cmd_decode(args)

    def test_the_pinned_source_reaches_the_load(self):
        with self.assertRaises(_Loaded):
            self.decode(revision=gigaam_v4_hf.REVISION, model=gigaam_v4_hf.REPO_ID)

    def test_another_revision_stops_the_dump_before_loading(self):
        with self.assertRaisesRegex(SystemExit, f"{_OTHER} differs"):
            self.decode(revision=_OTHER)

    def test_another_model_stops_the_dump_before_loading(self):
        with self.assertRaisesRegex(SystemExit, "--model 'ai-sage/GigaAM-v3'"):
            self.decode(model="ai-sage/GigaAM-v3")


class SupportedConfigTest(unittest.TestCase):
    def check(self, edit=None, drop=None, **top):
        cfg = copy.deepcopy(_V4_CFG)
        cfg["encoder"].update(edit or {})
        for key in drop or ():
            del cfg["encoder"][key]
        cfg.update(top)
        convert_v4.check_supported_config(cfg)

    def test_the_v4_config_is_accepted(self):
        self.check()

    def test_a_config_without_activation_takes_the_swish_default_and_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"cfg\.encoder\.activation is 'swish'"):
            self.check(drop=["activation"])

    def test_a_config_without_causal_frontend_takes_the_false_default_and_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"cfg\.encoder\.causal_frontend is False"):
            self.check(drop=["causal_frontend"])

    def test_a_causal_single_mode_encoder_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"cfg\.encoder\.causal is True"):
            self.check({"dual_mode": False, "causal": True, "chunk_size": 8})

    def test_an_embed_dim_other_than_the_first_stage_dim_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"cfg\.encoder\.embed_dim is 512"):
            self.check({"embed_dim": 512})

    def test_an_intermediate_downsampling_factor_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"cfg\.encoder\.downsampling_factor is '1,2,4,2'"):
            self.check({"downsampling_factor": "1,2,4,2", "encoder_dim": "768,1024,1024,768",
                        "num_encoder_layers": "4,4,4,4", "num_heads": "12,16,16,12",
                        "query_head_dim": "32,32,32,32", "value_head_dim": "32,32,32,32",
                        "feedforward_multiple": "4,4,4,4", "conv_params": "5,0,0,5"})

    def test_stages_with_different_query_head_dims_are_refused(self):
        with self.assertRaisesRegex(ValueError, r"cfg\.encoder\.query_head_dim is '32,64,32'"):
            self.check({"query_head_dim": "32,64,32"})

    def test_language_conditioning_is_refused(self):
        with self.assertRaisesRegex(ValueError, "language_conditioning"):
            self.check(language_conditioning={"languages": ["ru", "en"], "embedding_dim": 128})

    def test_multilingual_requires_conditioning_and_default_swish(self):
        cfg = copy.deepcopy(_V4_CFG)
        with self.assertRaisesRegex(ValueError, "activation"):
            convert_v4.check_supported_config(cfg, gigaam_v4_hf.MULTILINGUAL_REPO)
        del cfg["encoder"]["activation"]
        with self.assertRaisesRegex(ValueError, "language_conditioning"):
            convert_v4.check_supported_config(cfg, gigaam_v4_hf.MULTILINGUAL_REPO)

    def test_a_key_zapformer_encoder_does_not_take_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not take: lang_film"):
            self.check({"lang_film": True})


class StreamingContextsTest(unittest.TestCase):
    def cfg(self, contexts=None, **enc):
        cfg = copy.deepcopy(_V4_CFG)
        cfg["encoder"].update(enc)
        if contexts is not None:
            cfg["streaming"] = {"contexts": contexts}
        cfg["preprocessor"] = {"sample_rate": 16000, "hop_length": 160}
        return cfg

    @staticmethod
    def contexts():
        return [
            {"future_context_ms": 160, "left_context": 32},
            {"future_context_ms": 320, "left_context": 32},
            {"future_context_ms": 640, "left_context": 32},
        ]

    def parse(self, cfg):
        return convert_v4.streaming_contexts(cfg, cfg["encoder"], cfg["preprocessor"])

    def test_the_v4_streaming_contexts_are_accepted(self):
        cfg = self.cfg(self.contexts())
        self.assertEqual(self.parse(cfg), (40, [160, 320, 640], [32, 32, 32]))

    def test_a_checkpoint_without_streaming_config_is_offline(self):
        self.assertEqual(self.parse(self.cfg(None)), (0, [], []))

    def test_a_future_context_that_is_not_a_frame_multiple_is_refused(self):
        contexts = self.contexts()
        contexts[0]["future_context_ms"] = 150
        with self.assertRaisesRegex(ValueError, r"multiple of the 40 ms"):
            self.parse(self.cfg(contexts))

    def test_a_negative_left_context_is_refused(self):
        contexts = self.contexts()
        contexts[0]["left_context"] = -1
        with self.assertRaisesRegex(ValueError, r"left_context is -1"):
            self.parse(self.cfg(contexts))

    def test_a_window_that_disagrees_with_left_context_is_refused(self):
        cfg = self.cfg(self.contexts(), window_size=[[-1, -1], [16, 0], [32, 0], [32, 0]])
        with self.assertRaisesRegex(ValueError, r"window_size is \[16, 0\]"):
            self.parse(cfg)

    def test_a_chunk_size_that_disagrees_with_the_contexts_is_refused(self):
        cfg = self.cfg(self.contexts(), chunk_size=[-1, 4, 8, 32])
        with self.assertRaisesRegex(ValueError, r"chunk_size is \[-1, 4, 8, 32\]"):
            self.parse(cfg)

    def test_a_malformed_streaming_block_is_refused_with_a_value_error(self):
        # None (and a missing key) means "no streaming config"; a list or a
        # scalar is a malformed block.
        self.assertEqual(self.parse(self.cfg(None)), (0, [], []))
        for bad in ([], "x", 3):
            cfg = self.cfg(None)
            cfg["streaming"] = bad
            with self.assertRaisesRegex(ValueError, r"cfg\.streaming must be a mapping"):
                self.parse(cfg)
        cfg = self.cfg(None)
        cfg["streaming"] = {"contexts": {"future_context_ms": 160}}
        with self.assertRaisesRegex(ValueError, r"must be a list of"):
            self.parse(cfg)

    def test_a_context_without_left_context_is_refused(self):
        contexts = self.contexts()
        del contexts[0]["left_context"]
        with self.assertRaisesRegex(ValueError, r"has no left_context"):
            self.parse(self.cfg(contexts))

    def test_a_non_integer_context_is_refused(self):
        contexts = self.contexts()
        contexts[0]["future_context_ms"] = [160]
        with self.assertRaisesRegex(ValueError, r"not a pair of integers"):
            self.parse(self.cfg(contexts))

    def test_a_zero_sample_rate_is_refused(self):
        cfg = self.cfg(self.contexts())
        cfg["preprocessor"]["sample_rate"] = 0
        with self.assertRaisesRegex(ValueError, r"sample_rate is 0"):
            self.parse(cfg)

    def test_a_chunk_size_without_a_positive_entry_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"chunk_size is \[-1\]"):
            self.parse(self.cfg(self.contexts(), chunk_size=[-1]))

    def test_a_falsy_non_list_contexts_is_refused(self):
        for bad in (0, {}, "", False):
            cfg = self.cfg(None)
            cfg["streaming"] = {"contexts": bad}
            with self.assertRaisesRegex(ValueError, r"must be a list of"):
                self.parse(cfg)

    def test_a_null_chunk_size_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"chunk_size is null"):
            self.parse(self.cfg(self.contexts(), chunk_size=None))

    def test_a_window_entry_that_is_not_a_pair_is_refused(self):
        cfg = self.cfg(self.contexts(), window_size=[[-1, -1], 32, [32, 0], [32, 0]])
        with self.assertRaisesRegex(ValueError, r"expected a list of \[left, right\] pairs"):
            self.parse(cfg)

    def test_a_missing_hop_length_is_refused(self):
        cfg = self.cfg(self.contexts())
        del cfg["preprocessor"]["hop_length"]
        with self.assertRaisesRegex(ValueError, r"hop_length is missing or not an integer"):
            self.parse(cfg)

    def test_a_chunk_beyond_the_loader_bound_is_refused(self):
        contexts = self.contexts()
        contexts[0]["future_context_ms"] = 20000  # 500 frames at 40 ms
        with self.assertRaisesRegex(ValueError, r"the loader accepts at most 256"):
            self.parse(self.cfg(contexts))

    def test_a_left_context_beyond_the_loader_bound_is_refused(self):
        contexts = self.contexts()
        contexts[0]["left_context"] = 512
        cfg = self.cfg(contexts, window_size=[[-1, -1], [512, 0], [32, 0], [32, 0]])
        with self.assertRaisesRegex(ValueError, r"left_context is 512 frames"):
            self.parse(cfg)

    def test_a_context_count_that_disagrees_with_the_windows_is_refused(self):
        cfg = self.cfg(self.contexts()[:-1])
        with self.assertRaisesRegex(ValueError, r"2 entries but .* describes 3"):
            self.parse(cfg)



# cfg of ai-sage/GigaAM-Multilingual-v2 config.json at the pin (c21483b5),
# trimmed to what streaming_contexts and streaming_metadata read.
_ML2_ENCODER = {
    "_target_": "gigaam.encoder.ZapformerEncoder",
    "causal_frontend": True,
    "chunk_size": [-1, 4, 8, 16],
    "conv_params": "5,3,5",
    "downsampling_factor": "1,2,1",
    "dual_mode": True,
    "encoder_dim": "1024,1280,1024",
    "feedforward_multiple": "4,3,4",
    "frontend_channels": "16,64,128",
    "in_channels": 64,
    "num_encoder_layers": "7,12,6",
    "num_heads": "16,20,16",
    "query_head_dim": "64,64,64",
    "value_head_dim": "64,64,64",
    "window_size": [[-1, -1], [32, 0], [32, 0], [32, 0]],
}


class Multilingual2StreamingTest(unittest.TestCase):
    """The streaming KVs and the runtime guard for Multilingual-v2."""

    @staticmethod
    def ml2_cfg():
        return {
            "encoder": copy.deepcopy(_ML2_ENCODER),
            "preprocessor": {"sample_rate": 16000, "hop_length": 160},
            "streaming": {"contexts": StreamingContextsTest.contexts()},
            "language_conditioning": {"languages": ["ru", "en", "nl"], "embedding_dim": 128},
        }

    def metadata(self, cfg):
        frame, futures, lefts = convert_v4.streaming_contexts(cfg, cfg["encoder"], cfg["preprocessor"])
        return convert_v4.streaming_metadata(cfg.get("language_conditioning"), frame, futures, lefts)

    def test_the_ml2_streaming_contexts_are_accepted(self):
        cfg = self.ml2_cfg()
        self.assertEqual(convert_v4.streaming_contexts(cfg, cfg["encoder"], cfg["preprocessor"]),
                         (40, [160, 320, 640], [32, 32, 32]))

    def test_ml2_writes_the_streaming_kvs_the_graph_version_and_the_default(self):
        capability, kvs = self.metadata(self.ml2_cfg())
        self.assertEqual(kvs, [
            ("stt.gigaam.streaming.frame_ms", "u32", 40),
            ("stt.gigaam.streaming.future_context_ms", "i32[]", [160, 320, 640]),
            ("stt.gigaam.streaming.left_context", "i32[]", [32, 32, 32]),
            ("stt.gigaam.streaming.default_context_ms", "u32", 640),
            ("stt.gigaam.streaming.ml2_graph_version", "u32", 1),
        ])
        self.assertEqual(convert_v4.ML2_STREAM_GRAPH_VERSION, 1)
        self.assertEqual(convert_v4.ML2_STREAM_DEFAULT_CONTEXT_MS, 640)

    def test_ml2_keeps_the_capability_off_so_unguarded_runtimes_stay_offline(self):
        # The PR #313 converter set stt.capability.streaming=true for ML-v2;
        # a runtime without FiLM/fusion/swish in its streaming graph would
        # then stream wrong text. Only the version KV may turn it on.
        capability, _ = self.metadata(self.ml2_cfg())
        self.assertIs(capability, False)

    def test_v4_is_unchanged(self):
        cfg = StreamingContextsTest().cfg(StreamingContextsTest.contexts())
        capability, kvs = self.metadata(cfg)
        self.assertIs(capability, True)
        self.assertEqual([k for k, _, _ in kvs], [
            "stt.gigaam.streaming.frame_ms",
            "stt.gigaam.streaming.future_context_ms",
            "stt.gigaam.streaming.left_context",
        ])

    def test_an_ml2_checkpoint_without_streaming_config_is_offline(self):
        cfg = self.ml2_cfg()
        del cfg["streaming"]
        self.assertEqual(self.metadata(cfg), (False, []))

    def test_an_ml2_checkpoint_without_the_default_preset_is_refused(self):
        cfg = self.ml2_cfg()
        cfg["streaming"]["contexts"] = StreamingContextsTest.contexts()[:2]
        cfg["encoder"]["chunk_size"] = [-1, 4, 8]
        cfg["encoder"]["window_size"] = [[-1, -1], [32, 0], [32, 0]]
        with self.assertRaisesRegex(ValueError, r"default streaming context 640 ms is not one of .*\[160, 320\]"):
            self.metadata(cfg)

    def test_the_converter_version_matches_the_runtime_header(self):
        # The runtime compares the file's version with kMl2StreamGraphVersion;
        # the converter must not ask for a version the header does not know.
        header = (_SCRIPTS.parent / "src" / "arch" / "gigaam" / "stream_caps.h").read_text(encoding="utf-8")
        m = re.search(r"kMl2StreamGraphVersion\s*=\s*(\d+)", header)
        self.assertIsNotNone(m)
        self.assertIn(int(m.group(1)), (0, convert_v4.ML2_STREAM_GRAPH_VERSION))


if __name__ == "__main__":
    unittest.main()
