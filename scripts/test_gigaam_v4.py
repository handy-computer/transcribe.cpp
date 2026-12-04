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


if __name__ == "__main__":
    unittest.main()
