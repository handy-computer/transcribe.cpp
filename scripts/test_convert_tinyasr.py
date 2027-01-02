#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "gguf>=0.10",
#   "huggingface-hub",
#   "numpy",
#   "safetensors",
# ]
# ///
"""Unit tests for convert-tinyasr.py: Zapformer projection scaling, config
flattening, and tensor name mapping.

Run standalone (exit-code driven):   uv run scripts/test_convert_tinyasr.py
Or under pytest:                      pytest scripts/test_convert_tinyasr.py
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("convert_tinyasr", _SCRIPTS / "convert-tinyasr.py")
convert_tinyasr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(convert_tinyasr)


class ZapProjectionTest(unittest.TestCase):
    def test_scale_matches_the_author_zapformer_exporter(self):
        for full_dim in (256, 512, 1024):
            arr = np.arange(384 * full_dim, dtype=np.float32).reshape(384, full_dim) / 1000.0
            got = convert_tinyasr._scale_zap_proj(arr)
            expected = arr * ((full_dim ** -0.5) / 0.3)
            np.testing.assert_array_equal(got, expected)


class PointwiseSqueezeTest(unittest.TestCase):
    def test_conv2d_1x1_loses_only_its_spatial_dims(self):
        arr = np.zeros((8, 4, 1, 1), dtype=np.float32)
        self.assertEqual(convert_tinyasr._squeeze_pointwise(arr).shape, (8, 4))

    def test_depthwise_kernel_keeps_its_channel_dim(self):
        arr = np.zeros((3, 1, 4), dtype=np.float32)
        self.assertEqual(convert_tinyasr._squeeze_pointwise(arr).shape, (3, 1, 4))


class VocabRowsTest(unittest.TestCase):
    def test_trailing_unused_tokens_get_unreachable_rows(self):
        tokens = ["<blk>", "a", "b", "<unused>", "<unused>"]
        rows = convert_tinyasr.vocab_rows("ar", tokens, 3, shared=1, block=2)
        self.assertEqual(rows, [0, 1, 2])
        bias = convert_tinyasr.select_rows(
            "joiner.output_linear.bias", np.array([1, 2, 3], np.float32), "ar", rows, len(tokens))
        np.testing.assert_array_equal(bias, [1, 2, 3, -10000, -10000])
        emb = convert_tinyasr.select_rows("decoder.embedding.weight", np.ones((3, 2), np.float32), "ar", rows, 5)
        np.testing.assert_array_equal(emb, [[1, 1]] * 3 + [[0, 0]] * 2)

    def test_uz_drops_the_russian_block_and_language_row(self):
        tokens = ["<blk>", "en", "lat", "mix", "cyr"]
        rows = convert_tinyasr.vocab_rows("uz", tokens, 6, shared=1, block=1)
        self.assertEqual(rows, [0, 1, 3, 4, 5])
        lang = convert_tinyasr.select_rows("lang_embed.weight", np.arange(10).reshape(5, 2), "uz", rows, 5)
        np.testing.assert_array_equal(lang[:, 0], [0, 4, 6, 8])

    def test_unexplained_row_counts_are_rejected(self):
        with self.assertRaises(SystemExit):
            convert_tinyasr.vocab_rows("en-fa", ["<blk>", "a", "b"], 2, shared=1, block=1)
        with self.assertRaises(SystemExit):
            convert_tinyasr.vocab_rows("en-fa", ["<blk>", "a"], 3, shared=1, block=1)


class MappingTest(unittest.TestCase):
    def test_zap_proj_names_only_match_stack_projections(self):
        self.assertTrue(convert_tinyasr._is_zap_proj("encoder.encoders.0.proj.weight"))
        self.assertTrue(convert_tinyasr._is_zap_proj("encoder.encoders.13.proj.weight"))
        self.assertFalse(convert_tinyasr._is_zap_proj("encoder.encoders.0.layers.0.proj.weight"))
        self.assertFalse(convert_tinyasr._is_zap_proj("joiner.encoder_proj.weight"))

    def test_zapformer_layers_and_conv_modules_map_to_runtime_names(self):
        mapping = {
            "encoder.encoders.1.layers.0.self_attn.qkp_in_proj.weight":
                "encoder.1.layer.0.self_attn.qkp_in_proj.weight",
            "encoder.encoders.1.layers.0.conv_module.depthwise_conv.weight":
                "encoder.1.layer.0.conv_module.depthwise_conv.weight",
            "encoder.encoders.1.proj.weight": "encoder.1.proj.weight",
            "encoder.encoders.1.residual_scales": "encoder.1.residual_scales",
        }
        for src, dst in mapping.items():
            self.assertEqual(convert_tinyasr.map_tensor_name(src), dst)

    def test_unused_training_tensors_are_skipped(self):
        self.assertIsNone(convert_tinyasr.map_tensor_name("simple_am_proj.weight"))
        self.assertIsNone(convert_tinyasr.map_tensor_name("simple_lm_proj.bias"))
        self.assertIsNone(convert_tinyasr.map_tensor_name("encoder.encoders.0.layers.0.bypass_scale"))


class ResolveSourceTest(unittest.TestCase):
    def test_local_dequantized_checkpoint_is_accepted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "checkpoints" / "float32" / "ar"
            pack.mkdir(parents=True)
            (pack / "config.json").write_text("{}")
            (pack / "tokens.json").write_text("[]")
            (pack / "model.dequantized.safetensors").write_bytes(b"")
            cfg, tok, weights, repo = convert_tinyasr.resolve_source(tmp, "ar", "rev")
            self.assertEqual(cfg, pack / "config.json")
            self.assertEqual(tok, pack / "tokens.json")
            self.assertEqual(weights, pack / "model.dequantized.safetensors")
            self.assertIsNone(repo)


class FlattenConfigTest(unittest.TestCase):
    def test_zapformer_config_keeps_family_fields(self):
        raw = {
            "architecture": "zapformer",
            "runtime_config": {
                "arch": 1,
                "n_stacks": 1,
                "n_langs": 1,
                "shared": 2080,
                "lang_size": 0,
                "blank": 0,
                "context": 6,
                "decoder_dim": 512,
                "joiner_dim": 512,
                "encoder_dim.0": 256,
                "downsampling_factor.0": 1,
                "num_encoder_layers.0": 3,
                "num_heads.0": 4,
                "query_head_dim.0": 48,
                "value_head_dim.0": 64,
                "pos_head_dim.0": 4,
                "cnn_module_kernel.0": 31,
                "output_downsampling_factor": 2,
                "chunk": 16,
                "left_context": 128,
                "dec_conv2_k": 4,
                "first_block_all": 1,
            },
            "text_config": {
                "arch": "zapformer",
                "lang.0": "am",
                "lang.0.own": "ሀሁሂ",
            },
        }
        shapes = {
            "decoder.embedding.weight": (2080, 512),
            "joiner.output_linear.weight": (2080, 512),
        }
        cfg = convert_tinyasr.flatten_config(raw, "am", token_count=2080, shapes=shapes)
        self.assertEqual(cfg["model_type"], "tinyasr_zapformer_tdt")
        self.assertEqual(cfg["languages"], ["am"])
        self.assertEqual(cfg["language_own"], ["ሀሁሂ"])
        self.assertEqual(cfg["zapformer_arch"], 1)
        self.assertEqual(cfg["output_downsampling_factor"], 2)
        self.assertEqual(cfg["chunk"], 16)
        self.assertEqual(cfg["left_context"], 128)
        self.assertEqual(cfg["dec_conv2_k"], 4)
        self.assertEqual(cfg["first_block_all"], 1)


if __name__ == "__main__":
    unittest.main()
