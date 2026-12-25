import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn


COMFY_ROOT = Path(__file__).resolve().parents[3]
CUSTOM_NODES_ROOT = COMFY_ROOT / "custom_nodes"
PACKAGE_NAME = Path(__file__).resolve().parents[1].name
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(CUSTOM_NODES_ROOT))

quant = importlib.import_module(f"{PACKAGE_NAME}.int8_quant")
model_adapter = importlib.import_module(f"{PACKAGE_NAME}.int8_model_adapter")
profiles = importlib.import_module(f"{PACKAGE_NAME}.quantization_profiles")


class QuantizationProfileTests(unittest.TestCase):
	def test_profile_normalizes_names_defaults_and_patterns(self):
		profile = profiles.validate_quantization_profile({
			"schema": 1,
			"name": "unit",
			"model_type": "krea2",
			"layers": {
				"model.diffusion_model.blocks.0.attn.wq.weight": {"bits": 5},
				"diffusion_model.blocks.0.mlp.down": {"bits": 6},
			},
			"patterns": [
				{"pattern": "blocks.*.attn.wk", "bits": 4},
			],
		})

		self.assertEqual(
			profile["layers"]["blocks.0.attn.wq"],
			{"bits": 5, "group_size": 64},
		)
		self.assertEqual(
			profile["layers"]["blocks.0.mlp.down"],
			{"bits": 6, "group_size": 64},
		)
		self.assertEqual(
			profiles.get_profile_layer_spec(profile, "diffusion_model.blocks.7.attn.wk."),
			{"bits": 4, "group_size": 32},
		)
		self.assertEqual(
			profiles.quantization_profile_bits(profile),
			frozenset((4, 5, 6)),
		)

	def test_profile_validation_rejects_invalid_bits_and_group_sizes(self):
		for spec, message in (
			({"bits": 3}, "bits must be 4, 5, 6, or 8"),
			({"bits": 5, "group_size": 128}, "group_size must be one of 16, 32, or 64"),
			({"bits": 8, "group_size": 64}, "W8A8 layers do not use"),
		):
			with self.subTest(spec=spec):
				with self.assertRaisesRegex(profiles.QuantizationProfileError, message):
					profiles.validate_quantization_profile({
						"name": "invalid",
						"layers": {"layer": spec},
					})

	def test_profile_resolution_supports_paths_and_rejects_model_mismatch(self):
		profile_document = {
			"schema": 1,
			"name": "temp-profile",
			"model_type": "krea2",
			"layers": {"blocks.0.attn.wq": {"bits": 5}},
		}
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / "temp-profile.json"
			path.write_text(json.dumps(profile_document), encoding="utf-8")
			profile = profiles.resolve_quantization_profile(path)

		self.assertEqual(profile["name"], "temp-profile")
		profiles.validate_profile_model_type(profile, "auto")
		profiles.validate_profile_model_type(profile, "krea2")
		with self.assertRaisesRegex(profiles.QuantizationProfileError, "targets 'krea2'"):
			profiles.validate_profile_model_type(profile, "anima")

	def test_profile_fingerprint_changes_with_layer_assignment(self):
		first = profiles.validate_quantization_profile({
			"name": "fingerprint",
			"layers": {"layer": {"bits": 5}},
		})
		second = profiles.validate_quantization_profile({
			"name": "fingerprint",
			"layers": {"layer": {"bits": 6}},
		})
		self.assertNotEqual(
			profiles.fingerprint_quantization_profile(first),
			profiles.fingerprint_quantization_profile(second),
		)

	def test_model_adapter_uses_profile_bits_and_group_size(self):
		profile = profiles.validate_quantization_profile({
			"name": "adapter",
			"layers": {
				"low": {"bits": 5, "group_size": 64},
				"wide": {"bits": 8},
			},
		})

		def quantize(name, profile_value):
			module = nn.Linear(256, 16, bias=False, device="cpu", dtype=torch.float32)
			with mock.patch.object(
				model_adapter,
				"_get_int8_compute_device",
				return_value=torch.device("cpu"),
			):
				return model_adapter._quantize_linear_module(
					name,
					module,
					module.weight.detach(),
					quant.QUANTIZATION_MODE_INT8_CONVROT,
					quantization_profile=profile_value,
				)[0]

		low = quantize("low", profile)
		self.assertEqual(low._quant_format, quant.W5A8_FORMAT)
		self.assertEqual(low._grouped_int8_bits, 5)
		self.assertEqual(low._w4a8_group_size, 64)

		wide = quantize("wide", profile)
		self.assertEqual(wide._quant_format, "int8_tensorwise")
		self.assertEqual(quant._get_module_outlier_method(wide), quant.OUTLIER_METHOD_CONVROT)

		fallback = quantize("unlisted", profile)
		self.assertEqual(fallback._quant_format, "int8_tensorwise")
		self.assertEqual(quant._get_module_outlier_method(fallback), quant.OUTLIER_METHOD_CONVROT)

	def test_nodes_expose_profile_selector_after_quantization_mode(self):
		loader = importlib.import_module(f"{PACKAGE_NAME}.int8_unet_loader")
		adapter_inputs = model_adapter.INT8ModelAdapter.INPUT_TYPES()
		loader_inputs = loader.UNetLoaderINTW8A8.INPUT_TYPES()
		self.assertIn("krea2_balanced", profiles.list_quantization_profiles())
		adapter_required = list(adapter_inputs["required"])
		loader_required = list(loader_inputs["required"])
		self.assertEqual(
			adapter_required.index("quantization_profile"),
			adapter_required.index("quantization_mode") + 1,
		)
		self.assertEqual(
			loader_required.index("quantization_profile"),
			loader_required.index("quantization_mode") + 1,
		)
		self.assertIn("krea2_balanced", adapter_inputs["required"]["quantization_profile"][0])
		self.assertIn("krea2_balanced", loader_inputs["required"]["quantization_profile"][0])
		self.assertEqual(adapter_inputs["required"]["quantization_profile"][1]["default"], "none")
		self.assertEqual(loader_inputs["required"]["quantization_profile"][1]["default"], "none")

	def test_shipped_krea2_profile_is_valid_and_complete(self):
		profile = profiles.resolve_quantization_profile("krea2_balanced")
		expected_layers = {
			f"blocks.{block}.{layer}"
			for block in range(28)
			for layer in (
				"attn.wq",
				"attn.wk",
				"attn.wv",
				"attn.gate",
				"attn.wo",
				"mlp.gate",
				"mlp.up",
				"mlp.down",
			)
		}
		self.assertEqual(profile["model_type"], "krea2")
		self.assertEqual(len(profile["layers"]), 224)
		self.assertEqual(set(profile["layers"]), expected_layers)
		self.assertEqual(profile["layer_counts"], {
			"w8a8": 57,
			"w6a8": 133,
			"w5a8": 25,
			"w4a8": 9,
		})
		self.assertLessEqual(profile["projected_block_bytes"], profile["target_block_bytes"])
		self.assertLess(profile["projected_relative_rms"]["p95_relative_rms"], 0.03)
		self.assertLess(profile["projected_relative_rms"]["max_relative_rms"], 0.032)


if __name__ == "__main__":
	unittest.main()
