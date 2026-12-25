import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "calibrate_krea2_profile.py"
SPEC = importlib.util.spec_from_file_location("calibrate_krea2_profile", TOOL_PATH)
calibrate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(calibrate)


def _candidate(bits, group_size, relative_rms, storage_bytes):
	return {
		"bits": bits,
		"group_size": group_size,
		"relative_rms": relative_rms,
		"storage_bytes": storage_bytes,
	}


class CalibrationToolTests(unittest.TestCase):
	def test_allocate_uses_lowest_error_per_saved_byte(self):
		metrics = {
			"blocks.0.attn.wq": {
				"candidates": {
					"8": _candidate(8, None, 0.001, 100),
					"6": _candidate(6, 64, 0.003, 80),
					"5": _candidate(5, 64, 0.006, 70),
					"4": _candidate(4, 32, 0.020, 60),
				},
			},
			"blocks.0.attn.wk": {
				"candidates": {
					"8": _candidate(8, None, 0.001, 100),
					"6": _candidate(6, 64, 0.002, 82),
					"5": _candidate(5, 64, 0.005, 68),
					"4": _candidate(4, 32, 0.020, 58),
				},
			},
			"blocks.0.mlp.down": {
				"candidates": {
					"8": _candidate(8, None, 0.001, 100),
					"6": _candidate(6, 64, 0.0025, 85),
					"5": _candidate(5, 64, 0.009, 70),
					"4": _candidate(4, 32, 0.020, 60),
				},
			},
		}

		layers, w8_bytes, selected_bytes = calibrate._allocate(metrics, 0.80)

		self.assertEqual(w8_bytes, 300)
		self.assertEqual(selected_bytes, 233)
		self.assertEqual(layers["blocks.0.attn.wq"], {"bits": 6, "group_size": 64})
		self.assertEqual(layers["blocks.0.attn.wk"], {"bits": 5, "group_size": 64})
		self.assertEqual(layers["blocks.0.mlp.down"], {"bits": 6, "group_size": 64})

	def test_metrics_input_round_trip_builds_profile_without_model(self):
		metrics = {
			"blocks.0.attn.wq": {
				"shape": [6144, 6144],
				"samples": 64,
				"candidates": {
					"8": _candidate(8, None, 0.001, 100),
					"6": _candidate(6, 64, 0.003, 80),
					"5": _candidate(5, 64, 0.006, 70),
					"4": _candidate(4, 32, 0.020, 60),
				},
			},
		}
		args = SimpleNamespace(
			model=None,
			width=704,
			height=1024,
			steps=8,
			seed=101,
			prompt=[],
			max_rows=256,
			target_ratio=0.8,
			profile_name="unit-krea",
		)
		source_context = {
			"schema": 1,
			"model": "krea2.safetensors",
			"width": 704,
			"height": 1024,
			"steps": 8,
			"seed": 7,
			"prompts": 3,
			"max_rows_per_layer": 192,
		}

		with tempfile.TemporaryDirectory() as directory:
			metrics_path = Path(directory) / "metrics.json"
			calibrate._write_metrics(metrics_path, metrics, source_context)
			payload = calibrate._read_metrics(metrics_path)

		context = calibrate._context_from_metrics(payload, args)
		layers, w8_bytes, selected_bytes = calibrate._allocate(payload["layers"], args.target_ratio)
		profile = calibrate._build_profile(payload["layers"], args, layers, w8_bytes, selected_bytes, context)

		self.assertEqual(profile["name"], "unit-krea")
		self.assertEqual(profile["calibration"]["model"], "krea2.safetensors")
		self.assertEqual(profile["calibration"]["prompts"], 3)
		self.assertEqual(profile["calibration"]["max_rows_per_layer"], 192)
		self.assertEqual(profile["layer_counts"], {"w8a8": 0, "w6a8": 1, "w5a8": 0, "w4a8": 0})
		self.assertEqual(profile["projected_block_bytes"], selected_bytes)
		self.assertEqual(profile["projected_relative_rms"]["mean_relative_rms"], 0.003)

	def test_metrics_input_rejects_empty_payload(self):
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / "empty.json"
			path.write_text(json.dumps({"schema": 1, "layers": {}}), encoding="utf-8")
			with self.assertRaisesRegex(ValueError, "non-empty 'layers'"):
				calibrate._read_metrics(path)


if __name__ == "__main__":
	unittest.main()
