import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


COMFY_ROOT = Path(__file__).resolve().parents[3]
CUSTOM_NODES_ROOT = COMFY_ROOT / "custom_nodes"
PACKAGE_NAME = Path(__file__).resolve().parents[1].name
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(CUSTOM_NODES_ROOT))

try:
	import comfy_kitchen
	from comfy.ldm.modules.attention import (
		AttentionTensorContainer,
		attention_comfy_kitchen_int8,
	)
except Exception:
	comfy_kitchen = None
	AttentionTensorContainer = None
	attention_comfy_kitchen_int8 = None

compile_compat = importlib.import_module(
	f"{PACKAGE_NAME}.comfy_kitchen_attention_compile_compat"
)


def _safe_prequantize_attention(q, k, v):
	return q, k, v


def _safe_int8_attention_from_prequantized(quantized):
	return quantized[0]


def _direct_stream_prequantize_attention(q, k, v):
	return torch.cuda.current_stream(q.device).cuda_stream


def _direct_stream_int8_attention_from_prequantized(quantized):
	return torch.cuda.current_stream(quantized.device).cuda_stream


class ComfyKitchenAttentionCompileCompatTests(unittest.TestCase):
	def setUp(self):
		self.original_functions = {}
		if comfy_kitchen is not None:
			for function_name in compile_compat._TARGET_FUNCTION_NAMES:
				self.original_functions[function_name] = getattr(comfy_kitchen, function_name, None)
		if hasattr(torch, compile_compat._TORCH_STATE_ATTRIBUTE):
			delattr(torch, compile_compat._TORCH_STATE_ATTRIBUTE)
		torch._dynamo.reset()

	def tearDown(self):
		if comfy_kitchen is not None:
			for function_name, function in self.original_functions.items():
				if function is not None:
					setattr(comfy_kitchen, function_name, function)
		if hasattr(torch, compile_compat._TORCH_STATE_ATTRIBUTE):
			delattr(torch, compile_compat._TORCH_STATE_ATTRIBUTE)
		torch._dynamo.reset()

	@unittest.skipUnless(comfy_kitchen is not None, "comfy_kitchen is unavailable")
	def test_install_marks_buggy_attention_entrypoints_as_graph_breaks(self):
		status = compile_compat.install()

		self.assertEqual(status, compile_compat.STATUS_INSTALLED)
		self.assertTrue(compile_compat.is_installed())
		for function_name in compile_compat._TARGET_FUNCTION_NAMES:
			self.assertTrue(
				getattr(getattr(comfy_kitchen, function_name), "_torchdynamo_disable", False)
			)

	@unittest.skipUnless(comfy_kitchen is not None, "comfy_kitchen is unavailable")
	def test_install_is_idempotent(self):
		self.assertEqual(compile_compat.install(), compile_compat.STATUS_INSTALLED)
		installed_functions = {
			function_name: getattr(comfy_kitchen, function_name)
			for function_name in compile_compat._TARGET_FUNCTION_NAMES
		}

		self.assertEqual(compile_compat.install(), compile_compat.STATUS_INSTALLED)
		for function_name, installed_function in installed_functions.items():
			self.assertIs(getattr(comfy_kitchen, function_name), installed_function)

	def test_install_skips_compiler_safe_entrypoints(self):
		fake_package = SimpleNamespace(
			prequantize_int8_attention=_safe_prequantize_attention,
			int8_attention_from_prequantized=_safe_int8_attention_from_prequantized,
		)
		with mock.patch.object(
			compile_compat,
			"_get_comfy_kitchen_module",
			return_value=fake_package,
		):
			status = compile_compat.install()

		self.assertEqual(status, compile_compat.STATUS_NOT_NEEDED)
		self.assertFalse(compile_compat.is_installed())
		self.assertIs(
			fake_package.prequantize_int8_attention,
			_safe_prequantize_attention,
		)
		self.assertIs(
			fake_package.int8_attention_from_prequantized,
			_safe_int8_attention_from_prequantized,
		)

	def test_install_reports_missing_compile_disable(self):
		fake_package = SimpleNamespace(
			prequantize_int8_attention=_direct_stream_prequantize_attention,
			int8_attention_from_prequantized=_direct_stream_int8_attention_from_prequantized,
		)
		with mock.patch.object(
			compile_compat,
			"_get_comfy_kitchen_module",
			return_value=fake_package,
		):
			with mock.patch.object(compile_compat, "_compile_disable", None):
				status = compile_compat.install()

		self.assertEqual(status, compile_compat.STATUS_UNAVAILABLE)
		self.assertIn("disable is unavailable", compile_compat.get_install_error())

	@unittest.skipUnless(
		comfy_kitchen is not None
		and attention_comfy_kitchen_int8 is not None
		and torch.cuda.is_available()
		and comfy_kitchen.int8_attention_is_available(torch.device("cuda")),
		"comfy-kitchen CUDA INT8 attention is unavailable",
	)
	def test_compiled_prequantized_attention_matches_eager_after_install(self):
		if not any(
			compile_compat._uses_direct_cuda_stream_handle(function)
			for function_name in compile_compat._TARGET_FUNCTION_NAMES
			if callable((function := getattr(comfy_kitchen, function_name, None)))
		):
			self.skipTest("comfy-kitchen prequantized attention is already compiler-safe")

		torch.manual_seed(0)
		q = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
		k = torch.randn_like(q)
		v = torch.randn_like(q)

		def container_attention(q, k, v):
			return attention_comfy_kitchen_int8(
				AttentionTensorContainer(q),
				AttentionTensorContainer(k),
				AttentionTensorContainer(v),
				4,
				skip_reshape=True,
			)

		expected = container_attention(q, k, v)
		with self.assertRaisesRegex(AttributeError, "cuda_stream"):
			torch.compile(container_attention, backend="eager", dynamic=True)(q, k, v)

		torch._dynamo.reset()
		self.assertEqual(compile_compat.install(), compile_compat.STATUS_INSTALLED)
		actual = torch.compile(container_attention, backend="eager", dynamic=True)(q, k, v)
		torch.cuda.synchronize()

		self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
	unittest.main()
