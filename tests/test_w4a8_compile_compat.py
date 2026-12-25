import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F


COMFY_ROOT = Path(__file__).resolve().parents[3]
CUSTOM_NODES_ROOT = COMFY_ROOT / "custom_nodes"
PACKAGE_NAME = Path(__file__).resolve().parents[1].name
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(CUSTOM_NODES_ROOT))

compat = importlib.import_module(f"{PACKAGE_NAME}.w4a8_compile_compat")
quant = importlib.import_module(f"{PACKAGE_NAME}.int8_quant")


@unittest.skipUnless(quant._NATIVE_W4A8_AVAILABLE, "Native ComfyUI W4A8 layout is unavailable")
class W4A8CompileCompatTests(unittest.TestCase):
	def setUp(self):
		if hasattr(torch, compat._DISPATCH_STATE_ATTRIBUTE):
			delattr(torch, compat._DISPATCH_STATE_ATTRIBUTE)
		torch._dynamo.reset()

	def tearDown(self):
		try:
			torch._dynamo.reset()
		except Exception:
			pass

	def make_quantized_weight(self, dtype=torch.float32, device="cpu", bits=4):
		if bits == 5:
			return quant.quantize_native_w5a8(
				torch.randn(16, 256, dtype=dtype, device=device),
			)
		if bits == 6:
			return quant.quantize_native_w6a8(
				torch.randn(16, 256, dtype=dtype, device=device),
			)
		return quant.quantize_native_w4a8(
			torch.randn(16, 256, dtype=dtype, device=device),
		)

	def make_quantized_module(self, bits=4, weight_dtype=torch.float32):
		module = quant.Int8TensorwiseOps.Linear(
			256,
			16,
			bias=False,
			device="cpu",
			dtype=torch.float32,
		)
		q_weight = self.make_quantized_weight(dtype=weight_dtype, bits=bits)
		module.weight = torch.nn.Parameter(q_weight, requires_grad=False)
		module.weight_scale = None
		module._is_quantized = True
		module._quant_format = {
			4: quant.W4A8_FORMAT,
			5: quant.W5A8_FORMAT,
			6: quant.W6A8_FORMAT,
		}[bits]
		module._convrot_groupsize = q_weight._params.convrot_groupsize
		module._w4a8_group_size = q_weight._params.group_size
		module._grouped_int8_bits = bits
		module.eval()
		return module

	def make_native_layout_module(self, bits=5, weight_dtype=torch.bfloat16):
		class NativeLayoutLinear(torch.nn.Module):
			def __init__(self, weight):
				super().__init__()
				self.weight = torch.nn.Parameter(weight, requires_grad=False)

			def forward(self, x):
				return F.linear(x, self.weight, None)

		return NativeLayoutLinear(
			self.make_quantized_weight(dtype=weight_dtype, bits=bits)
		).eval()

	@unittest.skipUnless(compat._toolkit_op is not None, "Toolkit W4A8 compile custom op is unavailable")
	def test_toolkit_op_matches_native_eager_output(self):
		q_weight = self.make_quantized_weight()
		x = torch.randn(3, 256, dtype=torch.float32)
		bias = torch.randn(16, dtype=torch.float32)
		params = q_weight._params

		expected = F.linear(x, q_weight, bias)
		actual = compat.call_toolkit_w4a8_int8_linear(
			x,
			q_weight._qdata,
			params.scale,
			params.s_channel,
			params.codebook,
			params.correction,
			bias,
			params.group_size,
			params.convrot_groupsize,
			params.orig_dtype,
		)

		torch.testing.assert_close(actual, expected)

	@unittest.skipUnless(compat._toolkit_op is not None, "Toolkit W4A8 compile custom op is unavailable")
	def test_toolkit_op_supports_asymmetric_correction_metadata(self):
		q_weight = quant.QuantizedTensor.from_float(
			torch.randn(16, 256, dtype=torch.float32),
			"AsymW4A8Int8Layout",
			symmetric=False,
			codebook=False,
		)
		params = q_weight._params
		x = torch.randn(2, 3, 256, dtype=torch.float32)

		self.assertIsNotNone(params.correction)
		expected = F.linear(x, q_weight)
		actual = compat.call_toolkit_w4a8_int8_linear(
			x,
			q_weight._qdata,
			params.scale,
			params.s_channel,
			params.codebook,
			params.correction,
			None,
			params.group_size,
			params.convrot_groupsize,
			params.orig_dtype,
		)

		torch.testing.assert_close(actual, expected)

	@unittest.skipUnless(compat._toolkit_op is not None, "Toolkit W4A8 compile custom op is unavailable")
	def test_toolkit_op_registration_passes_pytorch_opcheck(self):
		q_weight = quant.QuantizedTensor.from_float(
			torch.randn(16, 256, dtype=torch.float32),
			"AsymW4A8Int8Layout",
			group_size=16,
			convrot_groupsize=256,
			scale_dtype=torch.float32,
		)
		params = q_weight._params
		arguments = (
			torch.randn(3, 256, dtype=torch.float32),
			q_weight._qdata,
			params.scale,
			params.s_channel,
			params.codebook,
			params.correction,
			None,
			params.group_size,
			params.convrot_groupsize,
			"float32",
		)

		results = torch.library.opcheck(
			compat._toolkit_op,
			arguments,
			test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
			raise_exception=True,
		)

		self.assertTrue(all(result == "SUCCESS" for result in results.values()))

	@unittest.skipUnless(compat._toolkit_op is not None, "Toolkit W4A8 compile custom op is unavailable")
	def test_fake_tensor_output_metadata_matches_linear(self):
		from torch._subclasses.fake_tensor import FakeTensorMode

		with FakeTensorMode():
			x = torch.empty(2, 3, 256, dtype=torch.float16, device="cuda")
			qweight = torch.empty(16, 128, dtype=torch.int8, device="cuda")
			s_rel = torch.empty(16, 16, dtype=torch.float8_e4m3fn, device="cuda")
			s_channel = torch.empty(16, dtype=torch.float32, device="cuda")
			output = compat.call_toolkit_w4a8_int8_linear(
				x,
				qweight,
				s_rel,
				s_channel,
				None,
				None,
				None,
				16,
				256,
				torch.bfloat16,
			)

		self.assertEqual(tuple(output.shape), (2, 3, 16))
		self.assertEqual(output.dtype, torch.bfloat16)
		self.assertEqual(output.device.type, "cuda")

	@unittest.skipUnless(compat._toolkit_op is not None, "Toolkit W4A8 compile custom op is unavailable")
	def test_quantized_module_compiles_fullgraph_with_dynamic_rows(self):
		module = self.make_quantized_module()
		compiled_module = torch.compile(module, backend="eager", fullgraph=True, dynamic=True)

		for row_count in (3, 5):
			with self.subTest(row_count=row_count):
				x = torch.randn(row_count, 256, dtype=torch.float32)
				expected = module(x)
				actual = compiled_module(x)

				torch.testing.assert_close(actual, expected)

	@unittest.skipUnless(
		compat._toolkit_op is not None and quant._NATIVE_W6A8_AVAILABLE,
		"Toolkit W6A8 compile support is unavailable",
	)
	def test_w6a8_module_compiles_fullgraph_with_dynamic_rows(self):
		module = self.make_quantized_module(bits=6)
		compiled_module = torch.compile(module, backend="eager", fullgraph=True, dynamic=True)

		for row_count in (3, 5):
			with self.subTest(row_count=row_count):
				x = torch.randn(row_count, 256, dtype=torch.float32)
				expected = module(x)
				actual = compiled_module(x)

				torch.testing.assert_close(actual, expected)

	@unittest.skipUnless(
		compat._toolkit_op is not None and quant._NATIVE_W5A8_AVAILABLE,
		"Toolkit W5A8 compile support is unavailable",
	)
	def test_w5a8_module_compiles_fullgraph_with_dynamic_rows(self):
		module = self.make_quantized_module(bits=5)
		compiled_module = torch.compile(module, backend="eager", fullgraph=True, dynamic=True)

		for row_count in (3, 5):
			with self.subTest(row_count=row_count):
				x = torch.randn(row_count, 256, dtype=torch.float32)
				expected = module(x)
				actual = compiled_module(x)

				torch.testing.assert_close(actual, expected)

	@unittest.skipUnless(
		compat._toolkit_op is not None and quant._NATIVE_W5A8_AVAILABLE,
		"Toolkit W5A8 compile support is unavailable",
	)
	def test_grouped_linear_output_uses_activation_dtype_in_eager_and_compiled_modes(self):
		module = self.make_quantized_module(bits=5, weight_dtype=torch.float16)
		x = torch.randn(3, 256, dtype=torch.bfloat16)

		expected = module(x)
		compiled_module = torch.compile(module, backend="eager", fullgraph=True)
		actual = compiled_module(x)

		self.assertEqual(expected.dtype, torch.bfloat16)
		self.assertEqual(actual.dtype, torch.bfloat16)
		torch.testing.assert_close(actual, expected)

	@unittest.skipUnless(
		compat._toolkit_op is not None and quant._NATIVE_W5A8_AVAILABLE,
		"Toolkit W5A8 compile support is unavailable",
	)
	def test_native_comfy_kitchen_layout_compiles_through_toolkit_op(self):
		self.assertEqual(compat.install(), compat.STATUS_INSTALLED)
		self.assertTrue(compat.is_installed())
		self.assertEqual(compat.install(), compat.STATUS_INSTALLED)
		module = self.make_native_layout_module(bits=5)
		original_call = compat._call_layout_grouped_linear
		proxy_calls = []

		def record_proxy_call(*args, **kwargs):
			proxy_calls.append((args, kwargs))
			return original_call(*args, **kwargs)

		with mock.patch.object(
			compat,
			"_call_layout_grouped_linear",
			side_effect=record_proxy_call,
		):
			compiled_module = torch.compile(
				module,
				backend="eager",
				fullgraph=True,
				dynamic=True,
			)
			for rows in (3, 5):
				with self.subTest(rows=rows):
					x = torch.randn(1, rows, 256, dtype=torch.bfloat16)
					expected = module(x)
					actual = compiled_module(x)

					self.assertEqual(actual.dtype, expected.dtype)
					torch.testing.assert_close(actual, expected)

		self.assertGreaterEqual(len(proxy_calls), 1)

	@unittest.skipUnless(
		compat._toolkit_op is not None
		and quant._NATIVE_W5A8_AVAILABLE
		and torch.cuda.is_available(),
		"Toolkit W5A8 CUDA Inductor compile support is unavailable",
	)
	def test_native_comfy_kitchen_layout_compiles_with_inductor_on_cuda(self):
		self.assertEqual(compat.install(), compat.STATUS_INSTALLED)
		module = self.make_native_layout_module(bits=5).cuda()
		x = torch.randn(1, 3, 256, device="cuda", dtype=torch.bfloat16)

		expected = module(x)
		compiled_module = torch.compile(
			module,
			backend="inductor",
			fullgraph=True,
			dynamic=True,
		)
		actual = compiled_module(x)
		torch.cuda.synchronize()

		self.assertEqual(actual.dtype, expected.dtype)
		torch.testing.assert_close(actual, expected)

	def test_eager_inference_keeps_native_layout_dispatch(self):
		x = torch.randn(3, 4)
		weight = torch.randn(5, 4)
		expected = torch.randn(3, 5, dtype=torch.float16)

		with mock.patch.object(compat, "_compile_support_source", compat.SUPPORT_SOURCE_TOOLKIT):
			with mock.patch.object(compat, "_is_compiling", return_value=False):
				with mock.patch.object(compat.F, "linear", return_value=expected) as linear:
					actual = compat.native_w4a8_linear(x, weight, None)

		self.assertEqual(actual.dtype, x.dtype)
		linear.assert_called_once_with(x, weight, None)

	@unittest.skipUnless(compat._toolkit_op is not None, "Toolkit W4A8 compile custom op is unavailable")
	def test_compiling_routes_plain_storage_through_toolkit_op_in_activation_dtype(self):
		x = torch.randn(3, 4, dtype=torch.bfloat16)
		params = SimpleNamespace(
			scale=torch.ones(5, 1),
			s_channel=torch.ones(5),
			codebook=None,
			correction=None,
			group_size=16,
			convrot_groupsize=256,
			orig_dtype=torch.bfloat16,
			mma_packed=False,
			decode_lut=None,
		)
		weight = SimpleNamespace(
			_qdata=torch.ones(5, 2, dtype=torch.int8),
			_params=params,
		)
		expected = object()

		with mock.patch.object(compat, "_compile_support_source", compat.SUPPORT_SOURCE_TOOLKIT):
			with mock.patch.object(compat, "_is_compiling", return_value=True):
				with mock.patch.object(
					compat,
					"call_toolkit_w4a8_int8_linear",
					return_value=expected,
				) as toolkit_linear:
					actual = compat.native_w4a8_linear(x, weight, None)

		self.assertIs(actual, expected)
		toolkit_linear.assert_called_once_with(
			x,
			weight._qdata,
			params.scale,
			params.s_channel,
			None,
			None,
			None,
			16,
			256,
			torch.bfloat16,
			mma_packed=False,
			decode_lut=None,
		)


if __name__ == "__main__":
	unittest.main()
