import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


COMFY_ROOT = Path(__file__).resolve().parents[3]
CUSTOM_NODES_ROOT = COMFY_ROOT / "custom_nodes"
PACKAGE_NAME = Path(__file__).resolve().parents[1].name
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(CUSTOM_NODES_ROOT))

quant = importlib.import_module(f"{PACKAGE_NAME}.int8_quant")
combined = importlib.import_module(f"{PACKAGE_NAME}.int8_static_combined")
krea = importlib.import_module("comfy.ldm.krea2.model")


def _quantized_convrot_linear(module, with_lora=False):
	result = quant.Int8TensorwiseOps.Linear(
		module.in_features,
		module.out_features,
		bias=False,
		device="cpu",
		dtype=torch.bfloat16,
	)
	result.weight = nn.Parameter(
		torch.randint(-100, 100, (result.out_features, result.in_features), dtype=torch.int8),
		requires_grad=False,
	)
	result.weight_scale = torch.rand((result.out_features, 1), dtype=torch.float32) * 0.01 + 0.001
	result._is_quantized = True
	result._quant_format = "int8_tensorwise"
	result._is_per_row = True
	result._outlier_method = quant.OUTLIER_METHOD_CONVROT
	result._convrot_groupsize = 256
	result.quarot_hadamard = quant._build_outlier_hadamard(
		quant.OUTLIER_METHOD_CONVROT,
		256,
		device="cpu",
		dtype=torch.float32,
	)
	if with_lora:
		lora_a = torch.randn(4, result.in_features) * 0.01
		lora_a = quant._transform_weight_like_for_outlier_method(
			lora_a,
			quant.OUTLIER_METHOD_CONVROT,
			torch.device("cpu"),
			offset=None,
		)
		lora_b = torch.randn(result.out_features, 4) * 0.01
		result.dynamic_lora_entries = [{"A": lora_a, "B": lora_b, "offset": None}]
	return result


def _build_attention(with_lora=False):
	attention = krea.Attention(
		256,
		4,
		kvheads=2,
		bias=False,
		device="cpu",
		dtype=torch.bfloat16,
		operations=quant.Int8TensorwiseOps,
	)
	for name in ("wq", "wk", "wv", "gate"):
		setattr(attention, name, _quantized_convrot_linear(getattr(attention, name), with_lora=with_lora))
	attention.qknorm.qnorm.scale.data.normal_(0.0, 0.1)
	attention.qknorm.knorm.scale.data.normal_(0.0, 0.1)
	attention.wo.weight.data.normal_(0.0, 0.02)
	return attention


class StaticCombinedProjectionTests(unittest.TestCase):
	def test_combined_attention_matches_separate_convrot_projections(self):
		attention = _build_attention()
		x = torch.randn(1, 5, 256, dtype=torch.bfloat16)
		with torch.no_grad():
			expected = attention(x)

		group = combined.StaticCombinedKreaAttention(attention)
		attention.forward = group.forward
		with torch.no_grad():
			self.assertTrue(group.prepare(torch.device("cpu")))
			actual = attention(x, None, None, {})

		torch.testing.assert_close(actual, expected, rtol=0, atol=0)

	def test_combined_attention_preserves_activation_space_dynamic_lora(self):
		attention = _build_attention(with_lora=True)
		x = torch.randn(1, 5, 256, dtype=torch.bfloat16)
		with torch.no_grad():
			expected = attention(x)

		group = combined.StaticCombinedKreaAttention(attention)
		attention.forward = group.forward
		with torch.no_grad():
			self.assertTrue(group.prepare(torch.device("cpu")))
			actual = attention(x, None, None, {})

		torch.testing.assert_close(actual, expected, rtol=0, atol=0)

	def test_compiled_combined_attention_matches_eager(self):
		attention = _build_attention()
		group = combined.StaticCombinedKreaAttention(attention)
		attention.forward = group.forward
		x = torch.randn(1, 5, 256, dtype=torch.bfloat16)
		with torch.no_grad():
			expected = attention(x)
			self.assertTrue(group.prepare(torch.device("cpu")))

			class Wrapper(nn.Module):
				def __init__(self, module):
					super().__init__()
					self.module = module

				def forward(self, value):
					return self.module(value)

			compiled = torch.compile(Wrapper(attention), backend="eager", fullgraph=False, dynamic=True)
			actual = compiled(x)
		try:
			torch.testing.assert_close(actual, expected, rtol=0, atol=0)
		finally:
			try:
				torch._dynamo.reset()
			except Exception:
				pass

	def test_prepare_shares_storage_and_repacks_after_weight_replacement(self):
		attention = _build_attention()
		group = combined.StaticCombinedKreaAttention(attention)
		with torch.no_grad():
			self.assertTrue(group.prepare(torch.device("cpu")))

		combined_ptr = group._combined_weight.untyped_storage().data_ptr()
		for module in group._modules():
			self.assertEqual(module.weight.untyped_storage().data_ptr(), combined_ptr)
			self.assertEqual(module.weight_scale.untyped_storage().data_ptr(), group._combined_scale.untyped_storage().data_ptr())

		old_signature = group._packed_signature
		attention.wq.weight = nn.Parameter(
			torch.randint(-100, 100, tuple(attention.wq.weight.shape), dtype=torch.int8),
			requires_grad=False,
		)
		with torch.no_grad():
			self.assertTrue(group.prepare(torch.device("cpu")))
		self.assertNotEqual(group._packed_signature, old_signature)
		self.assertEqual(
			attention.wq.weight.untyped_storage().data_ptr(),
			group._combined_weight.untyped_storage().data_ptr(),
		)

	def test_combine_eligibility_rejects_hooks_and_non_convrot_groups(self):
		attention = _build_attention()
		group = combined.StaticCombinedKreaAttention(attention)
		with torch.no_grad():
			self.assertTrue(group._can_combine(torch.device("cpu")))

		attention.wq._forward_hooks[0] = lambda *_args: None
		with torch.no_grad():
			self.assertFalse(group._can_combine(torch.device("cpu")))
		attention.wq._forward_hooks.clear()

		attention.wk._outlier_method = quant.OUTLIER_METHOD_NONE
		with torch.no_grad():
			self.assertFalse(group._can_combine(torch.device("cpu")))

	def test_installer_is_krea_specific_and_idempotent(self):
		def make_attention(quantized):
			attention = krea.Attention(
				6144,
				48,
				kvheads=12,
				bias=False,
				device="meta",
				dtype=torch.bfloat16,
				operations=quant.Int8TensorwiseOps,
			)
			if quantized:
				for name in ("wq", "wk", "wv", "gate"):
					module = getattr(attention, name)
					module.weight = nn.Parameter(
						torch.empty(module.weight.shape, dtype=torch.int8, device="meta"),
						requires_grad=False,
					)
					module.weight_scale = torch.empty((module.out_features, 1), dtype=torch.float32, device="meta")
					module._is_quantized = True
					module._quant_format = "int8_tensorwise"
					module._outlier_method = quant.OUTLIER_METHOD_CONVROT
					module._convrot_groupsize = 256
			return attention

		class FakeDiffusionModel(nn.Module):
			def __init__(self):
				super().__init__()
				self.blocks = nn.ModuleList([make_attention(quantized=True)])

		model = FakeDiffusionModel()
		self.assertEqual(combined.install_static_qkvg_groups(model), 1)
		self.assertEqual(combined.install_static_qkvg_groups(model), 0)
		attention = model.blocks[0]
		self.assertIsInstance(
			getattr(attention, combined._COMBINED_ATTRIBUTE),
			combined.StaticCombinedKreaAttention,
		)
		self.assertIsNotNone(getattr(model, combined._PRE_HOOK_ATTRIBUTE))

	def test_installer_defers_until_object_patches_materialize(self):
		attention = krea.Attention(
			6144,
			48,
			kvheads=12,
			bias=False,
			device="meta",
			dtype=torch.bfloat16,
			operations=quant.Int8TensorwiseOps,
		)
		diffusion_model = nn.Module()
		diffusion_model.blocks = nn.ModuleList([attention])
		callbacks = {}

		class FakeModelPatcher:
			model = SimpleNamespace(diffusion_model=diffusion_model)

			def add_callback_with_key(self, call_type, key, callback):
				callbacks.setdefault(call_type, {})[key] = callback

			def get_callbacks(self, call_type, key):
				return callbacks.get(call_type, {}).get(key, [])

		model_patcher = FakeModelPatcher()
		self.assertEqual(combined.register_static_qkvg_install(model_patcher), 0)
		self.assertNotIn(combined._COMBINED_ATTRIBUTE, attention.__dict__)
		callback = callbacks[combined.CallbacksMP.ON_LOAD][combined._INSTALL_CALLBACK_KEY]

		for name in ("wq", "wk", "wv", "gate"):
			module = getattr(attention, name)
			module.weight = nn.Parameter(
				torch.empty(module.weight.shape, dtype=torch.int8, device="meta"),
				requires_grad=False,
			)
			module.weight_scale = torch.empty((module.out_features, 1), dtype=torch.float32, device="meta")
			module._is_quantized = True
			module._quant_format = "int8_tensorwise"
			module._outlier_method = quant.OUTLIER_METHOD_CONVROT
			module._convrot_groupsize = 256

		callback(model_patcher)
		self.assertIsInstance(
			getattr(attention, combined._COMBINED_ATTRIBUTE),
			combined.StaticCombinedKreaAttention,
		)


if __name__ == "__main__":
	unittest.main()
