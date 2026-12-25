import logging
import os

import torch
import torch.nn.functional as F
from einops import rearrange

from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention_masked
from comfy.patcher_extension import CallbacksMP

from .int8_quant import (
	Int8TensorwiseOps,
	OUTLIER_METHOD_CONVROT,
	_apply_outlier_activation_transform,
	_disable_torch_compile,
	_get_module_outlier_method,
	apply_dynamic_lora_delta,
)


_COMBINED_ATTRIBUTE = "_quantization_toolkit_static_qkvg"
_PRE_HOOK_ATTRIBUTE = "_quantization_toolkit_static_qkvg_pre_hook"
_GROUPS_ATTRIBUTE = "_quantization_toolkit_static_qkvg_groups"
_INSTALL_CALLBACK_KEY = "quantization_toolkit_static_qkvg"
_DISABLE_ENV = "INT8_COMBINE_QKVG"
_KREA_FEATURES = 6144
_KREA_HEADS = (48, 12, 128)
_KREA_OUTPUT_WIDTHS = (6144, 1536, 1536, 6144)


def _tensor_is_native_convrot_int8(module):
	if not isinstance(module, Int8TensorwiseOps.Linear):
		return False
	if not getattr(module, "_is_quantized", False):
		return False
	if getattr(module, "_quant_format", None) != "int8_tensorwise":
		return False
	if _get_module_outlier_method(module) != OUTLIER_METHOD_CONVROT:
		return False
	if not isinstance(getattr(module, "weight", None), torch.Tensor):
		return False
	if module.weight.dtype != torch.int8:
		return False
	weight_scale = getattr(module, "weight_scale", None)
	if not isinstance(weight_scale, torch.Tensor):
		return False
	if weight_scale.dtype != torch.float32:
		return False
	if module.bias is not None or getattr(module, "bias_function", None) or getattr(module, "weight_function", None):
		return False
	if getattr(module, "comfy_force_forward", False):
		return False
	if getattr(module, "_prefetch", None) is not None or getattr(module, "prefetch", None) is not None:
		return False
	if getattr(module, "_forward_hooks", None) or getattr(module, "_forward_pre_hooks", None):
		return False
	return True


def _has_dynamic_lora(module):
	return bool(
		getattr(module, "dynamic_lora_entries", None)
		or getattr(module, "lora_A", None) is not None
		or getattr(module, "lora_B", None) is not None
	)


def _module_signature(module):
	weight = module.weight
	scale = module.weight_scale
	return (
		id(module),
		weight.device,
		weight.dtype,
		weight.data_ptr(),
		weight._version,
		scale.device,
		scale.dtype,
		scale.data_ptr(),
		scale._version,
	)


class StaticCombinedKreaAttention:
	"""Replace Krea-2's four ConvRot INT8 projections with one static GEMM."""

	def __init__(self, attention):
		self.attention = attention
		self.original_forward = attention.forward
		self._combined_weight = None
		self._combined_scale = None
		self._packed_signature = None
		self._group_size = None
		self._output_widths = None

	def _clear_packed(self):
		self._combined_weight = None
		self._combined_scale = None
		self._packed_signature = None
		self._group_size = None
		self._output_widths = None

	def _modules(self):
		attention = self.attention
		return (attention.wq, attention.wk, attention.wv, attention.gate)

	def _shape_spec(self):
		modules = self._modules()
		if not all(hasattr(module, "in_features") and hasattr(module, "out_features") for module in modules):
			return None
		in_features = modules[0].in_features
		widths = tuple(module.out_features for module in modules)
		if any(module.in_features != in_features for module in modules):
			return None
		return in_features, widths

	def _can_combine(self, device=None, *, require_resident=True):
		modules = self._modules()
		if not all(_tensor_is_native_convrot_int8(module) for module in modules):
			return False
		group_sizes = {int(getattr(module, "_convrot_groupsize", 0)) for module in modules}
		if len(group_sizes) != 1:
			return False
		shape_spec = self._shape_spec()
		if shape_spec is None:
			return False
		in_features, widths = shape_spec
		if (
			in_features % 256 != 0
			or len(widths) != 4
			or widths[0] != widths[3]
			or widths[1] != widths[2]
		):
			return False
		scale_shapes = []
		for module in modules:
			scale = module.weight_scale
			scale_shapes.append(tuple(scale.shape))
			if not scale.is_contiguous():
				return False
			if (
				require_resident
				and device is not None
				and (module.weight.device != device or scale.device != device)
			):
				return False
		tail = scale_shapes[0][1:]
		if any(shape[1:] != tail or shape[0] != module.out_features for shape, module in zip(scale_shapes, modules)):
			return False
		return True

	def prepare(self, device):
		device = torch.device(device)
		if torch.is_grad_enabled():
			self._clear_packed()
			return False
		if not self._can_combine(device):
			self._clear_packed()
			return False

		modules = self._modules()
		signature = tuple(_module_signature(module) for module in modules)
		shape_spec = self._shape_spec()
		if (
			self._combined_weight is not None
			and self._combined_scale is not None
			and self._packed_signature == signature
			and self._combined_weight.device == device
			and self._combined_scale.device == device
			and self._shape_spec() == shape_spec
		):
			return True

		in_features, widths = shape_spec
		total_width = sum(widths)
		scale_tail = tuple(modules[0].weight_scale.shape[1:])
		combined_weight = torch.empty((total_width, in_features), dtype=torch.int8, device=device)
		combined_scale = torch.empty((total_width, *scale_tail), dtype=modules[0].weight_scale.dtype, device=device)
		offset = 0
		for module, width in zip(modules, widths):
			end = offset + width
			combined_weight[offset:end].copy_(module.weight.detach())
			combined_scale[offset:end].copy_(module.weight_scale.detach())
			offset = end

		offset = 0
		for module, width in zip(modules, widths):
			end = offset + width
			module.weight = torch.nn.Parameter(
				combined_weight[offset:end],
				requires_grad=False,
			)
			module.weight_scale = combined_scale[offset:end]
			offset = end

		self._combined_weight = combined_weight
		self._combined_scale = combined_scale
		self._group_size = int(getattr(modules[0], "_convrot_groupsize", 256))
		self._output_widths = widths
		self._packed_signature = tuple(_module_signature(module) for module in modules)
		return True

	def _combined_projection(self, x):
		dtype_code = {
			torch.float32: 0,
			torch.float16: 1,
			torch.bfloat16: 2,
		}[x.dtype]
		combined = torch.ops.comfy_kitchen.int8_linear(
			x.contiguous(),
			self._combined_weight,
			self._combined_scale,
			None,
			dtype_code,
			True,
			self._group_size,
		)
		return combined.split(self._output_widths, dim=-1)

	@_disable_torch_compile
	def _combined_projection_with_lora(self, x):
		modules = self._modules()
		q, k, v, gate = self._combined_projection(x)
		if not any(_has_dynamic_lora(module) for module in modules):
			return q, k, v, gate

		x_transformed, correction_source = _apply_outlier_activation_transform(
			x,
			OUTLIER_METHOD_CONVROT,
			hadamard=modules[0].quarot_hadamard,
		)
		outputs = []
		for module, output in zip(modules, (q, k, v, gate)):
			if _has_dynamic_lora(module):
				output = apply_dynamic_lora_delta(
					x_input=x_transformed,
					y=output,
					lora_A=getattr(module, "lora_A", None),
					lora_B=getattr(module, "lora_B", None),
					lora_alpha=getattr(module, "lora_alpha", None),
					lora_entries=getattr(module, "dynamic_lora_entries", None),
					device=x.device,
					correction_x=correction_source,
				)
			outputs.append(output)
		return tuple(outputs)

	def forward(self, x, freqs=None, mask=None, transformer_options={}):
		modules = self._modules()
		if torch.is_grad_enabled():
			return self.original_forward(x, freqs, mask, transformer_options)
		can_use_packed = (
			self._combined_weight is not None
			and self._combined_weight.device == x.device
			and self._can_combine(x.device)
		)
		if not can_use_packed:
			return self.original_forward(x, freqs, mask, transformer_options)

		has_dynamic_lora = any(_has_dynamic_lora(module) for module in modules)
		if has_dynamic_lora:
			q, k, v, gate = self._combined_projection_with_lora(x)
		else:
			q, k, v, gate = self._combined_projection(x)

		transformer_patches = transformer_options.get("patches", {})
		extra_options = transformer_options.copy()

		q = rearrange(q, "B L (H D) -> B H L D", H=self.attention.heads)
		k = rearrange(k, "B L (H D) -> B H L D", H=self.attention.kvheads)
		v = rearrange(v, "B L (H D) -> B H L D", H=self.attention.kvheads)
		q, k = self.attention.qknorm(q, k)

		if "block_index" in transformer_options and "attn1_patch" in transformer_patches:
			for patch in transformer_patches["attn1_patch"]:
				out = patch(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra_options)
				q, k, v = out.get("q", q), out.get("k", k), out.get("v", v)
				freqs, mask = out.get("pe", freqs), out.get("attn_mask", mask)

		if freqs is not None:
			q, k = apply_rope(q, k, freqs)
		if self.attention.kvheads != self.attention.heads:
			repeat = self.attention.heads // self.attention.kvheads
			k = k.repeat_interleave(repeat, dim=1)
			v = v.repeat_interleave(repeat, dim=1)
		q_attention, k_attention, v_attention = (
			AttentionTensorContainer(q),
			AttentionTensorContainer(k),
			AttentionTensorContainer(v),
		)
		out = optimized_attention_masked(
			q_attention,
			k_attention,
			v_attention,
			self.attention.heads,
			mask=mask,
			skip_reshape=True,
			preferred_attention=self.attention.comfy_attention,
			transformer_options=transformer_options,
		)

		if "block_index" in transformer_options and "attn1_output_patch" in transformer_patches:
			for patch in transformer_patches["attn1_output_patch"]:
				out = patch(out, extra_options)

		return self.attention.wo(out * F.sigmoid(gate))


def _is_krea_qkvg_attention(module):
	if module.__class__.__name__ != "Attention":
		return False
	if module.__class__.__module__ != "comfy.ldm.krea2.model":
		return False
	if (getattr(module, "heads", None), getattr(module, "kvheads", None), getattr(module, "headdim", None)) != _KREA_HEADS:
		return False
	modules = tuple(getattr(module, name, None) for name in ("wq", "wk", "wv", "gate"))
	if not all(module is not None and hasattr(module, "in_features") and hasattr(module, "out_features") for module in modules):
		return False
	if any(module.in_features != _KREA_FEATURES for module in modules):
		return False
	if tuple(module.out_features for module in modules) != _KREA_OUTPUT_WIDTHS:
		return False
	return not any(getattr(module, "bias", None) is not None for module in modules)


def _prepare_groups(module, args, kwargs):
	x = args[0] if args else kwargs.get("x")
	if not torch.is_tensor(x) or x.ndim < 2 or torch.is_grad_enabled():
		return
	for group in getattr(module, _GROUPS_ATTRIBUTE, ()):
		group.prepare(x.device)


def _install_on_model_load(model_patcher, *_args, **_kwargs):
	diffusion_model = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
	install_static_qkvg_groups(diffusion_model)


def register_static_qkvg_install(model_patcher):
	diffusion_model = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
	installed = install_static_qkvg_groups(diffusion_model)
	add_callback = getattr(model_patcher, "add_callback_with_key", None)
	if not callable(add_callback):
		return installed
	get_callbacks = getattr(model_patcher, "get_callbacks", None)
	if callable(get_callbacks) and get_callbacks(CallbacksMP.ON_LOAD, _INSTALL_CALLBACK_KEY):
		return installed
	add_callback(CallbacksMP.ON_LOAD, _INSTALL_CALLBACK_KEY, _install_on_model_load)
	return installed


def install_static_qkvg_groups(diffusion_model):
	if os.environ.get(_DISABLE_ENV, "1") == "0":
		return 0
	if diffusion_model is None:
		return 0

	groups = getattr(diffusion_model, _GROUPS_ATTRIBUTE, None)
	if groups is None:
		groups = []
		setattr(diffusion_model, _GROUPS_ATTRIBUTE, groups)

	installed = 0
	for module in diffusion_model.modules():
		if not _is_krea_qkvg_attention(module):
			continue
		group = getattr(module, _COMBINED_ATTRIBUTE, None)
		if group is None:
			candidate = StaticCombinedKreaAttention(module)
			if not candidate._can_combine(require_resident=False):
				continue
			group = candidate
			setattr(module, _COMBINED_ATTRIBUTE, group)
			module.forward = group.forward
			installed += 1
		if group not in groups:
			groups.append(group)

	if groups and not getattr(diffusion_model, _PRE_HOOK_ATTRIBUTE, None):
		handle = diffusion_model.register_forward_pre_hook(_prepare_groups, with_kwargs=True)
		setattr(diffusion_model, _PRE_HOOK_ATTRIBUTE, handle)
	if installed:
		logging.info(
			"Quantization Toolkit: enabled static Krea-2 Q/K/V/gate projection fusion "
			f"for {installed} attention block(s)."
		)
	return installed
