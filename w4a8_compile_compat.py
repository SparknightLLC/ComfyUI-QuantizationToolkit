"""Temporary torch.compile compatibility boundary for comfy-kitchen W4A8/W5A8/W6A8.

The Toolkit's own Linear modules call this module directly while Dynamo traces.
Native ``.comfy_quant`` checkpoints instead load through ComfyUI's
``MixedPrecisionOps`` and ``F.linear``, whose ``AsymW4A8Int8Layout`` dispatch
enters comfy-kitchen's Python CUDA backend inside Dynamo's FakeTensor pass.
That backend reads ``torch.cuda.current_stream(...).cuda_stream``, which fails on
Torch 2.11's traced ``torch.Stream`` object. ``install`` replaces the native
linear/mm/addmm layout handlers for fake-tensor tracing only and routes those
operations through the same opaque Toolkit custom operator.

Retirement path:
1. Upstream registers ``comfy_kitchen::w4a8_int8_linear`` with a FakeTensor
   implementation.
2. ``get_compile_support_source`` detects that operator and the Toolkit routes
   grouped W4A8/W5A8/W6A8 through the regular ``F.linear`` layout dispatch again.
3. This module and the corresponding fallback warning can then be removed.
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import is_fake as _is_fake_tensor


_UPSTREAM_OP_NAME = "comfy_kitchen::w4a8_int8_linear"
_TOOLKIT_OP_NAME = "comfyui_quantization_toolkit::w4a8_int8_linear"
_TORCH_STATE_ATTRIBUTE = "_comfyui_quantization_toolkit_w4a8_compile_compat"
_DISPATCH_STATE_ATTRIBUTE = "_comfyui_quantization_toolkit_w4a8_dispatch_compat"
_SHIM_REVISION = 2
SUPPORT_SOURCE_UPSTREAM = "upstream"
SUPPORT_SOURCE_TOOLKIT = "toolkit_shim"
STATUS_INSTALLED = "installed"
STATUS_NOT_NEEDED = "not_needed"
STATUS_UNAVAILABLE = "unavailable"
_OUTPUT_DTYPES = {
	"bfloat16": torch.bfloat16,
	"float16": torch.float16,
	"float32": torch.float32,
}

try:
	_torch_is_compiling = torch.compiler.is_compiling
except Exception:
	try:
		_torch_is_compiling = torch._dynamo.is_compiling
	except Exception:
		def _torch_is_compiling():
			return False


def _get_registered_op(namespace, name):
	try:
		return getattr(getattr(torch.ops, namespace), name)
	except AttributeError:
		return None


def _has_fake_kernel(operator_name):
	try:
		return bool(torch._C._dispatch_has_kernel_for_dispatch_key(operator_name, "Meta"))
	except Exception:
		return False


def _get_upstream_compile_op():
	operator = _get_registered_op("comfy_kitchen", "w4a8_int8_linear")
	if operator is None or not _has_fake_kernel(_UPSTREAM_OP_NAME):
		return None
	return operator


def _load_upstream_python_linear():
	from comfy_kitchen.tensor.w4a8_int8 import w4a8_int8_linear

	return w4a8_int8_linear


def _load_upstream_dispatch_module():
	from comfy_kitchen.tensor import w4a8_int8

	return w4a8_int8


def _normalize_output_dtype_name(dtype):
	for name, candidate in _OUTPUT_DTYPES.items():
		if dtype == candidate:
			return name
	raise ValueError(f"W4A8 compile does not support output dtype {dtype}")


def _register_toolkit_op():
	existing_state = getattr(torch, _TORCH_STATE_ATTRIBUTE, None)
	if isinstance(existing_state, dict) and existing_state.get("operator") is not None:
		if existing_state.get("revision") != _SHIM_REVISION:
			return None, "A different Toolkit W4A8 compatibility shim revision is active; restart ComfyUI."
		return existing_state["operator"], existing_state.get("error")

	if _get_registered_op("comfyui_quantization_toolkit", "w4a8_int8_linear") is not None:
		return None, (
			f"{_TOOLKIT_OP_NAME} is already registered without the Toolkit compatibility state; "
			"restart ComfyUI to restore a known operator registration."
		)

	try:
		upstream_python_linear = _load_upstream_python_linear()

		@torch.library.custom_op(_TOOLKIT_OP_NAME, mutates_args=())
		def toolkit_w4a8_int8_linear(
			x: torch.Tensor,
			qweight: torch.Tensor,
			s_rel: torch.Tensor,
			s_channel: torch.Tensor,
			codebook: Optional[torch.Tensor],
			correction: Optional[torch.Tensor],
			bias: Optional[torch.Tensor],
			group_size: int,
			convrot_groupsize: int,
			output_dtype_name: str,
			mma_packed: bool = False,
			decode_lut: Optional[torch.Tensor] = None,
		) -> torch.Tensor:
			return upstream_python_linear(
				x,
				qweight,
				s_rel,
				s_channel,
				codebook=codebook,
				correction=correction,
				bias=bias,
				group_size=group_size,
				convrot_groupsize=convrot_groupsize,
				out_dtype=_OUTPUT_DTYPES[output_dtype_name],
				mma_packed=mma_packed,
				decode_lut=decode_lut,
			)

		@toolkit_w4a8_int8_linear.register_fake
		def toolkit_w4a8_int8_linear_fake(
			x,
			qweight,
			s_rel,
			s_channel,
			codebook,
			correction,
			bias,
			group_size,
			convrot_groupsize,
			output_dtype_name,
			mma_packed=False,
			decode_lut=None,
		):
			return x.new_empty(
				(*x.shape[:-1], qweight.shape[0]),
				dtype=_OUTPUT_DTYPES[output_dtype_name],
			)

		state = {
			"operator": toolkit_w4a8_int8_linear,
			"error": None,
			"revision": _SHIM_REVISION,
		}
		setattr(torch, _TORCH_STATE_ATTRIBUTE, state)
		return toolkit_w4a8_int8_linear, None
	except Exception as exception:
		error = f"{type(exception).__name__}: {exception}"
		logging.warning(f"W4A8 torch.compile compatibility shim is unavailable ({error}).")
		return None, error


if _get_upstream_compile_op() is None:
	_toolkit_op, _toolkit_op_error = _register_toolkit_op()
else:
	_toolkit_op, _toolkit_op_error = None, None


def _detect_compile_support_source():
	if _get_upstream_compile_op() is not None:
		return SUPPORT_SOURCE_UPSTREAM
	if _toolkit_op is not None and _has_fake_kernel(_TOOLKIT_OP_NAME):
		return SUPPORT_SOURCE_TOOLKIT
	return None


_compile_support_source = _detect_compile_support_source()


def get_compile_support_source():
	return _compile_support_source


def get_compile_support_error():
	if get_compile_support_source() is not None:
		return None
	return _toolkit_op_error or "No compiler-safe W4A8 operator with a FakeTensor implementation is available."


def is_compile_supported():
	return get_compile_support_source() is not None


def _get_dispatch_state():
	state = getattr(torch, _DISPATCH_STATE_ATTRIBUTE, None)
	if isinstance(state, dict) and state.get("revision") == _SHIM_REVISION:
		return state
	return None


def _record_dispatch_state(status, error=None):
	setattr(
		torch,
		_DISPATCH_STATE_ATTRIBUTE,
		{
			"status": status,
			"error": error,
			"revision": _SHIM_REVISION,
		},
	)
	return status


def get_install_error():
	state = _get_dispatch_state()
	if state is None:
		return "The comfy-kitchen grouped-linear compile shim has not been installed."
	return state.get("error")


def is_installed():
	state = _get_dispatch_state()
	return bool(state is not None and state.get("status") == STATUS_INSTALLED)


def _is_compiling():
	return bool(_torch_is_compiling())


def call_toolkit_w4a8_int8_linear(
	x,
	qweight,
	s_rel,
	s_channel,
	codebook,
	correction,
	bias,
	group_size,
	convrot_groupsize,
	output_dtype,
	mma_packed=False,
	decode_lut=None,
):
	if _toolkit_op is None:
		raise RuntimeError(get_compile_support_error())
	return _toolkit_op(
		x,
		qweight,
		s_rel,
		s_channel,
		codebook,
		correction,
		bias,
		int(group_size),
		int(convrot_groupsize),
		_normalize_output_dtype_name(output_dtype),
		bool(mma_packed),
		decode_lut,
	)


def native_w4a8_linear(x, weight, bias):
	"""Run W4A8 eagerly, or cross the opaque Toolkit op while Dynamo traces."""
	if get_compile_support_source() == SUPPORT_SOURCE_UPSTREAM or not _is_compiling():
		output = F.linear(x, weight, bias)
		return output if output.dtype == x.dtype else output.to(x.dtype)

	params = weight._params
	return call_toolkit_w4a8_int8_linear(
		x,
		weight._qdata,
		params.scale,
		params.s_channel,
		params.codebook,
		params.correction,
		bias,
		params.group_size,
		params.convrot_groupsize,
		x.dtype,
		mma_packed=params.mma_packed,
		decode_lut=params.decode_lut,
	)


def _should_proxy_grouped_layout(input_tensor, weight, *, transposed):
	if getattr(weight, "_layout_cls", None) != "AsymW4A8Int8Layout":
		return False
	if getattr(input_tensor, "_layout_cls", None) is not None:
		return False
	params = getattr(weight, "_params", None)
	if params is None or bool(params.transposed) != transposed:
		return False
	return _is_fake_tensor(input_tensor) or _is_compiling()


def _call_layout_grouped_linear(input_tensor, weight, bias, output_dtype):
	params = weight._params
	return call_toolkit_w4a8_int8_linear(
		input_tensor,
		weight._qdata,
		params.scale,
		params.s_channel,
		params.codebook,
		params.correction,
		bias,
		params.group_size,
		params.convrot_groupsize,
		output_dtype,
		mma_packed=params.mma_packed,
		decode_lut=params.decode_lut,
	)


def install():
	"""Route native fake-tensor grouped linear dispatch through the Toolkit op."""
	state = _get_dispatch_state()
	if state is not None:
		return state["status"]
	if get_compile_support_source() == SUPPORT_SOURCE_UPSTREAM:
		return _record_dispatch_state(STATUS_NOT_NEEDED)
	if _toolkit_op is None or not _has_fake_kernel(_TOOLKIT_OP_NAME):
		return _record_dispatch_state(STATUS_UNAVAILABLE, get_compile_support_error())

	try:
		dispatch_module = _load_upstream_dispatch_module()
		from comfy_kitchen.tensor import register_layout_op

		layout_cls = dispatch_module.AsymW4A8Int8Layout
		original_linear = dispatch_module._handle_w4a8int8_linear
		original_mm = dispatch_module._handle_w4a8int8_mm
		original_addmm = dispatch_module._handle_w4a8int8_addmm
	except Exception as exception:
		error = f"Could not load comfy-kitchen grouped layout dispatch: {type(exception).__name__}: {exception}"
		return _record_dispatch_state(STATUS_UNAVAILABLE, error)

	def compiler_safe_linear(qt, args, kwargs):
		input_tensor, weight = args[0], args[1]
		bias = args[2] if len(args) > 2 else None
		if _should_proxy_grouped_layout(input_tensor, weight, transposed=False):
			output_dtype = kwargs.get("out_dtype", weight._params.orig_dtype)
			return _call_layout_grouped_linear(input_tensor, weight, bias, output_dtype)
		return original_linear(qt, args, kwargs)

	def compiler_safe_mm(qt, args, kwargs):
		input_tensor, weight = args[0], args[1]
		if _should_proxy_grouped_layout(input_tensor, weight, transposed=True):
			return _call_layout_grouped_linear(
				input_tensor,
				weight,
				None,
				weight._params.orig_dtype,
			)
		return original_mm(qt, args, kwargs)

	def compiler_safe_addmm(qt, args, kwargs):
		bias, input_tensor, weight = args[0], args[1], args[2]
		scaled = kwargs.get("beta", 1) != 1 or kwargs.get("alpha", 1) != 1
		matrix_addend = isinstance(bias, torch.Tensor) and bias.dim() != 1
		if (
			not scaled
			and not matrix_addend
			and _should_proxy_grouped_layout(input_tensor, weight, transposed=True)
		):
			return _call_layout_grouped_linear(
				input_tensor,
				weight,
				bias,
				weight._params.orig_dtype,
			)
		return original_addmm(qt, args, kwargs)

	registrations = (
		(torch.ops.aten.linear.default, original_linear, compiler_safe_linear),
		(torch.ops.aten.mm.default, original_mm, compiler_safe_mm),
		(torch.ops.aten.addmm.default, original_addmm, compiler_safe_addmm),
	)
	installed = []
	try:
		for operator, original, handler in registrations:
			register_layout_op(operator, layout_cls)(handler)
			installed.append((operator, original))
	except Exception as exception:
		for operator, original in installed:
			register_layout_op(operator, layout_cls)(original)
		error = f"Could not install the grouped-linear compile boundary: {type(exception).__name__}: {exception}"
		return _record_dispatch_state(STATUS_UNAVAILABLE, error)

	logging.info(
		"torch.compile compatibility boundary installed for comfy-kitchen "
		"W4A8/W5A8/W6A8 grouped layout dispatch."
	)
	return _record_dispatch_state(STATUS_INSTALLED)
