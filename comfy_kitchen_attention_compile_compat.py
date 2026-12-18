"""Temporary torch.compile boundary for comfy-kitchen prequantized INT8 attention.

ComfyUI's low-memory INT8 attention path calls ``prequantize_int8_attention`` and
``int8_attention_from_prequantized`` as two Python functions. Both functions read
``torch.cuda.current_stream(...).cuda_stream`` directly. TorchDynamo 2.11 traces
that lookup as ``torch.Stream``, which does not expose ``cuda_stream``, so a
compiled transformer block fails with::

    AttributeError: 'torch.Stream' object has no attribute 'cuda_stream'

The native INT8 attention kernels are opaque to TorchDynamo anyway, so the Toolkit
marks the two Python entrypoints as graph breaks. Both calls execute eagerly,
their Q/K/V handoff remains intact, and the surrounding transformer block still
compiles.

Retirement path:
1. comfy-kitchen exposes the prequantized attention pair through compiler-safe
   custom operators with FakeTensor implementations, or stops reading the stream
   handle directly.
2. This module sees that neither public entrypoint directly reads
   ``cuda_stream`` and skips installation automatically.
3. The module and the lazy-compile warning path can then be removed.

Evidence basis: ComfyUI commit c4af008f7, comfy-kitchen 0.2.44, and
torch 2.11.0+cu130 on Windows with an RTX 3090. An unshimmed isolated compile
fails at ``comfy_kitchen/sage_attention.py`` while the eager call succeeds; after
installation, the same compiled call matches eager output exactly.
"""

import ast
import importlib
import inspect
import logging
import textwrap

import torch


_SHIM_REVISION = 1
_TORCH_STATE_ATTRIBUTE = "_comfyui_quantization_toolkit_comfy_kitchen_attention_compile_compat"
_TARGET_FUNCTION_NAMES = (
	"prequantize_int8_attention",
	"int8_attention_from_prequantized",
)
STATUS_INSTALLED = "installed"
STATUS_NOT_NEEDED = "not_needed"
STATUS_UNAVAILABLE = "unavailable"

try:
	_compile_disable = torch.compiler.disable
except AttributeError:
	_compile_disable = getattr(torch._dynamo, "disable", None)


def _get_comfy_kitchen_module():
	return importlib.import_module("comfy_kitchen")


def _uses_direct_cuda_stream_handle(function):
	source = textwrap.dedent(inspect.getsource(function))
	tree = ast.parse(source)
	return any(
		isinstance(node, ast.Attribute) and node.attr == "cuda_stream"
		for node in ast.walk(tree)
	)


def _record_state(status, functions=(), error=None):
	setattr(
		torch,
		_TORCH_STATE_ATTRIBUTE,
		{
			"revision": _SHIM_REVISION,
			"status": status,
			"functions": tuple(functions),
			"error": error,
		},
	)
	return status


def _get_state():
	state = getattr(torch, _TORCH_STATE_ATTRIBUTE, None)
	if isinstance(state, dict) and state.get("revision") == _SHIM_REVISION:
		return state
	return None


def get_install_error():
	state = _get_state()
	if state is None:
		return "The comfy-kitchen prequantized attention compile shim has not been installed."
	return state.get("error")


def is_installed():
	state = _get_state()
	return bool(state is not None and state.get("status") == STATUS_INSTALLED)


def install():
	"""Mark buggy comfy-kitchen prequantized attention calls as Dynamo graph breaks."""
	state = _get_state()
	if state is not None:
		return state["status"]

	try:
		comfy_kitchen = _get_comfy_kitchen_module()
	except ModuleNotFoundError as exception:
		if exception.name == "comfy_kitchen":
			return _record_state(STATUS_NOT_NEEDED)
		return _record_state(
			STATUS_UNAVAILABLE,
			error=f"Could not import comfy_kitchen: {type(exception).__name__}: {exception}",
		)
	except Exception as exception:
		return _record_state(
			STATUS_UNAVAILABLE,
			error=f"Could not import comfy_kitchen: {type(exception).__name__}: {exception}",
		)

	targets = {}
	for function_name in _TARGET_FUNCTION_NAMES:
		function = getattr(comfy_kitchen, function_name, None)
		if not callable(function):
			continue
		if getattr(function, "_torchdynamo_disable", False):
			continue
		try:
			uses_direct_stream_handle = _uses_direct_cuda_stream_handle(function)
		except Exception as exception:
			return _record_state(
				STATUS_UNAVAILABLE,
				error=(
					f"Could not inspect comfy_kitchen.{function_name} for direct CUDA stream access: "
					f"{type(exception).__name__}: {exception}"
				),
			)
		if uses_direct_stream_handle:
			targets[function_name] = function

	if not targets:
		logging.info(
			"torch.compile compatibility boundary skipped for comfy-kitchen prequantized INT8 attention: "
			"the installed entrypoints are already compiler-safe."
		)
		return _record_state(STATUS_NOT_NEEDED)
	if _compile_disable is None:
		return _record_state(
			STATUS_UNAVAILABLE,
			error="torch.compiler.disable or torch._dynamo.disable is unavailable.",
		)

	originals = {}
	installed_names = []
	try:
		for function_name, function in targets.items():
			originals[function_name] = function
			setattr(comfy_kitchen, function_name, _compile_disable(function))
			installed_names.append(function_name)
	except Exception as exception:
		for function_name, function in originals.items():
			setattr(comfy_kitchen, function_name, function)
		return _record_state(
			STATUS_UNAVAILABLE,
			error=f"Could not install the graph break: {type(exception).__name__}: {exception}",
		)

	logging.info(
		"torch.compile compatibility boundary installed for comfy-kitchen prequantized INT8 attention: "
		f"{', '.join(installed_names)}."
	)
	return _record_state(STATUS_INSTALLED, functions=installed_names)
