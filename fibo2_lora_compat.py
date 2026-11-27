"""Compatibility loading for fused Fibo 2.0 LoRAs.

ComfyUI currently exposes Fibo 2.0 attention and feed-forward weights under a
mix of fused and split names depending on the model variant. This module
adapts common PEFT LoRA names to the loaded module layout and rejects patches
whose tensor dimensions cannot match the selected checkpoint.

Retirement: remove this compatibility layer once upstream ComfyUI maps fused
Fibo 2.0 LoRA keys to every supported module layout itself. A search for
``Fibo2`` in ``comfy/lora.py`` is the quick check.
"""

import logging

import comfy.lora
import torch

try:
	from comfy.weight_adapter.lora import LoRAAdapter
	_LORA_ADAPTER_AVAILABLE = True
except Exception:
	LoRAAdapter = None
	_LORA_ADAPTER_AVAILABLE = False


_SPLIT_TARGETS = (
	(".attention.qkv", ("to_q", "to_k", "to_v")),
	(".cross_attention.to_kv", ("to_k", "to_v")),
	(".self_attention.to_kv", ("to_k", "to_v")),
	(".feed_forward.w13", ("w1", "w3")),
	(".ffn.w13", ("w1", "w3")),
)
_LORA_PAIRS = (
	(".lora_A.weight", ".lora_B.weight"),
	(".lora_down.weight", ".lora_up.weight"),
)
_DIRECT_OUTPUT_SUFFIXES = (
	".attention.out",
	".cross_attention.to_out",
	".self_attention.to_out",
)


def _resolved_targets(key_map):
	return {
		target
		for target in (
			_resolved_weight_target(value)
			for value in key_map.values()
		)
		if target is not None
	}


def _is_fibo2_model(model_patcher, key_map=None):
	model = getattr(model_patcher, "model", None)
	model_type = getattr(model, "model_type", None)
	model_type_name = str(getattr(model_type, "name", model_type or ""))
	if model_type_name.rsplit(".", 1)[-1].upper() == "FIBO2":
		return True
	if not isinstance(key_map, dict):
		return False

	targets = _resolved_targets(key_map)
	return (
		any(".perceiver." in target for target in targets)
		and any(".noise_refiner." in target for target in targets)
		and any(".attention." in target for target in targets)
	)


def _resolved_weight_target(value):
	if isinstance(value, tuple):
		return value[0] if value else None
	return value


def _find_lora_pair(lora, base):
	for down_suffix, up_suffix in _LORA_PAIRS:
		down_name = base + down_suffix
		up_name = base + up_suffix
		if down_name in lora and up_name in lora:
			alpha_name = base + ".alpha"
			return down_name, up_name, alpha_name if alpha_name in lora else None
	return None


def _map_direct_output(base, key_map, resolved_targets):
	if base.endswith(_DIRECT_OUTPUT_SUFFIXES):
		module_prefix = base.rsplit(".", 1)[0]
		module_name = base.rsplit(".", 1)[1]
	else:
		return False

	if module_name == "out":
		candidates = (
			f"{module_prefix}.to_out.weight",
			f"{module_prefix}.to_out.0.weight",
		)
	else:
		candidates = (
			f"{base}.0.weight",
			f"{base}.weight",
		)

	for target in candidates:
		if target in resolved_targets:
			key_map[base] = target
			return True
	return False


def _split_targets(base):
	for suffix, parts in _SPLIT_TARGETS:
		if base.endswith(suffix):
			prefix = base.rsplit(".", 1)[0]
			return tuple(f"{prefix}.{part}.weight" for part in parts), parts
	return None


def _prepare_split_lora(lora, base, target_parts):
	pair = _find_lora_pair(lora, base)
	if pair is None:
		return False
	if base + ".dora_scale" in lora or base + ".reshape_weight" in lora:
		return False

	down_name, up_name, alpha_name = pair
	down_weight = lora[down_name]
	up_weight = lora[up_name]
	if not isinstance(down_weight, torch.Tensor) or not isinstance(up_weight, torch.Tensor):
		return False
	if up_weight.ndim != 2 or up_weight.shape[0] % len(target_parts) != 0:
		return False

	split_up = torch.chunk(up_weight, len(target_parts), dim=0)
	for part, up_part in zip(target_parts, split_up):
		alias = f"{base}.__quantization_toolkit_{part}"
		lora[alias + ".lora_A.weight"] = down_weight
		lora[alias + ".lora_B.weight"] = up_part
		if alpha_name is not None:
			lora[alias + ".alpha"] = lora[alpha_name]

	del lora[down_name]
	del lora[up_name]
	if alpha_name is not None:
		del lora[alpha_name]
	return True


def prepare_fibo2_lora(model_patcher, lora, key_map):
	"""Rewrite fused Fibo 2.0 LoRA entries for the loaded module layout."""
	if not _is_fibo2_model(model_patcher, key_map):
		return 0, 0

	resolved_targets = _resolved_targets(key_map)
	mapped_count = 0
	split_count = 0

	lora_bases = set()
	for key in lora:
		for down_suffix, _up_suffix in _LORA_PAIRS:
			if key.endswith(down_suffix):
				lora_bases.add(key[:-len(down_suffix)])
				break

	for base in sorted(lora_bases):
		if base in key_map:
			continue

		if _map_direct_output(base, key_map, resolved_targets):
			mapped_count += 1
			continue

		split_targets = _split_targets(base)
		if split_targets is None:
			continue

		target_weight_keys, target_parts = split_targets
		if not all(target in resolved_targets for target in target_weight_keys):
			continue
		if not _prepare_split_lora(lora, base, target_parts):
			continue

		for target_part, target_weight_key in zip(target_parts, target_weight_keys):
			key_map[f"{base}.__quantization_toolkit_{target_part}"] = target_weight_key
		split_count += 1

	if mapped_count or split_count:
		logging.info(
			"Quantization Toolkit Fibo 2 LoRA compatibility: mapped %d output entries and split %d fused entries.",
			mapped_count,
			split_count,
		)
	return mapped_count, split_count


def _module_dimensions(module):
	in_features = getattr(module, "in_features", None)
	out_features = getattr(module, "out_features", None)
	if isinstance(in_features, int) and isinstance(out_features, int):
		return out_features, in_features

	weight = getattr(module, "weight", None)
	params = getattr(weight, "_params", None)
	orig_shape = getattr(params, "orig_shape", None)
	if orig_shape is not None and len(orig_shape) >= 2:
		return int(orig_shape[-2]), int(orig_shape[-1])
	if isinstance(weight, torch.Tensor) and weight.ndim >= 2:
		return int(weight.shape[-2]), int(weight.shape[-1])
	return None


def _adapter_dimensions(adapter):
	if not _LORA_ADAPTER_AVAILABLE or not isinstance(adapter, LoRAAdapter):
		return None
	weights = getattr(adapter, "weights", None)
	if not isinstance(weights, (tuple, list)) or len(weights) < 6:
		return None
	up_weight, down_weight = weights[:2]
	if not isinstance(up_weight, torch.Tensor) or not isinstance(down_weight, torch.Tensor):
		return None
	if up_weight.ndim != 2 or down_weight.ndim != 2 or weights[3] is not None:
		return None
	if weights[4] is not None or weights[5] is not None:
		return None
	return int(up_weight.shape[0]), int(down_weight.shape[1])


def _display_key(key):
	return key[0] if isinstance(key, tuple) else key


def filter_incompatible_fibo2_patches(model_patcher, patch_dict, module_cache, key_map=None, is_fibo2=None):
	"""Drop Fibo 2.0 LoRA patches whose input or output width is incompatible."""
	if is_fibo2 is None:
		is_fibo2 = _is_fibo2_model(model_patcher, key_map)
	if not is_fibo2:
		return patch_dict

	from .int8_lora_patching import _resolve_target_module_cached

	filtered = {}
	skipped = []
	for key, adapter in patch_dict.items():
		adapter_dimensions = _adapter_dimensions(adapter)
		if adapter_dimensions is None:
			filtered[key] = adapter
			continue

		try:
			target_module = _resolve_target_module_cached(model_patcher, key, module_cache)
		except Exception:
			filtered[key] = adapter
			continue

		target_dimensions = _module_dimensions(target_module)
		if target_dimensions is None or target_dimensions == adapter_dimensions:
			filtered[key] = adapter
			continue

		skipped.append((_display_key(key), adapter_dimensions, target_dimensions))

	if skipped:
		examples = ", ".join(
			f"{key} LoRA={lora_dims} target={target_dims}"
			for key, lora_dims, target_dims in skipped[:4]
		)
		logging.warning(
			"Quantization Toolkit Fibo 2 LoRA compatibility: skipped %d incompatible patches. "
			"Examples: %s. The LoRA likely targets a different Fibo variant or module layout.",
			len(skipped),
			examples,
		)
	return filtered


def load_compatible_lora(model_patcher, lora, key_map, log_missing=True, module_cache=None):
	"""Load a LoRA with Fibo 2.0 layout adaptation and shape validation."""
	prepare_fibo2_lora(model_patcher, lora, key_map)
	patch_dict = comfy.lora.load_lora(lora, key_map, log_missing=log_missing)
	return filter_incompatible_fibo2_patches(
		model_patcher,
		patch_dict,
		{} if module_cache is None else module_cache,
		key_map=key_map,
	)
