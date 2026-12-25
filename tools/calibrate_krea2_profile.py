"""Derive a Krea-2 mixed-bit profile from local activations and BF16 weights.

The script captures a bounded sample of each Krea-2 block linear's input while
running the BF16 model through ComfyUI's normal sampler, then measures each
candidate weight format's relative output error against the BF16 reference.
A greedy allocation chooses W8/W6/W5/W4A8 under a requested block-weight budget.
"""

import argparse
import gc
import importlib
import importlib.metadata
import json
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F


BLOCK_LAYER_PATTERN = re.compile(
	r"^blocks\.\d+\.(?:attn\.(?:wq|wk|wv|gate|wo)|mlp\.(?:gate|up|down))$"
)
CANDIDATES = (
	(8, None),
	(6, 64),
	(5, 64),
	(4, 32),
)
METRICS_SCHEMA_VERSION = 1


def _parse_args():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--comfy-root", default=os.environ.get("COMFYUI_ROOT", ""))
	parser.add_argument("--model", help="Krea-2 BF16 safetensors checkpoint.")
	parser.add_argument("--text-encoder", help="Qwen3-VL-4B text encoder safetensors checkpoint.")
	parser.add_argument("--prompt", action="append", default=[], help="Representative prompt; repeat for multiple prompts.")
	parser.add_argument("--metrics-input", help="Existing metrics JSON; skips model calibration.")
	parser.add_argument("--metrics-output", help="Where to write per-layer measurements.")
	parser.add_argument("--output", required=True, help="Profile JSON output path.")
	parser.add_argument("--profile-name", default="krea2_balanced")
	parser.add_argument("--width", type=int, default=704)
	parser.add_argument("--height", type=int, default=1024)
	parser.add_argument("--steps", type=int, default=8)
	parser.add_argument("--seed", type=int, default=101)
	parser.add_argument("--rows-per-step", type=int, default=32)
	parser.add_argument("--max-rows", type=int, default=256)
	parser.add_argument("--target-ratio", type=float, default=0.74, help="Target block-weight bytes as a fraction of ConvRot W8.")
	parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	return parser.parse_args()


def _configure_comfy_root(comfy_root):
	root = Path(comfy_root).expanduser().resolve() if comfy_root else Path(__file__).resolve().parents[3]
	if not (root / "comfy" / "sd.py").is_file():
		raise RuntimeError(
			"ComfyUI root was not found. Pass --comfy-root or set COMFYUI_ROOT "
			"to the directory containing comfy/sd.py."
		)
	sys.path.insert(0, str(root))
	return root


def _capture_block_activations(model_patcher, positive_conditions, args, comfy):
	diffusion_model = getattr(model_patcher.model, "diffusion_model", None)
	if diffusion_model is None:
		raise RuntimeError("The diffusion checkpoint did not produce a Krea-2 diffusion_model.")

	samples = {}
	row_counts = {}
	handles = []
	captured_steps = 0
	evaluation_count = max(1, len(positive_conditions) * max(1, args.steps))
	rows_per_evaluation = max(1, args.max_rows // evaluation_count)

	def make_hook(name):
		def hook(module, hook_args):
			nonlocal captured_steps
			if not hook_args or not torch.is_tensor(hook_args[0]):
				return
			x = hook_args[0]
			flat = x.reshape(-1, x.shape[-1])
			remaining = args.max_rows - row_counts.get(name, 0)
			if remaining <= 0:
				return
			rows = min(flat.shape[0], args.rows_per_step, rows_per_evaluation, remaining)
			if flat.shape[0] > rows:
				indices = torch.linspace(0, flat.shape[0] - 1, rows, device=flat.device).long()
				sampled = flat.index_select(0, indices)
			else:
				sampled = flat[:rows]
			samples.setdefault(name, []).append(sampled.detach().to("cpu", dtype=torch.bfloat16))
			row_counts[name] = row_counts.get(name, 0) + rows
		return hook

	for name, module in diffusion_model.named_modules():
		if not BLOCK_LAYER_PATTERN.match(name):
			continue
		in_features = getattr(module, "in_features", None)
		out_features = getattr(module, "out_features", None)
		if not isinstance(in_features, int) or in_features <= 0 or in_features % 256 != 0:
			continue
		if not isinstance(out_features, int) or out_features <= 1:
			continue
		handles.append(module.register_forward_pre_hook(make_hook(name)))

	latent = torch.zeros(
		[1, 4, args.height // 8, args.width // 8],
		device=comfy.model_management.intermediate_device(),
		dtype=comfy.model_management.intermediate_dtype(),
	)
	latent = comfy.sample.fix_empty_latent_channels(model_patcher, latent, 8)
	try:
		with torch.inference_mode():
			for index, positive in enumerate(positive_conditions):
				print(
					f"capturing prompt {index + 1}/{len(positive_conditions)}",
					flush=True,
				)
				noise = comfy.sample.prepare_noise(latent, args.seed + index)
				comfy.sample.sample(
					model_patcher,
					noise,
					args.steps,
					1.0,
					"euler",
					"simple",
					positive,
					positive,
					latent,
					denoise=1.0,
					callback=None,
					disable_pbar=True,
					seed=args.seed + index,
				)
				captured_steps += args.steps
	finally:
		for handle in handles:
			handle.remove()

	return {
		name: torch.cat(chunks, dim=0)
		for name, chunks in samples.items()
	}, captured_steps


def _quantized_tensor_bytes(q_weight):
	total = q_weight._qdata.nbytes
	for field in q_weight._params._tensor_fields():
		value = getattr(q_weight._params, field, None)
		if isinstance(value, torch.Tensor):
			total += value.nbytes
	return int(total)


def _quantized_weight(weight, bits, group_size, quant):
	if bits == 8:
		q_weight = quant.QuantizedTensor.from_float(
			weight.to(dtype=torch.bfloat16),
			"TensorWiseINT8Layout",
			per_channel=True,
			convrot=True,
			convrot_groupsize=256,
		)
	else:
		q_weight = quant.quantize_native_grouped_int8(
			weight.to(dtype=torch.bfloat16),
			bits=bits,
			group_size=group_size,
			convrot_groupsize=256,
		)
	return q_weight, _quantized_tensor_bytes(q_weight)


def _load_weight(handle, available_keys, layer_name):
	for key in (
		layer_name + ".weight",
		"diffusion_model." + layer_name + ".weight",
		"model.diffusion_model." + layer_name + ".weight",
	):
		if key in available_keys:
			return handle.get_tensor(key)
	raise KeyError(f"No safetensors weight found for captured layer {layer_name!r}")


def _measure_layers(model_path, samples, args, quant):
	from safetensors import safe_open

	device = torch.device(args.device)
	metrics = {}
	with safe_open(str(model_path), framework="pt", device="cpu") as handle:
		available_keys = set(handle.keys())
		for index, (layer_name, activation) in enumerate(sorted(samples.items()), start=1):
			weight = _load_weight(handle, available_keys, layer_name).to(device=device, dtype=torch.bfloat16)
			x = activation.to(device=device, dtype=torch.bfloat16)
			weight_reference = weight.to(dtype=torch.float32)
			with torch.inference_mode():
				reference = F.linear(x.to(dtype=torch.float32), weight_reference)
				denominator = reference.square().mean().clamp_min(1e-12).sqrt()
				layer_metrics = {
					"shape": [int(weight.shape[0]), int(weight.shape[1])],
					"samples": int(activation.shape[0]),
					"candidates": {},
				}
				for bits, group_size in CANDIDATES:
					q_weight, storage_bytes = _quantized_weight(weight, bits, group_size, quant)
					actual = F.linear(x, q_weight).to(dtype=torch.float32)
					relative_rms = float(((actual - reference).square().mean().sqrt() / denominator).item())
					layer_metrics["candidates"][str(bits)] = {
						"bits": bits,
						"group_size": group_size,
						"relative_rms": relative_rms,
						"storage_bytes": storage_bytes,
					}
					del q_weight, actual
			metrics[layer_name] = layer_metrics
			del weight, weight_reference, x, reference
			if index % 16 == 0 and torch.cuda.is_available():
				torch.cuda.empty_cache()
				print(f"measured {index}/{len(samples)} layers", flush=True)
	return metrics


def _allocate(metrics, target_ratio):
	layers = {}
	total_bytes = 0
	for name, layer in metrics.items():
		candidates = layer["candidates"]
		best = candidates["8"]
		layers[name] = {"rank": 0, "bits": 8}
		total_bytes += int(best["storage_bytes"])

	target_bytes = int(total_bytes * target_ratio)
	current_bytes = total_bytes
	while current_bytes > target_bytes:
		best_move = None
		for name, state in layers.items():
			candidates = metrics[name]["candidates"]
			current = candidates[str(state["bits"])]
			next_index = state["rank"] + 1
			if next_index >= len(CANDIDATES):
				continue
			next_bits = CANDIDATES[next_index][0]
			next_spec = candidates[str(next_bits)]
			saved = int(current["storage_bytes"]) - int(next_spec["storage_bytes"])
			if saved <= 0:
				continue
			delta_error = max(0.0, float(next_spec["relative_rms"]) - float(current["relative_rms"]))
			score = delta_error / saved
			move = (score, delta_error, name, next_index, next_bits, saved)
			if best_move is None or move < best_move:
				best_move = move
		if best_move is None:
			break
		_ratio, _delta, name, next_index, next_bits, saved = best_move
		layers[name] = {"rank": next_index, "bits": next_bits}
		current_bytes -= saved

	profile_layers = {}
	for name, state in sorted(layers.items()):
		bits = state["bits"]
		spec = {"bits": bits}
		if bits != 8:
			spec["group_size"] = metrics[name]["candidates"][str(bits)]["group_size"]
		profile_layers[name] = spec
	return profile_layers, total_bytes, current_bytes


def _build_run_context(args):
	return {
		"schema": METRICS_SCHEMA_VERSION,
		"model": Path(args.model).name,
		"width": args.width,
		"height": args.height,
		"steps": args.steps,
		"seed": args.seed,
		"prompts": len(args.prompt),
		"prompt_texts": list(args.prompt),
		"max_rows_per_layer": args.max_rows,
		**_environment_context(),
	}


def _environment_context():
	context = {"torch_version": torch.__version__}
	try:
		context["comfy_kitchen_version"] = importlib.metadata.version("comfy-kitchen")
	except importlib.metadata.PackageNotFoundError:
		pass
	if torch.cuda.is_available():
		context["cuda_device"] = torch.cuda.get_device_name(0)
	return context


def _read_metrics(path):
	payload = json.loads(Path(path).read_text(encoding="utf-8"))
	if not isinstance(payload, dict) or not isinstance(payload.get("layers"), dict) or not payload["layers"]:
		raise ValueError(f"Metrics file {path} does not contain a non-empty 'layers' object.")
	if int(payload.get("schema", METRICS_SCHEMA_VERSION)) != METRICS_SCHEMA_VERSION:
		raise ValueError(f"Unsupported metrics schema {payload.get('schema')!r} in {path}.")
	return payload


def _context_from_metrics(payload, args):
	prompt_texts = payload.get("prompt_texts") or list(args.prompt)
	return {
		"schema": METRICS_SCHEMA_VERSION,
		"model": payload.get("model", "unknown"),
		"width": int(payload.get("width", args.width)),
		"height": int(payload.get("height", args.height)),
		"steps": int(payload.get("steps", args.steps)),
		"seed": int(payload.get("seed", args.seed)),
		"prompts": int(payload.get("prompts", len(prompt_texts))),
		"prompt_texts": list(prompt_texts),
		"max_rows_per_layer": int(payload.get("max_rows_per_layer", args.max_rows)),
		"torch_version": payload.get("torch_version", torch.__version__),
		"comfy_kitchen_version": payload.get(
			"comfy_kitchen_version",
			_environment_context().get("comfy_kitchen_version"),
		),
		"cuda_device": payload.get(
			"cuda_device",
			torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
		),
	}


def _write_metrics(path, metrics, context):
	payload = {
		**context,
		"layers": metrics,
	}
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _projected_error_summary(metrics, layers):
	values = sorted(
		float(metrics[name]["candidates"][str(spec["bits"])]["relative_rms"])
		for name, spec in layers.items()
	)
	p95_index = max(0, min(len(values) - 1, int(0.95 * len(values) + 0.999999) - 1))
	return {
		"mean_relative_rms": statistics.mean(values),
		"median_relative_rms": statistics.median(values),
		"p95_relative_rms": values[p95_index],
		"max_relative_rms": values[-1],
	}


def _build_profile(metrics, args, layers, w8_bytes, selected_bytes, context):
	counts = Counter(spec["bits"] for spec in layers.values())
	return {
		"schema": METRICS_SCHEMA_VERSION,
		"name": args.profile_name,
		"model_type": "krea2",
		"description": (
			"Calibration-derived Krea-2 block profile. Candidate formats were measured "
			"against the BF16 checkpoint using captured block inputs and exact storage sizes."
		),
		"target_block_bytes": int(w8_bytes * args.target_ratio),
		"projected_block_bytes": int(selected_bytes),
		"layer_counts": {
			f"w{bits}a8": int(counts.get(bits, 0))
			for bits in (8, 6, 5, 4)
		},
		"projected_relative_rms": _projected_error_summary(metrics, layers),
		"calibration": {
			"method": "captured-activation output RMS error with greedy byte allocation",
			"model": context["model"],
			"resolution": [context["width"], context["height"]],
			"steps": context["steps"],
			"seed": context["seed"],
			"prompts": context["prompts"],
			"prompt_texts": context.get("prompt_texts", []),
			"max_rows_per_layer": context["max_rows_per_layer"],
			"target_ratio": args.target_ratio,
			"torch_version": context.get("torch_version"),
			"comfy_kitchen_version": context.get("comfy_kitchen_version"),
			"cuda_device": context.get("cuda_device"),
		},
		"layers": layers,
	}


def main():
	args = _parse_args()
	if not args.model and not args.metrics_input:
		raise RuntimeError("--model is required unless --metrics-input is used.")

	if args.metrics_input:
		payload = _read_metrics(args.metrics_input)
		metrics = payload["layers"]
		context = _context_from_metrics(payload, args)
	else:
		if not args.text_encoder or not args.prompt:
			raise RuntimeError("--text-encoder and at least one --prompt are required unless --metrics-input is used.")
		_configure_comfy_root(args.comfy_root)
		import comfy.sample
		import comfy.sd
		import comfy.model_management
		toolkit_root = Path(__file__).resolve().parents[1]
		sys.path.insert(0, str(toolkit_root.parent))
		quant = importlib.import_module(f"{toolkit_root.name}.int8_quant")
		clip = comfy.sd.load_clip(
			ckpt_paths=[args.text_encoder],
			embedding_directory=[],
			clip_type=comfy.sd.CLIPType.KREA2,
		)
		try:
			with torch.inference_mode():
				conditions = [
					clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
					for prompt in args.prompt
				]
		finally:
			del clip
			comfy.model_management.unload_all_models()
			gc.collect()
			if torch.cuda.is_available():
				torch.cuda.empty_cache()

		model_patcher = comfy.sd.load_diffusion_model(
			args.model,
			model_options={"dtype": torch.bfloat16},
		)
		samples, captured_steps = _capture_block_activations(model_patcher, conditions, args, comfy)
		del model_patcher, conditions
		comfy.model_management.unload_all_models()
		gc.collect()
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		print(f"captured {len(samples)} layers across {captured_steps} model evaluation(s)", flush=True)
		metrics = _measure_layers(args.model, samples, args, quant)
		context = _build_run_context(args)

	layers, w8_bytes, selected_bytes = _allocate(metrics, args.target_ratio)
	profile = _build_profile(metrics, args, layers, w8_bytes, selected_bytes, context)
	output_path = Path(args.output)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	output_path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
	metrics_path = Path(args.metrics_output) if args.metrics_output else output_path.with_suffix(".metrics.json")
	_write_metrics(metrics_path, metrics, context)
	print(
		f"wrote {output_path} ({profile['layer_counts']}, "
		f"{profile['projected_block_bytes'] / (1024 ** 3):.3f} GiB block weights, "
		f"mean relative RMS {profile['projected_relative_rms']['mean_relative_rms']:.5f})",
		flush=True,
	)


if __name__ == "__main__":
	main()
