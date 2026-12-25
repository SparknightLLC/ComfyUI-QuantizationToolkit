"""Sweep comfy-kitchen's fused CUTLASS INT8 tile configs on one GPU.

This benchmarks only the fused GEMM and dequant epilogue for representative
Krea-2 linear shapes. Activation quantization is shared by every tile config
and is therefore excluded.
"""

import argparse
import json
import random
import statistics
from pathlib import Path

import torch


OUT_DTYPE_CODE_BF16 = 2
CONFIGS = {
	0: "128x256x64, warp 64x64x64, stages 3",
	1: "128x128x64, warp 64x64x64, stages 4",
	2: "64x128x64, warp 32x64x64, stages 4",
	3: "64x256x64, warp 32x64x64, stages 3",
	4: "32x256x64, warp 32x64x64, stages 4",
	5: "32x128x64, warp 32x64x64, stages 4",
	6: "16x128x64, warp 16x64x64, stages 4",
	7: "64x128x128, warp 32x64x128, stages 3",
	8: "128x64x128, warp 64x32x128, stages 3",
	9: "64x128x64, K alignment 8, stages 4",
	10: "32x128x64, K alignment 8, stages 4",
	11: "16x128x64, K alignment 8, stages 4",
	12: "128x128x64, warp 64x64x64, stages 4, stream-K",
	13: "128x256x64, warp 64x64x64, stages 3, stream-K",
}


def _parse_args():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--m", type=int, default=3294)
	parser.add_argument("--iterations", type=int, default=80)
	parser.add_argument("--rounds", type=int, default=5)
	parser.add_argument("--configs", default="", help="Comma-separated CUTLASS config IDs to compare; defaults to all.")
	parser.add_argument("--shapes", default="", help="Comma-separated shape labels to run; defaults to all.")
	parser.add_argument("--seed", type=int, default=0, help="Shuffle seed for config order.")
	parser.add_argument("--min-gain", type=float, default=0.03, help="Minimum speedup fraction required to recommend a non-heuristic config.")
	parser.add_argument("--output", help="Optional JSON output path.")
	return parser.parse_args()


def _shapes(m):
	return (
		("q_gate", m, 6144, 6144),
		("k_v", m, 1536, 6144),
		("mlp_gate_up", m, 16384, 6144),
		("mlp_down", m, 6144, 16384),
		("combined_qkvg", m, 15360, 6144),
	)


def _dlpack(tensor):
	return torch.utils.dlpack.to_dlpack(tensor)


def _benchmark_config(extension, a, b, xs, ws, output, config, iterations, rounds):
	stream_ptr = torch.cuda.current_stream(a.device).cuda_stream
	valid = extension.cutlass_int8_dequant_config(
		_dlpack(a),
		_dlpack(b),
		_dlpack(xs),
		_dlpack(ws),
		_dlpack(output),
		OUT_DTYPE_CODE_BF16,
		config,
		stream_ptr,
	)
	if not valid:
		return None

	extension.benchmark_cutlass_int8_dequant_config(
		_dlpack(a),
		_dlpack(b),
		_dlpack(xs),
		_dlpack(ws),
		_dlpack(output),
		OUT_DTYPE_CODE_BF16,
		config,
		8,
		stream_ptr,
	)
	timings = []
	for _ in range(rounds):
		elapsed_ms = extension.benchmark_cutlass_int8_dequant_config(
			_dlpack(a),
			_dlpack(b),
			_dlpack(xs),
			_dlpack(ws),
			_dlpack(output),
			OUT_DTYPE_CODE_BF16,
			config,
			iterations,
			stream_ptr,
		)
		if elapsed_ms < 0:
			return None
		timings.append(float(elapsed_ms) / iterations)
	return {
		"median_ms": statistics.median(timings),
		"min_ms": min(timings),
		"max_ms": max(timings),
		"rounds_ms": timings,
	}


def _warm_gpu(extension):
	a = torch.randint(-128, 127, (2048, 2048), dtype=torch.int8, device="cuda")
	b = torch.randint(-128, 127, (2048, 2048), dtype=torch.int8, device="cuda")
	xs = torch.ones(2048, dtype=torch.float32, device="cuda")
	ws = torch.ones(2048, dtype=torch.float32, device="cuda")
	output = torch.empty((2048, 2048), dtype=torch.bfloat16, device="cuda")
	stream_ptr = torch.cuda.current_stream().cuda_stream
	for _ in range(6):
		extension.benchmark_cutlass_int8_dequant_config(
			_dlpack(a),
			_dlpack(b),
			_dlpack(xs),
			_dlpack(ws),
			_dlpack(output),
			OUT_DTYPE_CODE_BF16,
			0,
			120,
			stream_ptr,
		)
	torch.cuda.synchronize()


def _sweep_shape(extension, m, n, k, iterations, rounds, config_order):
	a = torch.randint(-128, 127, (m, k), dtype=torch.int8, device="cuda")
	b = torch.randint(-128, 127, (n, k), dtype=torch.int8, device="cuda")
	xs = torch.rand(m, dtype=torch.float32, device="cuda").clamp_min(1e-6)
	ws = torch.rand(n, dtype=torch.float32, device="cuda").clamp_min(1e-6)
	output = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
	selected = int(extension.cutlass_int8_selected_config(m, n, k))
	results = {}
	for config in config_order:
		try:
			measurement = _benchmark_config(
				extension,
				a,
				b,
				xs,
				ws,
				output,
				config,
				iterations,
				rounds,
			)
		except Exception as error:
			results[str(config)] = {"error": str(error)}
			continue
		if measurement is not None:
			results[str(config)] = {
				"description": CONFIGS[config],
				**measurement,
			}

	timed = [
		(float(entry["median_ms"]), int(config))
		for config, entry in results.items()
		if "median_ms" in entry
	]
	if not timed:
		raise RuntimeError(f"No CUTLASS INT8 config ran for shape ({m}, {n}, {k}).")
	best_ms, best_config = min(timed)
	selected_entry = results.get(str(selected), {})
	selected_ms = selected_entry.get("median_ms")
	speedup = selected_ms / best_ms if selected_ms else None
	return {
		"shape": [m, n, k],
		"heuristic_config": selected,
		"heuristic_ms": selected_ms,
		"best_config": best_config,
		"best_ms": best_ms,
		"best_over_heuristic": speedup,
		"configs": results,
	}


def main():
	args = _parse_args()
	if not torch.cuda.is_available():
		raise RuntimeError("CUDA is required for the INT8 tile sweep.")
	capability = torch.cuda.get_device_capability()
	if capability != (8, 6):
		raise RuntimeError(
			f"This sweep targets SM86 (RTX 3090); found SM{capability[0]}{capability[1]}."
		)
	import comfy_kitchen.backends.cuda._C as extension

	device = torch.cuda.get_device_properties(0)
	_warm_gpu(extension)
	allowed_shapes = {name.strip() for name in args.shapes.split(",") if name.strip()}
	known_shapes = {item[0] for item in _shapes(args.m)}
	if allowed_shapes - known_shapes:
		raise RuntimeError(f"Unknown shape label(s): {', '.join(sorted(allowed_shapes - known_shapes))}")
	allowed_configs = {int(value.strip()) for value in args.configs.split(",") if value.strip()}
	unknown_configs = allowed_configs - set(CONFIGS)
	if unknown_configs:
		raise RuntimeError(f"Unknown config ID(s): {', '.join(str(value) for value in sorted(unknown_configs))}")
	config_order = sorted(allowed_configs or CONFIGS)
	random.Random(args.seed).shuffle(config_order)
	report = {
		"device": device.name,
		"capability": list(capability),
		"sm_count": int(device.multi_processor_count),
		"l2_bytes": int(device.L2_cache_size),
		"iterations": args.iterations,
		"rounds": args.rounds,
		"config_order": config_order,
		"seed": args.seed,
		"shapes": {},
	}
	for label, m, n, k in _shapes(args.m):
		if allowed_shapes and label not in allowed_shapes:
			continue
		result = _sweep_shape(
			extension,
			m,
			n,
			k,
			args.iterations,
			args.rounds,
			config_order,
		)
		report["shapes"][label] = result
		speedup = result["best_over_heuristic"]
		speedup_text = f"{speedup:.3f}x" if speedup else "n/a"
		print(
			f"{label:16} ({m}x{n}x{k}): heuristic={result['heuristic_config']} "
			f"({result['heuristic_ms']:.3f} ms), best={result['best_config']} "
			f"({result['best_ms']:.3f} ms), {speedup_text}",
			flush=True,
		)
		torch.cuda.empty_cache()

	report["recommendations"] = {
		label: (
			result["best_config"]
			if result["best_over_heuristic"] is not None
			and result["best_over_heuristic"] >= 1.0 + args.min_gain
			else None
		)
		for label, result in report["shapes"].items()
	}
	if args.output:
		output_path = Path(args.output)
		output_path.parent.mkdir(parents=True, exist_ok=True)
		output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
		print(f"wrote {output_path}")


if __name__ == "__main__":
	main()
