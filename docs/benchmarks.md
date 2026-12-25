# Preliminary Benchmarks

These results are early observations from one machine and one model. They are intended to describe practical tradeoffs, not establish a general ranking. Quantization sensitivity varies by architecture, prompt, sampler, LoRA stack, and hardware.

## Krea2 on RTX 3090

Recorded 8 August 2026 with:

- NVIDIA GeForce RTX 3090 with 24 GB VRAM.
- Krea2 at 704 × 1024 with six sampling steps.
- Quantized Lazy Torch Compile enabled.
- The same two Stochastic LoRAs active at strength 1.0; both modes reported 224 quantized layers patched.
- ComfyUI 0.31.0 and comfy-kitchen 0.2.28.
- Identical workflow settings between quantization modes.
- Warm sampling runs after conversion and initial compilation.

| Observation | `w4a8` | `int8_convrot` | Difference |
| --- | ---: | ---: | ---: |
| Warm sampling throughput | Logged samples 1.37–1.41 it/s | Logged samples 1.64–1.66 it/s | W4A8 throughput was about 15% lower using the retained samples |
| Loaded Krea2 model weights reported by ComfyUI | 7,795.33 MB | 12,866.82 MB | W4A8 used 5,071.49 MB, or 39.4%, less |

The weight figure is not a true peak-VRAM measurement. ComfyUI reports the amount loaded for the model, while total process peak also includes activations, compiler workspaces, CUDA graphs, the text encoder, VAE, LoRAs, and allocator reservations. Post-sampling `usable` readings differed by approximately 5.1 GB in the same direction, which supports the model-footprint result but does not replace instrumented peak-memory measurement.

On this Ampere GPU, W4A8 therefore behaved primarily as a memory optimization rather than a speed optimization. Its smaller weights require additional low-bit decoding and use a different native kernel path; the Toolkit compiler shim allows the surrounding graph to compile but deliberately leaves that kernel opaque.

## Preliminary Visual Observations

Matched-prompt comparisons showed moderate composition changes. For example, a prompt that commonly produced a front-facing portrait under INT8 ConvRot sometimes produced a side view under W4A8. This is not sufficient evidence that either composition is worse: small numerical changes can alter the denoising trajectory and produce a different valid image.

Fine texture and fidelity on Krea2 appeared subjectively 10–15% lower with W4A8. Treat that estimate as model- and observer-specific rather than a measured quality score. Krea2 is a large, texture-rich photographic model and may expose four-bit weight error more readily than a more stylized model such as Anima, but Anima requires a separate controlled comparison before drawing that conclusion.

The active Stochastic LoRA stack is also a possible contributor. In W4A8 mode, Stochastic patching dequantizes the weights, applies the LoRA deltas, and requantizes once. Future comparisons should include both an unpatched baseline and a Standard-versus-Stochastic LoRA comparison.

## Improving The Benchmark

Future results should use multiple fixed seeds and prompts, report the median of at least three warm runs, and separate conversion, compilation, and sampling time. True peak VRAM should be collected around the sampling interval using PyTorch peak allocator statistics, with unrelated GPU applications closed where practical.

## Krea 2 Mixed-Bit Calibration

Recorded 24 December 2026 on an RTX 3090 with PyTorch 2.11.0+cu130 and comfy-kitchen 0.2.45.

Three 704 × 1024 Krea 2 prompts were run through the BF16 checkpoint for 8 steps at seed 101. Inputs were sampled from all 224 transformer-block linears, 256 rows per layer, and W8A8, W6A8, W5A8, and W4A8 candidates were measured against the BF16 weights and exact serialized storage sizes.

| Candidate | Mean relative output RMS | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| ConvRot W8A8 | 0.816% | 0.766% | 1.379% | 1.547% |
| W6A8, group 64 | 1.464% | 1.441% | 2.365% | 2.501% |
| W5A8, group 64 | 2.681% | 2.682% | 4.318% | 4.522% |
| W4A8, group 32 | 4.299% | 4.313% | 6.859% | 7.244% |

Allocating under a 0.74 block-byte target produced `krea2_balanced`: 57 W8A8, 133 W6A8, 25 W5A8, and 9 W4A8 layers, projected at 8.38 GiB versus 11.33 GiB for ConvRot W8A8. Its selected-layer RMS was 1.48% mean, 2.69% p95, and 3.09% maximum. Localized RMS is a useful ranking signal but does not measure accumulated error, visible fidelity, or sampling speed. The mixed Q/gate formats also prevent the static QKV+gate fusion from applying to those blocks.

A single-step end-to-end check used the same prompt, seed, and 704 × 1024 setup for the BF16 model, plain ConvRot W8A8, and `krea2_balanced`. Against BF16, plain W8A8 differed by 2.794% latent RMS and `krea2_balanced` differed by 3.526%; maximum absolute differences were 0.332 and 0.373 respectively. This is one numerical forward pass, not a held-out image-quality test.

## Dynamic LoRA Compile Memory

The Dynamic LoRA bypass previously compiled float32 LoRA factors directly into TorchInductor graphs, which materialized large float32 activation buffers between the quantized MLP projections. On the RTX 3090, a single Krea 2 MLP block at 2884 tokens peaked at 990 MiB; routing the delta through comfy-kitchen's `lora_bypass` operator reduced that to 579 MiB while preserving bfloat16 output.

With `krea2_balanced`, the rank-32 Krea Turbo SDA LoRA gated to its first two steps, Lazy Torch Compile (Inductor), and 704 × 1024 sampling, five steps peaked at 10.82 GiB allocated (11.06 GiB reserved) with no OOM. The first sample took 61.7 seconds because it compiled variants for both the active-LoRA and gated-off graphs; a second sample with the same stack took 3.53 seconds total, with steady-state steps around 0.56–0.58 seconds. Changing LoRA rank, entry count, or gate state can still trigger compilation of a new variant.

The mixed-bit profile is a memory optimization, not a throughput improvement. On this GPU, grouped W4A8/W5A8/W6A8 kernels trade some throughput for smaller weights, and `krea2_balanced` also prevents the static ConvRot W8A8 QKV+gate fusion from applying.

## Krea 2 SM86 INT8 Tile Sweep

The same RTX 3090 (82 SMs) was swept over comfy-kitchen's 14 fused CUTLASS INT8 tile configurations at `M = 3294`. Timings isolate the fused GEMM and dequantization epilogue; activation quantization is shared by every configuration and therefore excluded.

| Krea 2 shape `(M, N, K)` | Heuristic config | Heuristic | Best config | Best | Difference |
| --- | ---: | ---: | ---: | ---: | --- |
| Q / gate `(3294, 6144, 6144)` | 0 | 1.22 ms | 0 | 1.22 ms | None |
| K / V `(3294, 1536, 6144)` | 13 | 0.37 ms | 0 | 0.30 ms | Config 0 about 20–28% faster |
| MLP gate / up `(3294, 16384, 6144)` | 0 | 3.30 ms | 0 / 13 | 3.27–3.44 ms | No stable gain; config 13 ranged from a tie to about 9% faster |
| MLP down `(3294, 6144, 16384)` | 13 | 3.28–3.56 ms | 0 | 3.20–3.38 ms | Config 0 about 1–6% faster |
| Combined QKV+gate `(3294, 15360, 6144)` | 0 | 3.10 ms | 0–13 | 3.04–3.10 ms | Within 2.5% |

The fused Krea 2 QKV+gate path already uses the fastest configuration or remains within measurement noise, so the Toolkit does not override tile selection. The reproducible sweep tool is `tools/sweep_krea2_sm86_int8_tiles.py`.

## Krea 2 Combined QKV+Gate Projection

On the same RTX 3090 at `M = 3294`, warm ConvRot INT8 calls through `torch.ops.comfy_kitchen.int8_linear` measured:

- Four separate projections: 3.60–3.78 ms per block.
- One concatenated projection plus split: 3.08–3.32 ms per block.
- Output difference: zero.

The combined call saves roughly 0.45–0.52 ms per Krea 2 block, or 13–15 ms across 28 blocks per diffusion forward. Most of the saving comes from rotating and quantizing the shared activation once instead of four times, plus better utilization of the combined output width.
