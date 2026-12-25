# Advanced Usage

This guide covers runtime and workflow details that are useful after the basic Quantization Toolkit workflow is running.

## ComfyUI Core Or The Toolkit?

ComfyUI can load supported native W4A4, W4A8, W5A8, W6A8, and W8A8 checkpoints through its stock `Load Diffusion Model` node when the checkpoint contains `.comfy_quant` metadata. Prefer the stock node when no local conversion, Toolkit LoRA handling, runtime tuning, or native-format export is needed.

Use the Toolkit when you need to:

- Quantize a stock-loaded `MODEL` or convert a checkpoint locally.
- Apply architecture-aware mixed W4A4/W8A8 or W4A8/W8A8 policies, calibrated per-layer profiles, or full experimental W4A8/W5A8/W6A8.
- Apply LoRAs without losing the quantized fast path on every patched layer.
- Tune the INT8 runtime or compile after object patches are active.
- Save a compatible locally quantized model.

## Important Runtime Controls

- `small_batch_fallback=only_small_layers` is the recommended default. It limits floating-point fallback to small Toolkit W8A8 layers where tiny activation batches can make integer matrix multiplication inefficient. Native W4A4 and grouped INT8 execution ignore this option.
- `runtime_backend=torch_int_mm` is the simple, robust default for ordinary INT8 layers.
- `runtime_backend=triton` can be faster for some GPUs and shapes. It requires a Triton build compatible with the installed PyTorch/CUDA stack.
- `triton_legacy_unsafe` is diagnostic only and can be incorrect on tail shapes.
- `prepack_weights` affects only the Triton INT8 path and consumes an additional INT8 copy of affected weights.
- `int8_convrot` always uses comfy-kitchen's native fused runtime, regardless of `runtime_backend`.
- `w4a8`, `w4a8_mixed`, `w5a8`, and `w6a8` always use comfy-kitchen's native grouped INT8 runtime; `runtime_backend` and `prepack_weights` do not alter those paths.
- Keep runtime diagnostics disabled for normal benchmarks because console activity can distort results.

## LoRA Ordering

Some LoRA orders temporarily materialize large floating-point tensors and can cause a VRAM spike.

| LoRA method | Before `Enable Quantization on MODEL` | After quantization |
| --- | --- | --- |
| Stock `Load LoRA` | Recommended for stock workflows; bake during quantization. | Avoid on quantized layers unless testing. |
| Quantized `Standard` | Useful for A/B testing. | Compatibility/testing path. |
| Quantized `Stochastic` | Carries deferred quantization-aware patches. | Preferred speed-oriented mode; native grouped W4A8/W5A8/W6A8 is dequantized, patched, and requantized once. |
| Quantized `Dynamic` | Usually unnecessary. | Preserves runtime activation-space deltas for compatible INT8, W4A4, and grouped W4A8/W5A8/W6A8 layers. |

Dynamic LoRAs retain their factors and add matrix multiplications to each affected layer. Large or numerous LoRAs therefore consume more VRAM and make the first compiled dispatch more expensive. Compatible factors are consolidated per layer and reused while the model and stack remain unchanged. When comfy-kitchen exposes `lora_bypass`, the Toolkit routes the delta through that shared operator so TorchInductor does not materialize FP32 activation copies; runtime entries also follow module device moves and are released when a model is offloaded. Changing the number, rank, or active state of Dynamic LoRA entries can still create another compiled graph variant.

On mixed-precision models, Dynamic mode applies unsupported floating-point or format targets through ComfyUI's standard patch path so the complete LoRA remains active. Supported quantized formats are bypassed in activation space, keeping their quantized weights intact.

Each `Apply LoRA Stack (Quantized)` node in `Stochastic` mode quantizes the layers it touches once. An unpooled layer therefore sees one stochastic rounding step per apply node that patches it, and a later stack starts from the earlier stack's rounded integer weight. Enable `pool_stochastic_stacks` on those nodes to fold the candidates from every pooled apply node into one patch list per layer, so the layer is quantized once for the whole group. Pooling does not change float, native W4A4/grouped INT8, or `Dynamic` behavior: native layouts already aggregate their patch list before a single requantization, and `Dynamic` deltas are applied at runtime.

### Fibo 2 LoRA Compatibility

Different Fibo 2.0 checkpoints expose attention and feed-forward weights under different names. The Toolkit temporarily adapts common PEFT LoRAs by splitting fused `qkv`, `to_kv`, and `w13` factors into the matching loaded modules and mapping renamed attention outputs.

The adapter validates each LoRA input and output width against the target module. Incompatible patches, such as a 9728-wide LoRA feed-forward applied to a 9536-wide model variant, are skipped together with one summary warning instead of failing repeatedly during sampling. Compatible attention and other layers remain active.

This workaround can be retired when upstream ComfyUI's Fibo 2.0 LoRA key handling covers both fused and split module layouts. Check for Fibo-specific mappings in ComfyUI's `comfy/lora.py`; the Toolkit module documents the same retirement condition.

## Lazy Torch Compile

Place `Quantized Lazy Torch Compile` after quantization and quantized LoRAs:

```text
quantized MODEL
-> Apply LoRA Stack (Quantized)
-> Quantized Lazy Torch Compile
-> sampler
```

Recommended defaults:

- Keep `compile_transformer_blocks_only=True` unless an architecture requires whole-model compilation.
- Keep `use_guard_filter=True` so volatile per-block transformer options do not cause avoidable retracing.
- Leave `disable_dynamic_vram=True`. Like ComfyUI's stock compile behavior, this demotes only the compile node's MODEL branch rather than disabling Dynamic VRAM globally.
- Use `verbose=True` only while diagnosing preparation, graph growth, timing, or guard failures.

`dynamic_shape_tracing` controls TorchDynamo shape specialization; it is unrelated to ComfyUI Dynamic VRAM.

The Toolkit shares compatible compiled dispatchers between repeated transformer blocks and preserves structural graph families when a LoRA changes on the same base model. A genuinely different operation or required guard can still compile another graph family. Switching architectures clears the prior Toolkit compile output.

Native ConvRot INT4 compiler support varies with ComfyUI and comfy-kitchen versions. The Toolkit probes for an upstream compiler-safe operator and otherwise supplies a temporary opaque boundary. If neither path is available, it returns the model uncompiled with a detailed warning instead of failing during sampling.

Upstream W4A8/W5A8/W6A8 dispatch currently enters its native kernel through Python backend selection and DLPack, which FakeTensor cannot trace directly. The Toolkit supplies a temporary opaque `torch.library` custom operator with FakeTensor metadata so the surrounding transformer graph can still compile while eager inference continues to use the ordinary native layout dispatch. The same boundary covers native `.comfy_quant` checkpoints loaded through ComfyUI's `MixedPrecisionOps`, including the grouped layers in `krea2_balanced` when loaded from the stock `Load Diffusion Model` node. If the compatibility operator cannot be registered, the lazy compile node returns an uncompiled MODEL with a detailed warning.

Qwen Image 2.1 edit runs cache text and reference K/V in a cross-step cache (`Qwen Image 2.1 Cache`). When that cache is stored in host RAM, the cache write pins memory from inside the attention callable, which TorchDynamo cannot trace while the transformer blocks are compiled. The Toolkit marks that cache write as a graph break so the host cache keeps working and the blocks still compile, and logs a warning when it does. Set the cache node to `gpu` (cache stays in VRAM) or `off` (prefix is recomputed) before the compile node to skip the shim entirely.

Current comfy-kitchen releases expose their low-memory INT8 attention path as two Python calls, `prequantize_int8_attention` and `int8_attention_from_prequantized`. Both read the CUDA stream handle in a form TorchDynamo cannot trace on PyTorch 2.11. The Toolkit marks those two calls as graph breaks, so the native INT8 attention kernels run eagerly while the surrounding transformer blocks still compile. Because this boundary is a graph break, keep `fullgraph=False` for this attention path; `fullgraph=True` falls back to an uncompiled model. The compatibility boundary is skipped automatically once those public functions no longer directly read `cuda_stream`.

## Krea 2 Projection Fusion

For a fully resident Krea 2 ConvRot W8A8 model, the Toolkit merges each attention block's four separate `wq`, `wk`, `wv`, and `gate` INT8 projections into one static GEMM and splits the result. This preserves the exact separate-projection math and applies Dynamic LoRA deltas to each split output.

Fusion requires static weight residency. It automatically falls back to the four original projections when weights are offloaded, when Dynamic VRAM or low-VRAM loading prevents all four layers from being resident together, when another extension has installed hooks or a forced forward path, or when the layers are not matching ConvRot W8A8 modules. Because `krea2_balanced` assigns grouped formats to Q/gate projections, those blocks intentionally use separate projections rather than fusion. Set `INT8_COMBINE_QKVG=0` to disable fusion explicitly.

## Model Saving

`Save Quantized Model (DynamicVRAM Safe)` exports Toolkit W8A8 and native W4A4/W4A8/W5A8/W6A8 MODEL outputs.

- The default prefix is `output/quantized_models/Quantized_Model`.
- Unquantized inputs are rejected before ComfyUI loads or patches model weights.
- Dynamic LoRAs are runtime-only and cannot be serialized. Use Stochastic mode or bake stock LoRAs before quantization.
- Plain W8A8, ConvRot W8A8, ConvRot W4A4, and grouped W4A8/W5A8/W6A8 layers receive native `.comfy_quant` metadata.
- The saved file preserves the loaded model's transformer configuration, including architecture settings such as MiniMax H3 PDD output-head counts, so reloading does not have to infer them from packed weight shapes.
- QuaRot and HadaNorm require the Toolkit loader because ComfyUI core does not implement their activation transforms.

## Platform Notes

Use the PyTorch and CUDA versions supported by the installed ComfyUI release. Optional Triton packages must match that environment exactly. Grouped W4A8/W5A8/W6A8 require an SM80-or-newer GPU (Ampere or newer); comfy-kitchen's optimized NVIDIA backend currently requires a cu130 PyTorch build, while other configurations may use a much slower fallback. Native comfy-kitchen CUDA kernels are strongly preferred for low-bit modes.

Torch Compile is frequently necessary for quantized inference to realize its expected speedup. Restart ComfyUI after failed compiler experiments before comparing performance.
