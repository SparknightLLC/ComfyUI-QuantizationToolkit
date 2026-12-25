# Quantization Policies

## Methods And Native Compatibility

| Mode | Weight/activation behavior | Native export |
| --- | --- | --- |
| `int8` | Direct per-row tensorwise W8A8. | Yes |
| `int8_convrot` | Grouped regular Hadamard rotation with native ConvRot W8A8 execution. | Yes |
| `int8_quarot` | Toolkit legacy Hadamard rotation with 128-channel groups. | Toolkit loader required |
| `int8_hadanorm` | Experimental per-channel scaling, Hadamard mixing, and runtime correction. | Toolkit loader required |
| `int4_mixed` | Architecture-aware mixture of native ConvRot W4A4 and W8A8. | Yes |
| `int4_full` | Native ConvRot W4A4 wherever compatible, with INT8 shape fallback. | Yes |
| `w4a8` | Experimental asymmetric 4-bit weights with ConvRot INT8 activations; incompatible shapes use W8A8. | Yes |
| `w4a8_mixed` | Architecture-aware mixture of native W4A8 and ConvRot W8A8. | Yes |
| `w5a8` | Experimental uniform 5-bit weights with ConvRot INT8 activations; incompatible shapes use W8A8. | Yes |
| `w6a8` | Experimental uniform 6-bit weights with ConvRot INT8 activations; incompatible shapes use W8A8. | Yes |

The Toolkit's ConvRot path follows ComfyUI/comfy-kitchen semantics: compatible weights are rotated with grouped regular Hadamard blocks before quantization, and activations receive the matching runtime transform. This is native compatibility work based on the [ConvRot paper](https://arxiv.org/abs/2512.03673) and the broader [QuaRot](https://arxiv.org/abs/2404.00456) lineage.

`w4a8`, `w5a8`, and `w6a8` are grouped-weight formats: compatible layers store each weight at 4, 5, or 6 bits while quantizing runtime activations to INT8. W4A8 uses group size 16, W5A8 uses group size 64, and W6A8 uses group size 32 by default. W5A8 and W6A8 have uniform, codebook-free weight grids. `keep_float` exclusions still apply, and shapes that cannot use the native 256-channel ConvRot rotation fall back to W8A8 where possible.

`int4_mixed`, `w4a8_mixed`, and full `int4_full`/`w4a8`/`w5a8`/`w6a8` modes intentionally differ. The mixed modes assign whole eligible layers to the aggressive format or ConvRot W8A8, and `int4_mixed_ratio` controls how many remain W8A8. This lets a checkpoint preserve known write-back projections in INT8 without making the whole model more than twice as large. Full grouped modes do not use the mixed ratio or `int4_sensitive` tier.

## Calibrated Mixed-Bit Profiles

The `quantization_profile` input on the loader and `Enable Quantization on MODEL` accepts a validated JSON profile from `quantization_profiles/`. A profile assigns a bit width and optional group size to explicit layer names or glob patterns. Listed layers override the selected quantization mode; unlisted layers use that mode as their fallback. Supported entries are W8A8, W6A8, W5A8, and W4A8 with group sizes 16, 32, or 64.

Profiles may declare `model_type`; the Toolkit rejects a profile selected for a different architecture. Malformed bit widths, group sizes, schemas, layer maps, or patterns fail before model conversion. Use `tools/calibrate_krea2_profile.py` to derive a Krea 2 profile from captured activations and measured output RMS error rather than copying another user's layer map.

### Krea 2 Balanced Profile

`quantization_profiles/krea2_balanced.json` targets Krea 2 on the 28-block model. Candidate W8A8, W6A8, W5A8, and W4A8 weights were quantized from the BF16 checkpoint and compared at inputs captured across three prompts at 704 × 1024, 8 steps, and seed 101.

The greedy byte allocation selects 57 W8A8, 133 W6A8, 25 W5A8, and 9 W4A8 layers. Projected block weights are 8.38 GiB versus 11.33 GiB for ConvRot W8A8, saving about 2.95 GiB or 26.0%. The selected layers measured 1.48% mean, 2.69% p95, and 3.09% maximum relative output RMS at the captured block inputs. These are localized numerical measurements, not image-quality scores; compare full samples before changing defaults.

## Architecture Tiers

Architecture presets contain two policy tiers:

- `keep_float`: quality-sensitive or unsafe layers that remain floating-point in every mode.
- `int4_sensitive`: W4-compatible layers that receive priority within the `int4_mixed_ratio` W8A8 budget.

Krea 2 prioritizes `attn.wo` and `mlp.down`. Anima prioritizes self-attention and cross-attention `output_proj` layers plus `mlp.layer2`, while its final latent projection remains floating-point. MiniMax H3 preliminarily prioritizes `attn.out_proj` and `mlp.fc2`, while keeping its projections, embeddings, token refiner, AdaLN projections, and final layer floating-point during local conversion. MOSS-Image prioritizes `proj.o` and `proj.ffn_down`, while matching the official Comfy-Org quantization boundary: its video/text embedders, time embedding, shared modulation, output modulation, and final projection remain floating-point. On the stock 28-block architectures, ratios of approximately `0.25` for Krea 2 and `0.30` for Anima retain all of those write-back projections in W8A8; MOSS-Image needs approximately `0.50`.

These tiers follow the [Krea 2 implementation](https://github.com/krea-ai/krea-2/blob/main/mmdit.py), [Anima model lineage](https://huggingface.co/circlestone-labs/Anima), [ComfyUI Cosmos/Anima implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/predict2.py), [official MiniMax H3 repack](https://huggingface.co/Comfy-Org/MiniMax-H3), [ComfyUI MiniMax H3 implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/minimax/model.py), and the [official MOSS-Image repack](https://huggingface.co/Comfy-Org/MOSS-Image). They are structurally motivated rather than calibration-proven.

For architectures without a specific sensitive tier, `int4_mixed` distributes its W8A8 budget deterministically across eligible linears. Profiles are nested around the default `0.2`, so reducing the ratio removes W8A8 layers rather than selecting an unrelated profile.

## Presets

Current `model_type` choices include:

- `anima`
- `boogu`
- `chroma`
- `ernie`
- `flux2`
- `flux2_fast_unsafe`
- `hidream o1`
- `ideogram4`
- `krea2`
- `ltx2`
- `minimax_h3`
- `moss`
- `qwen`
- `sdxl`
- `wan`
- `z-image`

`auto` is recommended for `Enable Quantization on MODEL`. `flux2_fast_unsafe` is an opt-in, less conservative preset intended for experiments where speed matters more than defensive targeting.

## Mixed-Ratio Interpretation

`int4_mixed_ratio` is the fraction of W4-compatible eligible linears retained in ConvRot INT8 for `int4_mixed` or `w4a8_mixed`:

- `0.0` approaches `int4_full` or `w4a8` layer selection.
- `0.2` is the default mixed profile.
- `1.0` retains every compatible eligible linear in INT8.

Architecture-specific patterns receive priority, and any remaining budget is distributed deterministically. A selected fallback layer should not be interpreted as empirically proven sensitive without calibration data.
