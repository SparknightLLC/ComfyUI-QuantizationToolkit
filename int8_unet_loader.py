import logging

import torch
import folder_paths

from .int8_quant import (
    Int8TensorwiseOps,
    INT8_BACKEND_CHOICES,
    DEFAULT_INT8_BACKEND,
    INT8_BACKEND_TRITON,
    INT8_BACKEND_TRITON_LEGACY_UNSAFE,
    QUANTIZATION_MODE_CHOICES,
    QUANTIZATION_MODE_INT8,
    QUANTIZATION_MODE_INT4_MIXED,
    QUANTIZATION_MODE_W4A8,
    QUANTIZATION_MODE_W4A8_MIXED,
    QUANTIZATION_MODE_W5A8,
    QUANTIZATION_MODE_W6A8,
    normalize_quantization_mode,
    quantization_mode_outlier_method,
    quantization_mode_is_int4,
    quantization_mode_grouped_bits,
    quantization_mode_uses_mixed_int8,
    native_int4_available,
    native_w4a8_available,
    native_w5a8_available,
    native_w6a8_available,
    SMALL_BATCH_FALLBACK_CHOICES,
    DEFAULT_SMALL_BATCH_FALLBACK,
)
from .quantization_policy import DEFAULT_INT4_MIXED_RATIO
from .quantization_policy import is_int4_compatible_linear
from .quantization_policy import normalize_int4_mixed_ratio
from .quantization_policy import select_int4_mixed_layers
from .quantization_profiles import PROFILE_NONE
from .quantization_profiles import fingerprint_quantization_profile
from .quantization_profiles import list_quantization_profiles
from .quantization_profiles import quantization_profile_bits
from .quantization_profiles import resolve_quantization_profile
from .quantization_profiles import validate_profile_model_type
from .int8_static_combined import register_static_qkvg_install


MODEL_TYPE_FLUX2 = "flux2"
MODEL_TYPE_FLUX2_FAST_UNSAFE = "flux2_fast_unsafe"
MODEL_TYPE_BOOGU = "boogu"
MODEL_TYPE_HIDREAM_O1 = "hidream o1"
MODEL_TYPE_IDEOGRAM4 = "ideogram4"
MODEL_TYPE_KREA2 = "krea2"
MODEL_TYPE_MINIMAX_H3 = "minimax_h3"
MODEL_TYPE_MOSS = "moss"
MODEL_TYPE_CHOICES = [
    "anima",
    MODEL_TYPE_BOOGU,
    "chroma",
    "ernie",
    MODEL_TYPE_FLUX2,
    MODEL_TYPE_FLUX2_FAST_UNSAFE,
    MODEL_TYPE_HIDREAM_O1,
    MODEL_TYPE_IDEOGRAM4,
    MODEL_TYPE_KREA2,
    MODEL_TYPE_MINIMAX_H3,
    MODEL_TYPE_MOSS,
    "ltx2",
    "qwen",
    "sdxl",
    "wan",
    "z-image",
]
DEFAULT_QUANTIZATION_MODE = QUANTIZATION_MODE_INT8


def _get_model_type_keep_float(model_type):
    if model_type == MODEL_TYPE_FLUX2:
        return [
            "img_in", "time_in", "guidance_in", "txt_in", "final_layer",
            "double_stream_modulation_img", "double_stream_modulation_txt",
            "single_stream_modulation",
        ]
    if model_type == MODEL_TYPE_FLUX2_FAST_UNSAFE:
        return [
            "img_in", "time_in", "guidance_in", "txt_in",
            "double_stream_modulation_img", "double_stream_modulation_txt",
            "single_stream_modulation",
        ]
    if model_type == "z-image":
        return [
            "cap_embedder", "t_embedder", "x_embedder", "cap_pad_token", "context_refiner",
            "final_layer", "noise_refiner", "adaLN",
            "x_pad_token", "layers.0.",
        ]
    if model_type == "chroma":
        return [
            "distilled_guidance_layer", "final_layer", "img_in", "txt_in", "nerf_image_embedder",
            "nerf_blocks", "nerf_final_layer_conv", "__x0__", "nerf_final_layer_conv",
        ]
    if model_type == "qwen":
        return [
            "time_text_embed", "img_in", "norm_out", "proj_out", "txt_in",
        ]
    if model_type == "ernie":
        return [
            "time", "x_embedder", "text_proj", "adaLN",
        ]
    if model_type == "anima":
        return [
            "embed", "llm", "adaln", "final_layer",
        ]
    if model_type == MODEL_TYPE_BOOGU:
        return [
            "embed", "refine", "norm_out",
        ]
    if model_type == MODEL_TYPE_HIDREAM_O1:
        return [
            "embed", "language_model.layers.35.mlp",
        ]
    if model_type == MODEL_TYPE_IDEOGRAM4:
        return [
            "embed_image_indicator", "t_embedding",
        ]
    if model_type == MODEL_TYPE_KREA2:
        return [
            "first", "last", "tmlp", "tproj", "txtfusion", "txtmlp",
        ]
    if model_type == MODEL_TYPE_MINIMAX_H3:
        return [
            "video_patch_proj", "audio_patch_proj", "condition_proj", "time_embedder",
            "token_refiner", "adaln_proj", "final_layer",
        ]
    if model_type == MODEL_TYPE_MOSS:
        return [
            "video_embedder", "text_embedder", "time_embedding", "shared_block_modulation",
            "video_head_modulation", "final_linear_video", "final_norm_video",
        ]
    if model_type == "sdxl":
        return [
            "time_embed", "label_emb", "emb_layers", "proj_in", "proj_out",
        ]
    if model_type == "wan":
        return [
            "patch_embedding", "text_embedding", "time_embedding", "time_projection", "head",
            "img_emb", "face_adapter", "face_encoder", "motion_encoder", "pose_patch_embedding",
        ]
    if model_type == "ltx2":
        return [
            "adaln", "embedding", "patchify", "to_gate_logits", "proj_out",
            "model.audio", "model.video", "model.av", "model.patch", "model.proj", "shift",
            "adaln_single", "audio_adaln_single", "audio_caption_projection", "audio_patchify_proj", "audio_proj_out",
            "audio_scale_shift_table", "av_ca_a2v_gate_adaln_single", "av_ca_audio_scale_shift_adaln_single", "av_ca_v2a_gate_adaln_single",
            "av_ca_video_scale_shift_adaln_single", "caption_projection", "patchify_proj", "proj_out", "scale_shift_table",
        ]
    return []


def _get_model_type_int4_sensitive(model_type):
    if model_type == "anima":
        return [
            "self_attn.output_proj", "cross_attn.output_proj", "mlp.layer2",
        ]
    if model_type == MODEL_TYPE_KREA2:
        return [
            "attn.wo", "mlp.down",
        ]
    if model_type == MODEL_TYPE_MINIMAX_H3:
        return [
            "attn.out_proj", "mlp.fc2",
        ]
    if model_type == MODEL_TYPE_MOSS:
        return [
            "proj.o", "proj.ffn_down",
        ]
    return []


def get_model_type_quantization_preset(model_type):
    return {
        "keep_float": tuple(_get_model_type_keep_float(model_type)),
        "int4_sensitive": tuple(_get_model_type_int4_sensitive(model_type)),
    }


def _read_safetensors_metadata(path):
    if not isinstance(path, str) or not path.lower().endswith(".safetensors"):
        return None
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            return dict(metadata) if isinstance(metadata, dict) else None
    except Exception:
        return None


def _select_int4_mixed_layers_from_safetensors(path, keep_float_names, priority_patterns, ratio):
    if not isinstance(path, str) or not path.lower().endswith(".safetensors"):
        return None
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as handle:
            compatible_names = []
            for key in handle.keys():
                if not key.endswith(".weight"):
                    continue
                layer_name = key[:-len(".weight")]
                for prefix in ("model.diffusion_model.", "diffusion_model."):
                    if layer_name.startswith(prefix):
                        layer_name = layer_name[len(prefix):]
                        break
                if any(pattern in layer_name for pattern in keep_float_names):
                    continue
                weight_slice = handle.get_slice(key)
                if is_int4_compatible_linear(weight_slice):
                    compatible_names.append(layer_name)
        return set(select_int4_mixed_layers(
            compatible_names,
            ratio,
            priority_patterns,
        ))
    except Exception as e:
        logging.warning(f"Quantization Toolkit loader: failed to preselect the mixed low-bit profile ({e}).")
        return None


def _stash_safetensors_metadata(model, metadata):
    if not isinstance(metadata, dict):
        return

    metadata = dict(metadata)
    try:
        model._safetensors_metadata = metadata
    except Exception:
        pass

    inner_model = getattr(model, "model", None)
    if inner_model is None:
        return

    try:
        inner_model._int8_source_metadata = metadata
    except Exception:
        pass


class UNetLoaderINTW8A8:
    """
    Load INT8 tensorwise quantized diffusion models.
    
    Uses Int8TensorwiseOps for direct int8 loading.
    Inference uses fast torch._int_mm for blazing speed. (insert rocket emoji, fire emoji to taste)
    """
    
    @classmethod
    def INPUT_TYPES(s):
        profile_choices = [PROFILE_NONE, *list_quantization_profiles()]
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"), {"tooltip": "Diffusion model checkpoint to load from ComfyUI's diffusion_models folder."}),
                "weight_dtype": (["default", "fp8_e4m3fn", "fp16", "bf16"], {"tooltip": "Requested source weight dtype passed to ComfyUI during model construction. INT8 checkpoints still load as INT8 when weight_scale tensors are present."}),
                "model_type": (MODEL_TYPE_CHOICES, {"tooltip": "Architecture preset. Known quality-sensitive or unsafe layers remain floating-point in every mode. flux2_fast_unsafe is opt-in and less conservative."}),
                "on_the_fly_quantization": ("BOOLEAN", {"default": False, "tooltip": "Quantize eligible float or FP8 weights using the selected mode during loading. Leave off for checkpoints that already contain native quantization metadata."}),
                "quantization_mode": (QUANTIZATION_MODE_CHOICES, {"default": DEFAULT_QUANTIZATION_MODE, "tooltip": "Quantization mode. int4_mixed and int4_full use W4A4; w4a8 and w4a8_mixed use 4-bit weights with ConvRot INT8 activations; w5a8 and w6a8 use 5- or 6-bit weights. A selected quantization profile overrides the mode per listed layer; use int8_convrot as the calibrated-profile fallback."}),
                "quantization_profile": (profile_choices, {"default": PROFILE_NONE, "tooltip": "Per-layer calibrated mixed-bit recipe. Listed layers override quantization_mode during on-the-fly conversion; unlisted layers use quantization_mode as the fallback."}),
                "int4_mixed_ratio": ("FLOAT", {"default": DEFAULT_INT4_MIXED_RATIO, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Fraction of W4-compatible eligible linears kept in ConvRot INT8 for int4_mixed or w4a8_mixed. Architecture-specific sensitive layers are prioritized; the remaining budget is distributed deterministically. 0 uses the aggressive mode's full low-bit target and 1 keeps all compatible linears in INT8."}),
                "small_batch_fallback": (SMALL_BATCH_FALLBACK_CHOICES, {"default": DEFAULT_SMALL_BATCH_FALLBACK, "tooltip": "Controls the fp16/bf16 fallback for very small activation batches on Toolkit W8A8 layers. It does not alter native W4A4 or grouped INT8 execution. only_small_layers is the default; always can help tiny row counts but often slows larger layers; never forces the INT8 backend."}),
                "runtime_backend": (INT8_BACKEND_CHOICES, {"default": DEFAULT_INT8_BACKEND, "tooltip": "Backend for non-ConvRot INT8 linear layers. int8_convrot always uses Comfy-Kitchen's native fused runtime. torch_int_mm is the default for other INT8 modes; triton may be faster on some shapes; triton_legacy_unsafe is diagnostic only and may be incorrect on tail shapes."}),
                "prepack_weights": ("BOOLEAN", {"default": False, "tooltip": "Experimental runtime weight prepacking. This currently applies only to Triton INT8 layers, where it keeps an extra transposed weight buffer so output columns are read contiguously. It may improve speed but adds roughly one extra INT8 copy of each affected weight."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "loaders"
    DESCRIPTION = "Load native W8A8, W4A4, W4A8, W5A8, or W6A8 checkpoints, or quantize float and FP8 diffusion models on the fly with optional calibrated mixed-bit profiles."

    def load_unet(
        self,
        unet_name,
        weight_dtype,
        model_type,
        on_the_fly_quantization,
        quantization_mode=DEFAULT_QUANTIZATION_MODE,
        quantization_profile=PROFILE_NONE,
        int4_mixed_ratio=DEFAULT_INT4_MIXED_RATIO,
        small_batch_fallback=DEFAULT_SMALL_BATCH_FALLBACK,
        runtime_backend=DEFAULT_INT8_BACKEND,
        prepack_weights=False,
    ):
        unet_path = folder_paths.get_full_path("diffusion_models", unet_name)
        
        # Use Int8TensorwiseOps for proper direct int8 loading
        model_options = {"custom_operations": Int8TensorwiseOps}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp16":
            model_options["dtype"] = torch.float16
        elif weight_dtype == "bf16":
            model_options["dtype"] = torch.bfloat16
        
        # We need to peek at the model type to set exclusions for Flux
        # ComfyUI loads metadata before the full model
        from comfy.sd import load_diffusion_model
        
        # Set quantization flags for this load
        if runtime_backend not in INT8_BACKEND_CHOICES:
            runtime_backend = DEFAULT_INT8_BACKEND
        Int8TensorwiseOps.keep_float_names = []
        Int8TensorwiseOps.int4_sensitive_names = []
        profile = resolve_quantization_profile(quantization_profile)
        profile_name = profile.get("name", PROFILE_NONE) if profile is not None else PROFILE_NONE
        profile_fingerprint = fingerprint_quantization_profile(profile)
        validate_profile_model_type(profile, model_type)
        if profile is not None and not on_the_fly_quantization:
            logging.warning(
                "Quantization Toolkit loader: quantization_profile is ignored when "
                "on_the_fly_quantization is disabled."
            )
        Int8TensorwiseOps.dynamic_quantize = on_the_fly_quantization
        quantization_mode = normalize_quantization_mode(quantization_mode)
        if (
            on_the_fly_quantization
            and quantization_mode in (QUANTIZATION_MODE_W4A8, QUANTIZATION_MODE_W4A8_MIXED)
            and not native_w4a8_available()
        ):
            raise RuntimeError("W4A8 quantization requires ComfyUI 0.32.0 or newer with a compatible comfy-kitchen installation")
        if on_the_fly_quantization and quantization_mode == QUANTIZATION_MODE_W6A8 and not native_w6a8_available():
            raise RuntimeError("W6A8 quantization requires ComfyUI with compatible comfy-kitchen grouped INT8 support")
        if on_the_fly_quantization and quantization_mode == QUANTIZATION_MODE_W5A8 and not native_w5a8_available():
            raise RuntimeError("W5A8 quantization requires ComfyUI with compatible comfy-kitchen grouped INT8 support")
        profile_bits = quantization_profile_bits(profile)
        if on_the_fly_quantization:
            if 4 in profile_bits and not native_w4a8_available():
                raise RuntimeError("The selected quantization profile requires native W4A8 support.")
            if 5 in profile_bits and not native_w5a8_available():
                raise RuntimeError("The selected quantization profile requires native W5A8 support.")
            if 6 in profile_bits and not native_w6a8_available():
                raise RuntimeError("The selected quantization profile requires native W6A8 support.")
        if (
            on_the_fly_quantization
            and quantization_mode_grouped_bits(quantization_mode) is None
            and quantization_mode_is_int4(quantization_mode)
            and not native_int4_available()
        ):
            raise RuntimeError("INT4 quantization requires a recent ComfyUI and comfy-kitchen with ConvRot W4A4 support")
        Int8TensorwiseOps.quantization_mode = quantization_mode if on_the_fly_quantization else QUANTIZATION_MODE_INT8
        Int8TensorwiseOps.int4_mixed_ratio = normalize_int4_mixed_ratio(int4_mixed_ratio)
        Int8TensorwiseOps.outlier_method = quantization_mode_outlier_method(Int8TensorwiseOps.quantization_mode)
        Int8TensorwiseOps.use_triton = True
        Int8TensorwiseOps.small_batch_fallback_mode = small_batch_fallback
        Int8TensorwiseOps.runtime_backend = runtime_backend
        Int8TensorwiseOps.runtime_uses_triton = runtime_backend in (INT8_BACKEND_TRITON, INT8_BACKEND_TRITON_LEGACY_UNSAFE)
        Int8TensorwiseOps.runtime_uses_legacy_triton = runtime_backend == INT8_BACKEND_TRITON_LEGACY_UNSAFE
        Int8TensorwiseOps.prepack_int8_weights = bool(prepack_weights)
        Int8TensorwiseOps.quantization_profile = profile
        Int8TensorwiseOps.quantization_profile_name = profile_name
        Int8TensorwiseOps._is_prequantized = False
        Int8TensorwiseOps.reset_otf_progress()
        
        quantization_preset = get_model_type_quantization_preset(model_type)
        Int8TensorwiseOps.keep_float_names = list(quantization_preset["keep_float"])
        Int8TensorwiseOps.int4_sensitive_names = list(quantization_preset["int4_sensitive"])
        if on_the_fly_quantization:
            if profile is not None:
                logging.info(
                    "Quantization Toolkit loader: using calibrated quantization profile "
                    f"{profile_name!r} ({profile_fingerprint}); unlisted layers fall back to {quantization_mode}."
                )
            if quantization_mode_uses_mixed_int8(quantization_mode):
                selected_names = _select_int4_mixed_layers_from_safetensors(
                    unet_path,
                    Int8TensorwiseOps.keep_float_names,
                    Int8TensorwiseOps.int4_sensitive_names,
                    Int8TensorwiseOps.int4_mixed_ratio,
                )
                if selected_names is not None:
                    Int8TensorwiseOps.int4_mixed_selected_names = selected_names
                    Int8TensorwiseOps._mixed_profile_initialized = True
                    logging.info(
                        "Quantization Toolkit loader: mixed low-bit profile "
                        f"(kept_int8={len(selected_names)}, "
                        f"ratio={Int8TensorwiseOps.int4_mixed_ratio:.2f}, "
                        f"preset_patterns={len(Int8TensorwiseOps.int4_sensitive_names)})"
                    )
        if on_the_fly_quantization and model_type == MODEL_TYPE_FLUX2_FAST_UNSAFE:
            logging.info("Quantization Toolkit loader: flux2_fast_unsafe selected; using the less conservative Flux2 keep-float preset.")

        # Load model directly - Int8TensorwiseOps handles int8 weights natively
        model = load_diffusion_model(unet_path, model_options=model_options)
        register_static_qkvg_install(model)
        metadata = _read_safetensors_metadata(unet_path)
        if metadata is not None:
            _stash_safetensors_metadata(model, metadata)

        if on_the_fly_quantization:
            Int8TensorwiseOps.summarize_otf_progress()

        return (model,)

