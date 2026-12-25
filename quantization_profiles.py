import fnmatch
import hashlib
import json
from pathlib import Path


PROFILE_NONE = "none"
PROFILE_SCHEMA_VERSION = 1
PROFILE_DIRECTORY = Path(__file__).resolve().parent / "quantization_profiles"
DEFAULT_GROUP_SIZES = {
	4: 32,
	5: 64,
	6: 64,
}
VALID_GROUP_SIZES = frozenset((16, 32, 64))


class QuantizationProfileError(ValueError):
	pass


def normalize_profile_layer_name(name):
	value = str(name or "").strip().strip(".")
	if value.endswith(".weight"):
		value = value[:-len(".weight")]
	for prefix in (
		"model.diffusion_model.",
		"diffusion_model.",
		"_orig_mod.model.diffusion_model.",
		"_orig_mod.diffusion_model.",
	):
		if value.startswith(prefix):
			value = value[len(prefix):]
			break
	return value


def _normalize_layer_spec(spec, context):
	if isinstance(spec, int):
		spec = {"bits": spec}
	if not isinstance(spec, dict):
		raise QuantizationProfileError(f"{context}: layer entry must be an object or an integer bit width.")

	try:
		bits = int(spec.get("bits"))
	except (TypeError, ValueError) as error:
		raise QuantizationProfileError(f"{context}: bits must be 4, 5, 6, or 8.") from error
	if bits not in (4, 5, 6, 8):
		raise QuantizationProfileError(f"{context}: bits must be 4, 5, 6, or 8, got {bits}.")

	normalized = {"bits": bits}
	if bits == 8:
		if spec.get("group_size") is not None:
			raise QuantizationProfileError(f"{context}: W8A8 layers do not use a grouped weight size.")
		return normalized

	group_size = spec.get("group_size", DEFAULT_GROUP_SIZES[bits])
	try:
		group_size = int(group_size)
	except (TypeError, ValueError) as error:
		raise QuantizationProfileError(f"{context}: group_size must be one of 16, 32, or 64.") from error
	if group_size not in VALID_GROUP_SIZES:
		raise QuantizationProfileError(
			f"{context}: group_size must be one of 16, 32, or 64, got {group_size}."
		)
	normalized["group_size"] = group_size
	return normalized


def validate_quantization_profile(profile):
	if isinstance(profile, (str, Path)):
		return load_quantization_profile(profile)
	if not isinstance(profile, dict):
		raise QuantizationProfileError("Quantization profile must be a JSON object.")
	try:
		schema = int(profile.get("schema", PROFILE_SCHEMA_VERSION))
	except (TypeError, ValueError) as error:
		raise QuantizationProfileError(
			f"Unsupported quantization profile schema {profile.get('schema')!r}."
		) from error
	if schema != PROFILE_SCHEMA_VERSION:
		raise QuantizationProfileError(f"Unsupported quantization profile schema {profile.get('schema')!r}.")

	layers = profile.get("layers", {})
	if not isinstance(layers, dict):
		raise QuantizationProfileError("Quantization profile 'layers' must be an object.")
	normalized_layers = {}
	for raw_name, raw_spec in layers.items():
		name = normalize_profile_layer_name(raw_name)
		if not name:
			raise QuantizationProfileError("Quantization profile contains an empty layer name.")
		normalized_layers[name] = _normalize_layer_spec(raw_spec, f"layer {name!r}")

	raw_patterns = profile.get("patterns", [])
	if not isinstance(raw_patterns, list):
		raise QuantizationProfileError("Quantization profile 'patterns' must be an array.")
	patterns = []
	for index, entry in enumerate(raw_patterns):
		if not isinstance(entry, dict) or not isinstance(entry.get("pattern"), str):
			raise QuantizationProfileError(f"patterns[{index}] must contain a string 'pattern'.")
		pattern = normalize_profile_layer_name(entry["pattern"])
		if not pattern:
			raise QuantizationProfileError(f"patterns[{index}] contains an empty pattern.")
		patterns.append({
			"pattern": pattern,
			**_normalize_layer_spec(entry, f"pattern {pattern!r}"),
		})

	normalized = dict(profile)
	normalized["schema"] = PROFILE_SCHEMA_VERSION
	normalized["layers"] = normalized_layers
	normalized["patterns"] = patterns
	return normalized


def load_quantization_profile(path):
	path = Path(path)
	try:
		profile = json.loads(path.read_text(encoding="utf-8"))
	except (OSError, json.JSONDecodeError) as error:
		raise QuantizationProfileError(f"Failed to read quantization profile {path}: {error}") from error
	normalized = validate_quantization_profile(profile)
	normalized.setdefault("name", path.stem)
	return normalized


def list_quantization_profiles():
	if not PROFILE_DIRECTORY.is_dir():
		return ()
	return tuple(sorted(
		path.stem
		for path in PROFILE_DIRECTORY.glob("*.json")
		if path.is_file()
	))


def resolve_quantization_profile(selection):
	if selection is None or selection is False:
		return None
	if isinstance(selection, dict):
		return validate_quantization_profile(selection)
	if isinstance(selection, Path):
		return load_quantization_profile(selection)
	value = str(selection).strip()
	if not value or value.lower() == PROFILE_NONE:
		return None
	path = Path(value)
	if path.is_file():
		return load_quantization_profile(path)
	candidate = PROFILE_DIRECTORY / f"{value}.json"
	if not candidate.is_file():
		raise QuantizationProfileError(
			f"Unknown quantization profile {value!r}. Available profiles: "
			f"{', '.join(list_quantization_profiles()) or PROFILE_NONE}."
		)
	return load_quantization_profile(candidate)


def validate_profile_model_type(profile, model_type):
	if profile is None:
		return
	expected = profile.get("model_type")
	if not expected or model_type in (None, "", "auto", expected):
		return
	raise QuantizationProfileError(
		f"Quantization profile {profile.get('name', '<unnamed>')!r} targets {expected!r}, "
		f"but model_type is {model_type!r}."
	)


def get_profile_layer_spec(profile, layer_name):
	if profile is None:
		return None
	name = normalize_profile_layer_name(layer_name)
	spec = profile.get("layers", {}).get(name)
	if spec is not None:
		return spec
	for entry in profile.get("patterns", ()):
		if fnmatch.fnmatchcase(name, entry["pattern"]):
			return {key: value for key, value in entry.items() if key != "pattern"}
	return None


def quantization_profile_bits(profile):
	if profile is None:
		return frozenset()
	bits = {
		int(spec["bits"])
		for spec in profile.get("layers", {}).values()
	}
	bits.update(
		int(entry["bits"])
		for entry in profile.get("patterns", ())
	)
	return frozenset(bits)


def fingerprint_quantization_profile(profile):
	if profile is None:
		return PROFILE_NONE
	payload = {
		"name": profile.get("name", ""),
		"model_type": profile.get("model_type", ""),
		"layers": profile.get("layers", {}),
		"patterns": profile.get("patterns", []),
	}
	encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
	return hashlib.sha256(encoded).hexdigest()[:16]
