"""Plan SDXL UNet adapters using the shared projection, scaling and mount format."""

from collections import defaultdict
import json
from math import isfinite

from safetensors import SafetensorError, safe_open

from diffusion import lora


def _target(name):
    return lora.target_name(name).removeprefix("unet.")


def _patterns(patterns):
    # The shared parser has already validated and unescaped literal PEFT paths.
    # An explicit component prefix anchors the pattern to the whole module name.
    result = {}
    for key, value in patterns.items():
        path = key.removeprefix("^")
        if path.startswith("unet."):
            key = "^" + path.removeprefix("unet.")
        if key in result and result[key] != value:
            raise ValueError(f"Conflicting LoRA alphas for {key}.")
        result[key] = value
    return result


def _unet_info(metadata):
    """Validate bare PEFT fields and Diffusers UNet fields independently of both CLIPs."""
    if "lora_adapter_metadata" not in metadata:
        return {}
    raw = json.loads(metadata["lora_adapter_metadata"])
    if not isinstance(raw, dict):
        raise ValueError("Invalid LoRA metadata.")

    info = {}
    for prefix in ("unet.", ""):
        fields = {key.removeprefix(prefix): value for key, value in raw.items()
                  if key.startswith(prefix) and "." not in key.removeprefix(prefix)}
        if not fields:
            continue
        # The shared validator accepts PEFT metadata and returns transformer-scoped
        # keys for scaling. Never forward another component's scoped options.
        validated = lora._adapter_info({"lora_adapter_metadata": json.dumps(fields)})
        for key, value in validated.items():
            if key == "transformer.alpha_pattern":
                value = _patterns(value)
            if key in info and info[key] != value:
                raise ValueError(f"Conflicting LoRA metadata · {key.removeprefix('transformer.')}")
            info[key] = value
    return info


def _pairs(keys):
    pairs = defaultdict(dict)
    for key in sorted(keys):
        if _target(key).startswith(lora.TEXT_PREFIXES):
            continue
        if ".dora_scale" in key or ".lora_magnitude_vector" in key:
            raise ValueError("DoRA adapters are unsupported.")
        if key.endswith(".bias") and lora._BIAS_SUFFIX.fullmatch(key):
            raise ValueError(f"Unsupported LoRA bias tensor · {key}")
        if match := lora.PAIR_SUFFIX.fullmatch(key):
            name, suffix = match.groups()
            side = "down" if suffix in lora.DOWN_SUFFIXES else "up"
            if side in pairs[name]:
                raise ValueError(f"Duplicate LoRA tensor for {name}.")
            pairs[name][side] = key
    if not pairs:
        raise ValueError("No compatible diffusion LoRA tensor pairs were found.")
    return pairs


def _patches(file, targets, strength):
    metadata = file.metadata() or {}
    info = _unet_info(metadata)
    keys = set(file.keys())
    for name, pair in _pairs(keys).items():
        path = _target(name)
        target = targets.get(path)
        if target is None or len(pair) != 2:
            raise ValueError(f"Incompatible or incomplete model projection · {name}")
        down, up = file.get_slice(pair["down"]), file.get_slice(pair["up"])
        shape = down.get_shape()
        if (len(shape) != 2 or shape[0] < 1 or shape[1] != target.module.in_features
                or up.get_shape() != [target.width, shape[0]]
                or any(t.get_dtype() not in {"F16", "BF16", "F32", "F64"} for t in (down, up))):
            raise ValueError(f"LoRA dimensions or dtype do not match the diffusion model · {name}")
        rank = shape[0]
        # Explicit alpha belongs to the exact file key. Otherwise match PEFT
        # patterns against the normalized path, without probing alias tensors.
        if name + ".alpha" in keys:
            scale = lora.scaling(file, keys, name, rank, info, metadata)
        else:
            scale = lora.scaling(file, (), path, rank, info, metadata)
        scale *= strength
        if not isfinite(scale):
            raise ValueError(f"Invalid LoRA scale for {name}.")
        yield lora.Patch(target, pair["down"], pair["up"], scale, rank)


def plan_loras(model, adapters, checkpoint):
    targets = lora.projections(model)
    plans, resident_bytes, scratch_width = [], 0, 0
    for adapter in adapters:
        checkpoint()
        try:
            with safe_open(adapter.path, framework="pt", device="cpu") as file:
                patches = list(_patches(file, targets, adapter.strength))
        except (ValueError, TypeError, OverflowError, SafetensorError, OSError) as exc:
            raise ValueError(f"LoRA {adapter.path.name} · {exc}") from exc
        for patch in patches:
            width = patch.target.module.in_features + patch.target.width
            resident_bytes += 2 * patch.rank * width
            scratch_width = max(scratch_width, patch.rank + width)
        plans.append((adapter, patches))
    return plans, resident_bytes, scratch_width
