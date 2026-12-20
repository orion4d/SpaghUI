"""Apply LoRA residuals to diffusion projections while keeping their base weights packed."""

import json
import re
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite, sqrt

from safetensors import SafetensorError, safe_open
from torch import bfloat16, nn
from torch.nn import functional as F

from .convrot import ConvRotEmbedding, ConvRotLinear, ConvRotW4A4Linear
from .krea2_weights import ScaledLinear


_FACTOR = r"^(.+)\.(lora_A|lora_B|lora_down|lora_up|lora\.down|lora\.up)(?:\.default)?"
PAIR_SUFFIX = re.compile(_FACTOR + r"\.weight$")
_BIAS_SUFFIX = re.compile(_FACTOR + r"\.bias$")
DOWN_SUFFIXES = {"lora_A", "lora_down", "lora.down"}
TEXT_PREFIXES = ("text_encoder.", "text_encoder_2.", "lora_te_", "lora_te1_", "lora_te2_")


@dataclass(frozen=True)
class Projection:
    module: nn.Module
    offset: int
    width: int


@dataclass(frozen=True)
class Patch:
    target: Projection
    down: str
    up: str
    scale: float
    rank: int = 0


def projections(model):
    targets = {}
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, ConvRotLinear, ConvRotW4A4Linear, ScaledLinear)) or isinstance(module, ConvRotEmbedding):
            continue
        targets[name] = Projection(module, 0, module.out_features)
        if name.endswith(".img_mlp.gate_up"):
            prefix = name.removesuffix("gate_up")
            width = module.out_features // 2
            targets[prefix + "gate_layer"] = Projection(module, 0, width)
            targets[prefix + "proj"] = Projection(module, width, width)
    for alias, name in getattr(model, "lora_aliases", {}).items():
        if name in targets:
            targets[alias] = targets[name]
    targets.update({"lora_unet_" + name.replace(".", "_"): target for name, target in tuple(targets.items())})
    return targets


def target_name(name):
    name = name.removeprefix("base_model.model.").removeprefix("model.diffusion_model.")
    return name.removeprefix("diffusion_model.").removeprefix("transformer.")


def _alpha_patterns(patterns, alpha):
    """Normalize literal PEFT module paths without executing regexes from a checkpoint."""
    if not isinstance(patterns, dict):
        raise ValueError("Invalid LoRA alpha pattern.")
    result = {}
    for key, raw in patterns.items():
        path = key.removeprefix("^").removesuffix("$").replace(r"\.", ".")
        if not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", path):
            raise ValueError(f"Unsupported LoRA alpha pattern · {key}")
        if key.startswith("^") or path != target_name(path):
            path = "^" + target_name(path)
        value = alpha(raw)
        if path in result and result[path] != value:
            raise ValueError(f"Conflicting LoRA alphas for {path}.")
        result[path] = value
    return result


def _adapter_info(metadata):
    """Read both PEFT model saves and Diffusers pipeline saves once per adapter."""
    raw = json.loads(metadata.get("lora_adapter_metadata", "{}"))
    if not isinstance(raw, dict):
        raise ValueError("Invalid LoRA metadata.")

    def alpha(value):
        if isinstance(value, bool):
            raise ValueError("Invalid LoRA alpha.")
        value = float(value)
        if not isfinite(value):
            raise ValueError("Invalid LoRA alpha.")
        return value

    # Keep text-encoder settings separate from the diffusion projections.
    info = {}
    unsupported = ("use_dora", "fan_in_fan_out", "lora_bias")
    for field in ("lora_alpha", "alpha_pattern", "use_rslora", *unsupported):
        scoped = "transformer." + field
        for key in (scoped, field):
            if key not in raw:
                continue
            value = raw[key]
            if field == "lora_alpha":
                value = alpha(value)
            elif field == "alpha_pattern":
                value = _alpha_patterns(value, alpha)
            elif value not in (False, True):
                raise ValueError(f"Invalid LoRA flag · {key}")
            if scoped in info and info[scoped] != value:
                raise ValueError(f"Conflicting LoRA metadata · {field}")
            info[scoped] = value
    for field in unsupported:
        if info.get("transformer." + field):
            raise ValueError(f"Unsupported LoRA option · {field}")
    return info


def scaling(file, file_keys, name, rank, info, metadata):
    alpha_key = name + ".alpha"
    if alpha_key in file_keys:
        alpha = file.get_tensor(alpha_key)
        if alpha.numel() != 1:
            raise ValueError(f"Invalid LoRA alpha for {name}.")
        alpha = alpha.item()
    else:
        pattern = info.get("transformer.alpha_pattern", {})
        alpha = info.get("transformer.lora_alpha", metadata.get("ss_network_alpha", rank))
        target = target_name(name)
        matched = False
        for suffix, value in pattern.items():
            # Diffusers anchors per-layer alphas for mixed ranks. Match the
            # full module path literally, including the block index.
            if suffix.startswith("^"):
                matches = target == target_name(suffix[1:])
            else:
                matches = target == suffix or target.endswith("." + suffix)
            if matches:
                if matched and alpha != value:
                    raise ValueError(f"Conflicting LoRA alpha patterns for {target}.")
                alpha = value
                matched = True
    alpha = float(alpha)
    if not isfinite(alpha):
        raise ValueError(f"Invalid LoRA alpha for {name}.")
    return alpha / (sqrt(rank) if info.get("transformer.use_rslora") else rank)


def plan_loras(model, adapters, checkpoint):
    targets = projections(model)
    plans, resident_bytes, scratch_width = [], 0, 0
    for adapter in adapters:
        checkpoint()
        try:
            with safe_open(adapter.path, framework="pt", device="cpu") as file:
                metadata = file.metadata() or {}
                info = _adapter_info(metadata)
                pairs = defaultdict(dict)
                file_keys = set(file.keys())
                for key in sorted(file_keys):
                    if target_name(key).startswith(TEXT_PREFIXES):
                        continue
                    if ".dora_scale" in key or ".lora_magnitude_vector" in key:
                        raise ValueError("DoRA adapters are unsupported.")
                    if key.endswith(".bias") and _BIAS_SUFFIX.fullmatch(key):
                        raise ValueError(f"Unsupported LoRA bias tensor · {key}")
                    if match := PAIR_SUFFIX.fullmatch(key):
                        name, suffix = match.groups()
                        side = "down" if suffix in DOWN_SUFFIXES else "up"
                        if side in pairs[name]:
                            raise ValueError(f"Duplicate LoRA tensor for {name}.")
                        pairs[name][side] = key
                if not pairs:
                    raise ValueError("No compatible diffusion LoRA tensor pairs were found.")
                patches = []
                for name, keys in pairs.items():
                    target = targets.get(target_name(name))
                    if target is None or len(keys) != 2:
                        raise ValueError(f"Incompatible or incomplete model projection · {name}")
                    down, up = keys["down"], keys["up"]
                    down_slice, up_slice = file.get_slice(down), file.get_slice(up)
                    down_shape, up_shape = down_slice.get_shape(), up_slice.get_shape()
                    if (len(down_shape) != 2 or down_shape[0] < 1 or down_shape[1] != target.module.in_features
                            or up_shape != [target.width, down_shape[0]]
                            or any(t.get_dtype() not in {"F16", "BF16", "F32", "F64"} for t in (down_slice, up_slice))):
                        raise ValueError(f"LoRA dimensions or dtype do not match the diffusion model · {name}")
                    rank = down_shape[0]
                    scale = scaling(file, file_keys, name, rank, info, metadata) * adapter.strength
                    if not isfinite(scale):
                        raise ValueError(f"Invalid LoRA scale for {name}.")
                    patches.append(Patch(target, down, up, scale, rank))
                    resident_bytes += 2 * rank * (down_shape[1] + target.width)
                    scratch_width = max(scratch_width, rank + target.width + target.module.in_features)
                plans.append((adapter, patches))
        except (ValueError, TypeError, OverflowError, SafetensorError, OSError) as exc:
            raise ValueError(f"LoRA {adapter.path.name} · {exc}") from exc
    return plans, resident_bytes, scratch_width


def add_residuals(factors):
    def apply(module, args, kwargs, output):
        values = args[0]
        if kwargs.get("input_act") == "swiglu":
            gate, up = values.chunk(2, dim=-1)
            values = F.silu(gate).mul_(up)
        values = values.to(bfloat16)
        for index, (offset, scale) in enumerate(factors):
            storage = module._spagh_lora
            down, up = getattr(storage, f"down_{index}"), getattr(storage, f"up_{index}")
            delta = F.linear(F.linear(values, down), up)
            output[..., offset:offset + up.shape[0]].add_(delta, alpha=scale)
            # Only one full-width residual is budgeted, even for stacked LoRAs.
            del delta
        return output
    return apply


def mount_loras(plans, device, checkpoint):
    layers = defaultdict(list)
    for adapter, patches in plans:
        path = adapter.path
        try:
            stamp = path.stat()
            if (stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_size) != adapter.signature:
                raise ValueError("The file changed during this run. Run the workflow again.")
            with safe_open(path, framework="pt", device="cpu") as file:
                for patch in patches:
                    checkpoint()
                    down = file.get_tensor(patch.down).to(device=device, dtype=bfloat16)
                    up = file.get_tensor(patch.up).to(device=device, dtype=bfloat16)
                    layers[patch.target.module].append((patch.target.offset, down, up, patch.scale))
        except (OSError, SafetensorError, ValueError) as exc:
            raise ValueError(f"LoRA {path.name} · {exc}") from exc
    hooks = []
    # A failed mount must not leave a partial adapter in a cached model.
    with ExitStack() as rollback:
        for layer, factors in layers.items():
            storage = nn.Module()
            for index, (_, down, up, _) in enumerate(factors):
                storage.register_buffer(f"down_{index}", down)
                storage.register_buffer(f"up_{index}", up)
            previous = layer._modules.get("_spagh_lora")
            layer.add_module("_spagh_lora", storage)
            if previous is None:
                rollback.callback(delattr, layer, "_spagh_lora")
            else:
                rollback.callback(layer.add_module, "_spagh_lora", previous)
            hook = layer.register_forward_hook(
                add_residuals([(offset, scale) for offset, _, _, scale in factors]), with_kwargs=True)
            rollback.callback(hook.remove)
            hooks.append(hook)
        rollback.pop_all()
    return hooks
