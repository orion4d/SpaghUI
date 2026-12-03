import json
from dataclasses import replace
from math import isfinite

from diffusion.values import LoraAdapter, component
from utility_fields import slot, text, utility

from .files import lora_path, read_triggers, split_triggers, unique_triggers


def apply_stack(model, state):
    try:
        stack = json.loads(state)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid LoRA stack.") from exc
    rows = stack if isinstance(stack, list) else stack.get("rows", []) if isinstance(stack, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Invalid LoRA stack.")
    model = component(model, "diffusion_model")
    if isinstance(stack, dict) and stack.get("stack_enabled") is False:
        return model, ""

    adapters, triggers = [], []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid LoRA row.")
        name = row.get("name", "")
        if row.get("enabled") is False or not name:
            continue
        strength = row.get("strength", 1)
        if type(strength) not in (int, float) or not isfinite(strength):
            raise ValueError("LoRA strength must be a finite number.")
        strength = max(-1.0, min(2.0, strength))
        path = lora_path(name)
        if strength:
            stamp = path.stat()
            adapters.append(LoraAdapter(path, (stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_size), strength))
        trigger = row.get("trigger_text")
        if not isinstance(trigger, str):
            trigger, _ = read_triggers(path)
        triggers.extend(split_triggers(trigger))
    if adapters:
        model = replace(model, loras=(*model.loras, *adapters))
    return model, ", ".join(unique_triggers(triggers))


NODE = utility(
    "Model Only LoRA Stack", "Models", apply_stack,
    (slot("model", "Model", "diffusion_model", accepts=("diffusion_model", "diffusion_models")),
     text("stack", "LoRA stack", '{"stack_enabled":true,"rows":[]}', socket=False)),
    (("out", "Model", "diffusion_model"), ("triggers", "Triggers", "text")),
    category="Diffusion", icon="▰", editor="lora-stack", volatile=True,
    description="Stack model-only LoRAs on Qwen Image 2.1 or Krea 2 and output their trigger words.",
)
