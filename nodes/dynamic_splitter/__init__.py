import json

from graph_values import DeferredOutput, InactiveOutput
from utility_fields import slot, text, utility


MAX_OUTPUTS = 32
DEFAULT = '[{"label":"Output 1"},{"label":"Output 2"}]'


def split(value, config):
    configs = json.loads(config)
    if not isinstance(configs, list) or len(configs) > MAX_OUTPUTS or any(not isinstance(item, dict) for item in configs):
        raise ValueError(f"You can configure up to {MAX_OUTPUTS} outputs.")
    active = {i: item.get("label") or f"Output {i + 1}" for i, item in enumerate(configs)
              if item.get("enabled", True) and not item.get("removed", False)}
    source = DeferredOutput(value)
    blocked = InactiveOutput("This splitter output is disabled.")
    log = ", ".join(map(str, active.values()))
    return (f"{len(active)} active output(s) · {log}",
            *(source if index in active else blocked for index in range(MAX_OUTPUTS)))


NODE = utility("Répartiteur dynamique", None, split, (
    slot("input", "Entrée", lazy=True), text("config_json", "Sorties", DEFAULT, socket=False),
), (("out", "Journal", "text"),
    *((f"out_{i}", f"Output {i}", "any") for i in range(1, MAX_OUTPUTS + 1))),
    category="Routing", icon="⇶", editor="dynamic-splitter",
    description="Distribue une valeur sur les sorties actives.")
