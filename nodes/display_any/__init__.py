import json
from itertools import islice

from graph_values import Series, json_value
from utility_fields import slot, utility


def process(value):
    if isinstance(value, Series):
        sample = [json_value(item) for item in islice(value, 100)]
        rendered = json.dumps(sample, ensure_ascii=False, indent=2)
        if value.length > len(sample):
            rendered += f"\n… {value.length} values total"
        return rendered
    value = json_value(value)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


NODE = utility(
    "Afficher toute valeur", "Valeurs", process, (slot("value", "Valeur"),),
    (("out", "Affichage", "text"),), icon="◉", editor="display", terminal=True, collects=True,
    description="Inspecte tout type de valeur. Les images et les sons affichent leurs caractéristiques.",
)
