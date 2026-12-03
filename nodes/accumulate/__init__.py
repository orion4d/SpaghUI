import math

from graph_values import Series
from utility_fields import choice, slot, utility


def process(value, mode):
    values = value if isinstance(value, Series) else (value,)
    if mode == "sum":
        return sum(values)
    if mode == "product":
        return math.prod(values)
    if mode == "max":
        return max(values, default=-math.inf)
    return min(values, default=math.inf)


NODE = utility("Accumuler", "Mathématiques", process,
               (slot("values", "Nombres", "number"), choice("operation", "Opération", "sum", [
                   ("sum", "Somme"), ("product", "Produit"), ("max", "Maximum"), ("min", "Minimum")
               ])), collects=True, icon="Σ")
