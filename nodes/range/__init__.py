from graph_values import Series
from utility_fields import flag, number, utility


def process(start, include_start, stop, include_stop):
    first = start if include_start else start + 1
    last = stop if include_stop else stop - 1
    length = max(0, last - first + 1)
    if length > 10000:
        raise ValueError("A range is limited to 10,000 values.")
    return Series(length, lambda index: first + index)


NODE = utility("Plage de nombres", "Valeurs", process,
               (number("start", "Début", step=1), flag("include_start", "Inclure le début", True),
                number("stop", "Fin", 10, step=1), flag("include_stop", "Inclure la fin")),
               (("out", "Série de nombres", "number"),), icon="↦")
