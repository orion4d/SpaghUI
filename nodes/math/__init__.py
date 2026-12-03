import math
import operator

from utility_fields import choice, number, utility


OPERATIONS = {
    "add": ("Addition · A + B", operator.add), "sub": ("Soustraction · A − B", operator.sub),
    "mul": ("Multiplication · A × B", operator.mul), "div": ("Division · A ÷ B", operator.truediv),
    "pow": ("Puissance · A ^ B", math.pow), "log": ("Logarithme de A en base B", math.log),
    "max": ("Maximum", max), "min": ("Minimum", min), "mod": ("Modulo", operator.mod),
    "percent": ("Pourcentage · A × B / 100", lambda a, b: a * (b / 100)),
}


def process(operation, a, b):
    return OPERATIONS[operation][1](a, b)


NODE = utility("Calcul", "Mathématiques", process,
               (choice("operation", "Opération", "add", ((key, item[0]) for key, item in OPERATIONS.items())),
                number("a", "A"), number("b", "B")), icon="+")
