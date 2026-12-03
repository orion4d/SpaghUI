import re

from nodes.math_expression import process as evaluate_expression
from unit_conversion import RESULT
from utility_fields import choice, number, number_text, utility


PAIRS = ("ab", "ac", "bc")
OPERATIONS = [f"{a}{op}{b}" for a, b in PAIRS for op in ("+", "-", "*", "/", "^", " mod ")]
OPERATIONS += [f"{name}({a},{b})" for a, b in PAIRS for name in ("min", "max")]
OPERATIONS += ["a+b+c", "a*b*c"]
OPERATIONS += [f"{name}({letter})" for letter in "abc"
               for name in ("sin", "cos", "tan", "sqrt", "log", "abs", "round")]
VARIABLE = re.compile(r"\b[abc]\b")


def process(a, b, c, function):
    result = evaluate_expression(function.replace(" mod ", "%"), a, b, c)
    values = dict(zip("abc", (a, b, c), strict=True))
    equation = VARIABLE.sub(lambda match: number_text(values[match[0]]), function)
    return float(result), f"{equation} = {number_text(result)}"


NODE = utility(
    "Calculatrice scientifique", "Mathématiques", process,
    (*(number(letter, letter.upper(), step=.01) for letter in "abc"),
     choice("function", "Fonction", "a+b", [(item, item) for item in OPERATIONS])),
    RESULT, icon="ƒ", description="Opérations à trois entrées et fonctions trigonométriques en radians.",
)
