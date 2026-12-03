"""Common controls and output formatting for unit conversions."""

from math import isfinite

from nodes import english_label
from utility_fields import choice, number, number_text, utility


RESULT = (("out", "Résultat", "number"), ("out_text", "Calcul", "text"))


def finite_result(value):
    if not isfinite(value):
        raise ValueError("The result exceeds the finite numeric range.")
    return value


def unit_node(name, units, source, target):
    options = [(label, label) for label in units]

    def convert(value, from_unit, to_unit):
        result = finite_result(value * (units[from_unit] / units[to_unit]))
        return result, f"{number_text(value)} {english_label(from_unit)} = {number_text(result)} {english_label(to_unit)}"

    return utility(name, "Conversions", convert,
                   (number("value", "Valeur", 1), choice("from_unit", "De", source, options),
                    choice("to_unit", "Vers", target, options)), RESULT, icon="⇄")
