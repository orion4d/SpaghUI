from math import isfinite

from unit_conversion import finite_result
from utility_fields import slot, utility


TRUE_TEXT = {"true", "1", "t", "y", "yes", "vrai", "o", "oui"}


def process(decimal, integer, text, boolean):
    if decimal is not None:
        value = finite_result(float(decimal))
        return value, int(value), str(value), bool(value)
    if integer is not None:
        value = int(integer)
        return finite_result(float(value)), value, str(value), bool(value)
    if text is not None:
        try:
            value = float(text)
            if not isfinite(value):
                value = 0.0
        except ValueError:
            value = 0.0
        return value, int(value), text, text.strip().casefold() in TRUE_TEXT
    if boolean is not None:
        return float(boolean), int(boolean), str(boolean), boolean
    return 0.0, 0, "", False


NODE = utility(
    "Convertisseur universel", "Conversions", process,
    (slot("decimal", "Décimal", "number", optional=True), slot("integer", "Entier", "number", optional=True),
     slot("text", "Texte", "text", optional=True), slot("boolean", "Booléen", "boolean", optional=True)),
    (("out", "Décimal", "number"), ("out_int", "Entier", "number"), ("out_text", "Texte", "text"),
     ("out_bool", "Booléen", "boolean")), icon="⇄",
    description="Convertit la première entrée renseignée en décimal, entier, texte et booléen.",
)
