import math

from utility_fields import choice, number, utility


def process(value, operation, scale, multiple, base):
    rounding = {"floor": math.floor, "ceil": math.ceil, "nearest": lambda x: math.floor(x + .5)}[operation]
    if scale == "integer":
        return rounding(value)
    if scale == "multiple":
        if multiple <= 0:
            raise ValueError("The multiple must be positive.")
        return rounding(value / multiple) * multiple
    if value <= 0 or base <= 1:
        raise ValueError("Rounding to a power requires a positive value and a base greater than 1.")
    return base ** rounding(math.log(value, base))


NODE = utility("Arrondir", "Mathématiques", process,
               (number("value", "Nombre"), choice("operation", "Arrondi", "nearest", [
                   ("nearest", "Au plus proche"), ("floor", "Inférieur"), ("ceil", "Supérieur")
               ]), choice("scale", "Échelle", "integer", [
                   ("integer", "Entier"), ("multiple", "Multiple"), ("power", "Puissance")
               ]), number("multiple", "Multiple", 10), number("base", "Base", 2)), icon="≈")
