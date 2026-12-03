import math

from raster import color_as
from utility_fields import choice, color, utility


def process(value, mode):
    values = color_as(value, 4)
    if mode == "color":
        return tuple({"kind": "grayscale", "values": [float(value)]} for value in values)
    if mode == "percent":
        return tuple(round(float(value) * 100, 1) for value in values)
    return tuple(math.floor(float(value) * 255 + .5) for value in values)


NODE = utility("Séparer une couleur", "Couleurs", process,
               (color(), choice("mode", "Sorties", "byte", [
                   ("byte", "Entiers 0–255"), ("percent", "Pourcentages"), ("color", "Couleurs en gris")
               ])),
               (("out_r", "Rouge", "any"), ("out_g", "Vert", "any"),
                ("out_b", "Bleu", "any"), ("out_a", "Alpha", "any")), icon="◉")
