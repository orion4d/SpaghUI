import numpy as np

from sharpness_tools import blur, luma, sharpness_node
from utility_fields import choice, flag, number


def process(rgb, radius, amount, blend_mode, opacity, work_on_luma):
    base = luma(rgb) if work_on_luma else rgb
    detail = base - blur(base, radius)
    layer = np.clip(.5 + amount * detail, 0, 1)
    if work_on_luma:
        layer = layer[..., None]
    if blend_mode == "overlay":
        blended = np.where(rgb <= .5, 2 * rgb * layer, 1 - 2 * (1 - rgb) * (1 - layer))
    else:
        blended = (1 - 2 * layer) * rgb**2 + 2 * layer * rgb
    return rgb + opacity * (blended - rgb)


NODE = sharpness_node(
    "Netteté passe-haut", "Netteté", process,
    (number("radius", "Rayon", 3, minimum=0, maximum=100, step=.1),
     number("amount", "Intensité", 1, minimum=0, maximum=3, step=.05),
     choice("blend_mode", "Fusion", "overlay", [("overlay", "Incrustation"), ("soft_light", "Lumière tamisée")]),
     number("opacity", "Opacité", 1, minimum=0, maximum=1, step=.01),
     flag("work_on_luma", "Détails de luminance", True)),
    "Isole les hautes fréquences et les fusionne avec l’image.",
)
