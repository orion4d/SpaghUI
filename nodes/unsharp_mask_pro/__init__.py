import numpy as np

from sharpness_tools import blur, luma, replace_luma, sharpness_node
from utility_fields import flag, number


def process(rgb, radius, amount, threshold, luma_only):
    base = luma(rgb) if luma_only else rgb
    detail = base - blur(base, radius)
    result = base + amount * np.where(np.abs(detail) > threshold, detail, 0)
    return replace_luma(rgb, base, result) if luma_only else result


NODE = sharpness_node(
    "Masque flou Pro", "Netteté", process,
    (number("radius", "Rayon", 2, minimum=0, maximum=100, step=.1),
     number("amount", "Intensité", 1, minimum=0, maximum=5, step=.05),
     number("threshold", "Seuil (0–1)", 0, minimum=0, maximum=.2, step=.005),
     flag("luma_only", "Luminance seule", True)),
    "Accentue les détails dont le contraste dépasse le seuil, avec un mode luminance.",
)
