import numpy as np

from sharpness_tools import blur, luma, replace_luma, sharpness_node
from utility_fields import flag, number


def process(rgb, radius, strength, midtone_softness, luma_only):
    light = luma(rgb)
    distance = np.abs(light - .5)
    mask = np.where(distance <= midtone_softness, (1 + np.cos(distance * np.pi / (2 * midtone_softness))) / 2, 0)
    base = light if luma_only else rgb
    weight = mask if luma_only else mask[..., None]
    result = base + strength * (base - blur(base, radius)) * weight
    return replace_luma(rgb, light, result) if luma_only else result


NODE = sharpness_node(
    "Clarté locale", "Contraste local", process,
    (number("radius", "Rayon", 24, minimum=1, maximum=200, step=1),
     number("strength", "Intensité", .35, minimum=-1, maximum=1, step=.01),
     number("midtone_softness", "Plage des tons moyens", .35, minimum=.05, maximum=.5, step=.01),
     flag("luma_only", "Luminance seule", True)),
    "Renforce ou adoucit le contraste local des tons moyens.",
)
