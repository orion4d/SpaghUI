import numpy as np

from sharpness_tools import guided_luma, luma, replace_luma, sharpness_node
from utility_fields import number


def process(rgb, radius, amount, reduce_noise, fade_shadows, fade_highlights):
    light = luma(rgb)
    detail = light - guided_luma(light, radius * 2)
    if reduce_noise:
        amplitude = np.abs(detail)
        detail *= (amplitude / (amplitude + .03)) ** reduce_noise
    detail *= (1 - fade_shadows * (1 - light)) * (1 - fade_highlights * light)
    return replace_luma(rgb, light, light + amount * detail)


NODE = sharpness_node(
    "Netteté optimisée", "Netteté", process,
    (number("radius", "Rayon", 1.8, minimum=0, maximum=50, step=.1),
     number("amount", "Intensité", 1.2, minimum=0, maximum=5, step=.05),
     number("reduce_noise", "Réduction du bruit", .15, minimum=0, maximum=1, step=.01),
     number("fade_shadows", "Protection des ombres", .2, minimum=0, maximum=1, step=.01),
     number("fade_highlights", "Protection des hautes lumières", .2, minimum=0, maximum=1, step=.01)),
    "Accentue la luminance avec un filtre guidé, en protégeant les contours et les extrêmes.",
)
