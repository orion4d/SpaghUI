from sharpness_tools import blur, luma, replace_luma, sharpness_node
from utility_fields import flag, number


def process(rgb, radius, strength, luma_only):
    base = luma(rgb) if luma_only else rgb
    result = base + strength * (base - blur(base, radius))
    return replace_luma(rgb, base, result) if luma_only else result


NODE = sharpness_node(
    "Texture locale", "Contraste local", process,
    (number("radius", "Rayon", 2, minimum=.3, maximum=10, step=.1),
     number("strength", "Intensité", .4, minimum=-1, maximum=1, step=.01),
     flag("luma_only", "Luminance seule", True)),
    "Accentue ou atténue les détails fins et les textures de surface.",
)
