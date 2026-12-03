"""Resize to a total pixel target while keeping the source aspect ratio."""

from math import sqrt

from raster import resized
from utility_fields import choice, number, slot, utility


METHODS = {
    "nearest-exact": 0,
    "bilinear": 2,
    "area": 4,
    "bicubic": 3,
    "lanczos": 1,
}


def process(image, upscale_method, megapixels, divisible_by=1):
    if divisible_by not in (1, 8, 16, 32, 64):
        raise ValueError("Choose a valid Divisible by value.")
    # The default 1 preserves the original total-pixel sizing behavior.
    scale = sqrt(megapixels * 1024 * 1024 / (image.width * image.height))
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    width = max(divisible_by, width // divisible_by * divisible_by)
    height = max(divisible_by, height // divisible_by * divisible_by)
    return resized(image, width, height, METHODS[upscale_method])


NODE = utility(
    "Scale Image to Total Pixels", "Resize", process,
    (
        slot("image", "Image", "image"),
        choice("upscale_method", "Upscale method", "nearest-exact",
               tuple((method, method) for method in METHODS)),
        number("megapixels", "Megapixels", 1.0, minimum=0.01, maximum=16.0, step=0.01),
        choice("divisible_by", "Divisible by", 1, tuple((value, str(value)) for value in (1, 8, 16, 32, 64))),
    ),
    (("out", "Image", "image"),),
    category="Dimensions", icon="↗",
    description="Resizes to a total pixel target without cropping, preserving aspect ratio and alpha. "
                "Uses ComfyUI's convention: 1 MP = 1024 × 1024 pixels. Divisible by rounds dimensions down to a compatible grid.",
)
