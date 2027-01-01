import re
from math import sqrt

from PIL import Image, ImageDraw, ImageFont

from utility_fields import choice, flag, text, utility


ASPECTS = (
    "1:1", "2:3", "3:4", "3:5", "4:5", "5:7", "5:8", "7:9", "9:16", "9:19", "9:21", "9:32",
    "3:2", "4:3", "5:3", "5:4", "7:5", "8:5", "9:7", "16:9", "19:9", "21:9", "32:9",
)
ASPECT_LABELS = {"1:1": "1:1 (Square)", "2:3": "2:3 (Portrait)", "9:16": "9:16 (Vertical video)",
                 "3:2": "3:2 (Landscape)", "16:9": "16:9 (Widescreen)", "21:9": "21:9 (Ultrawide)"}
RATIO = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*:\s*([0-9]+(?:\.[0-9]+)?)")


def calculate(megapixels, aspect_ratio, divisor, custom_ratio, custom_aspect_ratio):
    ratio = custom_aspect_ratio if custom_ratio else aspect_ratio
    match = RATIO.fullmatch(ratio.strip())
    if match is None:
        raise ValueError("Use a ratio such as 16:9 or 1.85:1.")
    across, down = map(float, match.groups())
    if across <= 0 or down <= 0:
        raise ValueError("Both parts of the aspect ratio must be greater than zero.")

    pixels = float(megapixels) * 1_000_000
    aspect = across / down
    width, height = sqrt(pixels * aspect), sqrt(pixels / aspect)
    if width < divisor:
        width, height = divisor, pixels / divisor
    elif height < divisor:
        width, height = pixels / divisor, divisor
    width = max(1, round(width / divisor)) * divisor
    height = max(1, round(height / divisor)) * divisor
    resolution = f"{width} × {height}"
    return width, height, resolution, preview(width, height, resolution)


def preview(width, height, resolution):
    size = 480
    image = Image.new("RGB", (size, size), "#171e2a")
    draw = ImageDraw.Draw(image)
    scale = 368 / max(width, height)
    half_w, half_h = width * scale / 2, height * scale / 2
    x, y = size // 2, 206
    draw.rectangle((x - half_w, y - half_h, x + half_w, y + half_h), fill="#26384c", outline="#8bd0c3", width=2)
    draw.text((x, 419), resolution, fill="#eff5fa", font=ImageFont.load_default(size=24), anchor="mm")
    draw.text((x, 449), f"{width * height / 1_000_000:.2f} MP", fill="#afbfce",
              font=ImageFont.load_default(size=16), anchor="mm")
    return image


NODE = utility("Resolution Calc", "Latents", calculate, (
    choice("megapixels", "Megapixels", "1.0", tuple((f"{n / 10:.1f}", f"{n / 10:.1f}") for n in range(1, 169))),
    choice("aspect_ratio", "Aspect ratio", "1:1", tuple((ratio, ASPECT_LABELS.get(ratio, ratio)) for ratio in ASPECTS)),
    choice("divisible_by", "Divisible by", 64, tuple((n, str(n)) for n in (8, 16, 32, 64))),
    flag("custom_ratio", "Custom ratio", socket=False),
    text("custom_aspect_ratio", "Custom aspect ratio", "1:1", socket=False, maximum=64),
), (("out_width", "Width", "number"), ("out_height", "Height", "number"),
    ("out_resolution", "Resolution", "text"), ("out_preview", "Preview", "image")),
    category="Diffusion", icon="▭", editor="resolution-calc",
    description="Calculates image dimensions from a megapixel target and aspect ratio.")

# Scalar dimensions are safe to resolve while opening a connected editor.
from dataclasses import replace
NODE = replace(NODE, control_provider=True)
