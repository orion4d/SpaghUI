import re

from PIL import Image, ImageColor

from raster import size_ok
from utility_fields import number, text, utility


HEX = re.compile(r"#?(?:[a-fA-F0-9]{3}|[a-fA-F0-9]{6})")


def process(code, width, height):
    code = code.strip()
    if not HEX.fullmatch(code):
        raise ValueError("Enter a color in #RGB or #RRGGBB format.")
    return Image.new("RGB", size_ok(width, height), ImageColor.getrgb("#" + code.lstrip("#")))


NODE = utility("Hexa vers image", "Palettes", process,
               (text("hex", "Code hexa", "#ffffff", maximum=16, accepts_number=False),
                number("width", "Largeur", 1024, minimum=1, maximum=8192, step=1),
                number("height", "Hauteur", 1024, minimum=1, maximum=8192, step=1)),
               (("out", "Image", "image"),), category="Composition", icon="◉")
