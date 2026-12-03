from math import ceil, sqrt

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.cluster.vq import kmeans2

from utility_fields import choice, flag, number, slot, utility


LUMA = np.array([.2126, .7152, .0722])


def process(image, num_colors, resolution, style, show_hex):
    sample = image.convert("RGBA")
    sample.thumbnail((150, 150), Image.Resampling.BOX)
    rgba = np.asarray(sample).reshape(-1, 4)
    rgb = rgba[rgba[:, 3] > 0, :3]
    if not len(rgb):
        raise ValueError("The image is completely transparent.")
    colors = np.unique(rgb, axis=0)
    if len(colors) > num_colors:
        centers, _ = kmeans2(rgb.astype(np.float32), num_colors, iter=20, minit="++", seed=0)
        colors = np.unique(np.clip(np.rint(centers), 0, 255).astype(np.uint8), axis=0)
    colors = colors[np.argsort(colors @ LUMA, kind="stable")]
    hex_colors = ["#%02x%02x%02x" % tuple(color) for color in colors]

    columns = len(colors) if style == "line" else ceil(sqrt(len(colors)))
    rows = ceil(len(colors) / columns)
    height = max(1, resolution // columns // 2)
    preview = Image.new("RGBA", (resolution, rows * height))
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=max(1, min(resolution // 40, resolution // columns // 5, height // 2))) if show_hex else None
    for index, (color, code) in enumerate(zip(colors, hex_colors, strict=True)):
        column = index % columns
        left = column * resolution // columns
        right = (column + 1) * resolution // columns
        top = index // columns * height
        draw.rectangle((left, top, right - 1, top + height - 1), fill=tuple(map(int, color)) + (255,))
        if font is not None:
            label_color = "black" if color @ LUMA > 140 else "white"
            draw.text(((left + right) / 2, top + height / 2), code, fill=label_color, font=font, anchor="mm")
    return "\n".join(hex_colors), preview


NODE = utility(
    "Palette de couleurs dominantes", "Palettes", process,
    (slot("image", "Image", "image"), number("num_colors", "Couleurs", 6, minimum=1, maximum=20, step=1),
     number("resolution", "Largeur d’aperçu", 1024, minimum=100, maximum=4096, step=1),
     choice("style", "Disposition", "grid", [("grid", "Grille"), ("line", "Bande")]), flag("show_hex", "Afficher les codes", True)),
    (("out", "Liste hexa", "text"), ("out_preview", "Aperçu", "image")),
    category="Composition", icon="▦",
)
