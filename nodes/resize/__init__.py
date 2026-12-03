from PIL import Image

from nodes import Node, NumberField


def process(params, image):
    width = int(NODE.number(params, "width"))
    height = int(NODE.number(params, "height"))
    if width * height > 24_000_000:
        raise ValueError("Output exceeds 24 megapixels.")
    return image.resize((width, height), Image.Resampling.LANCZOS)


NODE = Node("Dimensions", "↗", "Image", process, fields={
    "width": NumberField("Largeur (px)", 256, 16, 8192),
    "height": NumberField("Hauteur (px)", 256, 16, 8192),
})
