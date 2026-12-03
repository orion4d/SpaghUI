from local_nodes import define


import numpy as np
from PIL import Image
from raster import image_from, pixels


def process(image, mode, rel_x, rel_y, x, y, fill):
    if mode == 0:
        x, y = round(rel_x * image.width / 100), round(rel_y * image.height / 100)
    if fill == 2:
        return image_from(np.roll(pixels(image), (y, x), axis=(0, 1)))
    if fill == 1:
        image = image.convert("RGBA")
    background = (0, 0, 0, 255) if fill == 0 and image.mode == "RGBA" else 0
    canvas = Image.new(image.mode, image.size, background)
    canvas.paste(image, (x, y))
    return canvas


NODE = define(__file__, process)
