from local_nodes import define


import math
from PIL import Image
from raster import size_ok


def process(image, angle, interpolation, expand, fill):
    resample = {0: Image.Resampling.NEAREST, 2: Image.Resampling.BILINEAR, 3: Image.Resampling.BICUBIC}
    if expand:
        radians = math.radians(angle % 360)
        cos, sin = abs(math.cos(radians)), abs(math.sin(radians))
        size_ok(math.ceil(image.width*cos + image.height*sin), math.ceil(image.width*sin + image.height*cos))
    if fill == 1:
        image = image.convert("RGBA")
    fill_value = (0, 0, 0, 255) if fill == 0 and image.mode == "RGBA" else None
    return image.rotate(-angle, resample[interpolation], expand=bool(expand), fillcolor=fill_value)


NODE = define(__file__, process)
