from local_nodes import define


import numpy as np
from PIL import Image
from raster import image_from, pixels, require_same


def process(expression, *images):
    images = [image for image in images if image is not None]
    if not images:
        raise ValueError("Relie au moins une image.")
    require_same(*images)
    result = Image.new("RGBA", images[0].size)
    operation = {"median": np.median, "mean": np.mean, "minimum": np.min, "maximum": np.max}[expression]
    for top in range(0, result.height, 64):
        end = min(top + 64, result.height)
        bands = [pixels(image.crop((0, top, result.width, end)), "RGBA") for image in images]
        result.paste(image_from(operation(bands, axis=0)), (0, top))
    return result


NODE = define(__file__, process)
