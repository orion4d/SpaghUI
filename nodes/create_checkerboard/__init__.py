from local_nodes import define


import numpy as np
from raster import color, color_as, image_from, size_ok


def process(width, height, first, second, square):
    size_ok(width, height)
    bands = max(len(color(first)), len(color(second)))
    mask = ((np.arange(height)[:, None] // square + np.arange(width)[None, :] // square) % 2 == 0)
    return image_from(np.where(mask[..., None], color_as(first, bands), color_as(second, bands)))


NODE = define(__file__, process)
