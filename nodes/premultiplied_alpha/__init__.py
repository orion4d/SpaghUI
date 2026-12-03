from local_nodes import define


import numpy as np
from raster import image_from, pixels


def process(image, conversion):
    values = pixels(image, "RGBA")
    alpha = values[..., 3:4]
    if conversion == "Straight -> Premultiplied":
        values[..., :3] *= alpha
    else:
        values[..., :3] = np.divide(values[..., :3], alpha, out=np.zeros_like(values[..., :3]), where=alpha > 0)
    return image_from(values)


NODE = define(__file__, process)
