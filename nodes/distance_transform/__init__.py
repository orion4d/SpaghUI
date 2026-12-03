from local_nodes import define


import numpy as np
from scipy.ndimage import distance_transform_edt
from raster import image_from, pixels


def process(image, spread, subpixel):
    values = pixels(image, "L")
    distance = distance_transform_edt(values >= .5)
    if subpixel:
        distance = np.maximum(0, distance + values - 1)
    return image_from(distance / max(spread, 1e-6))


NODE = define(__file__, process)
