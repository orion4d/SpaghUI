from local_nodes import define


import numpy as np
from raster import pixels


def process(image, tolerance):
    if image.mode == "L":
        return True
    values = pixels(image, "RGB")
    return bool((np.ptp(values, axis=2) <= tolerance / 255 + 1e-6).all())


NODE = define(__file__, process)
