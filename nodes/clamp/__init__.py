from local_nodes import define


import numpy as np
from raster import adjust


def process(image, minimum, maximum):
    if maximum < minimum:
        raise ValueError("Maximum must be greater than minimum.")
    return adjust(image, lambda rgb: np.clip(rgb, minimum, maximum))


NODE = define(__file__, process)
