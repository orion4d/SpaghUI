from local_nodes import define


import numpy as np
from raster import adjust, gaussian


def process(image, radius, amount, threshold):
    def sharpen(values):
        detail = values - gaussian(values, radius)
        return values + amount * np.where(np.abs(detail) >= threshold / 255, detail, 0)
    return adjust(image, sharpen)


NODE = define(__file__, process)
