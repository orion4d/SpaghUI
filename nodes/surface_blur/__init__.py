from local_nodes import define


import cv2
import numpy as np
from raster import adjust


def process(image, radius, color_sigma, space_sigma):
    if not radius:
        return image
    def bilateral(values):
        source = np.rint(values * 255).astype(np.uint8)
        return cv2.bilateralFilter(source, 2 * radius + 1, color_sigma, space_sigma) / 255
    return adjust(image, bilateral)


NODE = define(__file__, process)
