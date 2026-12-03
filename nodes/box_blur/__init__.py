from local_nodes import define


import cv2
import numpy as np
from raster import image_from, pixels


def kernel(radius):
    whole = int(radius)
    weights = np.ones(2 * whole + 1, dtype=np.float32)
    fraction = radius - whole
    if fraction:
        weights = np.pad(weights, 1, constant_values=fraction)
    return weights / weights.sum()


def process(image, radius_x, radius_y):
    if not radius_x and not radius_y:
        return image
    if radius_x == int(radius_x) and radius_y == int(radius_y):
        values = cv2.blur(pixels(image), (2 * int(radius_x) + 1, 2 * int(radius_y) + 1))
    else:
        values = cv2.sepFilter2D(pixels(image), -1, kernel(radius_x), kernel(radius_y))
    return image_from(values)


NODE = define(__file__, process)
