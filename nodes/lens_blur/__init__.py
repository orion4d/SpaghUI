from local_nodes import define


import cv2
import numpy as np
from raster import image_from, pixels


def process(image, radius, components, gamma):
    if not radius:
        return image
    support = int(np.ceil(radius))
    axis = np.arange(-support, support + 1, dtype=np.float32)
    weights = (axis[:, None] ** 2 + axis[None, :] ** 2 <= radius ** 2).astype(np.float32)
    if components > 1:
        weights = cv2.GaussianBlur(weights, (0, 0), .5 / components)
    weights /= weights.sum()
    return image_from(cv2.filter2D(pixels(image) ** gamma, -1, weights) ** (1 / gamma))


NODE = define(__file__, process)
