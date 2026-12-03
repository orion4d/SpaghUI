from local_nodes import define


import cv2
import numpy as np
from raster import image_from, size_ok


def process(size):
    size_ok(size, size)
    axis = np.linspace(-1, 1, size, dtype=np.float32)
    radius = np.hypot(axis[None, :], axis[:, None])
    hue = np.degrees(np.arctan2(axis[:, None], axis[None, :])) % 360
    hsv = np.dstack((hue, np.minimum(radius, 1), np.ones_like(radius)))
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return image_from(np.dstack((rgb, (radius <= 1).astype(np.float32))))


NODE = define(__file__, process)
