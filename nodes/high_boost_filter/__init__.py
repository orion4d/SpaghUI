from local_nodes import define


import cv2
import numpy as np
from raster import adjust


def process(image, kind, amount, adaptive, bias):
    kernel = np.array([[-kind, -1, -kind], [-1, 4 + 4 * kind, -1], [-kind, -1, -kind]], np.float32)
    def sharpen(values):
        detail = cv2.filter2D(values, -1, kernel)
        gain = amount / (1 + bias * np.abs(detail)) if adaptive else amount
        return values + detail * gain / 8
    return adjust(image, sharpen)


NODE = define(__file__, process)
