from local_nodes import define


import cv2
import numpy as np


def process(image, method):
    source = np.asarray(image.convert("L"))
    mode = cv2.THRESH_TRIANGLE if method else cv2.THRESH_OTSU
    value, _ = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY | mode)
    return float(value / 2.55)


NODE = define(__file__, process)
