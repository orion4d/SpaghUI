from local_nodes import define


import cv2
import numpy as np
from PIL import Image


def process(image, radius):
    if not radius:
        return image
    width = 2 * radius + 1
    return Image.fromarray(cv2.medianBlur(np.asarray(image), width))


NODE = define(__file__, process)
