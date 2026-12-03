from local_nodes import define


import cv2
import numpy as np
from PIL import Image


def process(image, kind, maximum, method, radius, constant):
    source = np.asarray(image.convert("L"))
    variant = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method else cv2.ADAPTIVE_THRESH_MEAN_C
    return Image.fromarray(cv2.adaptiveThreshold(source, maximum * 2.55, variant, kind, max(3, radius * 2 + 1), constant))


NODE = define(__file__, process)
