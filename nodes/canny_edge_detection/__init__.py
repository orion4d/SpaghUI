from local_nodes import define


import cv2
import numpy as np
from PIL import Image


def process(image, lower, upper):
    return Image.fromarray(cv2.Canny(np.asarray(image.convert("L")), lower, upper))


NODE = define(__file__, process)
