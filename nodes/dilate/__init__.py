from local_nodes import define


import cv2
from raster import image_from, pixels


def process(image, shape, radius, iterations):
    shape = {0: cv2.MORPH_RECT, 1: cv2.MORPH_CROSS, 2: cv2.MORPH_ELLIPSE}[shape]
    kernel = cv2.getStructuringElement(shape, (2 * radius + 1, 2 * radius + 1))
    return image_from(cv2.dilate(pixels(image), kernel, iterations=iterations))


NODE = define(__file__, process)
