from local_nodes import define


import cv2
import numpy as np
from raster import gaussian, image_from, pixels


def process(image, amount, algorithm, component, radius_a, radius_b):
    values = pixels(image, "L")
    if algorithm == 9:
        return image_from(abs(gaussian(values, radius_a) - gaussian(values, radius_b)) * amount)
    if algorithm in (7, 8):
        if algorithm == 8:
            values = gaussian(values, max(radius_a, 1))
        return image_from(abs(cv2.Laplacian(values, -1)) * amount)
    if algorithm == 1:
        dx, dy = cv2.Sobel(values, -1, 1, 0, scale=.25), cv2.Sobel(values, -1, 0, 1, scale=.25)
    elif algorithm == 2:
        dx, dy = cv2.Scharr(values, -1, 1, 0, scale=1/16), cv2.Scharr(values, -1, 0, 1, scale=1/16)
    else:
        kernels = {
            3: [[-.5, 0, .5]],
            4: [[-1, 1]],
            5: [[1, 0], [0, -1]],
            6: [[-1/3, 0, 1/3]] * 3,
        }
        kernel = np.asarray(kernels[algorithm], dtype=np.float32)
        dx, dy = cv2.filter2D(values, -1, kernel), cv2.filter2D(values, -1, kernel.T)
    result = np.hypot(dx, dy) if component == 1 else np.abs(dx if component == 2 else dy)
    return image_from(result * amount)


NODE = define(__file__, process)
