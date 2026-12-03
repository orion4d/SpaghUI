from local_nodes import define


import cv2
import numpy as np
from raster import color_as, image_from, pixels, size_ok


def process(image, border, color, mode, amount, left, top, right, bottom, width, height):
    if mode == 0:
        left = top = right = bottom = amount
    elif mode == 2:
        right = max(0, width - image.width - left)
        bottom = max(0, height - image.height - top)
    size_ok(image.width + left + right, image.height + top + bottom)
    values = pixels(image, "RGBA" if border == 5 else image.mode)
    border_types = {4: cv2.BORDER_REFLECT_101, 3: cv2.BORDER_WRAP, 1: cv2.BORDER_REPLICATE}
    if border in border_types:
        return image_from(cv2.copyMakeBorder(values, top, bottom, left, right, border_types[border]))
    bands = 1 if values.ndim == 2 else values.shape[2]
    if border == 7:
        fill = color_as(color, bands)
    elif border == 5:
        fill = np.zeros(bands)
    else:
        fill = np.full(bands, int(border == 6), dtype=float)
        if bands == 4:
            fill[3] = 1
    return image_from(cv2.copyMakeBorder(values, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                         value=tuple(map(float, fill))))


NODE = define(__file__, process)
