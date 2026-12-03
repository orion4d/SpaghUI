from local_nodes import define


import cv2
import numpy as np
from raster import image_from, pixels, size_ok


def process(image, kernel_text, padding):
    try:
        rows = [[float(item) for item in line.replace(",", " ").split()] for line in kernel_text.splitlines() if line.strip()]
        kernel = np.asarray(rows, dtype=np.float32)
    except ValueError as exc:
        raise ValueError("Enter a rectangular matrix of numbers.") from exc
    if kernel.ndim != 2 or not kernel.size or max(kernel.shape) > 255 or not np.isfinite(kernel).all():
        raise ValueError("Invalid convolution matrix (255 × 255 maximum).")
    size_ok(image.width + 2 * padding, image.height + 2 * padding)
    values = pixels(image)
    if padding:
        values = cv2.copyMakeBorder(values, padding, padding, padding, padding, cv2.BORDER_REFLECT_101)
    return image_from(cv2.filter2D(values, -1, kernel))


NODE = define(__file__, process)
