from local_nodes import define


import cv2
import numpy as np
from PIL import Image
from raster import image_from


def process(image, method, size):
    rgb = image.convert("RGB")
    if method == "all":
        colors = np.unique(np.asarray(rgb).reshape(-1, 3), axis=0)
    elif method == "median":
        quantized = rgb.quantize(colors=size, method=Image.Quantize.MEDIANCUT)
        colors = np.unique(np.asarray(quantized.convert("RGB")).reshape(-1, 3), axis=0)
    else:
        data = np.asarray(rgb).reshape(-1, 3)
        step = max(1, len(data)//65536)
        samples = data[::step].astype(np.float32)
        count = min(size, len(samples))
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, .1)
        _, _, palette = cv2.kmeans(samples, count, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
        colors = np.unique(np.rint(palette).astype(np.uint8), axis=0)
    if len(colors) > 8192:
        return image_from(np.pad(colors, ((0, (-len(colors)) % 4096), (0, 0)), mode="edge").reshape(-1, 4096, 3)/255)
    return Image.fromarray(colors[np.newaxis, ...])


NODE = define(__file__, process)
