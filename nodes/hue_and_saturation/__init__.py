from local_nodes import define


import cv2
import numpy as np
from raster import adjust


def process(image, hue, saturation, lightness):
    if image.mode == "L":
        return adjust(image, lambda values: values + lightness / 100)
    def transform(rgb):
        hls = cv2.cvtColor(rgb, cv2.COLOR_RGB2HLS)
        hls[..., 0] = (hls[..., 0] + hue) % 360
        hls[..., 1] = np.clip(hls[..., 1] + lightness / 100, 0, 1)
        hls[..., 2] = np.clip(hls[..., 2] * (1 + saturation / 100), 0, 1)
        return cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)
    return adjust(image, transform)


NODE = define(__file__, process)
