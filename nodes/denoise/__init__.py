from local_nodes import define


import cv2
import numpy as np
from raster import adjust


def process(image, luminance, chroma, patch, search):
    def smooth(values):
        source = np.rint(values * 255).astype(np.uint8)
        if source.ndim == 2:
            return cv2.fastNlMeansDenoising(source, None, luminance, 2 * patch + 1, 2 * search + 1) / 255
        return cv2.fastNlMeansDenoisingColored(source, None, luminance, chroma,
                                               2 * patch + 1, 2 * search + 1) / 255
    return adjust(image, smooth)


NODE = define(__file__, process)
