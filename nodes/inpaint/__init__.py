from local_nodes import define


import cv2
import numpy as np
from raster import adjust, require_same


def process(image, mask, method, radius):
    require_same(image, mask)
    area = (np.asarray(mask.convert("L")) > 0).astype(np.uint8)
    algorithm = cv2.INPAINT_TELEA if method else cv2.INPAINT_NS
    def fill(values):
        return cv2.inpaint(np.rint(values * 255).astype(np.uint8), area, radius, algorithm) / 255
    return adjust(image, fill)


NODE = define(__file__, process)
