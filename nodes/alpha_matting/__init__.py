from local_nodes import define


import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from raster import image_from, pixels, require_same


def process(image, trimap, foreground, background):
    require_same(image, trimap)
    if foreground <= background:
        raise ValueError("The foreground threshold must exceed the background threshold.")
    values = np.asarray(trimap.convert("L"))
    fg, bg = values >= foreground, values <= background
    if fg.any() and bg.any():
        to_fg, to_bg = distance_transform_edt(~fg), distance_transform_edt(~bg)
        matte = (to_bg / np.maximum(to_fg + to_bg, 1e-6)).astype(np.float32)
        matte = cv2.bilateralFilter(matte, 5, .2, 5)
        matte[fg], matte[bg] = 1, 0
    else:
        matte = np.clip((values.astype(np.float32) - background) / (foreground - background), 0, 1)
    rgba = pixels(image, "RGBA")
    rgba[..., 3] *= matte
    return image_from(rgba)


NODE = define(__file__, process)
