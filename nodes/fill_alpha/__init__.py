from local_nodes import define


import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from raster import image_from, pixels


def process(image, method):
    values = pixels(image, "RGBA")
    alpha = values[..., 3]
    mask = alpha == 0
    rgb = values[..., :3]
    if mask.any() and not mask.all():
        if method == 2:
            source = np.rint(rgb * 255).astype(np.uint8)
            rgb = cv2.inpaint(source, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA) / 255
        else:
            indices = distance_transform_edt(mask, return_distances=False, return_indices=True)
            rgb = rgb[tuple(indices)]
    return image_from(rgb), image_from(alpha)


NODE = define(__file__, process)
