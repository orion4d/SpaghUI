from local_nodes import define


import numpy as np
from raster import color_as, image_from, pixels


def process(image, color, method, threshold, background, foreground, confusion_bg, confusion_fg, trimap):
    values = pixels(image, "RGBA")
    key = color_as(color, 3)
    delta = values[..., :3] - key
    distance = np.linalg.norm(delta, axis=2) / np.sqrt(3)
    if method == 1:
        matte = (distance > threshold / 100).astype(np.float32)
    else:
        low = max(0, background - confusion_bg) / 100
        high = (foreground + confusion_fg) / 100
        if trimap:
            return image_from(np.where(distance <= low, 0, np.where(distance >= high, 1, .5)))
        matte = np.clip((distance - low) / max(high - low, 1e-6), 0, 1)
    values[..., 3] *= matte
    return image_from(values)


NODE = define(__file__, process)
