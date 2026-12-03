from local_nodes import define


import cv2
import numpy as np
from normal_vectors import encode
from raster import gaussian, pixels


def process(image, tileable, channel, blur, minimum_z, strength, filter_name,
            scale1, scale2, scale3, scale4, scale5, scale6, scale7, scale8, invert_r, invert_g, alpha_mode):
    rgba = pixels(image, "RGBA")
    rgb = rgba[..., :3]
    if channel == 0:
        height = rgb.mean(axis=2)
    elif channel == 1:
        height = rgb.max(axis=2)
    elif channel == 2:
        height = 1 - np.prod(1 - rgb, axis=2)
    else:
        height = rgba[..., channel - 3]
    border = "wrap" if tileable else "mirror"
    if blur:
        low = gaussian(height, abs(blur), mode=border)
        height = low if blur > 0 else np.clip(height * 2 - low, 0, 1)
    if filter_name == "multi-gauss":
        scales = (scale1, scale2, scale3, scale4, scale5, scale6, scale7, scale8)
        height = sum(weight * gaussian(height, 2 ** level, mode=border) for level, weight in enumerate(scales) if weight) if any(scales) else height
    size = int(filter_name[-1]) if filter_name.startswith("sobel-like") else 3
    if filter_name == "4-sample":
        dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * .5
        dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * .5
        if not tileable:
            dx[:, (0, -1)] = 0
            dy[(0, -1), :] = 0
    else:
        padding = size // 2
        padded = np.pad(height, padding, mode="wrap" if tileable else "edge")
        if filter_name == "scharr":
            dx = cv2.Scharr(padded, -1, 1, 0, scale=1/32)
            dy = cv2.Scharr(padded, -1, 0, 1, scale=1/32)
        elif filter_name == "prewitt":
            kernel = np.tile([-.1666667, 0, .1666667], (3, 1)).astype(np.float32)
            dx, dy = cv2.filter2D(padded, -1, kernel), cv2.filter2D(padded, -1, kernel.T)
        else:
            factor = 1 / 2 ** (size * 2 - 3)
            dx = cv2.Sobel(padded, -1, 1, 0, ksize=size, scale=factor)
            dy = cv2.Sobel(padded, -1, 0, 1, ksize=size, scale=factor)
        dx, dy = dx[padding:-padding, padding:-padding], dy[padding:-padding, padding:-padding]
    x = dx * strength * (1 if invert_r else -1)
    y = dy * strength * (1 if invert_g else -1)
    z = np.maximum(1, np.hypot(x, y) * minimum_z)
    alpha = {"none": None, "unchanged": rgba[..., 3], "height": height, "one": np.ones_like(height)}[alpha_mode]
    return encode(np.dstack((x, y, z)), alpha=alpha)


NODE = define(__file__, process)
