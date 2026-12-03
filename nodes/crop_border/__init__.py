from local_nodes import define


import cv2
import numpy as np
from raster import pixels


def process(image, tolerance, section, padding):
    rgb = pixels(image, "RGBA")
    difference = np.max(np.abs(rgb - rgb[0, 0]), axis=2)
    mask = (difference > tolerance / 100).astype(np.uint8)
    if not mask.any():
        return image
    if section != 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        index = labels[image.height // 2, image.width // 2] if section == 2 else 0
        if not index and count > 1:
            index = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        mask = (labels == index).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(mask)
    return image.crop((max(0, x-padding), max(0, y-padding),
                       min(image.width, x+width+padding), min(image.height, y+height+padding)))


NODE = define(__file__, process)
