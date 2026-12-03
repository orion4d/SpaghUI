"""Local contrast filters adapted from SharpnessPro. See nodes/ORION4D_EXTENSIONS_LICENSE.txt."""

import cv2
import numpy as np

from raster import image_from, pixels
from utility_fields import slot, utility


LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
EPSILON = 1e-6


def sharpness_node(name, group, process, controls, description):
    def apply(image, *settings):
        values = process(pixels(image, "RGB"), *settings)
        result = image_from(values)
        if image.mode == "L":
            return result.convert("L")
        if "A" in image.getbands():
            result.putalpha(image.getchannel("A"))
        return result

    return utility(name, group, apply, (slot("image", "Image", "image"), *controls),
                   (("out", "Image", "image"),), category="Filtres", icon="▦", description=description)


def luma(rgb):
    return rgb @ LUMA


def replace_luma(rgb, original, enhanced):
    scale = (np.clip(enhanced, 0, 1) + EPSILON) / (original + EPSILON)
    return rgb * scale[..., None]


def blur(values, radius):
    if radius <= 0:
        return values
    sigma = max(.15, radius * .5 + .25)
    size = 2 * int(3 * sigma + .5) + 1
    return cv2.GaussianBlur(values, (size, size), sigma, borderType=cv2.BORDER_REFLECT_101)


def guided_luma(values, radius):
    size = max(1, round(radius)) | 1

    def mean(data):
        return cv2.boxFilter(data, -1, (size, size), borderType=cv2.BORDER_REFLECT_101)

    average = mean(values)
    variance = np.maximum(0, mean(values * values) - average * average)
    weight = variance / (variance + .001)
    return mean(weight) * values + mean((1 - weight) * average)
