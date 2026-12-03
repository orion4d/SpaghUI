"""Preprocessing and color correction for single-frame SeedVR2 restoration."""

import cv2
import numpy as np
from PIL import Image, ImageStat

from raster import size_ok


def prepare(image):
    if min(image.size) < 2:
        raise ValueError("SeedVR2 requires an image at least 2 pixels wide and high.")
    size = size_ok((image.width + 15) // 16 * 16, (image.height + 15) // 16 * 16)
    result = Image.new("RGB", size)
    result.paste(image.convert("RGB"))
    return result


def low_frequencies(pixels):
    for radius in (1, 2, 4, 8, 16):
        kernel = np.zeros(2 * radius + 1, dtype=np.float32)
        kernel[[0, radius, -1]] = (.25, .5, .25)
        pixels = cv2.sepFilter2D(pixels, -1, kernel, kernel, borderType=cv2.BORDER_REPLICATE)
    return pixels


def rgb_strip(image, top, bottom):
    return np.asarray(image.crop((0, top, image.width, bottom)), dtype=np.float32)


def wavelet_strip(image, reference, top, bottom):
    start, end = max(0, top - 31), min(image.height, bottom + 31)
    pixels = rgb_strip(image, start, end)
    style = rgb_strip(reference, start, end)
    corrected = pixels - low_frequencies(pixels) + low_frequencies(style)
    return np.rint(corrected[top - start:bottom - start].clip(0, 255)).astype(np.uint8)


def histogram_lab(image, reference, rows):
    source_hist, style_hist = np.zeros((2, 3, 256), dtype=np.int64)
    for top, bottom in rows:
        source = cv2.cvtColor(wavelet_strip(image, reference, top, bottom), cv2.COLOR_RGB2LAB)
        style = cv2.cvtColor(np.asarray(reference.crop((0, top, reference.width, bottom))), cv2.COLOR_RGB2LAB)
        for i in range(3):
            source_hist[i] += np.bincount(source[:, :, i].ravel(), minlength=256)
            style_hist[i] += np.bincount(style[:, :, i].ravel(), minlength=256)
    source_cdf, style_cdf = source_hist.cumsum(axis=1), style_hist.cumsum(axis=1)
    mapping = np.array([np.searchsorted(style_cdf[i], source_cdf[i]).clip(0, 255) for i in range(3)])
    mapping[0] = np.rint(.2 * np.arange(256) + .8 * mapping[0])
    return mapping.astype(np.uint8)


def restore(image, reference, method):
    width, height = min(image.width, reference.width), min(image.height, reference.height)
    box = (0, 0, width, height)
    image = image.crop(box).convert("RGB")
    if method != "none":
        style = reference.crop(box).convert("RGB")
        corrected = Image.new("RGB", (width, height))
        rows = [(top, min(top + 192, height)) for top in range(0, height, 192)]
        if method == "lab":
            mapping = histogram_lab(image, style, rows)
        elif method == "adain":
            content, target = ImageStat.Stat(image), ImageStat.Stat(style)
            mean = np.asarray(content.mean, dtype=np.float32)
            scale = np.asarray(target.stddev, dtype=np.float32) / np.maximum(content.stddev, 1e-5)
            bias = np.asarray(target.mean, dtype=np.float32) - mean * scale
        for top, bottom in rows:
            if method == "adain":
                pixels = np.rint((rgb_strip(image, top, bottom) * scale + bias).clip(0, 255)).astype(np.uint8)
            else:
                pixels = wavelet_strip(image, style, top, bottom)
                if method == "lab":
                    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)
                    for channel, lookup in enumerate(mapping):
                        lab[:, :, channel] = lookup[lab[:, :, channel]]
                    pixels = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            corrected.paste(Image.fromarray(pixels), (0, top))
        image = corrected
    if "A" in reference.getbands():
        image.putalpha(reference.getchannel("A").crop(box))
    return image
