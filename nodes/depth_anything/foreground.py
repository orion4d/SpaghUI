"""Automatic image foreground selection. Depth stays in the original near-bright space."""

import numpy as np
from PIL import Image, ImageOps
from studio_log import log

from .maps import mask_lut


def _split(grey):
    # A hand or glass close to the camera can be considerably brighter than the
    # rest of a portrait. Cap its influence on the two class means, not on depth.
    hist = np.array(grey.histogram(), dtype=np.float64) / (grey.width * grey.height)
    if np.count_nonzero(hist) < 2:
        return 50.
    mass = hist.cumsum()
    cap = max(mass.searchsorted(.5), mass.searchsorted(.99) / 2)
    moment = np.cumsum(hist * np.minimum(np.arange(256), cap))
    # Between-class variance, favouring cuts through sparsely populated levels.
    variance = (moment - mass * moment[-1]) ** 2 / np.maximum(mass * (1 - mass), 1e-12)
    density = np.convolve(hist, np.hanning(17) / 8, mode="same")
    score = variance / (1 + 64 * density)
    peak = int(score.argmax())
    if not score[peak]:
        return 50.
    # Stay in the winning valley. Prefer its far side when several thresholds
    # separate the planes equally well, keeping hair and shoulders attached.
    low = high = peak
    while low and score[low - 1] >= .95 * score[peak]:
        low -= 1
    while high < 254 and score[high + 1] >= .95 * score[peak]:
        high += 1
    return (low + .25 * (high - low) + .5) * 100 / 255


def _thresholds(grey, split):
    """Estimate the distant plane, letting the background come closer at either side."""
    import cv2

    # Sample the top and upper sides. A subject often fills the lower edge.
    sample = np.asarray(grey.resize((160, 160), Image.Resampling.BOX)) * (100 / 255)
    left, right = sample[:, :8], sample[:, -8:]
    rim = np.concatenate((sample[:8].ravel(), left[8:80].ravel(), right[8:80].ravel()))
    # Leave a half-feather of clearance at default softness. Bound the correction
    # when the frame includes a very distant strip of sky or a close object.
    base = np.clip(np.percentile(rim, 75) + 2.5, split / 2, split)
    sides = np.column_stack([np.percentile(band, 75, axis=1) for band in (left, right)])
    sides = cv2.GaussianBlur(sides, (1, 0), sigmaX=0, sigmaY=2)
    sides = np.clip(sides + 3, base, split)
    return np.column_stack((sides[:, 0], np.full(len(sample), base), sides[:, 1]))


def _automatic_mask(grey, softness):
    import cv2

    far, near = grey.getextrema()
    if far == near:
        return grey.point(mask_lut(50, 100, softness, False))
    levels = _thresholds(grey, _split(grey))
    low, high = levels.min(), levels.max()
    log.info("Depth Anything · Auto foreground · base %.2f%% · sides up to %.2f%%", low, high)
    if low == high:
        return grey.point(mask_lut(float(low), 100, softness, False))

    # Interpolate just three columns vertically, then expand in bounded strips.
    levels = cv2.resize(levels.astype(np.float32), (3, grey.height), interpolation=cv2.INTER_LINEAR)
    mask = Image.new("L", grey.size)
    for y in range(0, grey.height, 256):
        end = min(y + 256, grey.height)
        threshold = cv2.resize(levels[y:end], (grey.width, end - y), interpolation=cv2.INTER_LINEAR)
        depth = np.asarray(grey.crop((0, y, grey.width, end)), dtype=np.float32) * (100 / 255)
        if softness:
            alpha = np.clip(.5 + (depth - threshold) / softness, 0, 1)
            band = (255 * alpha).round().astype(np.uint8)
        else:
            band = (depth >= threshold).astype(np.uint8) * 255
        mask.paste(Image.fromarray(band), (0, y))
    return mask


def _guided(rgb, mask, radius=None):
    """Fit the soft matte to local luminance edges, in strips to bound RAM."""
    import cv2

    if radius is None:
        radius = max(1, min(12, round(min(mask.size) / 220)))
    kernel = (2 * radius + 1,) * 2

    def mean(x):
        return cv2.boxFilter(x, -1, kernel)

    guide = rgb.convert("L")
    result = Image.new("L", mask.size)
    for y in range(0, mask.height, 256):
        top = max(0, y - 2 * radius)
        end = min(y + 256, mask.height)
        rect = (0, top, mask.width, min(mask.height, end + 2 * radius))
        g = np.asarray(guide.crop(rect), dtype=np.float32)
        m = np.asarray(mask.crop(rect), dtype=np.float32)
        gm, mm = mean(g), mean(m)
        a = (mean(g * m) - gm * mm) / (mean(g * g) - gm * gm + 8**2)
        refined = mean(a) * g + mean(mm - a * gm)
        # Keep flat foreground and background opaque/clear. Only feather the rim.
        band = refined[y - top:end - top]
        result.paste(Image.fromarray(band.round().clip(0, 255).astype(np.uint8)), (0, y))
    return result


def foreground(rgb, grey, softness, invert):
    mask = _automatic_mask(grey, softness)
    if softness:
        mask = _guided(rgb, mask)
    return ImageOps.invert(mask) if invert else mask
