"""Palette lookup and dithering shared by color quantization nodes."""

import numpy as np
from scipy.spatial import cKDTree
from raster import image_from, pixels


DIFFUSION = {
    "FS": (16, ((1,0,7), (-1,1,3), (0,1,5), (1,1,1))),
    "JJN": (48, ((1,0,7), (2,0,5), (-2,1,3), (-1,1,5), (0,1,7), (1,1,5), (2,1,3),
                 (-2,2,1), (-1,2,3), (0,2,5), (1,2,3), (2,2,1))),
    "ST": (42, ((1,0,8), (2,0,4), (-2,1,2), (-1,1,4), (0,1,8), (1,1,4), (2,1,2),
                (-2,2,1), (-1,2,2), (0,2,4), (1,2,2), (2,2,1))),
    "A": (8, ((1,0,1), (2,0,1), (-1,1,1), (0,1,1), (1,1,1), (0,2,1))),
    "B": (32, ((1,0,8), (2,0,4), (-2,1,2), (-1,1,4), (0,1,8), (1,1,4), (2,1,2))),
    "S": (32, ((1,0,5), (2,0,3), (-2,1,2), (-1,1,4), (0,1,5), (1,1,4), (2,1,2),
               (-1,2,2), (0,2,3), (1,2,2))),
    "S2": (16, ((1,0,4), (2,0,3), (-2,1,1), (-1,1,2), (0,1,3), (1,1,2), (2,1,1))),
    "SL": (4, ((1,0,2), (-1,1,1), (0,1,1))),
}


def bayer(size):
    matrix = np.zeros((1, 1), dtype=np.float32)
    while matrix.shape[0] < size:
        matrix = np.block([[4 * matrix, 4 * matrix + 2], [4 * matrix + 3, 4 * matrix + 1]])
    return (matrix + .5) / (size * size) - .5


def diffuse(values, nearest, stencil):
    height, width = values.shape[:2]
    factor, weights = DIFFUSION[stencil]
    for y in range(height):
        direction = 1 if y % 2 == 0 else -1
        row = range(width) if direction == 1 else range(width - 1, -1, -1)
        for x in row:
            old = values[y, x].copy()
            new = nearest(np.clip(old, 0, 1))
            values[y, x] = new
            error = (old - new) / factor
            for dx, dy, weight in weights:
                px, py = x + dx * direction, y + dy
                if 0 <= px < width and py < height:
                    values[py, px] += error * weight
    return values


def history_dither(values, nearest, length):
    from collections import deque

    height, width = values.shape[:2]
    errors = deque(maxlen=length)
    weights = np.geomspace(.02, .6, length)[::-1]
    weights /= max(1, weights.sum())
    for y in range(height):
        columns = range(width) if y % 2 == 0 else range(width - 1, -1, -1)
        for x in columns:
            correction = sum(weight * error for weight, error in zip(weights, errors))
            old = np.clip(values[y, x] + correction, 0, 1)
            new = nearest(old)
            values[y, x] = new
            errors.appendleft(old - new)
    return values


def palette_mapping(image, palette, method="None", stencil="FS", length=16, *, guide=None):
    colors = np.unique(np.asarray(palette.convert("RGB")).reshape(-1, 3), axis=0)
    if not len(colors):
        raise ValueError("La palette est vide.")
    colors = colors.astype(np.float32) / 255
    values = pixels(image, "RGB")
    tree = cKDTree(colors)

    def nearest(sample):
        return colors[tree.query(sample)[1]]

    if method == "Diffusion":
        values = diffuse(values, nearest, stencil)
    elif method == "Riemersma":
        values = history_dither(values, nearest, length)
    else:
        reference = guide if guide is not None else values
        for row in range(0, image.height, 64):
            values[row:row + 64] = nearest(reference[row:row + 64])
    result = image_from(values)
    if image.mode == "RGBA":
        result.putalpha(image.getchannel("A"))
    return result
