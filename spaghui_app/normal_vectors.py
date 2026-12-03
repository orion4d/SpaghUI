"""Conversions between encoded normal maps and unit vectors."""

import numpy as np
from raster import image_from, pixels


def unit(values):
    length = np.linalg.norm(values, axis=2, keepdims=True)
    normalized = np.divide(values, length, out=np.zeros_like(values), where=length > 1e-8)
    normalized[..., 2] = np.where(length[..., 0] > 1e-8, normalized[..., 2], 1)
    return normalized


def vectors(image, encoding="DirectX"):
    values = pixels(image, "RGB")
    x, y = values[..., 0] * 2 - 1, values[..., 1] * 2 - 1
    if encoding == "Octahedral":
        z = 1 - abs(x) - abs(y)
        x, y = (np.where(z < 0, (1 - abs(y)) * np.where(x >= 0, 1, -1), x),
                np.where(z < 0, (1 - abs(x)) * np.where(y >= 0, 1, -1), y))
    else:
        z = values[..., 2]
        if encoding == "OpenGL":
            y = -y
    return unit(np.dstack((x, y, z)).astype(np.float32))


def encode(values, encoding="DirectX", blue=0, alpha=None):
    x, y, z = np.moveaxis(unit(values), -1, 0)
    if encoding == "Octahedral":
        scale = abs(x) + abs(y) + abs(z)
        x, y = x / scale, y / scale
        x, y = (np.where(z < 0, (1 - abs(y)) * np.where(x >= 0, 1, -1), x),
                np.where(z < 0, (1 - abs(x)) * np.where(y >= 0, 1, -1), y))
        z = np.zeros_like(z)
    elif encoding == "OpenGL":
        y = -y
    if blue == 1:
        z = z * .5 + .5
    elif blue >= 2:
        z = np.full_like(z, (blue - 2) * .5)
    channels = (x * .5 + .5, y * .5 + .5, z)
    return image_from(np.dstack(channels if alpha is None else (*channels, alpha)))


def scaled(values, factor, method):
    if method == 0:
        result = values.copy()
        result[..., :2] *= factor
        return unit(result)
    x, y, z = np.moveaxis(values, -1, 0)
    radius = np.hypot(x, y)
    angle = np.arctan2(radius, z) * factor
    scale = np.divide(np.sin(angle), radius, out=np.zeros_like(radius), where=radius > 1e-8)
    return np.dstack((x * scale, y * scale, np.cos(angle)))
