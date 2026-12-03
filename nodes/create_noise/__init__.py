from local_nodes import define


import cv2
import numpy as np
from raster import gaussian, image_from, size_ok


GRADIENTS = np.array([(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0),
                      (0, 1), (0, -1)], dtype=np.float32)


def simplex(x, y, permutation):
    skew = (x + y) * .3660254038
    col = np.floor(x + skew).astype(np.int32)
    row = np.floor(y + skew).astype(np.int32)
    unskew = (col + row) * .2113248654
    x0, y0 = x - col + unskew, y - row + unskew
    dx = (x0 > y0).astype(np.int32)
    dy = 1 - dx

    def corner(x_dist, y_dist, column, line):
        mask = np.maximum(.5 - x_dist*x_dist - y_dist*y_dist, 0)
        index = permutation[(column + permutation[line & 255]) & 255] & 7
        return mask**4 * (x_dist*GRADIENTS[index, 0] + y_dist*GRADIENTS[index, 1])

    return .5 + 35 * (corner(x0, y0, col, row) +
                      corner(x0 - dx + .2113248654, y0 - dy + .2113248654, col+dx, row+dy) +
                      corner(x0 - .5773502692, y0 - .5773502692, col+1, row+1))


def simplex_field(width, height, period, permutation, tile_x, tile_y, spherical):
    x = (np.arange(width, dtype=np.float32) / period)[None, :]
    wrap_x = max(1, (width - 1) / period)
    wrap_y = max(1, (height - 1) / period)
    result = np.empty((height, width), dtype=np.float32)
    stride = max(1, min(128, 250_000 // width))
    for start in range(0, height, stride):
        end = min(height, start + stride)
        y = (np.arange(start, end, dtype=np.float32) / period)[:, None]

        def along_x(y_coords):
            values = simplex(x, y_coords, permutation)
            if tile_x or spherical:
                blend = x / wrap_x if width > 1 else 0
                values = (1-blend)*values + blend*simplex(x-wrap_x, y_coords, permutation)
            if spherical and height > 1:
                pole = np.sin(np.pi * (y * period / (height - 1))) ** 2
                values = pole*values + (1-pole)*values[:, :1]
            return values

        values = along_x(y)
        if tile_y and height > 1:
            blend = y / wrap_y
            values = (1-blend)*values + blend*along_x(y-wrap_y)
        result[start:end] = values
    return result


def process(width, height, seed, method, scale, brightness, tile_x, tile_y, spherical,
            fractal, layers, scale_ratio, brightness_ratio, increment, deviation):
    size_ok(width, height)
    if fractal == "None":
        layers = 1
    result = np.zeros((height, width), np.float32)
    total = 0
    for layer in range(layers):
        random = np.random.default_rng((seed + (layer if increment else 0)) % 2**64)
        weight = brightness_ratio ** -layer
        period = max(1, scale * scale_ratio ** -layer)
        if method == "Blue Noise":
            white = random.random((height, width), dtype=np.float32)
            octave = .5 + white - gaussian(white, deviation, mode="wrap" if tile_x or tile_y else "mirror")
        elif method == "Simplex":
            octave = simplex_field(width, height, period, random.permutation(256), tile_x, tile_y, spherical)
        else:
            columns = min(width + 1, max(2, round(width / period) + 1))
            rows = min(height + 1, max(2, round(height / period) + 1))
            grid = random.random((rows, columns), dtype=np.float32)
            if tile_x or spherical:
                grid[:, -1] = grid[:, 0]
            if tile_y:
                grid[-1, :] = grid[0, :]
            if spherical:
                grid[0, :] = grid[0, 0]
                grid[-1, :] = grid[-1, 0]
            interpolation = cv2.INTER_CUBIC if method == "Smooth Value Noise" else cv2.INTER_LINEAR
            octave = cv2.resize(grid, (width, height), interpolation=interpolation)
        if tile_x or spherical:
            octave[:, -1] = octave[:, 0]
        if tile_y:
            octave[-1] = octave[0]
        result += weight * octave
        total += weight
    return image_from(result / total * brightness / 100)


NODE = define(__file__, process)
