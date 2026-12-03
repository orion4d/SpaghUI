from local_nodes import define


import numpy as np
from raster import image_from, pixels, size_ok


def equivalent(a, b, threshold):
    equal = np.abs(a - b) <= threshold
    return equal.all(axis=2) if a.ndim == 3 else equal


def neighbors(values):
    padding = ((1, 1), (1, 1)) + ((0, 0),) * (values.ndim - 2)
    padded = np.pad(values, padding, mode="edge")
    height, width = values.shape[:2]
    return tuple(padded[y:y + height, x:x + width] for y in range(3) for x in range(3))


def scale_two(values, threshold, blend, eagle=False):
    tl, top, tr, left, _, right, bl, bottom, br = neighbors(values)
    edge = ~equivalent(top, bottom, threshold) & ~equivalent(left, right, threshold)
    output = np.repeat(np.repeat(values, 2, axis=0), 2, axis=1)
    corners = ((0, 0, top, left, tl), (0, 1, top, right, tr),
               (1, 0, bottom, left, bl), (1, 1, bottom, right, br))
    for y, x, vertical, horizontal, diagonal in corners:
        same = equivalent(vertical, horizontal, threshold)
        mask = same & equivalent(vertical, diagonal, threshold) if eagle else edge & same
        output[y::2, x::2][mask] = vertical[mask] * blend + values[mask] * (1 - blend)
    return output


def scale_three(values, threshold, blend):
    a, b, c, d, e, f, g, h, i = neighbors(values)

    def eq(first, second):
        return equivalent(first, second, threshold)

    db, bf, dh, hf = eq(d, b), eq(b, f), eq(d, h), eq(h, f)
    edge = ~eq(b, h) & ~eq(d, f)
    output = np.repeat(np.repeat(values, 3, axis=0), 3, axis=1)
    corners = (
        (0, 0, d, db), (0, 1, b, (db & ~eq(e, c)) | (bf & ~eq(e, a))), (0, 2, f, bf),
        (1, 0, d, (db & ~eq(e, g)) | (dh & ~eq(e, a))),
        (1, 2, f, (bf & ~eq(e, i)) | (hf & ~eq(e, c))),
        (2, 0, d, dh), (2, 1, h, (dh & ~eq(e, i)) | (hf & ~eq(e, g))), (2, 2, f, hf),
    )
    for y, x, neighbor, mask in corners:
        mask = edge & mask
        output[y::3, x::3][mask] = neighbor[mask] * blend + values[mask] * (1 - blend)
    return output


def process(image, method):
    scale = int(method[-2])
    size_ok(image.width * scale, image.height * scale)
    values = pixels(image)
    if scale == 3:
        return image_from(scale_three(values, .075 if method.startswith("hqx") else 0,
                                      .75 if method.startswith("hqx") else 1))
    eagle = "eagle" in method
    threshold, blend = 0, 1
    for prefix, options in {"super_eagle": (.03, .9), "hqx": (.075, .75),
                            "sai": (.035, .5), "super_sai": (.055, .65)}.items():
        if method.startswith(prefix):
            threshold, blend = options
            break
    result = scale_two(values, threshold, blend, eagle=eagle)
    if scale == 4:
        result = scale_two(result, threshold, blend, eagle=eagle)
    return image_from(result)


NODE = define(__file__, process)
