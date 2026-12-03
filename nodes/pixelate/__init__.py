from local_nodes import define


import numpy as np
from raster import image_from, pixels


def process(image, width, height):
    values = pixels(image)
    rows = np.arange(0, image.height, height)
    cols = np.arange(0, image.width, width)
    block_sum = np.add.reduceat(np.add.reduceat(values, rows, axis=0), cols, axis=1)
    block_area = np.diff(np.append(rows, image.height))[:, None] * np.diff(np.append(cols, image.width))[None, :]
    means = block_sum / (block_area if values.ndim == 2 else block_area[..., None])
    return image_from(means[np.arange(image.height)[:, None] // height, np.arange(image.width)[None, :] // width])


NODE = define(__file__, process)
