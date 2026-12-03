from local_nodes import define


import numpy as np
from raster import adjust


def process(image, mode, keep_colors, percentile, minimum, maximum):
    def stretch(values):
        axis = None if keep_colors or values.ndim == 2 else (0, 1)
        if mode == 2:
            low, high = minimum / 255, maximum / 255
        elif mode == 1:
            low, high = np.percentile(values, [percentile, 100 - percentile], axis=axis)
        else:
            low, high = values.min(axis=axis), values.max(axis=axis)
        delta = np.subtract(high, low)
        return np.divide(values - low, delta, out=values.copy(), where=delta > 0)
    return adjust(image, stretch)


NODE = define(__file__, process)
