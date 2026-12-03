from local_nodes import define


import numpy as np
from raster import pixels


def process(image, percentile):
    values = pixels(image)
    return tuple(map(float, (values.min(), values.max(), values.mean(), np.percentile(values, percentile))))


NODE = define(__file__, process)
