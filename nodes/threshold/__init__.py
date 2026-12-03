from local_nodes import define


import numpy as np
from raster import adjust


def process(image, threshold, kind, maximum, antialias, softness):
    level, ceiling = threshold / 100, maximum / 100
    def apply(values):
        if antialias:
            half = max(softness / 200, 1/255)
            mask = np.clip((values - level + half) / (2 * half), 0, 1)
        else:
            mask = (values > level).astype(np.float32)
        choices = (ceiling * mask, ceiling * (1 - mask), np.minimum(values, level),
                   values * mask, values * (1 - mask))
        return choices[kind]
    return adjust(image, apply)


NODE = define(__file__, process)
