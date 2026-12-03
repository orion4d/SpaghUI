from local_nodes import define


import numpy as np
from raster import adjust, gaussian, pixels, resized


def process(image, reference, scale):
    reference = resized(reference, *image.size)
    radius = max(.5, min(image.size) * scale / 100)
    def correct(values):
        other = pixels(reference, "L" if values.ndim == 2 else "RGB")
        return values + gaussian(other, radius) - gaussian(values, radius)
    return adjust(image, correct)


NODE = define(__file__, process)
