from local_nodes import define


import numpy as np
from quantization import palette_mapping
from raster import gaussian, pixels, resized


def process(target, reference, radius, spatial):
    guide = None
    if spatial:
        source = pixels(target, "RGB")
        aligned = pixels(resized(reference, *target.size), "RGB")
        fraction = spatial / 100 if spatial > 1 else spatial
        guide = source * (1 - fraction) + gaussian(aligned, radius) * fraction
    return palette_mapping(target, reference, guide=guide)


NODE = define(__file__, process)
