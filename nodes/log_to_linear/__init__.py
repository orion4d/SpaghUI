from local_nodes import define


import numpy as np
from raster import adjust


def process(image, black, white, gamma, invert):
    if white <= black or gamma <= 0:
        raise ValueError("Check the black point, white point, and gamma.")
    slope = .002 / gamma
    offset = 10 ** ((black - white) * slope)
    if invert:
        return adjust(image, lambda rgb: (np.log10(offset + (1 - offset) * rgb) / slope + white) / 1023)
    return adjust(image, lambda rgb: (10 ** ((rgb * 1023 - white) * slope) - offset) / (1 - offset))


NODE = define(__file__, process)
