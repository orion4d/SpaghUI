from local_nodes import define


import math
import numpy as np
from raster import gaussian, pixels, require_same


def process(original, comparison):
    require_same(original, comparison)
    first, second = pixels(original, "RGB"), pixels(comparison, "RGB")
    mse = float(np.mean((first - second) ** 2))
    if mse == 0:
        return 0.0, math.inf, 1.0
    m1, m2 = gaussian(first, 1.5), gaussian(second, 1.5)
    variance1 = gaussian(first * first, 1.5) - m1 * m1
    variance2 = gaussian(second * second, 1.5) - m2 * m2
    covariance = gaussian(first * second, 1.5) - m1 * m2
    similarity = ((2*m1*m2 + .01**2) * (2*covariance + .03**2)
                  / ((m1*m1 + m2*m2 + .01**2) * (variance1 + variance2 + .03**2)))
    return mse, -10 * math.log10(mse), float(similarity.mean())


NODE = define(__file__, process)
