from local_nodes import define


import numpy as np
from raster import adjust


def process(image, noise, coloring, amount, seed):
    random = np.random.default_rng(seed % 2**64)
    strength = amount / 100
    def apply(values):
        shape = values.shape if values.ndim == 2 or coloring == "rgb" else (*values.shape[:2], 1)
        if noise == "salt_and_pepper":
            dice = random.random(shape, dtype=np.float32)
            return np.where(dice < strength / 2, 0, np.where(dice > 1 - strength / 2, 1, values))
        if noise == "poisson":
            levels = max(1, 128 * (1 - strength) ** 2)
            samples = values.mean(axis=2, keepdims=True) if len(shape) == 3 and shape[2] == 1 else values
            return values + random.poisson(samples * levels) / levels - samples
        if noise == "uniform":
            variation = (random.random(shape, dtype=np.float32) - .5) * 2
        else:
            variation = random.standard_normal(shape, dtype=np.float32)
        return values + variation * strength * (.5 if noise == "uniform" else .2) * (values if noise == "speckle" else 1)
    return image if strength == 0 else adjust(image, apply)


NODE = define(__file__, process)
