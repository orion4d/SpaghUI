from local_nodes import define


import numpy as np
from quantization import bayer, diffuse, history_dither
from raster import adjust


def process(image, colors, algorithm, threshold, diffusion, history):
    levels = colors - 1
    def nearest(values):
        return np.rint(np.clip(values, 0, 1)*levels)/levels
    def quantize(values):
        if algorithm == "Ordered":
            size = int(threshold[1:])
            matrix = bayer(size)
            bias = matrix[np.arange(values.shape[0])[:,None] % size, np.arange(values.shape[1])[None,:] % size]
            if values.ndim == 3:
                bias = bias[..., None]
            return nearest(values + bias/levels)
        if algorithm == "Diffusion":
            return diffuse(values.copy(), nearest, diffusion)
        if algorithm == "Riemersma":
            return history_dither(values.copy(), nearest, history)
        return nearest(values)
    return adjust(image, quantize)


NODE = define(__file__, process)
