from local_nodes import define


import numpy as np
from raster import image_from, pixels


def process(image, red, green, blue, alpha, black, white, gamma, out_black, out_white):
    if white <= black or gamma <= 0:
        raise ValueError("Check the input levels and gamma.")
    values = pixels(image)
    enabled = (red, green, blue, alpha)

    def apply(channel):
        return np.clip((channel - black) / (white - black), 0, 1) ** (1 / gamma) * (out_white - out_black) + out_black

    if values.ndim == 2:
        return image_from(apply(values) if any(enabled[:3]) else values)
    for index in range(values.shape[2]):
        if enabled[index]:
            values[..., index] = apply(values[..., index])
    return image_from(values)


NODE = define(__file__, process)
