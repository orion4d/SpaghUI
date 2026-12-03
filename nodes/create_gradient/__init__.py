from local_nodes import define


import numpy as np
from raster import color, color_as, image_from, size_ok


def process(width, height, first, second, reverse, style, angle, span, inner, outer, rotation):
    size_ok(width, height)
    x = np.linspace(-1, 1, width, dtype=np.float32)[None, :] if width > 1 else np.zeros((1,1), np.float32)
    y = np.linspace(-1, 1, height, dtype=np.float32)[:, None] if height > 1 else np.zeros((1,1), np.float32)
    if style == "Radial":
        ramp = (np.hypot(x, y) - inner/100) / max((outer-inner)/100, 1e-6)
    elif style == "Conic":
        ramp = (np.arctan2(y, x)/(2*np.pi) + rotation/360) % 1
    else:
        angle = {"Horizontal": 0, "Vertical": 90}.get(style, angle)
        theta = np.deg2rad(angle)
        scale = max(span/100, 1e-6)
        ramp = .5 + (x*np.cos(theta) + y*np.sin(theta)) / (2*scale)
    ramp = np.clip(ramp, 0, 1)[..., None]
    if reverse:
        ramp = 1 - ramp
    bands = max(len(color(first)), len(color(second)))
    return image_from(color_as(first, bands)*(1-ramp) + color_as(second, bands)*ramp)


NODE = define(__file__, process)
