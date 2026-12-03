from local_nodes import define


import numpy as np
from PIL import Image
from raster import anchor_position, image_from, pixels, size_ok, solid


def mixed(base, overlay, mode):
    epsilon = 1e-6
    if mode == 9 or mode == 18:
        switch = base if mode == 9 else overlay
        return np.where(switch < .5, 2*base*overlay, 1-2*(1-base)*(1-overlay))
    if mode == 17:
        return (1 - 2*overlay)*base**2 + 2*overlay*base
    if mode == 19:
        return np.where(overlay < .5, 1 - (1-base)/np.maximum(2*overlay, epsilon),
                        base/np.maximum(2*(1-overlay), epsilon))
    if mode == 21:
        return np.where(overlay < .5, np.minimum(base, 2*overlay), np.maximum(base, 2*overlay-1))
    if mode == 13:
        return np.bitwise_xor(np.rint(base*255).astype(np.uint8), np.rint(overlay*255).astype(np.uint8))/255
    formulas = {0: lambda: overlay, 1: lambda: base*overlay, 2: lambda: np.minimum(base, overlay),
                3: lambda: np.maximum(base, overlay), 4: lambda: base+overlay,
                5: lambda: 1-(1-base)/np.maximum(overlay, epsilon), 6: lambda: base/np.maximum(1-overlay, epsilon),
                7: lambda: base**2/np.maximum(1-overlay, epsilon), 8: lambda: overlay**2/np.maximum(1-base, epsilon),
                10: lambda: abs(base-overlay), 11: lambda: 1-abs(1-base-overlay),
                12: lambda: 1-(1-base)*(1-overlay), 14: lambda: base-overlay,
                15: lambda: base/np.maximum(overlay, epsilon), 16: lambda: base+overlay-2*base*overlay,
                20: lambda: base+2*overlay-1, 22: lambda: base+overlay-1}
    return formulas[mode]()


def process(base, overlay, mode, position, px, py, x, y, crop):
    if not isinstance(base, Image.Image):
        base = solid(base, *(overlay.size if isinstance(overlay, Image.Image) else (1, 1)), 4)
    if not isinstance(overlay, Image.Image):
        overlay = solid(overlay, *base.size, 4)
    dw, dh = base.width - overlay.width, base.height - overlay.height
    if position == "percent_offset":
        x, y = round(dw * px / 100), round(dh * py / 100)
    elif position != "pixel_offset":
        x, y = anchor_position(position, dw, dh)
    if crop:
        left, top, right, bottom = 0, 0, base.width, base.height
    else:
        left, top = min(0, x), min(0, y)
        right, bottom = max(base.width, x + overlay.width), max(base.height, y + overlay.height)
    size = size_ok(right-left, bottom-top)
    lower, upper = Image.new("RGBA", size), Image.new("RGBA", size)
    lower.paste(base.convert("RGBA"), (-left, -top))
    upper.paste(overlay.convert("RGBA"), (x-left, y-top))
    a, b = pixels(lower), pixels(upper)
    ar, br, aa, ba = a[..., :3], b[..., :3], a[..., 3:4], b[..., 3:4]
    alpha = ba + aa*(1-ba)
    blend = np.clip(mixed(ar, br, mode), 0, 1)
    premultiplied = aa*(1-ba)*ar + ba*(1-aa)*br + aa*ba*blend
    rgb = np.divide(premultiplied, alpha, out=np.zeros_like(ar), where=alpha > 0)
    return image_from(np.concatenate((rgb, alpha), axis=2))


NODE = define(__file__, process)
