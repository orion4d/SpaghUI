from local_nodes import define


from PIL import Image
from raster import from_color_or_image


def process(red, green, blue, alpha):
    values = (red, green, blue, alpha)
    size = next((item.size for item in values if isinstance(item, Image.Image)), (1, 1))
    mode = "RGB" if alpha is None else "RGBA"
    return Image.merge(mode, tuple(from_color_or_image(value, size, "L") for value in values[:len(mode)]))


NODE = define(__file__, process)
