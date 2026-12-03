from local_nodes import define


from PIL import Image
from raster import from_color_or_image


def process(rgb, alpha):
    size = next((item.size for item in (rgb, alpha) if isinstance(item, Image.Image)), (1, 1))
    result = from_color_or_image(rgb, size, "RGB")
    result.putalpha(from_color_or_image(alpha, size, "L"))
    return result


NODE = define(__file__, process)
