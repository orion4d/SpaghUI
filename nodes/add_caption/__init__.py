from local_nodes import define


from PIL import Image
from raster import size_ok, text_image


def process(image, caption, size, position):
    result = Image.new("RGBA", size_ok(image.width, image.height + size), (27, 31, 39, 255))
    image_y = size if position == "top" else 0
    text_y = 0 if position == "top" else image.height
    result.paste(image.convert("RGBA"), (0, image_y))
    text = text_image(caption, image.width, size, "#ffffff")
    result.alpha_composite(text, (0, text_y))
    return result


NODE = define(__file__, process)
