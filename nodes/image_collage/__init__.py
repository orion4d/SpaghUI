from PIL import Image

from raster import size_ok
from utility_fields import choice, number, slot, utility


def process(direction, spacing, *inputs):
    images = [image for image in inputs if image is not None]
    if not images:
        raise ValueError("Relie au moins une image.")
    horizontal = direction == "horizontal"
    widths, heights = zip(*(image.size for image in images), strict=True)
    gap = spacing * (len(images) - 1)
    width = sum(widths) + gap if horizontal else max(widths)
    height = max(heights) if horizontal else sum(heights) + gap
    result = Image.new("RGB", size_ok(width, height), "white")
    offset = 0
    for image in images:
        position = (offset, (height - image.height) // 2) if horizontal else ((width - image.width) // 2, offset)
        if "A" in image.getbands():
            result.paste(image.convert("RGB"), position, image.getchannel("A"))
        else:
            result.paste(image.convert("RGB"), position)
        offset += (image.width if horizontal else image.height) + spacing
    return result


NODE = utility(
    "Collage d’images", "Assemblage", process,
    (choice("direction", "Direction", "horizontal", [("horizontal", "Horizontale"), ("vertical", "Verticale")]),
     number("spacing", "Espacement (px)", minimum=0, maximum=512, step=1),
     *(slot(f"image_{index}", f"Image {index}", "image", optional=True) for index in range(1, 9))),
    (("out", "Image", "image"),), category="Composition", icon="▦",
)
