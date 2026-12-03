from local_nodes import define


from PIL import Image
from raster import resized, size_ok


def process(orientation, *images):
    images = [image for image in images if image is not None]
    if not images:
        raise ValueError("Relie au moins une image.")
    horizontal = orientation == "horizontal"
    index = 1 if horizontal else 0
    edge = max(image.size[index] for image in images)
    lengths = [max(1, round(image.size[1-index] * edge / image.size[index])) for image in images]
    output_size = (sum(lengths), edge) if horizontal else (edge, sum(lengths))
    result = Image.new("RGBA", size_ok(*output_size))
    start = 0
    for image, length in zip(images, lengths, strict=True):
        size = (length, edge) if horizontal else (edge, length)
        position = (start, 0) if horizontal else (0, start)
        result.paste(resized(image, *size).convert("RGBA"), position)
        start += length
    return result


NODE = define(__file__, process)
