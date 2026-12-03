from local_nodes import define


from PIL import ImageOps


def process(image, axis):
    if axis in (1, -1):
        image = ImageOps.mirror(image)
    if axis in (0, -1):
        image = ImageOps.flip(image)
    return image


NODE = define(__file__, process)
