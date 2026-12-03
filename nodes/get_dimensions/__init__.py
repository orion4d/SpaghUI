from local_nodes import define


def process(image):
    return image.width, image.height, len(image.getbands())


NODE = define(__file__, process)
