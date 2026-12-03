from local_nodes import define


def process(image):
    if image.mode == "CMYK":
        return image.split()
    return image.convert("RGBA").split()


NODE = define(__file__, process, preserve_color_model=True)
