from local_nodes import define


def process(image):
    rgba = image.convert("RGBA")
    return rgba.convert("RGB"), rgba.getchannel("A")


NODE = define(__file__, process)
