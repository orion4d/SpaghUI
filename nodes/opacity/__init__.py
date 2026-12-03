from local_nodes import define


from raster import image_from, pixels


def process(image, percent):
    rgba = pixels(image, "RGBA")
    rgba[..., 3] *= percent / 100
    return image_from(rgba)


NODE = define(__file__, process)
