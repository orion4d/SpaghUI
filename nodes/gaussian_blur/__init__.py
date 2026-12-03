from local_nodes import define


from raster import gaussian, image_from, pixels


def process(image, radius_x, radius_y):
    return image_from(gaussian(pixels(image), radius_x, radius_y))


NODE = define(__file__, process)
