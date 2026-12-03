from local_nodes import define


from raster import content_box


def process(image, threshold):
    bounds = content_box(image, threshold)
    return image.crop(bounds) if bounds else image


NODE = define(__file__, process)
