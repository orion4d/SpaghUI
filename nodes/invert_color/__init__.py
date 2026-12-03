from local_nodes import define


from raster import adjust


def process(image):
    return adjust(image, lambda rgb: 1 - rgb)


NODE = define(__file__, process)
