from local_nodes import define


from raster import adjust


def process(image, brightness, contrast):
    factor = (100 + contrast) / 100
    return adjust(image, lambda rgb: (rgb - .5) * factor + .5 + brightness / 100)


NODE = define(__file__, process)
