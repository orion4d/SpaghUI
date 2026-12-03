from local_nodes import define


from raster import adjust


def process(image, factor):
    return adjust(image, lambda rgb: rgb * factor)


NODE = define(__file__, process)
