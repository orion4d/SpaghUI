from local_nodes import define


from raster import solid


def process(value, width, height):
    return solid(value, width, height)


NODE = define(__file__, process)
