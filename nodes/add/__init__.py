from local_nodes import define


from raster import adjust


def process(image, amount):
    return adjust(image, lambda rgb: rgb + amount / 100)


NODE = define(__file__, process)
