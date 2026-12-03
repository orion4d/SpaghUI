from local_nodes import define


from raster import adjust


def process(image, divisor):
    if divisor == 0:
        raise ValueError("The divisor must be nonzero.")
    return adjust(image, lambda rgb: rgb / divisor)


NODE = define(__file__, process)
