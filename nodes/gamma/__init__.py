from local_nodes import define


from raster import adjust


def process(image, gamma, invert):
    if gamma <= 0:
        raise ValueError("Gamma must be positive.")
    return adjust(image, lambda rgb: rgb ** (gamma if invert else 1 / gamma))


NODE = define(__file__, process)
