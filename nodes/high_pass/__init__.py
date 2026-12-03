from local_nodes import define


from raster import adjust, gaussian, pixels, require_same


def process(image, mode, radius, reference, contrast):
    if mode == 1:
        if reference is None:
            raise ValueError("Connect the blurred image.")
        require_same(image, reference)
    def difference(values):
        base = pixels(reference, "L" if values.ndim == 2 else "RGB") if mode else gaussian(values, radius)
        return (values - base) * contrast + .5
    return adjust(image, difference)


NODE = define(__file__, process)
