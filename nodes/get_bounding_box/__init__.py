from local_nodes import define


from raster import content_box


def process(image, threshold):
    bounds = content_box(image, threshold)
    if not bounds:
        return 0, 0, 0, 0
    x, y, right, bottom = bounds
    return x, y, right - x, bottom - y


NODE = define(__file__, process)
