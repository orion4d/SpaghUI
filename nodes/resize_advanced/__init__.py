from local_nodes import define


from raster import resized


def process(image, mode, percent, width, height, method, separate_alpha):
    if mode == 0:
        width = max(1, round(image.width * percent / 100))
        height = max(1, round(image.height * percent / 100))
    return resized(image, width, height, method, separate_alpha)


NODE = define(__file__, process)
