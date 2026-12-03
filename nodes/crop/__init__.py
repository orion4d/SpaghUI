from local_nodes import define


from raster import size_ok


def process(image, mode, amount, left, top, right, bottom, width, height):
    if mode == 0:
        left = top = right = bottom = amount
    if mode == 2:
        right, bottom = image.width - left - width, image.height - top - height
    x, y = min(image.width, max(0, left)), min(image.height, max(0, top))
    end_x, end_y = min(image.width, image.width - right), min(image.height, image.height - bottom)
    size_ok(end_x - x, end_y - y)
    return image.crop((x, y, end_x, end_y))


NODE = define(__file__, process)
