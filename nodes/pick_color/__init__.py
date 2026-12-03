from local_nodes import define


def process(image, mode, rel_x, rel_y, x, y):
    if mode == 1:
        x, y = round((image.width - 1) * rel_x / 100), round((image.height - 1) * rel_y / 100)
    x = max(0, min(x, image.width - 1))
    y = max(0, min(y, image.height - 1))
    values = image.getpixel((x, y))
    if isinstance(values, int):
        return {"kind": "grayscale", "values": [values / 255]}
    return {"kind": image.mode.lower(), "values": [channel / 255 for channel in values]}


NODE = define(__file__, process)
