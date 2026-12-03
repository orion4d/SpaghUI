from local_nodes import define


from quantization import palette_mapping


def process(image, palette):
    return palette_mapping(image, palette)


NODE = define(__file__, process)
