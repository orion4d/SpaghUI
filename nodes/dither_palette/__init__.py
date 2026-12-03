from local_nodes import define


from quantization import palette_mapping


def process(image, palette, algorithm, diffusion, history):
    return palette_mapping(image, palette, algorithm, diffusion, history)


NODE = define(__file__, process)
