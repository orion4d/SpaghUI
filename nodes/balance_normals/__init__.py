from local_nodes import define


from normal_vectors import encode, vectors


def process(image):
    values = vectors(image)
    values[..., :2] -= values[..., :2].mean(axis=(0, 1), keepdims=True)
    return encode(values)


NODE = define(__file__, process)
