from local_nodes import define


from normal_vectors import encode, scaled, vectors


def process(image, strength, method):
    return encode(scaled(vectors(image), strength / 100, method))


NODE = define(__file__, process)
