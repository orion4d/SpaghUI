from local_nodes import define


from normal_vectors import encode, vectors


def process(image, blue):
    return encode(vectors(image), blue=blue)


NODE = define(__file__, process)
