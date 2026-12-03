from local_nodes import define


from normal_vectors import encode, vectors


def process(image, source, target):
    return image if source == target else encode(vectors(image, source), target)


NODE = define(__file__, process)
