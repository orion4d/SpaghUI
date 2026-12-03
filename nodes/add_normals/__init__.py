from local_nodes import define


from normal_vectors import encode, scaled, vectors
from raster import require_same


def process(first, strength_a, second, strength_b, method):
    require_same(first, second)
    a = scaled(vectors(first), strength_a / 100, method)
    b = scaled(vectors(second), strength_b / 100, method)
    a[..., :2] += b[..., :2]
    a[..., 2] *= b[..., 2]
    return encode(a)


NODE = define(__file__, process)
