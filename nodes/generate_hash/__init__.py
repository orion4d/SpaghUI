from local_nodes import define


import base64
from hashlib import blake2b


def process(image, size):
    digest = blake2b(image.tobytes(), digest_size=size).digest()
    return digest.hex(), base64.b64encode(digest).decode("ascii")


NODE = define(__file__, process)
