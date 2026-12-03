from local_nodes import define


import numpy as np
from PIL import Image
from raster import image_from, pixels, resized


def process(diffuse, specular, gloss, metallic_min, metallic_max):
    if metallic_max <= metallic_min:
        raise ValueError("The maximum metalness threshold must exceed the minimum threshold.")
    spec = pixels(specular, "RGB")
    metal = np.clip((spec.max(axis=2) - metallic_min / 100) / ((metallic_max - metallic_min) / 100), 0, 1)
    base = pixels(diffuse, "RGB")
    metal_at_diffuse = pixels(resized(image_from(metal), *diffuse.size), "L")[..., None]
    spec_at_diffuse = pixels(resized(specular, *diffuse.size), "RGB")
    albedo = image_from(base * (1 - metal_at_diffuse) + spec_at_diffuse * metal_at_diffuse)
    if diffuse.mode == "RGBA":
        albedo.putalpha(diffuse.getchannel("A"))
    roughness = Image.new("L", (1, 1), 128) if gloss is None else image_from(1 - pixels(gloss, "L"))
    return albedo, image_from(metal), roughness


NODE = define(__file__, process)
