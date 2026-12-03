from local_nodes import define


from PIL import Image
from raster import image_from, pixels, resized


def process(albedo, metal, roughness):
    rgb = pixels(albedo, "RGB")
    metal_at_albedo = pixels(resized(metal, *albedo.size), "L")[..., None]
    diffuse = image_from(rgb * (1 - metal_at_albedo))
    if albedo.mode == "RGBA":
        diffuse.putalpha(albedo.getchannel("A"))
    metal_values = pixels(metal, "L")[..., None]
    base = pixels(resized(albedo, *metal.size), "RGB")
    specular = image_from(metal_values * base + (1 - metal_values) * .22)
    gloss = Image.new("L", (1, 1), 128) if roughness is None else image_from(1 - pixels(roughness, "L"))
    return diffuse, specular, gloss


NODE = define(__file__, process)
