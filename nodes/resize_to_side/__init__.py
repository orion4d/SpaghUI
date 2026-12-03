from local_nodes import define


from raster import resized


def process(image, target, side, condition, method):
    lengths = {"width": image.width, "height": image.height,
               "shorter side": min(image.size), "longer side": max(image.size)}
    scale = target / lengths[side]
    if condition == "upscale" and scale <= 1 or condition == "downscale" and scale >= 1:
        return image
    return resized(image, max(1, round(image.width * scale)), max(1, round(image.height * scale)), method)


NODE = define(__file__, process)
