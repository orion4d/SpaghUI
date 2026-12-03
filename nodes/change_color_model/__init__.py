from PIL import Image

from color_models import CMYK_ALPHA, alpha_channel, decode_components, encode_components, model_of
from local_nodes import define


SOURCES = {1006: None, 1000: "RGB", 0: "Gray", 1001: "YUV", 1002: "HSV", 1003: "HSL",
           6: "CMYK", 1004: "LAB", 1005: "LCH"}
TARGETS = {1: "RGB", 0: "Gray", 3: "YUV", 4: "HSV", 5: "HSL", 6: "CMYK", 10: "LAB", 12: "LCH"}


def process(image, source, target, alpha):
    stored = model_of(image)
    source = SOURCES[source] or stored or "RGB"
    target = TARGETS[target]
    if source == target == stored and image.mode == "CMYK":
        result = image.copy()
        if not alpha:
            result.info.pop(CMYK_ALPHA, None)
        return result

    mask = None
    if alpha:
        if source != "CMYK" or image.mode == "CMYK":
            mask = alpha_channel(image)
        if mask is None and target != "CMYK":
            mask = Image.new("L", image.size, 255)
    if source == target == stored and image.mode in {"RGB", "RGBA"}:
        result = image.convert("RGB")
        if mask is not None:
            result.putalpha(mask)
        return result
    return encode_components(decode_components(image, source), target, mask)


NODE = define(__file__, process, preserve_color_model=True)
