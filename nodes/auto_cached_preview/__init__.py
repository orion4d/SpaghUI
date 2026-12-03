from PIL import Image

from color_models import alpha_channel
from utility_fields import choice, slot, utility


def preview(image, mask, mode, *, read_preview, write_preview, preview_only=False):
    try:
        live_image = image() if mode == "live" else None
    except ValueError:
        if not preview_only:
            raise
        live_image = None
    if live_image is None:
        try:
            image, mask = read_preview()
        except FileNotFoundError as exc:
            raise ValueError("Run with a connected image or paste an image into the cache first.") from exc
    else:
        image, mask = live_image, mask()
    if mask is None:
        mask = alpha_channel(image)
        if mask is None:
            mask = Image.new("L", image.size, 255)
    elif mask.size != image.size:
        raise ValueError("The mask must have the same dimensions as the image.")
    mask = mask.convert("L")
    if live_image is not None:
        write_preview(image, mask)
    return image, mask


NODE = utility("Auto Cached Preview", "Preview", preview, (
    slot("image", "Image", "image", optional=True, lazy=True),
    slot("mask", "Mask", "image", optional=True, lazy=True),
    choice("mode", "Source", "live", (("live", "Live / cached fallback"), ("frozen", "Frozen cache"))),
), (("out", "Image", "image"), ("out_mask", "Mask", "image")),
    category="Input and Output", editor="preview", icon="◉", run_target=True, volatile=True,
    description="Keeps a reusable image and mask. Freeze the cache to skip all upstream image processing.")

from dataclasses import replace
NODE = replace(NODE, preview_provider=True)
