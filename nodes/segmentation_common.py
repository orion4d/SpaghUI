"""Device selection and alpha handling shared by the segmentation nodes."""

from PIL import Image

__version__ = "DEV2f"


def mask_channel(image):
    """Use a cutout's alpha or the luminance of an opaque mask."""
    if image.mode == "La":
        image = image.convert("LA")
    elif image.has_transparency_data and "A" not in image.getbands():
        image = image.convert("RGBA")
    if "A" in image.getbands():
        alpha = image.getchannel("A")
        if alpha.getextrema()[0] < 255:
            return alpha
    return image if image.mode == "L" else image.convert("L")


def device_for(requested, minimum_gib):
    import torch

    cuda = torch.cuda
    if requested == "cuda" and not cuda.is_available():
        raise ValueError("CUDA is unavailable. Select Auto or CPU.")
    if requested != "auto":
        return requested
    if not cuda.is_available():
        return "cpu"
    free, _ = cuda.mem_get_info()
    required = minimum_gib * 1024**3
    if free < required:
        # Driver-free bytes exclude PyTorch's cache. Count idle blocks only,
        # excluding pending frees and fragments pinned by active allocations.
        stats = cuda.memory_stats()
        active = max(stats.get("active_bytes.all.current", 0), stats.get("allocated_bytes.all.current", 0))
        fragmented = stats.get("inactive_split_bytes.all.current", 0)
        free += max(0, stats.get("reserved_bytes.all.current", 0) - active - fragmented)
    return "cuda" if free >= required else "cpu"


def model_rgb(image):
    """Neutral background for inference. Keep the original for straight-alpha output."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if "A" in image.getbands():
        alpha = image.getchannel("A")
        if alpha.getextrema()[0] < 255:
            return Image.composite(rgb, Image.new("RGB", image.size, (128, 128, 128)), alpha)
    return rgb


def mask_preview(image, mask, tint, opacity):
    preview = image.convert("RGB")
    preview.paste(tint, mask=mask.point(lambda v: v * opacity))
    if "A" in image.getbands():
        alpha = image.getchannel("A")
        preview.paste((0, 0, 0), mask=alpha.point(lambda v: 0 if v else 255))
        preview.putalpha(alpha)
    return preview
