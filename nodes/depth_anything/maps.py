"""Common model selection and relative depth display."""

from PIL import ImageOps


def weights(path):
    from model_paths import resolve_model
    from .checkpoints import SUFFIXES

    if not path.strip():
        raise ValueError("Use Browse to choose local Depth Anything weights.")
    file = resolve_model("diffusion_models", path.strip())
    if not file.is_file():
        raise ValueError(f"Missing {file.name}. Use Browse to choose local weights.")
    if file.suffix.lower() not in SUFFIXES:
        raise ValueError("Choose Depth Anything .safetensors, .pth or .pt weights.")
    return file


def compute_device(requested, *, video=False):
    import torch

    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Select Auto or CPU.")
        return "cuda"
    reserve = (4 if video else 2) * 1024**3
    return "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= reserve else "cpu"


def mask_lut(minimum, maximum, softness, invert):
    """Thresholds are relative to the original, near-bright map, even when displayed inverted."""
    if minimum >= maximum:
        raise ValueError("Mask min must be below Mask max.")
    def coverage(x):
        if not softness:
            return float(minimum <= x <= maximum)
        left = 1 if minimum == 0 else .5 + (x - minimum) / softness
        right = 1 if maximum == 100 else .5 + (maximum - x) / softness
        return max(0., min(left, right, 1.))

    values = [round(255 * coverage(i * 100 / 255)) for i in range(256)]
    return [255 - x for x in values] if invert else values


def depth_map(grey, invert):
    rgb = (ImageOps.invert(grey) if invert else grey).convert("RGB")
    rgb.info["_spaghui_control_mode"] = "depth"
    return rgb
