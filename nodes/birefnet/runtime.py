"""Offline inference. Model code is bundled; only safetensors weights are read."""
from dataclasses import dataclass
import importlib
import threading
import sys

import numpy as np
from PIL import Image, ImageChops

from .files import model_path

_LOCK = threading.RLock()
_cached = None


@dataclass
class Loaded:
    key: tuple
    model: object
    torch: object
    dtype: object


def dependencies():
    try:
        import torch
        import torchvision
        import timm
        import einops
        from safetensors.torch import load_file
        return torch, load_file
    except (ImportError, OSError, RuntimeError) as exc:
        raise ValueError("BiRefNet dependencies are unavailable. Run python scripts/update_dependencies.py "
                         f"in SpaghUI's Python environment. {exc}") from exc


def select_device(torch, device, precision):
    if device not in {"auto", "cuda", "cpu"} or precision not in {"auto", "fp16", "fp32"}:
        raise ValueError("Choose a valid BiRefNet device and precision.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose Auto or CPU.")
    selected = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
    if selected == "cpu" and precision == "fp16":
        raise ValueError("Use Auto or FP32 precision on CPU.")
    dtype = torch.float16 if precision == "fp16" or precision == "auto" and selected == "cuda" else torch.float32
    return selected, dtype


def default_resolution(path):
    name = path.stem.lower()
    if "512" in name:
        return 512
    if "-hr" in name or "-2k" in name:
        return 2048
    return 1024


def resolution_for(path, value):
    if value not in {"auto", "512", "1024", "1536", "2048", "2560"}:
        raise ValueError("Choose a valid BiRefNet processing resolution.")
    return default_resolution(path) if value == "auto" else int(value)


def architecture_for(path):
    from safetensors import safe_open
    with safe_open(path, framework="np") as weights:
        keys = set(weights.keys())
        if {"bb.patch_embed.proj.weight", "decoder.conv_out1.0.weight"} <= keys:
            shape = weights.get_slice("bb.patch_embed.proj.weight").get_shape()
            if tuple(shape) == (192, 3, 4, 4):
                return "full"
            if tuple(shape) == (96, 3, 4, 4):
                return "lite"
    raise ValueError("This file is not a supported 1038lab BiRefNet checkpoint.")


def release_model():
    global _cached
    with _LOCK:
        torch = _cached.torch if _cached else None
        _cached = None
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_model(path, torch, load_file, dtype):
    global _cached
    stamp = path.stat()
    key = (str(path), stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns, str(dtype))
    if _cached is not None and _cached.key == key:
        return _cached
    release_model()
    architecture = architecture_for(path)
    module = importlib.import_module(".vendor." + architecture, __package__)
    try:
        # No random initialized copy or backbone downloads; weights are assigned directly.
        with torch.device("meta"):
            model = module.BiRefNet(bb_pretrained=False)
        state = load_file(str(path), device="cpu")
        model.load_state_dict(state, strict=True, assign=True)
        del state
        model.to(device="cpu", dtype=dtype).eval().requires_grad_(False)
    except (RuntimeError, KeyError) as exc:
        raise ValueError(f"Incompatible BiRefNet weights ({path.name}): {exc}") from exc
    _cached = Loaded(key, model, torch, dtype)
    return _cached


def compose(image, mask, invert=False):
    if invert:
        mask = ImageChops.invert(mask)
    if "A" in image.getbands():
        mask = ImageChops.multiply(mask, image.getchannel("A"))
    result = image.convert("RGBA")
    result.putalpha(mask)
    return {"out": result, "mask": mask}


def remove_background(image, params, checkpoint=lambda: None):
    path = model_path(params.get("path", ""))
    resolution = resolution_for(path, params.get("resolution", "auto"))
    keep = params.get("keep_on_gpu", False)
    invert = params.get("invert_mask", False)
    if not isinstance(keep, bool) or not isinstance(invert, bool):
        raise ValueError("Keep on GPU and Invert mask must be boolean values.")
    torch, load_file = dependencies()
    device, dtype = select_device(torch, params.get("device", "auto"), params.get("precision", "auto"))
    with _LOCK:
        checkpoint()
        loaded = load_model(path, torch, load_file, dtype)
        model = loaded.model
        try:
            model.to(device=device)
            checkpoint()
            source = np.asarray(image.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC),
                                dtype=np.float32).copy()
            tensor = torch.from_numpy(source).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype) / 255
            mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = tensor.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            with torch.inference_mode():
                predictions = model((tensor - mean) / std)
                logits = predictions[-1] if isinstance(predictions, (list, tuple)) else predictions
                if logits.ndim != 4 or logits.shape[:2] != (1, 1):
                    raise ValueError("Unexpected BiRefNet mask dimensions.")
                mask = logits.float().sigmoid()
                if not torch.isfinite(mask).all().item():
                    raise ValueError("BiRefNet produced a non-finite mask. Try FP32 precision.")
                mask = torch.nn.functional.interpolate(mask, size=(image.height, image.width),
                                                       mode="bilinear", align_corners=False)
                packed = mask[0, 0].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
            del tensor, mean, std, logits, predictions, mask
            checkpoint()
            return compose(image, Image.fromarray(packed), invert)
        except torch.cuda.OutOfMemoryError as exc:
            raise ValueError("BiRefNet ran out of VRAM. Reduce Resolution or select CPU, "
                             "and release other GPU models.") from exc
        finally:
            if device == "cuda" and (not keep or sys.exc_info()[0] is not None):
                model.to("cpu")
                torch.cuda.empty_cache()
