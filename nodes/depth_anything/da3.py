"""Single-view inference for Depth Anything 3 checkpoints.

Architecture references: ByteDance-Seed/Depth-Anything-3 and Meta DINOv2
(Apache-2.0). Only the backbone and depth path are needed for a still image.
The camera regressors and auxiliary ray decoder run independently of depth.
"""
import math

import numpy as np
import torch
from PIL import Image
from safetensors import SafetensorError
from torch import nn

from .backbone import Encoder, Head, _frequencies
from .checkpoints import read_state, width_of


_PATCH = 14


# Index of the first alternating attention block and the four feature taps.
_DUAL = {
    384: (4, (5, 7, 9, 11)),
    768: (4, (5, 7, 9, 11)),
    1024: (8, (11, 15, 19, 23)),
    1536: (13, (19, 27, 33, 39)),
}


def _add_uv(x):
    """Add the decoder's separable sine/cosine embedding without a dense UV grid."""
    _, channels, height, width = x.shape
    diagonal = math.hypot(width, height)
    bands = _frequencies(channels // 4, x.device)

    def axis(length):
        limit = (length - 1) / diagonal
        centers = torch.linspace(-limit, limit, length, device=x.device, dtype=x.dtype)
        phase = torch.outer(bands, centers)
        return torch.cat((phase.sin(), phase.cos()), dim=0) * 0.1

    half = channels // 2
    x[:, :half].add_(axis(width).unsqueeze(1))
    x[:, half:].add_(axis(height).unsqueeze(2))
    return x


class DA3(nn.Module):
    def __init__(self, width, dual, swiglu=None):
        super().__init__()
        start, taps = _DUAL[width] if dual else (None, None)
        encoder = Encoder(width, da3=True, alternate=start, taps=taps, swiglu=swiglu)
        self.backbone = nn.ModuleDict({"pretrained": encoder})
        self.head = Head(width, da3=True, dual=dual)
        self.dual = dual

    def forward(self, image, check):
        features = self.backbone.pretrained(image, check)
        logits = self.head(features, check, _add_uv if self.dual else None)
        return torch.exp(logits[0])


def _load(path, device):
    try:
        raw = read_state(path)
        state = {k.removeprefix("model."): v for k, v in raw.items()}
        dual = "backbone.pretrained.camera_token" in state
        sizes = tuple(_DUAL) if dual else (1024,)
        width = width_of(state, "backbone.pretrained.cls_token", "DA3", sizes)
        with torch.device("meta"):
            model = DA3(width, dual, swiglu="backbone.pretrained.blocks.0.mlp.w12.weight" in state)
        # Camera, ray and sky heads are independent of single-view depth.
        used = {}
        for name, param in model.state_dict().items():
            tensor = state.get(name)
            if tensor is None or tensor.shape != param.shape or not tensor.is_floating_point():
                raise ValueError(f"Missing or incompatible DA3 tensor {name} in {path.name}.")
            used[name] = tensor
        model.load_state_dict(used, strict=True, assign=True)
    except (RuntimeError, SafetensorError) as exc:
        raise ValueError(f"Invalid DA3 weights in {path.name}.") from exc
    return model.eval().to(device=device, dtype=torch.float32)


def _expose(image, mode):
    """Use one luminance curve for all channels, only on the inference copy."""
    if mode == "original":
        return image
    counts = np.asarray(image.convert("L").histogram(), dtype=np.float64)
    cdf = counts.cumsum() / counts.sum()
    if mode == "auto":
        # Leave normal exposures, clipped blacks and nearly flat scenes alone.
        if cdf[160] > .9 or cdf[0] > .2:
            return image
        # A dark jacket or a navy background alone need not be underexposed.
        # Count recoverable, very dark tones separately from all shadows.
        strength = min(1., (cdf[16] - cdf[0] - .25) / .15, (cdf[32] - .35) / .15)
        if strength <= 0:
            return image
    else:
        strength = 1.
    equalized = (cdf - .5 * counts / counts.sum()) * 255
    lut = (1 - strength) * np.arange(256) + strength * equalized
    lut[0], lut[-1] = 0, 255
    return image.point(lut.round().astype(np.uint8).tolist() * 3)


def _prepare(image, resolution, device, resize_by, exposure):
    scale = resolution / (min(image.size) if resize_by == "short" else max(image.size))
    size = tuple(max(1, (round(n * scale) + _PATCH // 2) // _PATCH) * _PATCH for n in image.size)
    if size[0] * size[1] > 4_194_304:
        raise ValueError(f"DA3 inference would use {size[0]} × {size[1]} pixels. Select Long side or a smaller size.")
    image = _expose(image, exposure)
    arr = np.array(image.resize(size, Image.Resampling.LANCZOS))
    rgb = torch.from_numpy(arr).to(device=device, dtype=torch.float32).div_(255)
    mean = rgb.new_tensor((0.485, 0.456, 0.406))
    std = rgb.new_tensor((0.229, 0.224, 0.225))
    return ((rgb - mean) / std).permute(2, 0, 1).unsqueeze(0).contiguous()


@torch.inference_mode()
def predict(image, path, resolution, device, check, resize_by, exposure):
    """Return positive relative depth at the inference size."""
    check()
    pixels = _prepare(image, resolution, device, resize_by, exposure)
    model = _load(path, device)
    check()
    depth = model(pixels, check).cpu().numpy()
    check()
    if not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError("DA3 produced invalid depth values.")
    return depth
