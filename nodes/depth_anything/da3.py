"""Single-view inference for the depth-anything/DA3-SMALL safetensors.

Architecture references: ByteDance-Seed/Depth-Anything-3 and Meta DINOv2
(Apache-2.0). Only the backbone and depth path are needed for a still image.
The camera regressors and auxiliary ray decoder run independently of depth.
"""
import math
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from safetensors import SafetensorError, safe_open
from torch import nn
from torch.nn import functional as F


_PATCH = 14
_WIDTH = 384
_HEADS = 6
_GRID = 37  # Learned position table for 518 x 518 inputs.


def _frequencies(count, device):
    indices = torch.arange(count, device=device, dtype=torch.float32)
    return 1.0 / (100.0 ** (indices / count))


def _rotations(rows, cols, device):
    """Local blocks use patch coordinates. Global blocks use one shared position."""
    y = torch.arange(1, rows + 1, device=device)
    x = torch.arange(1, cols + 1, device=device)
    coords = torch.cartesian_prod(y, x)
    bands = _frequencies(_WIDTH // _HEADS // 4, device)

    def angles(positions):
        # Position zero is reserved for the camera token.
        phase = F.pad(positions, (0, 0, 1, 0)).unsqueeze(-1) * bands
        return phase.cos(), phase.sin()

    return angles(coords), angles(torch.ones_like(coords))


def _rotate(tensor, rotation):
    cos, sin = rotation
    # Each head has two axes (y, x), with real and imaginary halves per axis.
    real, imag = tensor.unflatten(-1, (2, 2, -1)).unbind(-2)
    return torch.stack((real * cos - imag * sin, imag * cos + real * sin), dim=-2).flatten(-3)


class _Attention(nn.Module):
    def __init__(self, use_rope):
        super().__init__()
        self.qkv = nn.Linear(_WIDTH, 3 * _WIDTH)
        self.proj = nn.Linear(_WIDTH, _WIDTH)
        if use_rope:
            self.q_norm = nn.LayerNorm(_WIDTH // _HEADS)
            self.k_norm = nn.LayerNorm(_WIDTH // _HEADS)

    def forward(self, x, rotation):
        parts = self.qkv(x).unflatten(-1, (3, _HEADS, -1))
        q, k, v = parts.permute(2, 0, 3, 1, 4)
        if rotation is not None:
            q = _rotate(self.q_norm(q), rotation)
            k = _rotate(self.k_norm(k), rotation)
        mixed = F.scaled_dot_product_attention(q, k, v)
        return self.proj(mixed.transpose(1, 2).flatten(2))


class _Block(nn.Module):
    def __init__(self, use_rope):
        super().__init__()
        self.norm1 = nn.LayerNorm(_WIDTH, eps=1e-6)
        self.norm2 = nn.LayerNorm(_WIDTH, eps=1e-6)
        self.attn = _Attention(use_rope)
        self.mlp = nn.Sequential(OrderedDict(
            fc1=nn.Linear(_WIDTH, _WIDTH * 4),
            act=nn.GELU(),
            fc2=nn.Linear(_WIDTH * 4, _WIDTH),
        ))
        self.ls1 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(_WIDTH))})
        self.ls2 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(_WIDTH))})

    def forward(self, x, rotation=None):
        x = x + self.ls1.gamma * self.attn(self.norm1(x), rotation)
        return x + self.ls2.gamma * self.mlp(self.norm2(x))


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Sequential(OrderedDict(proj=nn.Conv2d(3, _WIDTH, _PATCH, _PATCH)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, _WIDTH))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + _GRID ** 2, _WIDTH))
        self.camera_token = nn.Parameter(torch.zeros(1, 2, _WIDTH))
        self.blocks = nn.ModuleList(_Block(use_rope=i >= 4) for i in range(12))
        self.norm = nn.LayerNorm(_WIDTH)

    def _positions(self, rows, cols):
        if rows == cols == _GRID:
            return self.pos_embed
        grid = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, _WIDTH, _GRID, _GRID)
        # DINOv2 uses a 0.1 patch offset when interpolating learned positions.
        scale = ((rows + 0.1) / _GRID, (cols + 0.1) / _GRID)
        grid = F.interpolate(grid, scale_factor=scale, mode="bicubic", align_corners=False)
        return torch.cat((self.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)

    def forward(self, image, check):
        patches = self.patch_embed(image)
        rows, cols = patches.shape[-2:]
        tokens = torch.cat((self.cls_token, patches.flatten(2).transpose(1, 2)), dim=1)
        tokens = tokens + self._positions(rows, cols)
        for i in range(4):
            check()
            tokens = self.blocks[i](tokens)

        # The only image is the reference view. Replace CLS with its camera token.
        tokens = torch.cat((self.camera_token[:, :1], tokens[:, 1:]), dim=1)
        local_pos, global_pos = _rotations(rows, cols, tokens.device)
        features = []
        for i in range(4, 12, 2):
            check()
            local = self.blocks[i](tokens, local_pos)
            check()
            tokens = self.blocks[i + 1](local, global_pos)
            # DA3 normalizes only the global half before concatenation.
            features.append(torch.cat((local[:, 1:], self.norm(tokens[:, 1:])), dim=-1))
        return features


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


class _Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class _Fusion(nn.Module):
    def __init__(self, lateral):
        super().__init__()
        self.resConfUnit1 = _Residual() if lateral else None
        self.resConfUnit2 = _Residual()
        self.out_conv = nn.Conv2d(64, 64, 1)

    def forward(self, top, skip, size):
        x = skip if top is None else top + self.resConfUnit1(skip)
        x = F.interpolate(self.resConfUnit2(x), size=size, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class _DepthHead(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (48, 96, 192, 384)
        self.norm = nn.LayerNorm(2 * _WIDTH)
        self.projects = nn.ModuleList(nn.Conv2d(2 * _WIDTH, c, 1) for c in widths)
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(48, 48, 4, stride=4),
            nn.ConvTranspose2d(96, 96, 2, stride=2),
            nn.Identity(),
            nn.Conv2d(384, 384, 3, stride=2, padding=1),
        ])
        self.scratch = nn.ModuleDict()
        for i, c in enumerate(widths, 1):
            self.scratch[f"layer{i}_rn"] = nn.Conv2d(c, 64, 3, padding=1, bias=False)
            self.scratch[f"refinenet{i}"] = _Fusion(lateral=i < 4)
        self.scratch["output_conv1"] = nn.Conv2d(64, 32, 3, padding=1)
        self.scratch["output_conv2"] = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 2, 1)
        )

    def forward(self, features, size, check):
        rows, cols = (length // _PATCH for length in size)
        top = None
        for i in reversed(range(4)):
            check()
            x = self.norm(features[i]).transpose(1, 2).reshape(1, 2 * _WIDTH, rows, cols)
            x = self.resize_layers[i](_add_uv(self.projects[i](x)))
            skip = self.scratch[f"layer{i + 1}_rn"](x)
            scale = 2 ** (3 - i)
            top = self.scratch[f"refinenet{i + 1}"](top, skip, (rows * scale, cols * scale))
        check()
        x = self.scratch.output_conv1(top)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
        logits = self.scratch.output_conv2(_add_uv(x))
        # Channel 0 is log depth. Channel 1 is confidence.
        return torch.exp(logits[0, 0])


class DA3Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.ModuleDict({"pretrained": _Encoder()})
        self.head = _DepthHead()

    def forward(self, image, check):
        features = self.backbone.pretrained(image, check)
        return self.head(features, image.shape[-2:], check)


def _load(path, device):
    # Map only tensors used for single-view depth and require an exact match
    # for every one. No initial copy of the network, downloads or remote code.
    with torch.device("meta"):
        model = DA3Small()
    state = {}
    try:
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            keys = set(weights.keys())
            prefix = "model." if "model.backbone.pretrained.cls_token" in keys else ""
            for name, param in model.state_dict().items():
                key = prefix + name
                if key not in keys:
                    raise ValueError(f"DA3-SMALL checkpoint is missing {key}.")
                tensor = weights.get_tensor(key)
                if tensor.shape != param.shape or not tensor.is_floating_point():
                    raise ValueError(f"Incompatible DA3-SMALL tensor {key} in {path.name}.")
                state[name] = tensor
    except SafetensorError as exc:
        raise ValueError(f"Invalid DA3-SMALL safetensors file {path.name}.") from exc
    model.load_state_dict(state, strict=True, assign=True)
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
        raise ValueError("DA3-SMALL produced invalid depth values.")
    return depth
