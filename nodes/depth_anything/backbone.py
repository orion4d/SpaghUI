"""Shared DINOv2 and DPT layers for native Depth Anything V2, DA3 and video weights.

Architectures: DepthAnything/Depth-Anything-V2, ByteDance-Seed/Depth-Anything-3 and DepthAnything/Video-Depth-Anything.
"""
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


# Hidden width -> feature taps, projection widths, fusion width.
VARIANTS = {
    384: ((2, 5, 8, 11), (48, 96, 192, 384), 64),
    768: ((2, 5, 8, 11), (96, 192, 384, 768), 128),
    1024: ((4, 11, 17, 23), (256, 512, 1024, 1024), 256),
    1536: ((9, 19, 29, 39), (1536,) * 4, 384),
}


def _frequencies(count, device):
    indices = torch.arange(count, device=device, dtype=torch.float32)
    return 1.0 / (100.0 ** (indices / count))


def _rotations(rows, cols, device):
    """Local blocks use patch coordinates. Global blocks use one shared position."""
    y = torch.arange(1, rows + 1, device=device)
    x = torch.arange(1, cols + 1, device=device)
    coords = torch.cartesian_prod(y, x)
    bands = _frequencies(16, device)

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


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = ((8 * width // 3 + 7) // 8) * 8
        self.w12 = nn.Linear(width, 2 * hidden)
        self.w3 = nn.Linear(hidden, width)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, width, rope=False, swiglu=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(width, 3 * width)
        self.attn.proj = nn.Linear(width, width)
        if rope:
            self.attn.q_norm = nn.LayerNorm(64)
            self.attn.k_norm = nn.LayerNorm(64)
        if swiglu:
            self.mlp = SwiGLU(width)
        else:
            self.mlp = nn.Sequential(OrderedDict(
                fc1=nn.Linear(width, width * 4), act=nn.GELU(), fc2=nn.Linear(width * 4, width),
            ))
        self.ls1 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(width))})
        self.ls2 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(width))})

    def forward(self, x, rotation=None):
        parts = self.attn.qkv(self.norm1(x)).unflatten(-1, (3, -1, 64))
        q, k, v = parts.permute(2, 0, 3, 1, 4)
        if rotation is not None:
            q = _rotate(self.attn.q_norm(q), rotation)
            k = _rotate(self.attn.k_norm(k), rotation)
        mixed = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + self.ls1.gamma * self.attn.proj(mixed)
        return x + self.ls2.gamma * self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, width, *, da3=False, alternate=None, taps=None, swiglu=None):
        super().__init__()
        self.taps = taps or VARIANTS[width][0]
        self.alternate = alternate
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, width, 14, stride=14)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        if not da3:
            self.mask_token = nn.Parameter(torch.zeros(1, width))
        if alternate is not None:
            self.camera_token = nn.Parameter(torch.zeros(1, 2, width))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, width))
        if swiglu is None:
            swiglu = width == 1536
        self.blocks = nn.ModuleList(
            Block(width, alternate is not None and i >= alternate, swiglu)
            for i in range(self.taps[-1] + 1)
        )
        self.norm = nn.LayerNorm(width)

    def _positions(self, height, width):
        if (height, width) == (37, 37):
            return self.pos_embed
        grid = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, -1, 37, 37)
        grid = F.interpolate(grid, scale_factor=((height + .1) / 37, (width + .1) / 37),
                             mode="bicubic", align_corners=False)
        return torch.cat((self.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)

    def forward(self, images, check):
        patches = self.patch_embed.proj(images)
        n, _, h, w = patches.shape
        x = torch.cat((self.cls_token.expand(n, -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
        x = x + self._positions(h, w)
        taps = []
        rotations = None
        for i, block in enumerate(self.blocks):
            check()
            if i == self.alternate:
                # The single reference view receives the first camera token.
                x = torch.cat((self.camera_token[:, :1], x[:, 1:]), dim=1)
                rotations = _rotations(h, w, x.device)
            x = block(x, rotations[i % 2] if rotations else None)
            if rotations and i % 2 == 0:
                local = x[:, 1:]
            if i in self.taps:
                features = self.norm(x[:, 1:])
                if rotations:
                    features = torch.cat((local, features), dim=-1)
                taps.append(features.transpose(1, 2).reshape(n, -1, h, w))
        return taps


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class Fusion(nn.Module):
    def __init__(self, c, lateral=True):
        super().__init__()
        self.resConfUnit1 = Residual(c) if lateral else None
        self.resConfUnit2 = Residual(c)
        self.out_conv = nn.Conv2d(c, c, 1)

    def forward(self, x, size, skip=None):
        if skip is not None:
            x = x + self.resConfUnit1(skip)
        x = F.interpolate(self.resConfUnit2(x), size=size, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class Head(nn.Module):
    def __init__(self, width, *, da3=False, dual=False):
        super().__init__()
        _, channels, fusion = VARIANTS[1024 if da3 and width == 1536 else width]
        dim = 2 * width if dual else width
        if dual:
            self.norm = nn.LayerNorm(dim)
        self.projects = nn.ModuleList(nn.Conv2d(dim, c, 1) for c in channels)
        a, b, _, d = channels
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(a, a, 4, stride=4),
            nn.ConvTranspose2d(b, b, 2, stride=2),
            nn.Identity(),
            nn.Conv2d(d, d, 3, stride=2, padding=1),
        ])
        self.scratch = nn.Module()
        for i, c in enumerate(channels, 1):
            setattr(self.scratch, f"layer{i}_rn", nn.Conv2d(c, fusion, 3, padding=1, bias=False))
            setattr(self.scratch, f"refinenet{i}", Fusion(fusion, i < 4 or not da3))
        self.scratch.output_conv1 = nn.Conv2d(fusion, fusion // 2, 3, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(fusion // 2, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 2 if dual else 1, 1),
        )

    def forward(self, features, check, position=None):
        h, w = features[0].shape[-2:]
        top = None
        for i in reversed(range(4)):
            check()
            x = features[i]
            if position:
                tokens = self.norm(x.flatten(2).transpose(1, 2))
                x = tokens.transpose(1, 2).reshape(x.shape)
            x = self.projects[i](x)
            x = self.resize_layers[i](position(x) if position else x)
            skip = getattr(self.scratch, f"layer{i+1}_rn")(x)
            scale = 2 ** (3 - i)
            fuse = getattr(self.scratch, f"refinenet{i+1}")
            top = fuse(skip if top is None else top, (h * scale, w * scale), None if top is None else skip)
        check()
        x = F.interpolate(self.scratch.output_conv1(top), (14*h, 14*w), mode="bilinear", align_corners=True)
        return self.scratch.output_conv2(position(x) if position else x)[:, 0]
