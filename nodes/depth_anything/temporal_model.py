"""Inference network for the original Video Depth Anything checkpoints.

Chen et al., CVPR 2025, https://github.com/DepthAnything/Video-Depth-Anything
The module tree follows the published state dictionary so all tensors, including
the temporal position buffers, are checked by PyTorch's strict loader.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import Encoder, Head, VARIANTS

WINDOW = 32


def _group(**fields):
    """Preserve nested names such as attn.qkv without extra forward methods."""
    module = nn.Module()
    for name, value in fields.items():
        setattr(module, name, value)
    return module


def _attention(q, k, v, heads):
    parts = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(*parts).transpose(1, 2).flatten(2)


class _TimeAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pos_encoder = nn.Module()
        self.pos_encoder.register_buffer("pe", torch.zeros(1, WINDOW, c))
        self.to_q = nn.Linear(c, c, bias=False)
        self.to_k = nn.Linear(c, c, bias=False)
        self.to_v = nn.Linear(c, c, bias=False)
        self.to_out = nn.Sequential(nn.Linear(c, c))

    def forward(self, x):
        x = x + self.pos_encoder.pe.to(x.dtype)
        return self.to_out(_attention(self.to_q(x), self.to_k(x), self.to_v(x), 8))


class _GEGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c, c * 8)

    def forward(self, x):
        values, gate = self.proj(x).chunk(2, dim=-1)
        return values * F.gelu(gate)


class _Motion(nn.Module):
    """Each image location sees the entire sequence, independently of other locations."""

    def __init__(self, c):
        super().__init__()
        block = _group(
            attention_blocks=nn.ModuleList([_TimeAttention(c), _TimeAttention(c)]),
            norms=nn.ModuleList([nn.LayerNorm(c), nn.LayerNorm(c)]),
            ff_norm=nn.LayerNorm(c),
            ff=_group(net=nn.Sequential(_GEGLU(c), nn.Identity(), nn.Linear(4 * c, c))),
        )
        self.temporal_transformer = _group(
            norm=nn.GroupNorm(32, c, eps=1e-6),
            proj_in=nn.Linear(c, c),
            transformer_blocks=nn.ModuleList([block]),
            proj_out=nn.Linear(c, c),
        )

    def forward(self, maps, check):
        transformer = self.temporal_transformer
        block = transformer.transformer_blocks[0]
        pixels = transformer.norm(maps).flatten(2).permute(2, 0, 1)
        # Tile over space only. In particular the GEGLU projection temporarily
        # expands channels eightfold, which would otherwise dominate peak VRAM.
        output = torch.empty_like(pixels, dtype=maps.dtype)
        tile = 65536 // maps.size(1)
        for offset in range(0, len(pixels), tile):
            check()
            span = slice(offset, offset + tile)
            x = transformer.proj_in(pixels[span].contiguous())
            for norm, attention in zip(block.norms, block.attention_blocks):
                x = x + attention(norm(x))
            x = x + block.ff.net(block.ff_norm(x))
            output[span] = transformer.proj_out(x)
        return maps + output.permute(1, 2, 0).reshape_as(maps)


class _DepthHead(Head):
    def __init__(self, width):
        super().__init__(width)
        _, channels, fusion = VARIANTS[width]
        self.motion_modules = nn.ModuleList(_Motion(c) for c in (*channels[2:], fusion, fusion))
        self.scratch.output_conv2.append(nn.ReLU())

    def forward(self, features, check, count):
        fine, medium, coarse, deep = features
        h, w = coarse.shape[-2:]
        s = self.scratch
        motion = self.motion_modules
        coarse = s.layer3_rn(motion[0](coarse, check))
        deep = s.layer4_rn(motion[1](self.resize_layers[3](deep), check))
        path = motion[2](s.refinenet4(deep, (h, w)), check)
        path = motion[3](s.refinenet3(path, (2 * h, 2 * w), coarse), check)

        # The remaining layers are spatial. Decode just two full-resolution
        # frames at once, immediately releasing each batch to the CPU.
        depth = torch.empty((count, 14 * h, 14 * w), device="cpu", dtype=torch.float32)
        for first in range(0, count, 2):
            check()
            batch = slice(first, min(first + 2, count))
            mid = s.layer2_rn(self.resize_layers[1](medium[batch]))
            high = s.layer1_rn(self.resize_layers[0](fine[batch]))
            x = s.refinenet2(path[batch], (4 * h, 4 * w), mid)
            x = s.refinenet1(x, (8 * h, 8 * w), high)
            x = F.interpolate(s.output_conv1(x), (14 * h, 14 * w), mode="bilinear", align_corners=True)
            with torch.autocast(device_type=x.device.type, enabled=False):
                depth[batch].copy_(s.output_conv2(x.float())[:, 0])
        return depth


class VideoDepth(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pretrained = Encoder(width)
        self.head = _DepthHead(width)

    def encode(self, images, check):
        maps = self.pretrained(images, check)
        return tuple(layer(x) for layer, x in zip(self.head.projects, maps))

    def forward(self, features, check, count):
        return self.head(features, check, count)
