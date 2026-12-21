"""Inference network for the original Video Depth Anything Small checkpoint.

Chen et al., CVPR 2025, https://github.com/DepthAnything/Video-Depth-Anything
The module tree follows the published state dictionary so all tensors, including
the temporal position buffers, are checked by PyTorch's strict loader.
"""

import torch
from torch import nn
from torch.nn import functional as F


WINDOW = 32
CHANNELS = (48, 96, 192, 384)


def _group(**fields):
    """Preserve nested names such as attn.qkv without extra forward methods."""
    module = nn.Module()
    for name, value in fields.items():
        setattr(module, name, value)
    return module


def _attention(q, k, v, heads):
    parts = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(*parts).transpose(1, 2).flatten(2)


class _ImageBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(384, eps=1e-6)
        self.attn = _group(qkv=nn.Linear(384, 1152), proj=nn.Linear(384, 384))
        self.ls1 = _group(gamma=nn.Parameter(torch.ones(384)))
        self.norm2 = nn.LayerNorm(384, eps=1e-6)
        self.mlp = _group(fc1=nn.Linear(384, 1536), fc2=nn.Linear(1536, 384))
        self.ls2 = _group(gamma=nn.Parameter(torch.ones(384)))

    def forward(self, x):
        q, k, v = self.attn.qkv(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.ls1.gamma * self.attn.proj(_attention(q, k, v, 6))
        hidden = F.gelu(self.mlp.fc1(self.norm2(x)))
        return x + self.ls2.gamma * self.mlp.fc2(hidden)


class _DinoSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = _group(proj=nn.Conv2d(3, 384, 14, stride=14))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.mask_token = nn.Parameter(torch.zeros(1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, 384))
        self.blocks = nn.ModuleList(_ImageBlock() for _ in range(12))
        self.norm = nn.LayerNorm(384, eps=1e-6)

    def _positions(self, height, width):
        if (height, width) == (37, 37):
            return self.pos_embed
        grid = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)
        # Match the DINOv2 non-register model's sampling offset.
        grid = F.interpolate(
            grid, scale_factor=((height + 0.1) / 37, (width + 0.1) / 37),
            mode="bicubic", align_corners=False,
        )
        return torch.cat((self.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)

    def forward(self, images, check):
        patches = self.patch_embed.proj(images)
        n, _, h, w = patches.shape
        tokens = torch.cat((self.cls_token.expand(n, -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
        tokens = tokens + self._positions(h, w)
        taps = []
        for i, block in enumerate(self.blocks):
            check()
            tokens = block(tokens)
            if i in (2, 5, 8, 11):
                taps.append(self.norm(tokens[:, 1:]).transpose(1, 2).reshape(n, 384, h, w))
        return taps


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


class _Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class _Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.resConfUnit1 = _Residual()
        self.resConfUnit2 = _Residual()
        self.out_conv = nn.Conv2d(64, 64, 1)

    def forward(self, x, size, skip=None):
        if skip is not None:
            x = x + self.resConfUnit1(skip)
        x = F.interpolate(self.resConfUnit2(x), size=size, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class _DepthHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projects = nn.ModuleList(nn.Conv2d(384, c, 1) for c in CHANNELS)
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(48, 48, 4, stride=4),
            nn.ConvTranspose2d(96, 96, 2, stride=2),
            nn.Identity(),
            nn.Conv2d(384, 384, 3, stride=2, padding=1),
        ])
        self.motion_modules = nn.ModuleList(_Motion(c) for c in (192, 384, 64, 64))
        self.scratch = _group(
            output_conv1=nn.Conv2d(64, 32, 3, padding=1),
            output_conv2=nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 1, 1), nn.ReLU(),
            ),
        )
        for i, c in enumerate(CHANNELS, 1):
            setattr(self.scratch, f"layer{i}_rn", nn.Conv2d(c, 64, 3, padding=1, bias=False))
            setattr(self.scratch, f"refinenet{i}", _Fusion())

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


class VideoDepthSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.pretrained = _DinoSmall()
        self.head = _DepthHead()

    def encode(self, images, check):
        maps = self.pretrained(images, check)
        return tuple(layer(x) for layer, x in zip(self.head.projects, maps))

    def forward(self, features, check, count):
        return self.head(features, check, count)
