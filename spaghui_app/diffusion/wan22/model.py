"""Wan 2.2 TI2V, native PyTorch. Architecture from Wan-Video/Wan2.2.
Copyright 2024-2025 The Alibaba Wan Team Authors. Apache-2.0.
SpaghUI changes: per-frame modulation, SDPA, chunked feedforward, DynamicVRAM blocks.
"""

import torch
from torch import nn
from torch.nn import functional as F


def grid(t, h, w, width, device):
    # Split complex rotary pairs across time / height / width (22,21,21 for d=128).
    n = width // 6
    parts = []
    for axis, (size, pairs) in enumerate(zip((t, h, w), (width // 2 - 2 * n, n, n))):
        inv = 10000.0 ** (-torch.arange(pairs, device=device, dtype=torch.float64) / pairs)
        angles = torch.outer(torch.arange(size, device=device, dtype=inv.dtype), inv)
        shape = [1, 1, 1, pairs]
        shape[axis] = size
        parts.append(
            torch.polar(torch.ones_like(angles), angles)
            .to(torch.complex64)
            .view(shape)
            .expand(t, h, w, pairs)
        )
    return torch.cat(parts, -1).reshape(1, t * h * w, 1, width // 2)


def rotate(x, freq):
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freq).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = (nn.RMSNorm(dim, eps=1e-6) for _ in range(2))

    def forward(self, x, context=None, freq=None):
        shape = (self.heads, x.shape[-1] // self.heads)
        source = x if context is None else context
        q = self.norm_q(self.q(x)).unflatten(-1, shape)
        k = self.norm_k(self.k(source)).unflatten(-1, shape)
        v = self.v(source).unflatten(-1, shape)
        if freq is not None:
            q = rotate(q, freq)
            k = rotate(k, freq)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.o(y.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim, hidden, heads):
        super().__init__()
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))
        self.self_attn = Attention(dim, heads)
        self.cross_attn = Attention(dim, heads)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))

    def forward(self, x, mod, freq, context):
        # x = [batch, frames, spatial tokens, channels]. Never expand the six
        # modulation vectors into a separate tensor spanning all spatial tokens.
        a, b, c, d, e, f = (mod + self.modulation.float()).chunk(6, dim=2)
        y = F.layer_norm(x, (x.size(-1),), eps=1e-6) * (1 + b) + a
        y = self.self_attn(y.flatten(1, 2).to(context.dtype), freq=freq)
        x = x + c * y.view_as(x)
        y = self.norm3(x.to(context.dtype)).flatten(1, 2)
        x = x + self.cross_attn(y, context).view_as(x)
        y = F.layer_norm(x, (x.size(-1),), eps=1e-6) * (1 + e) + d
        flat = y.contiguous().flatten(1, 2)
        for part in flat.split(4096, dim=1):
            part.copy_(self.ffn(part.to(context.dtype)))
        return x + f * flat.view_as(x)


class Head(nn.Module):
    def __init__(self, dim, channels):
        super().__init__()
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))
        self.head = nn.Linear(dim, 4 * channels)

    def forward(self, x, time):
        a, b = (self.modulation.float() + time.unsqueeze(2)).chunk(2, dim=2)
        y = F.layer_norm(x, (x.size(-1),), eps=1e-6) * (1 + b) + a
        return self.head(
            y.to(self.head.weight.dtype if self.head.weight.is_floating_point() else torch.bfloat16)
        )


class WanTI2V(nn.Module):
    def __init__(self, dim=3072, hidden=14336, heads=24, depth=30, text=4096):
        super().__init__()
        self.patch_embedding = nn.Conv3d(48, dim, (1, 2, 2), stride=(1, 2, 2))
        self.text_embedding = nn.Sequential(
            nn.Linear(text, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList(Block(dim, hidden, heads) for _ in range(depth))
        self.head = Head(dim, 48)
        self.head_width = dim // heads

    def prompt(self, context):
        return self.text_embedding(F.pad(context, (0, 0, 0, 512 - context.size(1))))

    def forward(self, x, sigma, context, freq, first, check):
        y = self.patch_embedding(x.to(self.patch_embedding.weight.dtype))
        b, c, t, h, w = y.shape
        y = y.flatten(3).permute(0, 2, 3, 1).contiguous().float()
        ticks = torch.full((t,), 1000.0 * sigma, device=x.device, dtype=torch.float64)
        if first:
            ticks[0] = 0.0
        angles = torch.outer(ticks, 10000.0 ** (-torch.arange(128, device=x.device, dtype=ticks.dtype) / 128))
        time = self.time_embedding(torch.cat((angles.cos(), angles.sin()), 1).float()).unsqueeze(0)
        mod = self.time_projection(time).reshape(1, t, 6, c)
        for block in self.blocks:
            check()
            y = block(y, mod, freq, context)
        y = self.head(y, time).view(b, t, h, w, 2, 2, 48)
        return y.permute(0, 6, 1, 2, 4, 3, 5).reshape(b, 48, t, h * 2, w * 2).float()
