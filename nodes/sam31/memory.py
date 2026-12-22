"""SAM 3.1 spatial mask encoding and decoupled image/memory attention."""

import torch
from torch import nn
from torch.nn import functional as F


GRID = 72
WIDTH = 256
SLOTS = 16


def flatten(x):
    return x.flatten(2).transpose(1, 2)


class _ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class _Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv = nn.Conv2d(WIDTH, WIDTH, 7, padding=3, groups=WIDTH)
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.pwconv1 = nn.Linear(WIDTH, 1024)
        self.pwconv2 = nn.Linear(1024, WIDTH)
        self.gamma = nn.Parameter(torch.empty(WIDTH))

    def forward(self, x):
        context = self.norm(self.dwconv(x).movedim(1, -1))
        delta = self.pwconv2(F.gelu(self.pwconv1(context))) * self.gamma
        return x + delta.movedim(-1, 1)


class SpatialMemory(nn.Module):
    def __init__(self):
        super().__init__()
        steps = []
        channels = 2 * SLOTS
        for next_channels in (16, 64, 256, 1024):
            steps.extend((
                nn.Conv2d(channels, next_channels, 3, stride=2, padding=1),
                _ChannelNorm(next_channels, eps=1e-6),
                nn.GELU(),
            ))
            channels = next_channels
        self.mask_downsampler = nn.Sequential(*steps, nn.Conv2d(channels, WIDTH, 1))
        self.pix_feat_proj = nn.Conv2d(WIDTH, WIDTH, 1)
        self.fuser = nn.Sequential(_Fusion(), _Fusion())

    def forward(self, image, logits, initial, present, absence):
        # The 32 channels are sixteen signed masks followed by sixteen flags.
        # Resize only active slots. A constant flag needs no interpolation.
        n = len(logits)
        extent = GRID * 16
        signed = logits.float().sigmoid().mul_(2).sub_(1)
        packed = image.new_zeros((1, SLOTS * 2, extent, extent))
        packed[0, :n] = F.interpolate(
            signed, (extent, extent), mode="bilinear", align_corners=False, antialias=True
        )[:, 0]
        if initial:
            packed[:, SLOTS:SLOTS + n] = 1
        masks = self.mask_downsampler(packed)
        encoded = self.fuser(self.pix_feat_proj(image) + masks)
        missing = F.pad(~present.flatten(), (0, SLOTS - n), value=True)
        return flatten(encoded) + absence.masked_fill(~missing[:, None], 0).sum(0)


def rotation_table(device):
    axis = torch.arange(GRID, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    freq = 10000 ** (-torch.arange(8, device=device, dtype=torch.float32) / 8)
    theta = torch.stack((x, y), -1).reshape(GRID**2, 2, 1) * freq
    return torch.polar(torch.ones_like(theta), theta).flatten(1)


def _rotate(tensor, rotation):
    # The same two-axis rotation repeats for each spatial entry. Temporal
    # pointer tokens are position encoded separately and never reach here.
    pairs = tensor.float().reshape(-1, GRID**2, 8, 16, 2)
    product = torch.view_as_complex(pairs) * rotation[:, None, :]
    return torch.view_as_real(product).reshape_as(tensor).to(tensor.dtype)


def _attention(q, k, v, rotation, pointers=0):
    q = _rotate(q, rotation)
    if pointers:
        k = torch.cat((_rotate(k[:, :-pointers], rotation), k[:, -pointers:]), dim=1)
    else:
        k = _rotate(k, rotation)

    def heads(x):
        return x.unflatten(-1, (8, 32)).transpose(1, 2)

    q, k, v = map(heads, (q, k, v))
    # Bound temporary scores even when CUDA has fallen back to math SDPA.
    if q.is_cuda and not torch.backends.cuda.can_use_flash_attention(
        torch.backends.cuda.SDPAParams(q, k, v, None, 0., False, False)
    ):
        out = torch.cat([F.scaled_dot_product_attention(part, k, v) for part in q.split(256, dim=2)], 2)
    else:
        out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).flatten(2)


class _ReadLayer(nn.Module):
    def __init__(self):
        super().__init__()
        for kind in ("self_attn", "cross_attn", "image_cross_attn"):
            for name in (("q", "k") if kind.startswith("image_") else ("q", "k", "v", "out")):
                setattr(self, f"{kind}_{name}_proj", nn.Linear(WIDTH, WIDTH))
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.norm3 = nn.LayerNorm(WIDTH)
        self.linear1 = nn.Linear(WIDTH, 2048)
        self.linear2 = nn.Linear(2048, WIDTH)

    def forward(self, x, image, history, masks, positions, rotation, pointers):
        normalized = self.norm1(x)
        mix = _attention(self.self_attn_q_proj(normalized), self.self_attn_k_proj(normalized),
                         self.self_attn_v_proj(normalized), rotation)
        x = x + self.self_attn_out_proj(mix)
        # Compare appearances as well as object-conditioned features. Only the
        # latter are read as values. Image features stay fixed across layers.
        q = self.cross_attn_q_proj(self.norm2(x)) + self.image_cross_attn_q_proj(image)
        k = self.cross_attn_k_proj(masks) + self.image_cross_attn_k_proj(history) + positions
        read = _attention(q, k, self.cross_attn_v_proj(masks), rotation, pointers)
        x = x + self.cross_attn_out_proj(read)
        return x + self.linear2(F.gelu(self.linear1(self.norm3(x))))


class MemoryReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(_ReadLayer() for _ in range(4))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, current, spatial_pos, history, masks, positions, rotation, pointers):
        image = flatten(current)
        x = image + 0.1 * spatial_pos
        for layer in self.layers:
            x = layer(x, image, history, masks, positions, rotation, pointers)
        return self.norm(x).transpose(1, 2).reshape_as(current)
