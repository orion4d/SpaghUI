"""One-step keyframe model for the Comfy-Org RelayVSR checkpoints.
Architecture references: kopperx/RelayVSR and ComfyUI comfy/ldm/wan/model_vsr.py.
Uses SpaghUI Wan blocks, with causal spatial windows and a CPU history per layer.
"""

import torch
from comfy_kitchen import window_attention
from torch import nn
from torch.nn import functional as F

from ..wan22.model import Attention, WanTI2V, grid, rotate


class Guide(nn.Module):
    def __init__(self, scale, dim):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(3 * (4 * scale) ** 2, 768, 1)
        self.norm1 = nn.RMSNorm(768, eps=1e-6)
        self.conv2 = nn.Conv2d(768, dim, 3, 2, 1)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.linear = nn.Linear(dim, dim)

    def forward(self, rgb):
        if self.scale == 4:
            rgb = F.interpolate(rgb, scale_factor=4, mode="bilinear", align_corners=False)
        x = self.conv1(F.pixel_unshuffle(rgb, 4 * self.scale))
        x = F.silu(self.norm1(x.movedim(1, -1))).movedim(-1, 1)
        x = self.conv2(x).flatten(2).transpose(1, 2)
        return self.linear(F.silu(self.norm2(x)))


def pack(t):
    # Three previous planes suffice for the four-keyframe causal window.
    t = t[:, -3:]
    scale = (t.abs().amax(-1, keepdim=True) / 127.0).clamp_min(torch.finfo(t.dtype).tiny)
    q = (t.float() / scale.float()).round_().clamp_(-127, 127).to(torch.int8)
    return q.cpu(), scale.cpu()


def extend(hist, t):
    q, scale = hist
    return torch.cat((q.to(t.device, dtype=t.dtype) * scale.to(t.device), t), dim=1)


class LocalAttention(Attention):
    def forward(self, x, context=None, freq=None):
        rope, h, w, history, index, keep = freq
        shape = (self.heads, x.size(-1) // self.heads)
        plane = (x.size(0), -1, h, w, *shape)
        q = rotate(self.norm_q(self.q(x)).unflatten(-1, shape), rope).view(plane)
        k = rotate(self.norm_k(self.k(x)).unflatten(-1, shape), rope).view(plane)
        v = self.v(x).view(plane)
        previous = history.pop(index, None)
        if previous is not None:
            k, v = extend(previous[0], k), extend(previous[1], v)
        if keep:
            history[index] = (pack(k), pack(v))
        result = window_attention(q, k, v, (22, 40), temporal_window=4)
        return self.o(result.reshape_as(x))


class RelayWan(WanTI2V):
    def __init__(self, scale, dim=3072, heads=24, **kwargs):
        super().__init__(dim=dim, heads=heads, **kwargs)
        self.positive_conditioning = nn.Parameter(torch.empty(512, 4096), requires_grad=False)
        self.lq_proj_in = Guide(scale, dim)
        for block in self.blocks:
            block.self_attn = LocalAttention(dim, heads)

    def forward(self, noise, rgb, offset, history, more, check, positive=None):
        # A single diffusion step at sigma=1. The video frames are not VAE encoded.
        context = self.prompt(
            self.positive_conditioning.unsqueeze(0)
            if positive is None
            else positive.to(self.positive_conditioning)
        )
        patches = self.patch_embedding(noise.float())
        b, c, t, h, w = patches.shape
        y = patches.flatten(3).permute(0, 2, 3, 1).contiguous()
        for i in range(t):
            check()
            y[:, i].add_(self.lq_proj_in(rgb[i : i + 1].to(context.dtype)))
        # Wan RoPE is relative. Generate only this chunk's time coordinates.
        rope = grid(t, h, w, self.head_width, noise.device)
        if offset:
            nt = self.head_width // 2 - 2 * (self.head_width // 6)
            a = offset * 10000.0 ** (-torch.arange(nt, device=noise.device, dtype=torch.float64) / nt)
            rope[..., :nt] *= torch.polar(torch.ones_like(a), a).to(rope.dtype)
        a = 1000.0 * 10000.0 ** (-torch.arange(128, dtype=torch.float64, device=noise.device) / 128)
        time = self.time_embedding(torch.cat([a.cos(), a.sin()]).float().view(1, 1, 256))
        mod = self.time_projection(time).view(1, 1, 6, c)
        for i, block in enumerate(self.blocks):
            check()
            y = block(y, mod, (rope, h, w, history, i, more), context)
        velocity = self.head(y, time).view(b, t, h, w, 2, 2, 48)
        return velocity.permute(0, 6, 1, 2, 4, 3, 5).reshape_as(noise).float()
