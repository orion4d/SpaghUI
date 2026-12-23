"""Single-image ERNIE-Image flow field. CPU checkpoint names follow the Baidu export."""
import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Dimensions:
    width: int = 4096
    heads: int = 32
    inner: int = 12288
    layers: int = 36
    text: int = 3072
    channels: int = 128
    axes: tuple = (32, 48, 48)


def position_table(spec, h, w, length, device):
    # Image patches come first in memory, on the plane immediately after the text.
    flat = torch.arange(h*w, device=device)
    patch = torch.stack((torch.full_like(flat, length), flat//w, flat%w), 1)
    words = torch.zeros(length, 3, device=device, dtype=torch.long)
    words[:, 0] = torch.arange(length, device=device)
    ids = torch.cat((patch, words)).double()
    phase = []
    for pos, width in zip(ids.unbind(1), spec.axes):
        exponent = torch.arange(0, width, 2, dtype=torch.float64, device=device)/width
        phase.append(torch.outer(pos, (256.**exponent).reciprocal()))
    angle = torch.cat(phase, 1)
    cos, sin = (v.float().repeat_interleave(2, dim=-1).chunk(2, dim=-1)
                for v in (angle.cos(), angle.sin()))
    # Kitchen split-half pairs the two halves of each head, not adjacent channels.
    table = torch.stack((cos[0], -sin[0], sin[1], cos[1]), -1)
    return table.view(1, h*w+length, 1, -1, 2, 2)


class Attention(nn.Module):
    def __init__(self, spec):
        super().__init__()
        w = spec.width
        self.heads = spec.heads
        self.kernel = F.scaled_dot_product_attention
        self.fusion = None
        self.to_q, self.to_k, self.to_v = (nn.Linear(w, w, bias=False) for _ in range(3))
        self.norm_q, self.norm_k = (nn.RMSNorm(w//self.heads, eps=1e-6) for _ in range(2))
        self.to_out = nn.Sequential(nn.Linear(w, w, bias=False))

    def forward(self, x, rotation):
        import comfy_kitchen as ck
        q, k, v = (layer(x).unflatten(-1, (self.heads, -1)) for layer in (self.to_q, self.to_k, self.to_v))
        args = (q, k, rotation, self.norm_q.weight, self.norm_k.weight, self.norm_q.eps)
        if self.fusion is None:
            q, k = ck.rms_rope_split_half(*args)
        else:
            q, k = self.fusion.rope(ck, *args)
        del args
        y = self.kernel(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        del q, k, v
        return self.to_out(y.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.fusion = None
        self.gate_proj = nn.Linear(spec.width, spec.inner, bias=False)
        self.up_proj = nn.Linear(spec.width, spec.inner, bias=False)
        self.linear_fc2 = nn.Linear(spec.inner, spec.width, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x)
        gate = self.fusion.gelu(gate) if self.fusion is not None else F.gelu(gate)
        return self.linear_fc2(gate.mul_(self.up_proj(x)))


class Block(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.adaLN_sa_ln = nn.RMSNorm(spec.width, eps=1e-6)
        self.adaLN_mlp_ln = nn.RMSNorm(spec.width, eps=1e-6)
        self.self_attention = Attention(spec)
        self.mlp = FeedForward(spec)
        self.fusion = None

    def forward(self, x, factors, rotation):
        shift, scale, gate, bias, gain, mix = factors
        if self.fusion is not None and not self.fusion.disabled:
            apply = self.fusion.apply
            y = apply(self.adaLN_sa_ln(x), scale, shift, residual=False)
            x = apply(self.self_attention(y, rotation), gate, x, residual=True)
            del y
            y = apply(self.adaLN_mlp_ln(x), gain, bias, residual=False)
            return apply(self.mlp(y), mix, x, residual=True)
        y = self.adaLN_sa_ln(x).mul_(scale).add_(shift)
        y = self.self_attention(y, rotation)
        x = x + y.mul_(gate)
        del y
        y = self.adaLN_mlp_ln(x).mul_(gain).add_(bias)
        return x + self.mlp(y).mul_(mix)


class Flow(nn.Module):
    def __init__(self, spec=Dimensions()):
        super().__init__()
        self.spec = spec
        w = spec.width
        self.x_embedder = nn.Module()
        self.x_embedder.proj = nn.Conv2d(spec.channels, w, 1)
        self.text_proj = nn.Linear(spec.text, w, bias=False)
        self.time_embedding = nn.Module()
        self.time_embedding.linear_1 = nn.Linear(w, w)
        self.time_embedding.linear_2 = nn.Linear(w, w)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w, 6*w))
        self.layers = nn.ModuleList(Block(spec) for _ in range(spec.layers))
        self.final_norm = nn.Module()
        self.final_norm.linear = nn.Linear(w, 2*w)
        self.final_linear = nn.Linear(w, spec.channels)

    def prepare(self, context, height, width):
        return self.text_proj(context), position_table(self.spec, height, width, context.shape[1], context.device)

    def time(self, timesteps, dtype):
        half = self.spec.width//2
        freq = torch.arange(half, device=timesteps.device, dtype=torch.float32)
        angles = timesteps.float().reshape(-1, 1) * torch.exp(-math.log(10000.) * freq / half)
        code = torch.cat((angles.sin(), angles.cos()), 1).to(dtype)
        t = self.time_embedding.linear_2(F.silu(self.time_embedding.linear_1(code)))
        a, b, c, d, e, f = self.adaLN_modulation(t)[:, None].chunk(6, dim=-1)
        return t, (a, b+1, c, d, e+1, f)

    def forward(self, latent, step, condition):
        text, rotation = condition
        patches = self.x_embedder.proj(latent).flatten(2).transpose(1, 2)
        x = torch.cat((patches, text), dim=1)
        count = patches.size(1)
        del patches
        t, factors = step
        for layer in self.layers:
            x = layer(x, factors, rotation)
        # No text tokens contribute after the last joint attention.
        scale, bias = self.final_norm.linear(t)[:, None].chunk(2, dim=-1)
        y = F.layer_norm(x[:, :count], (self.spec.width,), eps=1e-6)
        y = self.final_linear(torch.addcmul(bias, y, 1+scale))
        return y.transpose(1, 2).reshape_as(latent)
