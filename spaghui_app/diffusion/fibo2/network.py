"""FIBO 2.0 flow field, packed Comfy-Org checkpoint layout. One sample per call."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Architecture:
    width: int = 3584
    heads: int = 28
    inner: int = 9728
    fused: bool = True
    channels: int = 128
    context: int = 7680
    axes: tuple = (32, 48, 48)
    queries: int = 512
    refiners: int = 2
    readers: int = 2
    depth: int = 44
    injection: tuple = (6, 14, 22, 30, 38)


def rms(n):
    return nn.RMSNorm(n, eps=1e-5)


def projection(a, b):
    return nn.Linear(a, b, bias=False)


def mix(q, k, v):
    result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return result.transpose(1, 2).flatten(2)


def coordinates(spec, count, grids, device):
    # Share the interleaved two-dimensional rotation matrices across all blocks.
    parts = [torch.stack((torch.arange(1, count+1), torch.zeros(count), torch.zeros(count)), 1)]
    for index, (h, w) in enumerate(grids):
        v = torch.arange(h*w)
        parts.append(torch.stack((torch.full_like(v, spec.queries+1+index), v//w, v%w), 1))
    pos = torch.cat(parts).to(device=device, dtype=torch.float64)
    angles = []
    for axis, n in enumerate(spec.axes):
        omega = torch.arange(0, n, 2, device=device, dtype=torch.float64) / n
        angles.append(pos[:, axis:axis+1] * (1.0 / (256.0 ** omega)))
    phase = torch.cat(angles, 1)
    cos, sin = phase.cos().float(), phase.sin().float()
    return torch.stack([cos, -sin, sin, cos], -1).unflatten(-1, (2, 2))[:, None].contiguous()


class Joint(nn.Module):
    def __init__(self, spec):
        super().__init__()
        w = spec.width
        self.heads = spec.heads
        self.qkv = projection(w, 3*w)
        self.out = projection(w, w)
        self.q_norm = rms(w // spec.heads)
        self.k_norm = rms(w // spec.heads)

    def forward(self, x, phase):
        q, k, v = self.qkv(x).reshape(1, x.size(1), 3, self.heads, -1).unbind(2)
        from comfy_kitchen import rms_rope
        q, k = rms_rope(q, k, phase.unsqueeze(0), self.q_norm.weight, self.k_norm.weight, self.q_norm.eps)
        return self.out(mix(q, k, v))


class Read(nn.Module):
    def __init__(self, spec, source):
        super().__init__()
        w = spec.width
        self.heads = spec.heads
        self.to_q = projection(w, w)
        self.to_kv = projection(source, 2*w)
        self.norm_k = rms(w//self.heads)
        self.norm_q = rms(w//self.heads)
        self.to_out = projection(w, w)

    def forward(self, x, bank):
        q = self.to_q(x).reshape(1, -1, self.heads, x.shape[-1]//self.heads)
        k, v = self.to_kv(bank).reshape(1, bank.size(1), 2, self.heads, -1).unbind(2)
        return self.to_out(mix(self.norm_q(q), self.norm_k(k), v))


class MLP(nn.Module):
    def __init__(self, spec):
        super().__init__()
        if spec.fused:
            self.w13 = projection(spec.width, 2*spec.inner)
        else:
            self.w1 = projection(spec.width, spec.inner)
            self.w3 = projection(spec.width, spec.inner)
        self.w2 = projection(spec.inner, spec.width)

    def forward(self, x):
        if hasattr(self, "w13"):
            pair = self.w13(x)
            if pair.is_cuda and hasattr(self.w2, "group_size") and self.w2.weight.dtype == torch.int8:
                return self.w2(pair, input_act="swiglu")
            a, b = pair.chunk(2, -1)
        else:
            a, b = self.w1(x), self.w3(x)
        return self.w2(F.silu(a) * b)


class Reader(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.cross_attn_norm = rms(spec.width)
        self.cross_attention = Read(spec, spec.context)
        self.self_attn_norm = rms(spec.width)
        self.self_attention = Read(spec, spec.width)
        self.ffn_norm = rms(spec.width)
        self.ffn = MLP(spec)

    def forward(self, x, bank):
        x = x + self.cross_attention(self.cross_attn_norm(x), bank)
        norm = self.self_attn_norm(x)
        x = x + self.self_attention(norm, norm)
        return x + self.ffn(self.ffn_norm(x))


class PromptSummary(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.latent_queries = nn.Parameter(torch.zeros(spec.queries, spec.width))
        self.layers = nn.ModuleList(Reader(spec) for _ in range(spec.readers))
        self.norm_out = rms(spec.width)

    def forward(self, bank):
        limit = self.latent_queries.shape[0]
        fraction = min(max(bank.shape[1]-256, 0), 1792)
        growth = math.ceil(fraction*max(limit-256, 0)/(1792*64))
        count = min(limit, 256 + 64*growth)
        x = self.latent_queries[None, :count]
        for read in self.layers:
            x = read(x, bank)
        return self.norm_out(x)


def modulate(y, factors, region):
    # Only the output canvas receives the current time. Context stays at t=0.
    start, end = region
    if factors.size(0) == 1:
        return y * factors[:, None]
    fixed, evolving = factors.unbind(0)
    if start:
        y[:, :start].mul_(fixed)
    y[:, start:end].mul_(evolving)
    if end < y.shape[1]:
        y[:, end:].mul_(fixed)
    return y


class FlowStep(nn.Module):
    def __init__(self, spec, conditioned):
        super().__init__()
        w = spec.width
        self.attention = Joint(spec)
        self.feed_forward = MLP(spec)
        self.adaLN_modulation = nn.Sequential(nn.Linear(256, w*4))
        self.attention_norm1, self.attention_norm2 = rms(w), rms(w)
        self.ffn_norm1, self.ffn_norm2 = rms(w), rms(w)
        if conditioned:
            self.cross_attn_norm1, self.cross_attn_norm2 = rms(w), rms(w)
            self.cross_attention = Read(spec, spec.context)
            self.cross_attn_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, t, region, phase, bank):
        a, b, c, d = self.adaLN_modulation(t).chunk(4, -1)
        att = self.attention(modulate(self.attention_norm1(x), 1+a, region), phase)
        x = x + modulate(self.attention_norm2(att), b.tanh(), region)
        del att
        if bank is not None:
            read = self.cross_attention(self.cross_attn_norm1(x), bank)
            x = torch.addcmul(x, self.cross_attn_norm2(read), self.cross_attn_gate.tanh())
            del read
        ff = self.feed_forward(modulate(self.ffn_norm1(x), 1+c, region))
        return x + modulate(self.ffn_norm2(ff), d.tanh(), region)


class FiboFlow(nn.Module):
    def __init__(self, spec=Architecture()):
        super().__init__()
        self.spec = spec
        self.x_embedder = nn.Linear(spec.channels, spec.width)
        self.t_embedder = nn.Module()
        self.t_embedder.mlp = nn.Sequential(nn.Linear(256, 1024), nn.SiLU(), nn.Linear(1024, 256))
        self.perceiver = PromptSummary(spec)
        self.noise_refiner = nn.ModuleList(FlowStep(spec, False) for _ in range(spec.refiners))
        self.layers = nn.ModuleList(FlowStep(spec, i in spec.injection) for i in range(spec.depth))
        self.final_layer = nn.Module()
        self.final_layer.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(256, spec.width))
        self.final_layer.linear = nn.Linear(spec.width, spec.channels)

    def prepare(self, banks, canvas, references):
        if len(banks) != len(self.spec.injection)+1:
            raise ValueError("Invalid FIBO text conditioning.")
        summary = self.perceiver(banks[0])
        grids = [x.shape[-2:] for x in (canvas, *references)]
        rotation = coordinates(self.spec, summary.size(1), grids, canvas.device)
        return summary, rotation, dict(zip(self.spec.injection, banks[1:]))

    def forward(self, canvas, time, conditioning, references):
        gist, phase, inject = conditioning
        h, w = canvas.shape[-2:]
        start = gist.size(1)
        freqs = torch.arange(128, device=canvas.device, dtype=torch.float32)
        freq = (-math.log(10000.) * freqs / 128).exp()
        angles = torch.stack((torch.zeros_like(time), time)).float().reshape(2, 1)*1000*freq
        t = self.t_embedder.mlp(torch.cat([angles.cos(), angles.sin()], dim=1).to(canvas.dtype))
        pixels = torch.cat([z.flatten(2).transpose(1, 2) for z in (canvas, *references)], dim=1)
        x = self.x_embedder(pixels)
        for refine in self.noise_refiner:
            x = refine(x, t if references else t[1:], (0, h*w), phase[start:], None)
        x = torch.cat((gist, x), dim=1)
        region = (start, start+h*w)
        for i, block in enumerate(self.layers):
            x = block(x, t, region, phase, inject.get(i))
        y = F.layer_norm(x[:, start:start+h*w], (self.spec.width,), eps=1e-6)
        gain = self.final_layer.adaLN_modulation(t[1:])
        velocity = self.final_layer.linear(y * (1+gain[:, None]))
        return velocity.transpose(1, 2).reshape_as(canvas)
