"""Frame-wise RelayVSR Flash reconstruction from paired normalized latents.
Checkpoint conventions: Comfy-Org/RelayVSR and kopperx/RelayVSR.
"""

import torch
from comfy_kitchen import window_attention
from torch import nn
from torch.nn import functional as F

from ..wan22.model import rotate


def norm(d):
    return nn.RMSNorm(d, eps=1e-5)


def frequencies(h, w, device):
    # Flash partitions the 64 head channels as 16 time, 24 row, 24 column.
    def axis(n, pairs):
        angles = torch.outer(
            torch.arange(n, device=device, dtype=torch.float64),
            10000.0 ** (-torch.arange(pairs, device=device, dtype=torch.float64) / pairs),
        )
        return torch.polar(torch.ones_like(angles), angles).to(torch.complex64)

    t, y, x = axis(2, 8), axis(h, 12), axis(w, 12)
    spatial = (y[:, None].expand(h, w, 12), x[None].expand(h, w, 12))
    return tuple(
        torch.cat([stamp.expand(h, w, 8), *spatial], -1).view(1, h * w, 1, 32)
        for stamp in (t[0], t[1].conj())
    )


class Encoder(nn.Module):
    def __init__(self, stride=None):
        super().__init__()
        self.norm = norm(512)
        if stride is None:
            self.projection = nn.Conv2d(48, 512, 1)
        else:
            self.layers = nn.Sequential(
                nn.Conv2d(3, 64, 3, 2, 1),
                nn.SiLU(),
                nn.Conv2d(64, 128, 3, 2, 1),
                nn.SiLU(),
                nn.Conv2d(128, 128, 3, stride, 1),
                nn.SiLU(),
                nn.Conv2d(128, 512, 1),
            )

    def forward(self, x):
        conv = self.layers if hasattr(self, "layers") else self.projection
        return self.norm(conv(x).flatten(2).transpose(1, 2))


class FlashAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(512, 512)
        self.output = nn.Linear(512, 512)
        self.key_norm = norm(64)
        self.value_norm = norm(64)
        for name in ("key", "value", "condition_key", "condition_value"):
            setattr(self, name, nn.Linear(512, 128))

    def forward(self, x, h, w, rope, ends, past):
        guide = ends is None
        shape = (1, 1, h, w, 2, 64)
        q = rotate(self.query(x).view(1, -1, 8, 64), rope[0]).view(1, 1, h, w, 8, 64)
        to_k, to_v = (self.condition_key, self.condition_value) if guide else (self.key, self.value)
        k = self.key_norm(to_k(x).view(1, -1, 2, 64))
        v = self.value_norm(to_v(x).view(1, -1, 2, 64))
        current = (rotate(k, rope[0]).view(shape), v.view(shape))
        if guide:
            key, value = current
            windows = (48, 48)
        else:
            planes = list(ends)
            if past is not None:
                planes.append((rotate(past[0], rope[1]).view(shape), past[1].view(shape)))
            planes.append(current)
            key, value = (torch.cat(group, dim=1) for group in zip(*planes))
            windows = [(48, 48), (48, 48)] + [(24, 24)] * (len(planes) - 2)
        out = window_attention(q, key, value, windows, clamp=False)
        return self.output(out.reshape_as(x)), current if guide else (k, v)


class GatedFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Linear(512, 2816, bias=False)
        self.down = nn.Linear(1408, 512, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, -1)
        return self.down(F.silu(gate) * up)


class FlashLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = FlashAttention()
        self.attention_norm = norm(512)
        self.feed_forward = GatedFFN()
        self.feed_forward_norm = norm(512)

    def forward(self, x, *args):
        delta, kv = self.attention(self.attention_norm(x), *args)
        x = x + delta
        out = [part + self.feed_forward(self.feed_forward_norm(part)) for part in x.split(4096, dim=1)]
        return torch.cat(out, dim=1), kv


class Flash(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.lr_encoder = Encoder(4 // scale)
        self.condition_encoder = Encoder()
        self.video_type_embedding = nn.Parameter(torch.empty(1, 1, 512))
        self.condition_type_embedding = nn.Parameter(torch.empty(1, 1, 512))
        self.backbone = nn.Module()
        self.backbone.blocks = nn.ModuleList(FlashLayer() for _ in range(10))
        self.spatial_head = nn.Sequential(nn.Linear(512, 1024), nn.SiLU())
        self.residual_projection = nn.Linear(1024, 768)

    def frames(self, latents, indices, frame, detail, check):
        h, w = latents.shape[-2:]
        device = self.video_type_embedding.device
        dtype = self.video_type_embedding.dtype
        rope = frequencies(h, w, device)

        def run(x, ends=None, history=None):
            state = []
            for i, layer in enumerate(self.backbone.blocks):
                check()
                pair = None if ends is None else (ends[0][i], ends[1][i])
                x, kv = layer(x, h, w, rope, pair, None if history is None else history[i])
                state.append(kv)
            return x, state

        def guide(index):
            z = latents[:, :, index].to(device=device, dtype=dtype)
            return run(self.condition_encoder(z) + self.condition_type_embedding)[1]

        left = guide(0)
        for j, first in enumerate(indices[:-1] or indices):
            last = indices[min(j + 1, len(indices) - 1)]
            right = guide(j + 1) if first != last else left
            history = None
            for i in range(first, last + 1):
                check()
                low = frame(i)
                x, history = run(
                    self.lr_encoder(low.to(dtype)) + self.video_type_embedding, (left, right), history
                )
                if j and i == first:
                    # Shared endpoint is replayed for history only.
                    continue
                residual = (
                    self.residual_projection(self.spatial_head(x)).transpose(1, 2).reshape(1, 768, h, w)
                )
                image = F.interpolate(low, scale_factor=self.scale, mode="bicubic", align_corners=False)
                image.add_(F.pixel_shuffle(residual, 16), alpha=detail)
                yield image
            left = right
