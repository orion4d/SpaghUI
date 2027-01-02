"""Bound the single-image VAE working set without localizing its attention."""

from math import ceil

import torch
from studio_log import log

MIB = 1 << 20


def plan(width, height, krea, available):
    # The low-resolution features stay global. Allow for QKV, SDPA scratch,
    # and the assembled pixels, in addition to the largest padded tile.
    pixels = width * height
    global_peak = 1024 * MIB + pixels * 192
    per_pixel = (3 if krea else 6) * 1024
    for side in ((1536, 1280, 1024, 768, 512) if krea else (1280, 1024, 896, 768)):
        area = min(width, side) * min(height, side)
        workspace = max(global_peak, area * per_pixel + pixels * 48)
        if workspace <= available:
            break
    return side, workspace


class _QuerySlices(torch.overrides.TorchFunctionMode):
    """Bound even the math SDPA fallback. Every query still sees all keys."""

    def __init__(self, check):
        super().__init__()
        self.check = check

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not torch.nn.functional.scaled_dot_product_attention or len(args) != 3 or kwargs:
            return func(*args, **kwargs)
        q, k, v = args
        # The pinned Qwen VAEs use one unmasked head and one frame.
        chunk = max(1, (64 * MIB) // k.size(-2))
        if q.size(-2) <= chunk:
            return func(q, k, v)
        result = torch.empty_like(q)
        for start in range(0, q.size(-2), chunk):
            self.check()
            span = slice(start, start + chunk)
            result[..., span, :] = func(q[..., span, :], k, v)
        return result


def _spans(length, limit, stride):
    # Each up block has six spatial 3x3 convolutions and at most one
    # resampling convolution. The radius including the head is <16 latent
    # cells after accounting for the successive 2x changes of scale.
    margin = 16
    if length <= limit:
        return [(slice(None), slice(None), slice(None))]
    count = ceil((length - 2 * margin) / (limit - 2 * margin))
    spans = []
    for i in range(count):
        left = margin + i * (length - 2 * margin) // count if i else 0
        right = margin + (i + 1) * (length - 2 * margin) // count if i + 1 < count else length
        start, stop = max(0, left - margin), min(length, right + margin)
        spans.append((slice(start, stop), slice((left - start) * stride, (right - start) * stride),
                      slice(left * stride, right * stride)))
    return spans


def decode(vae, values, krea, side, check):
    decoder = vae.decoder
    stride = 8 if krea else 16
    h, w = values.shape[-2:]
    rows = _spans(h, side // stride, stride)
    cols = _spans(w, side // stride, stride)
    log.info("%s · VAE decode · global attention · %d × %d tiles · max %d px",
             "Krea 2" if krea else "Qwen", len(cols), len(rows), side)
    if not krea:
        values = values.squeeze(2).contiguous(memory_format=torch.channels_last).unsqueeze(2)
    features = decoder.conv_in(vae.post_quant_conv(values))
    with _QuerySlices(check):
        features = decoder.mid_block(features)
    result = features.new_empty((1, 3 if krea else 4, 1, h * stride, w * stride))
    for sy, cy, dy in rows:
        for sx, cx, dx in cols:
            check()
            x = features[..., sy, sx].contiguous()
            for block in decoder.up_blocks:
                x = block(x) if krea else block(x, first_chunk=True)
            x = decoder.conv_out(decoder.nonlinearity(decoder.norm_out(x)))
            # Discard the halo. No blending or rescaling of the final image.
            result[..., dy, dx].copy_(x[..., cy, cx])
            del x
    return result.clamp_(-1, 1) if krea else result
