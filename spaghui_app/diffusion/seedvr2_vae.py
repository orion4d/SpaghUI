"""Single-frame SeedVR2 VAE and bounded spatial tiling."""

from itertools import product

import numpy as np
from PIL import Image

from .qwen_weights import F, load_weights, nn, safe_open, torch


STRIDE = 8
LATENT_SCALE = 0.9152
CHANNELS = (128, 256, 512, 512)


def conv(inputs, outputs, kernel=3, *, stride=1, padding=None):
    return nn.Conv2d(inputs, outputs, kernel, stride=stride, padding=kernel // 2 if padding is None else padding)


def norm(channels):
    return nn.GroupNorm(32, channels, eps=1e-6)


class Residual(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.norm1 = norm(inputs)
        self.conv1 = conv(inputs, outputs)
        self.norm2 = norm(outputs)
        self.conv2 = conv(outputs, outputs)
        self.conv_shortcut = conv(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x):
        state = self.conv1(F.silu(self.norm1(x), inplace=True))
        state = self.conv2(F.silu(self.norm2(state), inplace=True))
        return state.add_(self.conv_shortcut(x))


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.group_norm = norm(channels)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, pixels):
        tokens = self.group_norm(pixels).flatten(2).transpose(1, 2)
        query, key, value = [project(tokens).unsqueeze(1) for project in (self.to_q, self.to_k, self.to_v)]
        result = torch.empty_like(query)
        for start in range(0, query.shape[2], 256):
            region = slice(start, start + 256)
            result[:, :, region] = F.scaled_dot_product_attention(query[:, :, region], key, value)
        result = self.to_out[0](result[:, 0]).transpose(1, 2).reshape(pixels.shape)
        return result + pixels


class Middle(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.resnets = nn.ModuleList([Residual(channels, channels) for _ in range(2)])
        self.attentions = nn.ModuleList([Attention(channels)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = conv(channels, channels, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.upscale_conv = conv(channels, 4 * channels, 1)
        self.conv = conv(channels, channels)

    def forward(self, x):
        return self.conv(F.pixel_shuffle(self.upscale_conv(x), 2))


def stages(channels, sampler, key, depth):
    blocks = nn.ModuleList()
    previous = channels[0]
    for index, current in enumerate(channels):
        block = nn.Module()
        block.resnets = nn.ModuleList([Residual(previous, current),
                                       *(Residual(current, current) for _ in range(depth - 1))])
        setattr(block, key, nn.ModuleList([sampler(current)]) if index + 1 < len(channels) else nn.ModuleList())
        blocks.append(block)
        previous = current
    return blocks


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = conv(3, CHANNELS[0])
        self.down_blocks = stages(CHANNELS, Downsample, "downsamplers", 2)
        self.mid_block = Middle(CHANNELS[-1])
        self.conv_norm_out = norm(CHANNELS[-1])
        self.conv_out = conv(CHANNELS[-1], 32)

    def forward(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            for operation in (*block.resnets, *block.downsamplers):
                x = operation(x)
        x = self.mid_block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x), inplace=True))[:, :16].mul(LATENT_SCALE)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = conv(16, CHANNELS[-1])
        self.mid_block = Middle(CHANNELS[-1])
        self.up_blocks = stages(CHANNELS[::-1], Upsample, "upsamplers", 3)
        self.conv_norm_out = norm(CHANNELS[0])
        self.conv_out = conv(CHANNELS[0], 3)

    def forward(self, x):
        x = self.mid_block(self.conv_in(x / LATENT_SCALE))
        for block in self.up_blocks:
            for operation in (*block.resnets, *block.upsamplers):
                x = operation(x)
        return self.conv_out(F.silu(self.conv_norm_out(x), inplace=True))


def spatial_weights(name, weights, target):
    # On frame zero the causal temporal halo repeats that frame. The equivalent
    # 2-D kernel sums the temporal taps. An upsampler emits only temporal phase 0.
    if weights.ndim == 5:
        weights = weights[:, :, 0] if weights.shape[2] == 1 else weights.sum(dim=2, dtype=torch.float32)
    if ".upscale_conv." in name:
        channels = target.shape[0] // 4
        weights = weights.reshape(4, -1, channels, *weights.shape[1:])[:, 0].transpose(0, 1)
        weights = weights.reshape(target.shape)
    return weights


def load_vae(path, device, check, *, encode):
    direction = "encoder" if encode else "decoder"
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        if "decoder.up_blocks.2.upsamplers.0.upscale_conv.weight" not in keys:
            raise ValueError("Choose the SeedVR2 EMA VAE checkpoint.")
        with torch.device("meta"):
            model = Encoder() if encode else Decoder()
        model = load_weights(model, checkpoint, keys, lambda name: f"{direction}.{name}", device, check,
                             prepare=spatial_weights)
        return model.to(memory_format=torch.channels_last)


def intervals(length, size, overlap):
    result = []
    for start in range(0, length, size - overlap):
        end = min(length, start + size)
        result.append((start, end))
        if end == length:
            break
    return result


def blend_weights(start, end, length, overlap):
    weight = torch.ones(end - start)
    if overlap:
        fade = torch.arange(1, overlap + 1, dtype=torch.float32).div_(overlap + 1)
        if start:
            weight[:overlap] = fade
        if end < length:
            weight[-overlap:] = fade.flip(0)
    return weight


def tiled(model, size, tile, overlap, read, check, report, *, encode):
    width, height = size
    divisor = STRIDE if encode else 1
    multiplier = 1 if encode else STRIDE
    result = torch.zeros((16 if encode else 3, height // divisor * multiplier, width // divisor * multiplier))
    rows = intervals(height, tile, overlap)
    columns = intervals(width, tile, overlap)
    output_overlap = overlap // divisor * multiplier
    for index, ((top, bottom), (left, right)) in enumerate(product(rows, columns), 1):
        check()
        values = model(read(left, top, right, bottom))[0].to(device="cpu", dtype=torch.float32)
        top, bottom, left, right = (position // divisor * multiplier for position in (top, bottom, left, right))
        wy = blend_weights(top, bottom, result.shape[-2], output_overlap)
        wx = blend_weights(left, right, result.shape[-1], output_overlap)
        result[:, top:bottom, left:right].add_(values.mul_(wy[:, None]).mul_(wx))
        report(index / (len(rows) * len(columns)))
    return result


def encode_image(model, image, tile, overlap, device, check, report):
    image = image.convert("RGB")

    def read(left, top, right, bottom):
        array = np.array(image.crop((left, top, right, bottom)))
        tile = torch.from_numpy(array).to(device, dtype=torch.bfloat16).div_(127.5).sub_(1)
        return tile.permute(2, 0, 1).unsqueeze(0).contiguous(memory_format=torch.channels_last)

    return tiled(model, image.size, tile, overlap, read, check, report, encode=True).unsqueeze(0).unsqueeze(2)


def decode_image(model, latent, tile, overlap, device, check, report):
    def read(left, top, right, bottom):
        values = latent[:, :, 0, top:bottom, left:right].to(device, dtype=torch.bfloat16)
        return values.contiguous(memory_format=torch.channels_last)

    size = latent.shape[-1], latent.shape[-2]
    result = tiled(model, size, tile // STRIDE, overlap // STRIDE, read, check, report, encode=False)
    result.add_(1).mul_(127.5).clamp_(0, 255).round_()
    return Image.fromarray(result.permute(1, 2, 0).to(torch.uint8).contiguous().numpy())
