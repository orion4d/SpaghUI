"""SeedVR2 7B image denoiser using the installed single-file INT8 checkpoint."""

from math import ceil, sqrt

from .qwen_weights import F, load_weights, nn, safe_open, torch

WIDTH = 3072
HEADS = 24
CHANNELS = 16
DEPTH = 36
EPS = 1e-5


class Modal(nn.Module):
    def __init__(self, factory):
        super().__init__()
        self.vid = factory()
        self.txt = factory()


class Projection(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.proj = nn.Linear(inputs, outputs)


class TimeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_in = nn.Linear(256, WIDTH)
        self.proj_hid = nn.Linear(WIDTH, WIDTH)
        self.proj_out = nn.Linear(WIDTH, 6 * WIDTH)

    def forward(self, sigma):
        from diffusers.models.embeddings import get_timestep_embedding

        time = self.proj_in.weight.new_tensor([sigma * 1000], dtype=torch.float32)
        state = get_timestep_embedding(time, 256, downscale_freq_shift=0).to(self.proj_in.weight.dtype)
        state = F.silu(self.proj_in(state))
        state = F.silu(self.proj_hid(state))
        return self.proj_out(state).reshape(WIDTH, 2, 3)


class Modulation(nn.Module):
    def __init__(self):
        super().__init__()
        for stage in ("attn", "mlp"):
            for value in ("shift", "scale", "gate"):
                self.register_parameter(f"{stage}_{value}", nn.Parameter(torch.empty(WIDTH)))

    def parameters_for(self, stage, modulation):
        shift, scale, gate = modulation.unbind(-1)
        return (shift + getattr(self, f"{stage}_shift"),
                scale + getattr(self, f"{stage}_scale"),
                gate + getattr(self, f"{stage}_gate"))


def normalized(values, shift, scale):
    return F.rms_norm(values, (WIDTH,), eps=EPS).mul_(scale).add_(shift)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_in = nn.Linear(WIDTH, 4 * WIDTH)
        self.proj_out = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, values):
        return self.proj_out(F.gelu(self.proj_in(values), approximate="tanh"))


def intervals(length, size, shifted):
    offset = (size + 1) // 2 if shifted and size < length else 0
    return [(max(0, start), min(length, start + size)) for start in range(-offset, length, size)
            if start + size > 0]


def window_grid(height, width, shifted):
    ratio = sqrt(3600 / (height * width))
    h = max(1, ceil(round(height * ratio) / 3))
    w = max(1, ceil(round(width * ratio) / 3))
    return [(slice(top, bottom), slice(left, right))
            for left, right in intervals(width, w, shifted)
            for top, bottom in intervals(height, h, shifted)]


def rotary_grid(height, width, device):
    frequencies = torch.linspace(1, 128, 10, device=device) * torch.pi
    y = torch.linspace(-1, 1, height, device=device)[:, None, None] * frequencies
    x = torch.linspace(-1, 1, width, device=device)[None, :, None] * frequencies
    times = -frequencies.expand(height, width, 10)
    angles = torch.cat((times, y.expand_as(times), x.expand_as(times)), dim=-1).reshape(-1, 1, 30)
    return angles.cos(), angles.sin()


def rotary(values, phases):
    cosine, sine = phases
    pairs = values[..., :60].unflatten(-1, (30, 2)).float()
    left, right = pairs.unbind(-1)
    rotated = torch.stack((left * cosine - right * sine, left * sine + right * cosine), dim=-1)
    return torch.cat((rotated.flatten(-2).to(values.dtype), values[..., 60:]), dim=-1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_qkv = Modal(lambda: nn.Linear(WIDTH, 3 * WIDTH, bias=False))
        self.proj_out = Modal(lambda: nn.Linear(WIDTH, WIDTH))
        self.norm_q = Modal(lambda: nn.RMSNorm(128, eps=EPS))
        self.norm_k = Modal(lambda: nn.RMSNorm(128, eps=EPS))

    def qkv(self, values, stream):
        query, key, value = getattr(self.proj_qkv, stream)(values).reshape(-1, 3, HEADS, 128).unbind(1)
        return getattr(self.norm_q, stream)(query), getattr(self.norm_k, stream)(key), value

    def window(self, image, text_qkv, phases):
        query, key, value = self.qkv(image, "vid")
        query = rotary(query, phases)
        key = rotary(key, phases)
        joined = [torch.cat((part, text), dim=0).transpose(0, 1).unsqueeze(0)
                  for part, text in zip((query, key, value), text_qkv)]
        output = F.scaled_dot_product_attention(*joined).squeeze(0).transpose(0, 1).reshape(-1, WIDTH)
        return output.split((image.shape[0], text_qkv[0].shape[0]))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.mlp = Modal(FeedForward)
        self.ada = Modal(Modulation)

    def forward(self, image, text, time, windows, check):
        vs, vc, vg = self.ada.vid.parameters_for("attn", time[:, 0])
        ts, tc, tg = self.ada.txt.parameters_for("attn", time[:, 0])
        text_qkv = self.attn.qkv(normalized(text, ts, tc), "txt")
        accumulated = torch.zeros_like(text, dtype=torch.float32)
        for rows, columns, phases in windows:
            check()
            original = image[rows, columns]
            values = original.reshape(-1, WIDTH)
            refined, text_out = self.attn.window(normalized(values, vs, vc), text_qkv, phases)
            original.add_(self.attn.proj_out.vid(refined).mul_(vg).reshape(original.shape))
            accumulated.add_(text_out)
        text = text + self.attn.proj_out.txt((accumulated / len(windows)).to(text.dtype)).mul_(tg)

        vs, vc, vg = self.ada.vid.parameters_for("mlp", time[:, 1])
        ts, tc, tg = self.ada.txt.parameters_for("mlp", time[:, 1])
        for patch in image.view(-1, WIDTH).split(2048):
            patch.add_(self.mlp.vid(normalized(patch, vs, vc)).mul_(vg))
        text.add_(self.mlp.txt(normalized(text, ts, tc)).mul_(tg))
        return text


class SeedVR2Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.vid_in = Projection(4 * (2 * CHANNELS + 1), WIDTH)
        self.txt_in = nn.Linear(5120, WIDTH)
        self.emb_in = TimeEmbedding()
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.vid_out = Projection(WIDTH, 4 * CHANNELS)
        self.register_buffer("positive_conditioning", torch.empty(58, 5120))
        self.register_buffer("negative_conditioning", torch.empty(64, 5120))

    def forward(self, values, reference, sigma, positive, check, progress):
        height, width = values.shape[-2:]
        pixels = torch.cat((values, reference, torch.ones_like(reference[:, :1])), dim=1)
        pixels = pixels.reshape(2 * CHANNELS + 1, height // 2, 2, width // 2, 2)
        pixels = pixels.permute(1, 3, 2, 4, 0).reshape(height // 2, width // 2, -1)
        image = self.vid_in.proj(pixels)
        del pixels
        text = self.txt_in(self.positive_conditioning if positive else self.negative_conditioning)
        time = self.emb_in(sigma)
        phases = {}
        windows = []
        for shift in (False, True):
            layout = []
            for rows, columns in window_grid(height // 2, width // 2, shift):
                shape = rows.stop - rows.start, columns.stop - columns.start
                if shape not in phases:
                    phases[shape] = rotary_grid(*shape, image.device)
                layout.append((rows, columns, phases[shape]))
            windows.append(layout)
        for index, block in enumerate(self.blocks):
            check()
            text = block(image, text, time, windows[index % 2], check)
            progress((index + 1) / len(self.blocks))
        pixels = self.vid_out.proj(image)
        return pixels.reshape(height // 2, width // 2, 2, 2, CHANNELS).permute(4, 0, 2, 1, 3).reshape(
            1, CHANNELS, height, width
        )


def load_transformer(path, device, check):
    with safe_open(path, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        if "blocks.35.mlp.vid.proj_out.weight" not in keys:
            raise ValueError("Choose the SeedVR2 7B INT8 ConvRot checkpoint for this workflow.")
        with torch.device("meta"):
            model = SeedVR2Transformer()
        return load_weights(model, weights, keys, lambda key: key, device, check)
