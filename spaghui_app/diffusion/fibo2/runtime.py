"""SpaghUI-native orchestration. Input and output images use the graph's PIL representation."""
from functools import lru_cache
import math
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch
import torch.nn.functional as F

from studio_log import log
from ..flux2_vae import tiling
from ..flux2_vae.weights import inspect_vae, load_vae
from . import conditioning, weights


@lru_cache(maxsize=128)
def trained_size(w, h):
    # Beyond 64:1 even an aligned 1 MP canvas would exceed the node limit.
    # Preserve the ratio by lowering the area before resorting to a crop.
    if max(w, h) > 64*min(w, h):
        short = max(64, round(512*min(w, h)/max(w, h))*16)
        return (8192, short) if w > h else (short, 8192)
    target = 1024**2
    candidates = []
    for x in range(64, 8193, 16):
        for y in range(max(64, math.ceil(.9*target/(x*16))*16), min(8192, int(1.1*target/x))+1, 16):
            error = 1-min(x*h/(y*w), y*w/(x*h))
            candidates.append((round(error, 9), abs(x*y-target), -x, y))
    _, _, x, y = min(candidates)
    return -x, y


def inputs(images, mask, width, height, auto, check=lambda: None):
    if any(not isinstance(im, Image.Image) for im in images):
        raise ValueError("Connect individual images to the FIBO references.")
    if mask is not None:
        if len(images)!=1 or not isinstance(mask, Image.Image) or mask.size != images[0].size:
            raise ValueError("Use one reference and a mask with the same dimensions.")
        binary = mask.convert("L").point(lambda x: 255 if x >= 128 else 0)
        images = [Image.composite(Image.new("RGB", mask.size, (128,)*3), images[0].convert("RGB"), binary)]
    if auto and images:
        width, height = trained_size(*images[0].size)
    sizes = [trained_size(*im.size) for im in images] if len(images)>1 else [(width, height)]
    for w, h in [(width, height), *sizes]:
        if not (64 <= min(w, h) <= max(w, h) <= 8192 and w*h <= 4096**2 and w%16 == h%16 == 0):
            raise ValueError("Use multiples of 16, between 64 and 8192 per side and up to 16 megapixels.")
    resized = []
    for im, size in zip(images, sizes):
        check()
        resized.append(ImageOps.fit(im.convert("RGB"), size, method=Image.Resampling.LANCZOS))
    return resized, width, height


def statistics(path, check):
    with safe_open(str(path), framework="pt", device="cpu") as ck:
        _, keys = inspect_vae(ck, check)
        stats = []
        for key in ("bn.running_mean", "bn.running_var"):
            if key not in keys or ck.get_slice(keys[key]).get_shape()!=[128]:
                raise ValueError("Select the FLUX.2 VAE with 128 batch normalization channels.")
            value = ck.get_tensor(keys[key]).float().view(1, 128, 1, 1)
            if not torch.isfinite(value).all():
                raise ValueError("Invalid FLUX.2 VAE statistics.")
            stats.append(value)
    if (stats[1]<0).any():
        raise ValueError("Negative FLUX.2 VAE variance.")
    return stats[0], (stats[1]+1e-4).sqrt()


def vae_pass(net, ref, role, tensor, size, check):
    edge = 0

    def plan(resident_bytes):
        nonlocal edge
        edge = tiling.choose_tile(*size, tiling.available_vram(ref), resident_bytes)
        dims = [min(n, edge) if edge else n for n in size]
        return tiling.workspace(*dims)

    with weights.phase(net, ref, "vae_"+role, plan, check) as poll:
        if edge:
            log.info("FIBO · %s · VAE tile %d px", role, edge)
            value = tiling.tiled_forward(net, tensor, role=role, edge=edge, check=poll, device=weights.GPU)
        else:
            value = net(tensor.to(weights.GPU, torch.bfloat16)).float().cpu()
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite FLUX.2 VAE output.")
    return value


def reference_latents(ref, images, stats, check):
    if not images:
        return []
    mean, std = stats
    result = []
    net = weights.load_cpu(ref, check, load_vae, "encoder")
    for im in images:
        check()
        x = torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)[None].float()/127.5 - 1
        z = vae_pass(net, ref, "encoder", x, im.size, check)
        result.append(((F.pixel_unshuffle(z, 2)-mean)/std).bfloat16())
    return result


def decode(ref, z, stats, check):
    mean, std = stats
    value = F.pixel_shuffle(z.float()*std+mean, 2)
    net = weights.load_cpu(ref, check, load_vae, "decoder")
    image = vae_pass(net, ref, "decoder", value, (z.shape[3]*16, z.shape[2]*16), check)
    pixels = ((image[0]+1)*127.5).clamp(0, 255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).contiguous().numpy())


def schedule(steps):
    # Flux shift followed by Simple subsampling of the 10k table.
    if type(steps) is not int or not 1 <= steps <= 200:
        raise ValueError("Choose 1 to 200 Euler steps.")
    indices = torch.tensor([10000-int(i*(10000/steps)) for i in range(steps)])
    multiplier = math.exp(1.15)
    values = multiplier / (multiplier + (1/(indices/10000) - 1))
    return torch.cat((values, torch.zeros(1)))


def sample(net, banks, references, w, h, seed, steps, cfg, check, device, dtype=torch.bfloat16):
    noise = torch.randn((1, net.spec.channels, h//16, w//16),
                        generator=torch.Generator(device="cpu").manual_seed(seed))
    state = noise.to(device)
    refs = [r.to(device, dtype) for r in references]
    conditions = {}
    for key, group in banks.items():
        check()
        conditions[key] = net.prepare([t.to(device, dtype) for t in group], state, refs)
    timeline = schedule(steps)
    sigmas = timeline.to(device)
    for i in range(steps):
        check()
        sigma = sigmas[i]
        key = "early" if "early" in conditions and timeline[i] > .9 else "positive"
        x = state.to(dtype)
        velocity = net(x, sigma, conditions[key], refs).float()
        if cfg != 1.:
            check()
            other = net(x, sigma, conditions["negative"], refs).float()
            velocity = other + cfg*(velocity-other)
        state.add_(velocity * (sigmas[i+1]-sigma))
        if i==0 or (i+1)%5==0 or i+1==steps:
            log.info("FIBO · Euler %d/%d · sigma %.4f", i+1, steps, timeline[i])
    check()
    if not torch.isfinite(state).all():
        raise ValueError("FIBO generated non-finite latents.")
    return state.cpu()


def denoise(ref, banks, refs, width, height, seed, steps, cfg, check):
    model = weights.load_cpu(ref, check, weights.flow)
    nt = width*height//256 + sum(z.shape[-1]*z.shape[-2] for z in refs) + model.spec.queries
    bank_size = sum(t.numel()*2 for group in banks.values() for t in group)
    reserve = 384*weights.MIB + nt*196608 + bank_size
    with weights.phase(model, ref, "dit", reserve, check):
        return sample(model, banks, refs, width, height, seed, steps, cfg, check, weights.GPU)


def require_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("FIBO 2.0 requires CUDA with BF16 support, including for INT8 ConvRot.")


@torch.inference_mode()
def run(dit, encoder, vae, prompt, negative, width, height, seed, images, mask, auto, turbo, steps, cfg, check, slots=None):
    dit = weights.selected(dit, "diffusion_model")
    encoder = weights.selected(encoder, "text_encoder")
    vae = weights.selected(vae, "vae")
    check()
    weights.validate_encoder(encoder.path)
    if type(seed) is not int or not 0 <= seed <= 2**53-1 or not 1 <= cfg <= 20:
        raise ValueError("Invalid FIBO seed or guidance.")
    if turbo:
        steps, cfg = 4, 1.
    schedule(steps)
    images, width, height = inputs(images, mask, width, height, auto, check)
    check()
    require_cuda()
    weights.ram_guard(dit, check)()
    with safe_open(str(dit.path), framework="pt", device="cpu") as ck:
        weights.layout(ck)
        quantized = any(k.endswith(".comfy_quant") for k in ck.keys())
    begin = perf_counter()
    log.info("FIBO 2.0 · %s · %s · %dx%d · %d refs · %d steps · CFG %.2f · seed %d",
             ("Edit Turbo" if images else "Turbo T2I") if turbo else "Dev", "INT8" if quantized else "BF16",
             width, height, len(images), steps, cfg, seed)
    try:
        stats = weights.load_cpu(vae, check, statistics)
        banks = conditioning.encode(encoder, prompt, negative, images, cfg, check, slots)
        refs = reference_latents(vae, images, stats, check)
        check()
        start = perf_counter()
        z = denoise(dit, banks, refs, width, height, seed, steps, cfg, check)
        log.info("FIBO · DiT including load · %.2f s", perf_counter()-start)
        del banks, refs
        result = decode(vae, z, stats, check)
        check()
        log.info("FIBO · done · %.2f s", perf_counter()-begin)
        return result
    finally:
        torch.cuda.empty_cache()
