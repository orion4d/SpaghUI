"""SDXL execution behind the shared SpaghUI loaders and KSampler."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from diffusion.lora import mount_loras
from diffusion.values import QwenConditioning, QwenLatent
from studio_log import log

from . import dimensions, sampling, text, weights
from .lora import plan_loras
from .session import SDXLSession, prepare


MIB = 2 ** 20


def _take(cache, role, spec, dtype, loader, check, pending, hits):
    """Check out a CPU module. Only a fully offloaded, successful stage puts it back."""
    check()
    stamp = spec.path.stat()
    if (stamp.st_mtime_ns, stamp.st_size) != spec.signature:
        raise ValueError(f"{spec.path.name} changed while loading. Run the workflow again.")
    identity = spec.identity, stamp.st_ctime_ns, stamp.st_ino, dtype
    previous = cache.pop(role, None)
    if previous is not None and previous[0] == identity:
        net = previous[1]
        hits.append(role)
    else:
        del previous  # Drop the old file before allocating its replacement.
        net = loader(spec.path, dtype, check)
    pending[role] = identity, net
    return net


@contextmanager
def stage(runtime, spec, name, loader, workspace, check, *, guides=()):
    """Keep one inactive module per role. Maps and adapters belong to this pass."""
    roles = ("text_encoder", "transformer", "vae", "vae_encoder")
    active = [role for role in roles if getattr(runtime, role, None) is not None]
    if active:
        runtime.release(*active)
    memory = runtime.memory
    device = torch.device(memory.device)
    dtype = torch.float32 if name == "vae" or device.type == "cpu" else torch.float16
    key = "sdxl_" + name
    start = perf_counter()
    pending, hits = {}, []
    role = {"clip": "text_encoder", "unet": "transformer", "vae": "vae"}[name]
    cache = spec.cpu_weights if isinstance(spec, SDXLSession) else {}
    net = _take(cache, role, spec, dtype, loader, check, pending, hits)
    hooks, layers = [], set()
    try:
        if name == "unet" and spec.loras:
            plans, _, scratch = plan_loras(net, spec.loras, check)
            # Two aliases in a single file must never double the strength.
            # Stacking separate adapters on the same projection is intentional.
            for adapter, patches in plans:
                if len({patch.target for patch in patches}) != len(patches):
                    raise ValueError(f"LoRA {adapter.path.name} · duplicate names for one SDXL projection.")
            layers = {patch.target.module for _, patches in plans for patch in patches}
            hooks = mount_loras(plans, "cpu", check)
            workspace += 2 * scratch * 8192
        if name == "unet" and guides:
            from . import union
            from .guidance import control_spec
            control = _take(cache, "controlnet", control_spec(guides), dtype,
                            union.load, check, pending, hits)
            # Alternate the networks under one DynamicVRAM budget.
            net = torch.nn.ModuleDict({"unet": net, "control": control})
        check()
        memory.add(key, net)
        if spec.memory_mode == "resident":
            base, groups = memory.models[key]
            runtime.require_vram(workspace + base.size + sum(group.size for group in groups), key)
        memory.activate(key, workspace, check)
        prepared = perf_counter()
        yield net
        check()
        log.info("SDXL · %s · %.2f s · prepare=%.2f s%s", name, perf_counter() - prepared, prepared - start,
                 " · reused CPU weights · " + ", ".join(hits) if hits else "")
    finally:
        memory.remove(key)
        for hook in hooks:
            hook.remove()
        for layer in layers:
            layer._modules.pop("_spagh_lora", None)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    cache.update(pending)


def encode_text(runtime, model, prompt, check):
    with stage(runtime, model, "clip", text.load_text, 512 * MIB, check) as encoders:
        result = text.condition(encoders, prompt, check)
        if not all(torch.isfinite(t).all() for t in result):
            raise ValueError("SDXL CLIP returned invalid values. Check the text encoder weights.")
        return result


def sample(runtime, model, positive, negative, latent, seed, cfg, checkpoint, **settings):
    if not isinstance(latent, QwenLatent) or latent.family not in (None, "sdxl"):
        raise ValueError("Connect an empty latent or a latent encoded with the SDXL VAE.")
    width, height = dimensions(latent.width, latent.height)
    for p in ([positive] if cfg == 1 else [positive, negative]):
        if (not isinstance(p, QwenConditioning) or p.family != "sdxl"
                or not isinstance(p.embeddings, text.TextFeatures) or p.signature != positive.signature):
            raise ValueError("Use SDXL Text Encode with the same CLIP for both prompts. "
                             "Connect the negative prompt when CFG differs from 1.")
    workspace = max(768 * MIB, width * height * (1800 if cfg != 1 else 1100))
    guides = getattr(model, "controls", ())
    if guides and not model.guides_aligned:
        raise ValueError("For ControlNet, use KSampler or SDXL · ControlNet Upscale to align each tile.")
    if guides:
        # Reserve space for the full-resolution hint encoder and the skip residuals.
        workspace += max(512 * MIB, width * height * (1100 if cfg != 1 else 600))
    active, guard = prepare(runtime, model, checkpoint)
    with runtime.operation(active, guard) as check, stage(
        runtime, active, "unet", weights.load_unet, workspace, check, guides=guides
    ) as unet:
        if guides:
            from .guidance import UnionGuidance
            settings["guidance"] = UnionGuidance(unet["control"], guides, (width, height), settings["steps"], check)
            unet = unet["unet"]
        result = sampling.sample(unet, positive.embeddings, negative.embeddings if cfg != 1 else None,
                                 latent, seed, cfg, check, report=getattr(checkpoint, "report", None), **settings)
        if not torch.isfinite(result).all():
            raise ValueError("SDXL sampling returned invalid values. Check the checkpoint and guidance.")
        return QwenLatent(width, height, result, "sdxl")


@contextmanager
def vae_stage(runtime, spec, width, height, checkpoint, tiled=None):
    # The original SDXL decoder can overflow FP16. Use FP32, and limit
    # activation size at larger resolutions using AutoencoderKL's tiling.
    pixels = width * height
    if tiled is not False and max(width, height) > 1024:
        pixels = min(width, 1024) * min(height, 1024)
    workspace = max(512 * MIB, pixels * 3200)
    active, guard = prepare(runtime, spec, checkpoint)
    with runtime.operation(active, guard) as check, stage(
        runtime, active, "vae", weights.load_vae, workspace, check
    ) as vae:
        if tiled is not False and max(width, height) > 1024:
            vae.enable_tiling()
        else:
            vae.disable_tiling()
        yield vae


def decode(runtime, model, latent, checkpoint, *, tiled=None):
    if not isinstance(latent, QwenLatent) or latent.family not in ("sdxl", None) or latent.samples is None:
        raise ValueError("SDXL VAE Decode needs a sampled SDXL latent.")
    width, height = dimensions(latent.width, latent.height)
    if tuple(latent.samples.shape) != (1, 4, height // 8, width // 8):
        raise ValueError("Incompatible latent shape for SDXL VAE Decode.")
    with vae_stage(runtime, model, width, height, checkpoint, tiled) as vae:
        samples = latent.samples.to(device=runtime.memory.device, dtype=torch.float32)
        pixels = vae.decode(samples / vae.config.scaling_factor, return_dict=False)[0][0]
        if not torch.isfinite(pixels).all():
            raise ValueError("SDXL VAE produced invalid pixels. Check the VAE weights.")
        rgb = ((pixels + 1) * 127.5).clamp_(0, 255).round_().to(torch.uint8)
        return Image.fromarray(rgb.permute(1, 2, 0).contiguous().cpu().numpy())


def encode_image(runtime, model, image, checkpoint):
    if not isinstance(image, Image.Image):
        raise ValueError("SDXL VAE Encode expects a single image.")
    width, height = dimensions(*image.size)
    with vae_stage(runtime, model, width, height, checkpoint) as vae:
        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None]
        pixels = pixels.to(device=runtime.memory.device, dtype=torch.float32).div_(127.5).sub_(1)
        samples = vae.encode(pixels).latent_dist.mode() * vae.config.scaling_factor
        if not torch.isfinite(samples).all():
            raise ValueError("SDXL VAE produced an invalid latent. Check the VAE weights.")
        return QwenLatent(width, height, samples.contiguous().cpu(), "sdxl")
