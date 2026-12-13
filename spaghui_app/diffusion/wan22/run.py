"""One resident component at a time. Never store CUDA tensors on graph outputs."""

import hashlib
import math
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import torch
from PIL import Image, ImageOps
from studio_log import log

from ..lora import mount_loras, plan_loras
from ..sampling import schedule, step
from ..values import QwenConditioning
from . import WanLatent, require
from .model import grid
from .weights import load, tokenize

MIB = 2**20


@contextmanager
def stage(runtime, spec, which, workspace, check):
    runtime.release("text_encoder", "vae", "vae_encoder", "transformer")
    memory = runtime.memory
    name = "wan22_" + which
    device = torch.device(memory.device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    net = load(spec.path, which, check)
    hooks = []
    try:
        if spec.loras and which == "dit":
            plans, _, scratch = plan_loras(net, spec.loras, check)
            hooks = mount_loras(plans, "cpu", check)
            workspace += 2 * scratch * 4096
        memory.add(name, net)
        if spec.memory_mode == "resident":
            base, groups = memory.models[name]
            runtime.require_vram(workspace + base.size + sum(g.size for g in groups), name)
        memory.activate(name, workspace, check)
        yield net
    finally:
        memory.remove(name)
        for hook in hooks:
            hook.remove()
        if device.type == "cuda":
            log.info(
                "Wan 2.2 · %s · peak allocated %.0f MiB", which, torch.cuda.max_memory_allocated(device) / MIB
            )
            torch.cuda.empty_cache()


def encode_text(runtime, model, prompt, check):
    ids = tokenize(prompt)
    with stage(runtime, model, "text", 512 * MIB, check) as net:
        values = net(torch.tensor([ids], device=runtime.memory.device))
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite UMT5 output.")
        return values.cpu()


def encode_image(runtime, model, first, width, height, checkpoint):
    if not isinstance(first, Image.Image):
        raise ValueError("Wan 2.2 needs a single starting image.")
    frame = ImageOps.fit(first.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
    with runtime.operation(model, checkpoint) as check:
        with stage(runtime, model, "encoder", max(512 * MIB, width * height * 2500), check) as net:
            pixels = torch.from_numpy(np.array(frame)).permute(2, 0, 1)[None, :, None]
            pixels = pixels.to(runtime.memory.device).float().div_(127.5).sub_(1)
            z = net.encode_first(pixels.to(net.conv1.weight.dtype))
            if not torch.isfinite(z).all():
                raise ValueError("Invalid Wan first frame latent.")
            return z.cpu()


def fingerprint(prompt):
    # Small diagnostic without logging the prompt or exporting its content.
    embeddings = prompt.embeddings.detach().cpu().contiguous()
    digest = hashlib.sha256(embeddings.view(torch.uint8).numpy()).hexdigest()[:10]
    return f"{embeddings.shape[1]} tokens / {digest}"


def sample(
    runtime,
    model,
    positive,
    negative,
    latent,
    seed,
    cfg,
    checkpoint,
    *,
    steps,
    sampler_name,
    scheduler,
    denoise,
):
    require(model, "diffusion_model")
    if not isinstance(latent, WanLatent):
        raise ValueError("Connect Wan 2.2 Video Latent.")
    if not math.isfinite(cfg) or cfg < 0:
        raise ValueError("Invalid Wan guidance.")
    prompts = [positive] if cfg == 1 else [positive, negative]
    for p in prompts:
        if (
            not isinstance(p, QwenConditioning)
            or p.family != "wan22"
            or not isinstance(p.embeddings, torch.Tensor)
            or p.embeddings.ndim != 3
            or p.embeddings.size(0) != 1
            or p.embeddings.size(2) != 4096
            or not 1 <= p.embeddings.size(1) <= 512
            or p.signature != positive.signature
        ):
            raise ValueError(
                "Connect Wan 2.2 Text Encode using the same UMT5 encoder for both prompts (negative required for CFG != 1)."
            )
    log.info(
        "Wan 2.2 · positive %s · negative %s",
        fingerprint(positive),
        fingerprint(negative) if len(prompts) == 2 else "unused",
    )
    if len(prompts) == 2 and torch.equal(positive.embeddings, negative.embeddings):
        log.warning("Wan 2.2 · Positive and negative conditioning are identical.")
    if scheduler == "turbo":
        raise ValueError("Use Simple for Wan 2.2 TI2V 5B. Turbo is a Qwen schedule.")
    if denoise < 1 and latent.samples is None:
        raise ValueError("Set Denoise to 1 for a new Wan clip.")
    sigmas = schedule(scheduler, steps, denoise, mu=math.log(latent.shift))
    device = runtime.memory.device
    _, _, t, h, w = latent.shape
    tokens = t * h * w // 4
    workspace = 640 * MIB + tokens * 128 * 1024
    with runtime.operation(model, checkpoint) as check:
        with stage(runtime, model, "dit", workspace, check) as net:
            contexts = [net.prompt(p.embeddings.to(device=device, dtype=torch.bfloat16)) for p in prompts]
            freq = grid(t, h // 2, w // 2, net.head_width, device)
            generator = torch.Generator(device=device).manual_seed(seed)

            def noise():
                return torch.randn(latent.shape, device=device, dtype=torch.float32, generator=generator)

            x = noise()
            if denoise < 1:
                x.lerp_(latent.samples.to(device), 1 - sigmas[0])
            first = latent.first.to(device) if latent.first is not None else None

            def pin(z):
                if first is not None:
                    z[:, :, :1].copy_(first)
                return z

            log.info(
                "Wan 2.2 · %s / %s · shift %.3g · CFG %.3g · seed %d · %d × %d × %d",
                sampler_name,
                scheduler,
                latent.shift,
                cfg,
                seed,
                latent.width,
                latent.height,
                latent.frames,
            )
            first_prediction = True

            def predict(z, sigma):
                nonlocal first_prediction
                check()
                pin(z)
                v = net(z, sigma, contexts[0], freq, first is not None, check)
                if len(contexts) > 1:
                    n = net(z, sigma, contexts[1], freq, first is not None, check)
                    delta = v - n
                    if first_prediction:
                        log.info(
                            "Wan 2.2 · First positive-negative velocity RMS %.7g",
                            delta.square().mean().sqrt().item(),
                        )
                    v = n + cfg * delta
                first_prediction = False
                if not torch.isfinite(v).all():
                    raise ValueError("Nonfinite Wan velocity. Check the diffusion checkpoint and LoRA.")
                return v

            for i, (sigma, following) in enumerate(zip(sigmas, sigmas[1:]), 1):
                log.info(
                    "Wan 2.2 · %s · %d/%d · %d tokens · sigma %.5f",
                    "I2V" if first is not None else "T2V",
                    i,
                    len(sigmas) - 1,
                    tokens,
                    sigma,
                )
                x = pin(step(sampler_name, x, predict(x, sigma), sigma, following, predict, noise))
            log.info("Wan 2.2 · Final latent mean %.5f · std %.5f", x.mean().item(), x.std().item())
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite Wan latent.")
            return replace(latent, samples=x.cpu())


def decode(runtime, vae, latent, checkpoint):
    from graph_values import Series

    model = require(vae, "vae")
    if (
        not isinstance(latent, WanLatent)
        or latent.samples is None
        or tuple(latent.samples.shape) != latent.shape
    ):
        raise ValueError("Connect the sampled Wan 2.2 TI2V latent.")
    if latent.vae_id is not None and model.identity != latent.vae_id:
        raise ValueError("Use the same Wan 2.2 VAE for first frame and decode.")
    with runtime.operation(model, checkpoint) as check:
        check()
        frames = np.empty((latent.frames, latent.height, latent.width, 3), dtype=np.uint8)
        count = 0
        with stage(
            runtime, model, "decoder", max(768 * MIB, latent.width * latent.height * 6500), check
        ) as net:
            for chunk in net.chunks(latent.samples.to(runtime.memory.device), check):
                if not torch.isfinite(chunk).all():
                    raise ValueError("Nonfinite Wan VAE output.")
                rgb = chunk[0].permute(1, 2, 3, 0).float().clamp_(-1, 1).add_(1).mul_(127.5).round_()
                frames[count : count + len(rgb)] = rgb.byte().cpu().numpy()
                count += len(rgb)
                log.info("Wan 2.2 · Decoded %d/%d frames", count, latent.frames)
                del rgb, chunk
        if count != latent.frames:
            raise ValueError(f"Wan 2.2 produced {count} of {latent.frames} frames.")
    return Series(count, lambda index: Image.fromarray(frames[index]))
