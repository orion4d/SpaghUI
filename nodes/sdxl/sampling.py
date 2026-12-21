"""SDXL Base epsilon prediction in sigma space for SpaghUI's KSampler."""

from math import sqrt

import numpy as np

from diffusion.sampling import SAMPLERS
from studio_log import log


def schedule(name, steps, denoise):
    """Return noise levels (including final zero) and UNet timesteps."""
    import torch

    if steps < 1 or not 0 < denoise <= 1:
        raise ValueError("SDXL needs at least one step and Denoise between 0 and 1.")
    total = int(steps / denoise)
    if total > 10_000:
        raise ValueError("Increase Denoise or reduce Steps. The expanded schedule exceeds 10,000 steps.")

    # SDXL was trained on 1000 scaled-linear betas. The solver works in
    # sigma = sqrt((1 - alpha_bar) / alpha_bar), the network in training time.
    betas = torch.linspace(sqrt(.00085), sqrt(.012), 1000, dtype=torch.float32, device="cpu").square()
    alpha = (1 - betas).cumprod(0)
    table = ((1 - alpha) / alpha).sqrt().numpy()
    low, high = float(table[0]), float(table[-1])
    indices = np.arange(len(table))
    times = None

    if name == "simple":
        times = 999 - np.arange(total) * 1000 // total
    elif name in ("normal", "sgm_uniform"):
        times = np.linspace(999, 0, total, endpoint=name == "normal")
    elif name == "ddim_uniform":
        # Leading timestep spacing with SDXL's one-step training offset.
        stride = 1000 // total if total <= 1000 else 1000 / total
        times = np.minimum(999, 1 + np.arange(total)[::-1] * stride)
    elif name == "beta":
        from scipy.special import betaincinv

        times = np.rint(999 * betaincinv(.6, .6, 1 - np.arange(total) / total))
    elif name == "karras":
        sigmas = np.linspace(high ** (1 / 7), low ** (1 / 7), total) ** 7
    elif name == "exponential":
        sigmas = np.geomspace(high, low, total)
    elif name == "kl_optimal":
        sigmas = np.tan(np.linspace(np.arctan(high), np.arctan(low), total))
    elif name == "linear_quadratic":
        midpoint = max(1, total // 2)
        slope = .025 / midpoint
        curvature = (1 - slope * total) / max(1, total - midpoint) ** 2
        positions = np.arange(total)
        sigmas = high * (1 - slope * positions - curvature * np.maximum(0, positions - midpoint) ** 2)
    else:
        raise ValueError(f"Unsupported SDXL scheduler · {name}")

    if times is not None:
        sigmas = np.interp(times, indices, table)
    else:
        times = np.interp(np.log(sigmas), np.log(table), indices)
    return (*map(float, sigmas[-steps:]), 0.0), times[-steps:]


def sample(unet, positive, negative, latent, seed, cfg, check, *, steps, sampler_name, scheduler, denoise,
           report=None, guidance=None):
    """Denoise a single latent. SDXL VAE scaling is applied at the VAE boundary."""
    import torch

    if sampler_name not in SAMPLERS:
        raise ValueError(f"Unsupported SDXL sampler · {sampler_name}")
    if cfg != 1 and negative is None:
        raise ValueError("Connect negative SDXL conditioning when CFG differs from 1.")
    if scheduler == "turbo":  # The shared node's default is a Qwen-only flow table.
        scheduler = "simple"
    shape = (1, 4, latent.height // 8, latent.width // 8)
    if latent.samples is not None and tuple(latent.samples.shape) != shape:
        raise ValueError("SDXL expects a four-channel latent at one eighth of the image size.")
    check()
    sigmas, times = schedule(scheduler, steps, denoise)
    parameter = next(unet.parameters())
    device, dtype = parameter.device, parameter.dtype
    times = torch.tensor(times.copy(), device=device, dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def noise():
        return torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32).to(device)

    initial_sigma = sigmas[0]
    if scheduler == "ddim_uniform" and latent.samples is None:
        # Leading schedules use the full marginal variance at their starting step.
        initial_sigma = sqrt(1 + initial_sigma ** 2)
    samples = noise().mul_(initial_sigma)
    if latent.samples is not None:
        samples.add_(latent.samples.to(device=device, dtype=torch.float32))

    # Original height/width, top/left crop, target height/width.
    size = (latent.height, latent.width)
    time_ids = torch.tensor([[*size, 0, 0, *size]], device=device, dtype=dtype)

    def prepare(condition):
        hidden, pooled = condition
        return dict(encoder_hidden_states=hidden.to(device=device, dtype=dtype),
                    added_cond_kwargs={"text_embeds": pooled.to(device=device, dtype=dtype),
                                       "time_ids": time_ids.expand(hidden.shape[0], -1)})

    # Unequal prompt lengths must retain their own attention contexts.
    batched = cfg != 1 and positive[0].shape[1] == negative[0].shape[1]
    if batched:
        cond = prepare(tuple(torch.cat(pair) for pair in zip(negative, positive)))
    else:
        cond = prepare(positive)
        if cfg != 1:
            uncond = prepare(negative)

    def predict(values, index, step):
        check()
        x = (values / sqrt(1 + sigmas[index] ** 2)).to(dtype)
        t = times[index:index + 1]

        def evaluate(batch, context):
            extra = {}
            if guidance is not None:
                extra = guidance.residuals(step, batch, t, context)
                check()
            return unet(batch, t, **context, **extra, return_dict=False)[0].float()

        if batched:
            eps = evaluate(torch.cat((x, x)), cond)
            baseline, direction = eps.chunk(2)
        else:
            direction = evaluate(x, cond)
            if cfg == 1:
                return direction
            check()
            baseline = evaluate(x, uncond)
        return baseline + cfg * (direction - baseline)

    log.info("SDXL · Sampling %d × %d · %s / %s · CFG %g · denoise %g",
             latent.width, latent.height, sampler_name, scheduler, cfg, denoise)
    interval = max(1, (steps + 9) // 10)
    for i, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        if i == 0 or i + 1 == steps or (i + 1) % interval == 0:
            log.info("SDXL · Denoising step %d/%d", i + 1, steps)
        # For epsilon prediction, dx / d_sigma is exactly the predicted noise.
        eps = predict(samples, i, i)
        delta = following - sigma
        if sampler_name == "heun" and following:
            estimate = samples.add(eps, alpha=delta)
            eps = (eps + predict(estimate, i + 1, i)) * .5
        if sampler_name == "euler_ancestral" and following:
            down = following ** 2 / sigma
            up = sqrt(max(0., following ** 2 - down ** 2))
            samples.add_(eps, alpha=down - sigma).add_(noise(), alpha=up)
        else:
            samples.add_(eps, alpha=delta)
        if report is not None:
            report((i + 1) / steps)
    return samples.contiguous().cpu()
