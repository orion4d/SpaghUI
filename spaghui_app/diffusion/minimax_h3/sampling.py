"""Independent AV Euler integration in the shared video-sigma coordinate.

The prediction callback receives the two *physical* streams, both sigmas,
and the complete manual schedule. It returns noise-directed derivatives,
i.e. derivatives with respect to each stream's own sigma, NOT clean samples.
Masks, CFG, PDD heads and reference reinjection belong to future model adapters.
"""
import math
from .values import AVLatent


def validate_sigmas(values):
    sigmas = tuple(float(v) for v in values)
    if len(sigmas) < 2 or sigmas[-1] != 0.0 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in sigmas):
        raise ValueError("H3 sigmas must be finite values in [0, 1], ending at zero.")
    if any(a <= b for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError("H3 sigmas must strictly decrease.")
    return sigmas


def simple_sigmas(steps, shift=12.0):
    """Simple schedule on a 1000-point rectified-flow grid."""
    if type(steps) is not int or not 1 <= steps <= 1000 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Invalid H3 schedule settings.")
    base = ((1000 - i * 1000 // steps) / 1000 for i in range(steps))
    # The table is sampled from high to low, with no interpolation.
    return validate_sigmas([shift * x / (1 + (shift - 1) * x) for x in base] + [0.0])


def _scale(video_shift, audio_shift):
    if not all(math.isfinite(x) and x > 0 for x in (video_shift, audio_shift)):
        raise ValueError("Flow shifts must be positive and finite.")
    return video_shift / audio_shift


def audio_sigma(sigma, video_shift=12.0, audio_shift=3.0):
    ratio = _scale(video_shift, audio_shift)
    return sigma / (ratio + (1 - ratio) * sigma)


def sample_euler(latent, sigmas, predict, *, seed, device="cpu", checkpoint=lambda: None,
                 video_shift=12.0, audio_shift=3.0):
    """AV Euler with explicit audio coordinate transport; no global RNG changes.

    With r = shift_v/shift_a, the sampler's audio variable is
    y = (r + (1-r)*sigma_v) * x_audio. The chain rule gives the
    derivative used below, and x_audio = y/r at the end of sampling.
    """
    import torch
    sigmas = validate_sigmas(sigmas)
    ratio = _scale(video_shift, audio_shift)
    if not isinstance(latent, AVLatent):
        raise TypeError("Expected an AVLatent.")
    if latent.video is None and sigmas[0] != 1:
        raise ValueError("An empty H3 latent requires a full-denoise schedule.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    checkpoint()
    v = torch.randn(latent.geometry.video_shape, generator=generator, dtype=torch.float32).to(device)
    a = torch.randn(latent.geometry.audio_shape, generator=generator, dtype=torch.float32).to(device)
    start = sigmas[0]
    if latent.video is not None:
        v = torch.lerp(latent.video.to(device=device, dtype=torch.float32), v, start)
        a = torch.lerp(latent.audio.to(device=device, dtype=torch.float32), a,
                       audio_sigma(start, video_shift, audio_shift))
    a = a * (ratio + (1-ratio)*start)
    with torch.inference_mode():
        for now, later in zip(sigmas, sigmas[1:]):
            checkpoint()
            physical = a / (ratio + (1-ratio)*now)
            sa = audio_sigma(now, video_shift, audio_shift)
            dv, da = predict(v, physical, now, sa, sigmas)
            if (not isinstance(dv, torch.Tensor) or not isinstance(da, torch.Tensor)
                    or dv.shape != v.shape or da.shape != a.shape or dv.device != v.device or da.device != a.device
                    or not dv.is_floating_point() or not da.is_floating_point()):
                raise ValueError("The H3 predictor returned incompatible velocities.")
            a = a + (later-now) * ((1-ratio)*physical + (1+(ratio-1)*sa)*da.float())
            v = v + (later-now) * dv.float()
    checkpoint()
    return AVLatent(latent.geometry, v.cpu(), (a/ratio).cpu())


def partial_sigmas(steps, denoise, shift=12.0):
    """Simple schedule for denoise < 1: the low-noise tail of a longer schedule."""
    if not math.isfinite(denoise) or not 0 < denoise <= 1:
        raise ValueError("Denoise must be in (0, 1].")
    if denoise == 1:
        return simple_sigmas(steps, shift)
    total = max(steps, int(steps / denoise))
    if total <= 1000:
        return validate_sigmas(simple_sigmas(total, shift)[-(steps + 1):])
    # A longer schedule cannot use distinct points on the native 1000-step
    # grid. Evaluate only its requested low-noise tail at full precision.
    if type(steps) is not int or not 1 <= steps <= 1000 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Invalid H3 schedule settings.")
    return validate_sigmas([shift * i / (total + (shift - 1) * i)
                            for i in range(steps, 0, -1)] + [0.0])


def sample_euler_masked(latent, sigmas, predict, *, seed, device="cpu", checkpoint=lambda: None):
    """Video inpainting with ``latent.mask`` (1 regenerates, 0 keeps), audio held.

    Each step blends the model input with the source re-noised to the current
    sigma outside the mask, and keeps the source in the denoised estimate there.
    The model is given the held audio as clean conditioning (``predict`` runs
    with the target audio held), and the source audio is returned unchanged.
    """
    import torch
    sigmas = validate_sigmas(sigmas)
    if not isinstance(latent, AVLatent) or latent.video is None or latent.mask is None:
        raise TypeError("Masked sampling needs a sampled AVLatent with a mask.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    checkpoint()
    noise = torch.randn(latent.geometry.video_shape, generator=generator, dtype=torch.float32).to(device)
    clean = latent.video.to(device=device, dtype=torch.float32)
    held_audio = latent.audio.to(device=device, dtype=torch.float32)
    mask = latent.mask.to(device=device, dtype=torch.float32)
    x = torch.lerp(clean, noise, sigmas[0])
    with torch.inference_mode():
        for now, later in zip(sigmas, sigmas[1:]):
            checkpoint()
            blended = x * mask + torch.lerp(clean, noise, now) * (1 - mask)
            dv, _ = predict(blended, held_audio, now, audio_sigma(now), sigmas)
            denoised = (blended - now * dv.float()) * mask + clean * (1 - mask)
            x = x + (later - now) * (x - denoised) / now
    checkpoint()
    return AVLatent(latent.geometry, x.cpu(), latent.audio.detach().float().cpu())


SAMPLERS = ("euler", "euler_ancestral", "heun")
SCHEDULERS = ("simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal",
              "linear_quadratic", "kl_optimal")
VIDEO_SHIFT = 12.0


def h3_sigmas(scheduler, steps, denoise=1.0):
    """H3 schedules: native Simple, or SpaghUI's flow schedules at the H3 video shift."""
    import numpy as np
    if scheduler == "simple":
        return partial_sigmas(steps, denoise, VIDEO_SHIFT)
    if scheduler not in SCHEDULERS:
        raise ValueError(f"MiniMax H3 does not support the {scheduler} scheduler.")
    if type(steps) is not int or not 1 <= steps <= 1000 or not math.isfinite(denoise) or not 0 < denoise <= 1:
        raise ValueError("Invalid H3 schedule settings.")
    from ..sampling import flow_schedule
    total = steps if denoise == 1 else max(steps, int(steps / denoise))
    if scheduler == "ddim_uniform":
        # A fixed integer stride can omit sigma 1 or become zero for very
        # long schedules. Space exactly 'total' times from 1 to 2/10000.
        from ..sampling import flow_shift
        t = 1.0 - np.arange(total - steps, total) * ((1.0 - 2 / 10000) / max(1, total - 1))
        values = flow_shift(t, math.log(VIDEO_SHIFT))
    else:
        if total > 10000:
            raise ValueError("Increase Denoise or reduce Steps. The expanded schedule exceeds 10,000 steps.")
        values = np.asarray(flow_schedule(scheduler, total, math.log(VIDEO_SHIFT)), dtype=np.float64)[-steps:]
    if denoise == 1:
        # In particular, tan(atan(1)) may return 0.9999999999999999.
        values[0] = 1.0
    return validate_sigmas([*np.minimum(values, 1.0).tolist(), 0.0])


def sample_av(latent, sigmas, predict, *, sampler="euler", seed, device="cpu", checkpoint=lambda: None,
              video_shift=VIDEO_SHIFT, audio_shift=3.0):
    """Euler, Heun or Euler ancestral for the two H3 streams.

    Euler is exactly ``sample_euler``. Heun averages the derivatives at both ends
    of each step, in the same transported audio coordinate. Euler ancestral steps
    each stream down in its own sigma and re-noises it to the next one.
    """
    import torch
    if sampler == "euler":
        return sample_euler(latent, sigmas, predict, seed=seed, device=device, checkpoint=checkpoint,
                            video_shift=video_shift, audio_shift=audio_shift)
    if sampler not in SAMPLERS:
        raise ValueError(f"MiniMax H3 does not support the {sampler} sampler.")
    sigmas = validate_sigmas(sigmas)
    ratio = _scale(video_shift, audio_shift)
    if not isinstance(latent, AVLatent):
        raise TypeError("Expected an AVLatent.")
    if latent.video is None and sigmas[0] != 1:
        raise ValueError("An empty H3 latent requires a full-denoise schedule.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    checkpoint()
    v = torch.randn(latent.geometry.video_shape, generator=generator, dtype=torch.float32).to(device)
    a = torch.randn(latent.geometry.audio_shape, generator=generator, dtype=torch.float32).to(device)
    start = sigmas[0]
    if latent.video is not None:
        v = torch.lerp(latent.video.to(device=device, dtype=torch.float32), v, start)
        a = torch.lerp(latent.audio.to(device=device, dtype=torch.float32), a, audio_sigma(start, video_shift, audio_shift))

    def call(v, a, sigma):
        sa = audio_sigma(sigma, video_shift, audio_shift)
        dv, da = predict(v, a, sigma, sa, sigmas)
        if (not isinstance(dv, torch.Tensor) or not isinstance(da, torch.Tensor)
                or dv.shape != v.shape or da.shape != a.shape or dv.device != v.device or da.device != a.device
                or not dv.is_floating_point() or not da.is_floating_point()):
            raise ValueError("The H3 predictor returned incompatible velocities.")
        return dv.float(), da.float(), sa

    with torch.inference_mode():
        for now, later in zip(sigmas, sigmas[1:]):
            checkpoint()
            dv, da, sa = call(v, a, now)
            if sampler == "heun":
                # Transported audio coordinate y = (r + (1-r) sigma) * x_audio, as in sample_euler.
                y = a * (ratio + (1 - ratio) * now)
                dy = (1 - ratio) * a + (1 + (ratio - 1) * sa) * da
                v_end, y_end = v + (later - now) * dv, y + (later - now) * dy
                if later:
                    a_end = y_end / (ratio + (1 - ratio) * later)
                    dv2, da2, sa2 = call(v_end, a_end, later)
                    dy2 = (1 - ratio) * a_end + (1 + (ratio - 1) * sa2) * da2
                    v_end = v + (later - now) * (dv + dv2) * .5
                    y_end = y + (later - now) * (dy + dy2) * .5
                v, a = v_end, y_end / (ratio + (1 - ratio) * later)
            else:
                v = _ancestral(v, dv, now, later, generator)
                a = _ancestral(a, da, sa, audio_sigma(later, video_shift, audio_shift), generator)
    checkpoint()
    return AVLatent(latent.geometry, v.cpu(), a.cpu())


def _ancestral(x, derivative, sigma, following, generator):
    """One rectified-flow ancestral step of a stream in its own sigma (SpaghUI's formula)."""
    import torch
    if not following or following == sigma:
        return x + (following - sigma) * derivative
    down = following ** 2 / sigma
    balance = (1 - following) / (1 - down)
    variance = max(0.0, following ** 2 - (down * balance) ** 2)
    x = (x + (down - sigma) * derivative) * balance
    noise = torch.randn(x.shape, generator=generator, dtype=torch.float32).to(x.device)
    return x + noise * math.sqrt(variance)
