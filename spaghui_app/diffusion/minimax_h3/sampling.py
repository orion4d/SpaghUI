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
