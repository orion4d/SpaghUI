"""Native endpoint conditioning for H3 FL2VA.

Each reference remains a separate clean latent with a fixed pixel-frame time.
Target video/audio noise is not overwritten by reference data.
"""
from dataclasses import dataclass
import torch
from .packing import video_to_rows

VISUAL_GUIDE_TIME = .999


@dataclass(frozen=True)
class Endpoint:
    frame: int
    rows: torch.Tensor


def prepare_endpoints(geometry, latents, seed):
    """Prepare immutable visual guide rows once per generation, on CPU."""
    expected = (1, 24, 1, geometry.height // 16, geometry.width // 16)
    endpoints = []
    seen = set()
    for frame, latent in latents:
        if type(frame) is not int or frame not in (0, geometry.frames - 1) or frame in seen:
            raise ValueError('FL2VA expects distinct first/last frame anchors.')
        if not isinstance(latent, torch.Tensor) or tuple(latent.shape) != expected or not latent.is_floating_point() or not torch.isfinite(latent).all():
            raise ValueError(f'Invalid FL2VA image latent, expected {expected}.')
        rows = video_to_rows(latent.detach().float().cpu())
        # A tiny fixed augmentation, in the same seed domain as the target.
        noise = torch.randn(rows.shape, generator=torch.Generator(device='cpu').manual_seed(seed))
        rows = rows * VISUAL_GUIDE_TIME + noise * (1 - VISUAL_GUIDE_TIME)
        endpoints.append(Endpoint(frame, rows))
        seen.add(frame)
    if not endpoints:
        raise ValueError('FL2VA requires at least one endpoint.')
    return tuple(sorted(endpoints, key=lambda x: x.frame))


def insert_endpoint_positions(target, text_count, audio_count, video_shape, endpoints):
    """Insert anchored positions without advancing the target timeline."""
    _, _, t, h, w = video_shape
    spatial_count = h*w//4
    frames = 17*(t//5) + (0,1,5,9,13)[t%5]
    spatial = target[text_count + 2*audio_count:text_count + 2*audio_count + spatial_count, 1:]
    result = []
    previous = -1
    for endpoint in endpoints:
        if (type(endpoint.frame) is not int or endpoint.frame not in (0,frames-1) or endpoint.frame <= previous
                or endpoint.rows.shape != (spatial_count,96)):
            raise ValueError('Incompatible FL2VA endpoint geometry or ordering.')
        p = spatial.new_empty((spatial_count,3))
        p[:,0] = text_count + endpoint.frame * (40/24)
        p[:,1:] = spatial
        result.append(p)
        previous = endpoint.frame
    return torch.cat((target[:text_count], *result, target[text_count:])) if result else target
