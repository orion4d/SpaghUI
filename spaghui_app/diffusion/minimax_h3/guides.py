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


# Temporal guides anywhere on the target timeline (motion context, interior
# keyframes) and timeline guide audio. Times count from the target origin, in
# pixel frames at 24 fps; references, when present, move that origin forward.
FRAME_TIME = 40 / 24
LATENT_FRAME_SPANS = (1, 4, 4, 4, 4)


@dataclass(frozen=True)
class Keyframe:
    """Immutable clean guide rows placed at a target pixel frame.

    ``kind`` is 'video' (rows [T*h*w/4, 96], latent shape kept for its time grid)
    or 'audio' (stereo rows [2*T, 32]).
    """
    kind: str
    frame: float
    rows: torch.Tensor
    shape: tuple


def latent_frame_offsets(count):
    """Pixel-frame offset of each latent frame: 0, 1, 5, 9, 13, 17, ..."""
    offsets, total = [], 0
    for index in range(count):
        offsets.append(total)
        total += LATENT_FRAME_SPANS[index % 5]
    return offsets


def prepare_keyframes(geometry, video_guides, audio_guides, seed):
    """Pack clean video/audio guide latents once per generation, on CPU.

    Visual guides get the same tiny augmentation as FL2VA endpoints (each
    guide restarts the seed stream); guide audio stays clean.
    """
    from .packing import audio_to_rows
    h, w = geometry.height // 16, geometry.width // 16
    result = []
    for frame, latent in video_guides:
        frame = float(frame)
        if (not isinstance(latent, torch.Tensor) or latent.ndim != 5 or tuple(latent.shape[:2]) != (1, 24)
                or tuple(latent.shape[3:]) != (h, w) or not latent.is_floating_point() or not torch.isfinite(latent).all()):
            raise ValueError(f'Invalid H3 video guide, expected [1,24,T,{h},{w}].')
        if not -geometry.frames < frame < geometry.frames:
            raise ValueError('H3 video guide lies outside the target timeline.')
        rows = video_to_rows(latent.detach().float().cpu())
        noise = torch.randn(rows.shape, generator=torch.Generator(device='cpu').manual_seed(seed))
        rows = rows * VISUAL_GUIDE_TIME + noise * (1 - VISUAL_GUIDE_TIME)
        result.append(Keyframe('video', frame, rows, tuple(latent.shape)))
    for frame, latent in audio_guides:
        if (not isinstance(latent, torch.Tensor) or latent.ndim != 4 or tuple(latent.shape[:3]) != (1, 32, 2)
                or not latent.shape[-1] or not latent.is_floating_point() or not torch.isfinite(latent).all()):
            raise ValueError('Invalid H3 audio guide, expected [1,32,2,T].')
        result.append(Keyframe('audio', float(frame), audio_to_rows(latent.detach().float().cpu()), tuple(latent.shape)))
    return tuple(result)


def keyframe_positions(target, text_count, video_shape, audio_count, keyframes):
    """Positions of each keyframe, anchored to the target origin found in ``target``.

    ``target`` holds text, optional references, then target audio and video
    positions; the guides share the target spatial grid and audio channels.
    """
    _, _, t, h, w = video_shape
    spatial_count = h * w // 4
    video_start = len(target) - t * spatial_count
    audio_start = video_start - 2 * audio_count
    origin = float(target[audio_start, 0])
    spatial = target[video_start:video_start + spatial_count, 1:]
    low, high = target[audio_start, 2], target[audio_start + audio_count, 2]
    result = []
    for keyframe in keyframes:
        start = origin + keyframe.frame * FRAME_TIME
        if keyframe.kind == 'video':
            frames = keyframe.shape[2]
            if keyframe.rows.shape != (frames * spatial_count, 96):
                raise ValueError('Incompatible H3 video guide geometry.')
            times = start + torch.tensor(latent_frame_offsets(frames), device=target.device, dtype=torch.float64) * FRAME_TIME
            p = target.new_empty((frames, spatial_count, 3))
            p[:, :, 0] = times[:, None].to(target)
            p[:, :, 1:] = spatial
            result.append(p.reshape(-1, 3))
        elif keyframe.kind == 'audio':
            count = keyframe.shape[-1]
            if keyframe.rows.shape != (2 * count, 32):
                raise ValueError('Incompatible H3 audio guide geometry.')
            p = target.new_zeros((2, count, 3))
            p[:, :, 0] = (start + torch.arange(count, device=target.device, dtype=torch.float64)).to(target)
            p[0, :, 2], p[1, :, 2] = low, high
            result.append(p.reshape(-1, 3))
        else:
            raise ValueError('Unknown H3 guide kind.')
    return result
