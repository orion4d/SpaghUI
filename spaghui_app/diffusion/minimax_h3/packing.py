"""Reversible H3 video patch and stereo token layouts."""
import torch


def video_to_rows(video):
    if video.ndim != 5 or video.shape[:2] != (1, 24) or any(n <= 0 for n in video.shape[2:]):
        raise ValueError("Expected a single 24-channel video latent.")
    _, c, t, h, w = video.shape
    if h % 2 or w % 2:
        raise ValueError("Video latent must have even spatial dimensions.")
    # Unfold the two spatial axes into 2x2 patches, preserving channel-major order.
    tiles = video.unfold(3, 2, 2).unfold(4, 2, 2)
    return tiles.permute(0, 2, 3, 4, 1, 5, 6).reshape(t * h * w // 4, c * 4)


def rows_to_video(rows, shape):
    b, c, t, h, w = shape
    if b != 1 or c != 24 or min(t, h, w) <= 0 or h % 2 or w % 2 or tuple(rows.shape) != (t*h*w//4, 96):
        raise ValueError("Invalid H3 video row geometry.")
    patches = rows.view(t, h//2, w//2, c, 2, 2) if rows.is_contiguous() else rows.reshape(t,h//2,w//2,c,2,2)
    return patches.permute(3, 0, 1, 4, 2, 5).reshape(shape)


def audio_to_rows(audio):
    if audio.ndim != 4 or audio.shape[:3] != (1, 32, 2) or audio.shape[-1] <= 0:
        raise ValueError("Expected a single stereo H3 audio latent.")
    return audio.squeeze(0).flatten(1).transpose(0, 1).contiguous()


def rows_to_audio(rows):
    if rows.ndim != 2 or rows.shape[1] != 32 or rows.shape[0] <= 0 or rows.shape[0] % 2:
        raise ValueError("Invalid H3 audio rows.")
    return rows.transpose(0, 1).reshape(1, 32, 2, -1).contiguous()
