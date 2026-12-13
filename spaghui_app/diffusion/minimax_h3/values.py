"""Audiovisual latent geometry, separate from the existing image latent values."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AVGeometry:
    width: int
    height: int
    frames: int

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.width, self.height, self.frames)):
            raise ValueError("H3 dimensions and frame count must be positive integers.")
        if self.width % 32 or self.height % 32:
            raise ValueError("H3 width and height must be multiples of 32.")
        object.__setattr__(self, "frames", max(5, self.frames) + (5 - max(5, self.frames)) % 17)

    @property
    def video_shape(self):
        return (1, 24, 2 + 5 * ((self.frames - 5) // 17), self.height // 16, self.width // 16)

    @property
    def audio_shape(self):
        return (1, 32, 2, round(self.frames * 40 / 24))

    @property
    def duration(self):
        return self.frames / 24

    @property
    def video_tokens(self):
        _, _, t, h, w = self.video_shape
        return t * (h // 2) * (w // 2)

    @property
    def audio_tokens(self):
        return 2 * self.audio_shape[-1]


@dataclass(frozen=True)
class AVLatent:
    geometry: AVGeometry
    video: object = None
    audio: object = None
    # Optional video denoise mask [1,1,T,H,W] in [0, 1]: 1 regenerates, 0 keeps the
    # source latent. Audio is kept whenever a mask is set.
    mask: object = None
    family = "minimax_h3"

    def __post_init__(self):
        if (self.video is None) != (self.audio is None):
            raise ValueError("H3 needs both latent streams, or neither for an empty latent.")
        if self.video is not None:
            import torch
            for name, value, shape in (("video", self.video, self.geometry.video_shape),
                                       ("audio", self.audio, self.geometry.audio_shape)):
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not value.is_floating_point():
                    raise ValueError(f"Invalid H3 {name} latent; expected {shape}.")
            if self.video.device != self.audio.device:
                raise ValueError("H3 latent streams must be on the same device.")
        if self.mask is not None:
            import torch
            _, _, t, h, w = self.geometry.video_shape
            if (self.video is None or not isinstance(self.mask, torch.Tensor) or tuple(self.mask.shape) != (1, 1, t, h, w)
                    or not self.mask.is_floating_point() or not torch.isfinite(self.mask).all()
                    or self.mask.min() < 0 or self.mask.max() > 1):
                raise ValueError(f"Invalid H3 latent mask; expected [1,1,{t},{h},{w}] in [0,1] on a sampled latent.")

    @property
    def width(self):
        return self.geometry.width

    @property
    def height(self):
        return self.geometry.height
