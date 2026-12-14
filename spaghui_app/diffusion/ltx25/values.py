"""Separate audiovisual clocks and explicit LTX geometry."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    frames: int
    fps: float
    audio_channels: int = 8
    audio_bins: int = 16
    audio_rate: float = 25.0

    def __post_init__(self):
        for name in ('width', 'height', 'frames', 'audio_channels', 'audio_bins'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'LTX {name} must be a positive integer.')
        for name in ('fps', 'audio_rate'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f'LTX {name} must be positive and finite.')
        if self.width % 32 or self.height % 32:
            raise ValueError('LTX direct dimensions must be multiples of 32; no automatic resize.')
        if (self.frames - 1) % 8:
            raise ValueError(f'LTX frames must be 8n+1; nearest lower/upper: '
                             f'{1 + 8*((self.frames-1)//8)} / {1 + 8*((self.frames+6)//8)}.')
        if round(self.duration * self.audio_rate) < 1:
            raise ValueError('Requested duration is shorter than one audio latent position.')

    @property
    def duration(self):
        return self.frames / self.fps

    @property
    def video_shape(self):
        return (1, 128, 1 + (self.frames - 1)//8, self.height//32, self.width//32)

    @property
    def audio_shape(self):
        return (1, self.audio_channels, round(self.duration*self.audio_rate), self.audio_bins)

    def half(self):
        from dataclasses import replace
        if self.width % 64 or self.height % 64:
            raise ValueError('LTX two-pass dimensions must be multiples of 64.')
        return replace(self, width=self.width//2, height=self.height//2)

    @property
    def video_tokens(self):
        _, _, t, h, w = self.video_shape
        return t*h*w


def patch_video(x):
    return x.permute(0, 2, 3, 4, 1).flatten(1, 3)


def unpatch_video(x, geometry):
    b, c, t, h, w = geometry.video_shape
    if tuple(x.shape) != (b,t*h*w,c):
        raise ValueError('Wrong LTX video token shape.')
    return x.reshape(b,t,h,w,c).permute(0,4,1,2,3).contiguous()


def patch_audio(x):
    return x.transpose(1,2).flatten(2)


def unpatch_audio(x, geometry):
    b,c,t,m = geometry.audio_shape
    if tuple(x.shape) != (b,t,c*m):
        raise ValueError('Wrong LTX audio token shape.')
    return x.reshape(b,t,c,m).transpose(1,2).contiguous()


@dataclass(frozen=True)
class AVLatent:
    geometry: Geometry
    video: object
    audio: object

    def __post_init__(self):
        import torch
        for name, shape in (('video', self.geometry.video_shape), ('audio', self.geometry.audio_shape)):
            value = getattr(self, name)
            if not isinstance(value, torch.Tensor) or not value.is_floating_point() or tuple(value.shape) != shape:
                raise ValueError(f'Invalid LTX {name} latent, expected {shape}.')
        if self.video.device != self.audio.device or self.video.dtype != self.audio.dtype:
            raise ValueError('LTX AV streams must share device and dtype.')
