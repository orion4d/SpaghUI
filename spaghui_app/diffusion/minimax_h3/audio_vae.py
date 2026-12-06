"""Native FP32 H3 audio decoder (inference only).

Architecture reference: MiniMax-AI/MiniMax-H3, Ref2VA/audio_vae,
including dac_audio_vae.py (Apache-2.0), dac_bigvgan.py (MIT, NVIDIA),
and the documented alias-free resampling geometry. Implementation operates
on the fused, already weight-normalized Comfy-format checkpoint tensors.
No external VAE/pipeline imports. The waveform encoder is implemented separately in audio_encoder.py.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AudioDecoderSpec:
    latent_channels: int = 32
    projection_channels: int = 2048
    initial_channels: int = 1024
    strides: tuple = (5, 5, 2, 2, 2, 2, 2)
    kernels: tuple = (9, 9, 4, 4, 4, 4, 4)
    residual_kernels: tuple = (3, 7, 11)
    dilations: tuple = (1, 3, 5)
    sample_rate: int = 32000

    @property
    def hop(self):
        return math.prod(self.strides)


H3_AUDIO = AudioDecoderSpec()


class PeriodicActivation(nn.Module):
    """Band-limited SnakeBeta: double rate, nonlinear activation, low-pass decimate."""
    def __init__(self, alpha, beta, up_filter, down_filter):
        super().__init__()
        for name, value in [('alpha', alpha), ('beta', beta), ('up_filter', up_filter), ('down_filter', down_filter)]:
            self.register_buffer(name, value)

    def forward(self, x):
        channels = x.shape[1]
        # The trained filters are stored in the checkpoint, not recomputed.
        z = F.conv_transpose1d(F.pad(x, (5, 5), mode='replicate'),
                               self.up_filter.expand(channels, 1, 12), stride=2, groups=channels)
        z = z[..., 15:-15] * 2
        z = z + torch.sin(z * self.alpha.exp()[None, :, None]).square() / (self.beta.exp()[None, :, None] + 1e-9)
        return F.conv1d(F.pad(z, (5, 6), mode='replicate'), self.down_filter.expand(channels, 1, 12), stride=2, groups=channels)


class AudioResidual(nn.Module):
    def __init__(self, pairs):
        super().__init__()
        self.pairs = nn.ModuleList(nn.Sequential(*pair) for pair in pairs)

    def forward(self, x):
        for pair in self.pairs:
            x = x + pair(x)
        return x


class AudioStage(nn.Module):
    def __init__(self, up, branches):
        super().__init__()
        self.up = up
        self.branches = nn.ModuleList(branches)

    def forward(self, x):
        x = self.up(x)
        total = None
        for branch in self.branches:
            value = branch(x)
            total = value if total is None else total + value
        return total / len(self.branches)


class H3AudioDecoder(nn.Module):
    def __init__(self, spec, mean, std, project, pre, stages, post_act, post):
        super().__init__()
        self.spec = spec
        self.register_buffer('latent_mean', mean.reshape(1, -1, 1))
        self.register_buffer('latent_std', std.reshape(1, -1, 1))
        self.project, self.pre = project, pre
        self.stages = nn.ModuleList(stages)
        self.post_act, self.post = post_act, post

    def decode(self, z, *, check=lambda: None, progress=lambda i,n: None):
        if z.ndim != 4 or z.shape[1:3] != (self.spec.latent_channels, 2) or not z.numel():
            raise ValueError('H3 audio latents must be [B,32,2,T].')
        if z.device != self.latent_mean.device or not torch.isfinite(z).all():
            raise ValueError('Invalid audio latent values or device.')
        batch, _, stereo, time = z.shape
        result = []
        # Process independent mono channels sequentially; no stereo duplication
        # of the highest resolution intermediate activations.
        for i in range(batch):
            for channel in range(stereo):
                check()
                x = z[i:i+1, :, channel, :].float() * self.latent_std + self.latent_mean
                x = self.pre(self.project(x))
                for j, stage in enumerate(self.stages):
                    check(); x = stage(x); progress(j+1, len(self.stages))
                x = self.post(self.post_act(x)).clamp(-1., 1.)
                if x.shape != (1, 1, time * self.spec.hop):
                    raise RuntimeError('Unexpected H3 decoded waveform length.')
                result.append(x[0, 0])
        return torch.stack(result).reshape(batch, stereo, -1)

    forward = decode


def load_audio_decoder(checkpoint, *, spec=H3_AUDIO, device='cpu', check=lambda: None):
    """Load only decode-side tensors, strictly validating the fused FP32 layout."""
    if (len(spec.strides) != len(spec.kernels) or not spec.strides or not spec.residual_kernels
            or not spec.dilations or spec.initial_channels % (2**len(spec.strides))):
        raise ValueError('Invalid audio decoder geometry.')
    keys = set(checkpoint.keys()); used = set()
    def tensor(key, shape):
        check()
        if key not in keys:
            raise ValueError('Missing H3 audio decoder tensor: ' + key)
        value = checkpoint.get_tensor(key)
        if tuple(value.shape) != tuple(shape) or value.dtype != torch.float32:
            raise ValueError('Invalid H3 audio decoder tensor: ' + key)
        used.add(key)
        return value.to(device)
    def conv(key, cin, cout, k, *, stride=1, dilation=1, transposed=False, bias=True):
        pad = (k-stride)//2 if transposed else dilation*(k-1)//2
        cls = nn.ConvTranspose1d if transposed else nn.Conv1d
        layer = cls(cin, cout, k, stride=stride, padding=pad, dilation=dilation, bias=bias, device='meta')
        shape = (cin, cout, k) if transposed else (cout, cin, k)
        layer.weight = nn.Parameter(tensor(key+'.weight',shape), requires_grad=False)
        if bias:
            layer.bias = nn.Parameter(tensor(key+'.bias',(cout,)),requires_grad=False)
        return layer
    def activation(key, channels):
        return PeriodicActivation(tensor(key+'.act.alpha',(channels,)), tensor(key+'.act.beta',(channels,)),
                                  tensor(key+'.upsample.filter',(1,1,12)), tensor(key+'.downsample.lowpass.filter',(1,1,12)))
    mean = tensor('latents_mean',(spec.latent_channels,)); std = tensor('latents_std',(spec.latent_channels,))
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():
        raise ValueError('Invalid H3 audio latent normalization.')
    project = conv('dec_in_proj',spec.latent_channels,spec.projection_channels,1)
    pre = conv('decoder.conv_pre',spec.projection_channels,spec.initial_channels,7)
    stages=[]; cin=spec.initial_channels
    for i,(stride,kernel) in enumerate(zip(spec.strides,spec.kernels)):
        cout=cin//2
        up=conv(f'decoder.ups.{i}.0',cin,cout,kernel,stride=stride,transposed=True)
        branches=[]
        for j,k in enumerate(spec.residual_kernels):
            prefix=f'decoder.resblocks.{i*len(spec.residual_kernels)+j}'
            pairs=[]
            for d,dilation in enumerate(spec.dilations):
                pairs.append((activation(f'{prefix}.activations.{2*d}',cout),
                              conv(f'{prefix}.convs1.{d}',cout,cout,k,dilation=dilation),
                              activation(f'{prefix}.activations.{2*d+1}',cout),
                              conv(f'{prefix}.convs2.{d}',cout,cout,k)))
            branches.append(AudioResidual(pairs))
        stages.append(AudioStage(up,branches)); cin=cout
    post_act=activation('decoder.activation_post',cin)
    post=conv('decoder.conv_post',cin,1,7,bias=False)
    unused={k for k in keys if k.startswith(('decoder.','dec_in_proj.'))}-used
    if unused:
        raise ValueError('Unrecognized H3 audio decoder tensors: '+', '.join(sorted(unused)[:8]))
    return H3AudioDecoder(spec,mean,std,project,pre,stages,post_act,post).eval().requires_grad_(False)
