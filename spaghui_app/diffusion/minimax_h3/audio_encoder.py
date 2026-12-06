"""Native H3 DAC-lineage audio encoder, inference only.

Architecture reference: MiniMax-AI/MiniMax-H3 Ref2VA/audio_vae,
 dac_audio_vae.py and dac_attn_proj.py (Apache-2.0). Implements the
 fused checkpoint layout with ordinary PyTorch layers. No ComfyUI imports.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AudioEncoderSpec:
    initial_channels: int = 64
    strides: tuple = (2, 4, 4, 5, 5)
    feature_channels: int = 2048
    latent_channels: int = 32
    heads: int = 8
    sample_rate: int = 32000

    @property
    def hop(self):
        return math.prod(self.strides)


H3_AUDIO_ENCODER = AudioEncoderSpec()


class Snake(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.register_buffer('alpha', alpha)

    def forward(self, x):
        return x + (self.alpha*x).sin().square()/(self.alpha+1e-9)


class EncoderResidual(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.path = nn.Sequential(*path)

    def forward(self, x):
        return x + self.path(x)


class PosteriorFeatures(nn.Module):
    def __init__(self, heads, norm_attn, norm_skip, skip, qkv, q_bias, k_bias, v_bias,
                 attn_out, norm_ff, norm_inner, gate, value, ff_out):
        super().__init__()
        self.heads = heads
        self.norm_attn, self.norm_skip, self.skip = norm_attn, norm_skip, skip
        self.qkv, self.attn_out = qkv, attn_out
        self.register_buffer('qkv_bias', torch.cat((q_bias, k_bias, v_bias)))
        self.norm_ff, self.norm_inner = norm_ff, norm_inner
        self.gate, self.value, self.ff_out = gate, value, ff_out

    def forward(self, x):
        b, t, c = x.shape
        qkv = self.qkv(self.norm_attn(x)) + self.qkv_bias
        q, k, v = qkv.reshape(b,t,3,self.heads,c//self.heads).permute(2,0,3,1,4).unbind(0)
        pooled = F.scaled_dot_product_attention(q,k,v,is_causal=True).mean(dim=1)
        pooled = F.adaptive_avg_pool1d(pooled, self.skip.out_features)
        y = self.skip(self.norm_skip(x)) + self.attn_out(pooled)
        n = self.norm_inner(self.norm_ff(y))
        return y + self.ff_out(F.gelu(self.gate(n), approximate='tanh')*self.value(n))


class H3AudioEncoder(nn.Module):
    def __init__(self, spec, mean, std, pre, stages, post, features, posterior):
        super().__init__()
        self.spec = spec
        self.register_buffer('latent_mean',mean.reshape(1,-1,1))
        self.register_buffer('latent_std',std.reshape(1,-1,1))
        self.pre, self.stages, self.post = pre, nn.ModuleList(stages), post
        self.features, self.posterior = features, posterior

    def encode(self, waveform, *, check=lambda:None, progress=lambda i,n:None):
        """32 kHz [B,2,L] -> deterministic normalized [B,C,2,ceil(L/hop)]."""
        if waveform.ndim!=3 or waveform.shape[1]!=2 or not waveform.numel():
            raise ValueError('H3 audio input must be nonempty [B,2,L] at 32 kHz.')
        if waveform.device!=self.latent_mean.device or not torch.is_floating_point(waveform):
            raise ValueError('Audio input device or dtype mismatch.')
        if not torch.isfinite(waveform).all() or waveform.abs().max()>1.00001:
            raise ValueError('Expected finite waveform in [-1,1].')
        b, _, length = waveform.shape
        frames = (length+self.spec.hop-1)//self.spec.hop
        result=[]
        # Whole channel, not chunks: preserves the causal attention history.
        for item in range(b):
            for channel in range(2):
                check()
                x=F.pad(waveform[item:item+1,channel:channel+1].float(),(0,frames*self.spec.hop-length))
                x=self.pre(x)
                for i,stage in enumerate(self.stages):
                    check(); x=stage(x); progress(i+1,len(self.stages))
                x=self.post(x)
                check(); z=self.posterior(self.features(x.transpose(1,2)).transpose(1,2))
                z=(z-self.latent_mean)/self.latent_std
                if z.shape!=(1,self.spec.latent_channels,frames):
                    raise RuntimeError('Unexpected H3 audio encoder geometry.')
                result.append(z[0])
        return torch.stack(result).reshape(b,2,self.spec.latent_channels,frames).transpose(1,2).contiguous()

    forward=encode


def load_audio_encoder(checkpoint, *, spec=H3_AUDIO_ENCODER, device='cpu', check=lambda:None):
    """Load only the FP32 encode-side weights. No decoder allocation."""
    if (not spec.strides or any(s<2 for s in spec.strides) or spec.heads<1 or
        spec.feature_channels%spec.heads or spec.feature_channels<spec.latent_channels or
        min(spec.initial_channels,spec.latent_channels)<1):
        raise ValueError('Invalid audio encoder geometry.')
    keys=set(checkpoint.keys()); used=set()
    def tensor(key,shape):
        check()
        if key not in keys: raise ValueError('Missing H3 audio encoder tensor: '+key)
        t=checkpoint.get_tensor(key)
        if t.dtype!=torch.float32 or tuple(t.shape)!=tuple(shape):
            raise ValueError('Invalid H3 audio encoder tensor: '+key)
        used.add(key)
        return t.to(device)
    def assign(layer,key,shape,bias_shape=None):
        layer.weight=nn.Parameter(tensor(key+'.weight',shape),requires_grad=False)
        if bias_shape is not None:
            layer.bias=nn.Parameter(tensor(key+'.bias',bias_shape),requires_grad=False)
        return layer
    def conv(key,ci,co,k,*,stride=1,dilation=1,pad=None):
        pad=dilation*(k-1)//2 if pad is None else pad
        return assign(nn.Conv1d(ci,co,k,stride=stride,dilation=dilation,padding=pad,device='meta'),key,(co,ci,k),(co,))
    def linear(key,ci,co,bias=True):
        return assign(nn.Linear(ci,co,bias=bias,device='meta'),key,(co,ci),(co,) if bias else None)
    def norm(key,c):
        return assign(nn.LayerNorm(c,device='meta'),key,(c,),(c,))
    def snake(key,c): return Snake(tensor(key+'.alpha',(1,c,1)))
    c=spec.initial_channels; root='encoder.block'
    pre=conv(root+'.0',1,c,7)
    stages=[]
    for i,stride in enumerate(spec.strides,1):
        p=f'{root}.{i}.block'; path=[]
        for j,d in enumerate((1,3,9)):
            r=f'{p}.{j}.block'
            path.append(EncoderResidual([snake(r+'.0',c),conv(r+'.1',c,c,7,dilation=d),
                                         snake(r+'.2',c),conv(r+'.3',c,c,1)]))
        path.extend([snake(p+'.3',c),conv(p+'.4',c,c*2,2*stride,stride=stride,pad=(stride+1)//2)])
        stages.append(nn.Sequential(*path)); c*=2
    i=len(spec.strides)+1; f=spec.feature_channels; z=spec.latent_channels; p='pre_block'
    post=nn.Sequential(snake(f'{root}.{i}',c),conv(f'{root}.{i+1}',c,f,3))
    features=PosteriorFeatures(spec.heads,norm(p+'.norm1',f),norm(p+'.norm3',f),linear(p+'.proj',f,z),
          linear(p+'.attn.qkv',f,3*f,False),tensor(p+'.attn.q_bias',(f,)),tensor(p+'.attn.zero_k_bias',(f,)),
          tensor(p+'.attn.v_bias',(f,)),linear(p+'.attn.proj',z,z),norm(p+'.norm2',z),norm(p+'.mlp.norm',z),
          linear(p+'.mlp.w0',z,2*z),linear(p+'.mlp.w1',z,2*z),linear(p+'.mlp.w2',2*z,z))
    posterior=conv('mean_proj',z,z,1)
    mean=tensor('latents_mean',(z,));std=tensor('latents_std',(z,))
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():
        raise ValueError('Invalid H3 audio latent normalization.')
    # The posterior variance is not used for deterministic conditioning.
    unused={k for k in keys if k.startswith(('encoder.','pre_block.','mean_proj.'))}-used
    if unused: raise ValueError('Unrecognized H3 audio encoder tensors: '+', '.join(sorted(unused)[:8]))
    return H3AudioEncoder(spec,mean,std,pre,stages,post,features,posterior).eval().requires_grad_(False)
