"""Native causal RGB reference encoder for the stock H3 video VAE.

Architecture and default statistics reference: MiniMax-AI/MiniMax-H3,
Ref2VA/video_vae/{vae_cnn.py,conv.py,norm.py,klvae.py,config.json}, Apache-2.0.
Single-device implementation using torch only; no external model pipeline.
The posterior mean is used for deterministic video reference conditioning.
Input RGB is [0,1], output is normalized float32 H3 latents on CPU.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .video_vae import blend_overlap


@dataclass(frozen=True)
class VideoEncoderSpec:
    channels: int = 24
    base: int = 128
    multipliers: tuple = (1, 2, 2, 4, 4, 8)
    spatial_strides: tuple = (2, 2, 2, 2, 1, 1)
    temporal_strides: tuple = (1, 2, 2, 1, 1, 1)
    residual_blocks: int = 2
    groups: int = 32
    tile_pixels: int = 256
    overlap_pixels: int = 64

    @property
    def ratio(self): return math.prod(self.spatial_strides)


H3_ENCODER = VideoEncoderSpec()


def latent_count(frames):
    if frames < 1: raise ValueError('Expected at least one frame.')
    return 1 if frames == 1 else 5 * math.ceil(frames / 17) - 3


def tile_offsets(size, tile, overlap, ratio):
    if size < ratio or size % ratio or tile % ratio or overlap % ratio or not 0 <= overlap < tile:
        raise ValueError('Invalid aligned encoder tiles.')
    if size <= tile: return [0]
    count = 1 + math.ceil((size - tile) / (tile - overlap))
    # Distribute aligned stride units, with the smaller steps first.
    q, r = divmod((size - tile) // ratio, count - 1)
    return [(i * q + max(0, i - (count - 1 - r))) * ratio for i in range(count)]


class FrameGroupNorm(nn.GroupNorm):
    def forward(self, x):
        b,c,t,h,w = x.shape
        y = x.transpose(1,2).reshape(b*t,c,h,w)
        y = super().forward(y)
        return y.reshape(b,t,c,h,w).transpose(1,2).contiguous()


class CausalConv(nn.Conv3d):
    def forward(self, x):
        # Spatial reflection and zero history (not repeated first frame).
        kt,kh,kw = self.kernel_size
        if self.stride[-1] == 2:
            x = F.pad(x, (0,1,0,1,0,0), mode='reflect')
        elif kh > 1:
            x = F.pad(x, (kw//2,kw//2,kh//2,kh//2,0,0), mode='reflect')
        if kt > 1:
            x = F.pad(x, (0,0,0,0,kt-1,0))
        return F.conv3d(x,self.weight,self.bias,stride=self.stride)


class Residual(nn.Module):
    def __init__(self, norm1,conv1,norm2,conv2,shortcut):
        super().__init__();self.norm1=norm1;self.conv1=conv1;self.norm2=norm2;self.conv2=conv2;self.shortcut=shortcut

    def forward(self,x):
        h=self.conv1(F.silu(self.norm1(x)))
        h=self.conv2(F.silu(self.norm2(h)))
        return self.shortcut(x)+h


class H3VideoEncoder(nn.Module):
    def __init__(self,spec,first,levels,norm,last,quant,mean,std):
        super().__init__();self.spec=spec;self.first=first;self.levels=nn.ModuleList(levels);self.norm=norm;self.last=last;self.quant=quant
        self.register_buffer('mean',mean.reshape(1,-1,1,1,1));self.register_buffer('std',std.reshape(1,-1,1,1,1))
        self.register_buffer('pixel_mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1,1),persistent=False)
        self.register_buffer('pixel_std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1,1),persistent=False)

    def _tile(self, pixels, check):
        x=pixels.to(device=self.first.weight.device,dtype=torch.float32)
        x=((x-self.pixel_mean.float())/self.pixel_std.float()).to(self.first.weight.dtype)
        x=self.first(x)
        for level in self.levels:
            for layer in level:
                check();x=layer(x)
        x=self.quant(self.last(F.silu(self.norm(x))))
        return x.float().cpu()

    def _spatial(self, x, check):
        s=self.spec;ratio=s.ratio;tile=s.tile_pixels
        ys=tile_offsets(x.shape[-2],tile,s.overlap_pixels,ratio);xs=tile_offsets(x.shape[-1],tile,s.overlap_pixels,ratio)
        # Retain only the previous raw tile row on CPU. Blend above then left,
        # using already blended neighbours, and trim to the next start position.
        previous=None;output=[]
        for i,y in enumerate(ys):
            raw=[];row=[];left=None
            for j,a in enumerate(xs):
                check();part=self._tile(x[...,y:y+tile,a:a+tile],check)
                if previous is not None:
                    n=previous[j].shape[-2]-(y-ys[i-1])//ratio
                    part=blend_overlap(previous[j],part,n,-2).narrow(-2,previous[j].shape[-2]-n,part.shape[-2])
                if left is not None:
                    n=left.shape[-1]-(a-xs[j-1])//ratio
                    part=blend_overlap(left,part,n,-1).narrow(-1,left.shape[-1]-n,part.shape[-1])
                raw.append(part);left=part
                end_y=(ys[i+1]-y)//ratio if i+1<len(ys) else part.shape[-2]
                end_x=(xs[j+1]-a)//ratio if j+1<len(xs) else part.shape[-1]
                row.append(part[...,:end_y,:end_x])
            output.append(torch.cat(row,dim=-1));previous=raw
        return torch.cat(output,dim=-2)

    @torch.inference_mode()
    def encode(self,x,*,check=lambda:None,progress=lambda i,n:None):
        if x.ndim==4: x=x.unsqueeze(2)
        if x.ndim!=5 or x.shape[:2]!=(1,3) or min(x.shape)<=0:raise ValueError('Expected [1,3,T,H,W] RGB or [1,3,H,W].')
        s=self.spec
        if any(n%s.ratio or n<2*s.ratio for n in x.shape[-2:]):raise ValueError('Reference dimensions must be aligned multiples of at least twice the VAE spatial ratio.')
        if not x.is_floating_point() or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError('RGB must be finite floating point in [0,1].')
        x=x.detach().cpu();t=x.shape[2];n=1 if t==1 else math.ceil(t/17);pieces=[]
        for i in range(n):
            check();clip=x[:,:,i*17:(i+1)*17]
            if t>1 and clip.shape[2]<17:
                clip=torch.cat((clip,clip[:,:,-1:].expand(-1,-1,17-clip.shape[2],-1,-1)),dim=2)
            part=self._spatial(clip,check)[:,:s.channels]
            if t>1 and i==n-1:part=part[:,:,:-3]
            pieces.append(part);progress(i+1,n)
        z=torch.cat(pieces,dim=2)
        z=(z-self.mean.float().cpu())/self.std.float().cpu()
        if tuple(z.shape)!=(1,s.channels,latent_count(t),x.shape[-2]//s.ratio,x.shape[-1]//s.ratio) or not torch.isfinite(z).all():
            raise RuntimeError('Invalid H3 reference latent output.')
        return z

    forward=encode


def load_video_encoder(checkpoint,*,spec=H3_ENCODER,device='cpu',dtype=torch.bfloat16,check=lambda:None,progress=lambda i,n:None):
    s=spec;keys=set(checkpoint.keys());used=set()
    if len(s.multipliers)!=len(s.spatial_strides) or len(s.multipliers)!=len(s.temporal_strides) or math.prod(s.temporal_strides)!=4 or any(v not in (1,2) for v in s.spatial_strides+s.temporal_strides):raise ValueError('Invalid encoder topology.')
    def tensor(key,shape,dt=dtype):
        check()
        if key not in keys:raise ValueError('Missing video encoder tensor: '+key)
        value=checkpoint.get_tensor(key)
        if tuple(value.shape)!=tuple(shape) or not value.is_floating_point():raise ValueError(f'Invalid video encoder tensor {key}: {tuple(value.shape)}, expected {shape}.')
        used.add(key);return value.to(device=device,dtype=dt)
    def conv(key,ci,co,k=3,stride=(1,1,1)):
        m=CausalConv(ci,co,k,stride=stride,device='meta')
        m.weight=nn.Parameter(tensor(key+'.weight',(co,ci,k,k,k)),requires_grad=False)
        m.bias=nn.Parameter(tensor(key+'.bias',(co,)),requires_grad=False);return m
    def norm(key,c):
        m=FrameGroupNorm(s.groups,c,eps=1e-6,device='meta');m.weight=nn.Parameter(tensor(key+'.weight',(c,)),requires_grad=False);m.bias=nn.Parameter(tensor(key+'.bias',(c,)),requires_grad=False);return m
    if 'latents_mean' in keys or 'latents_std' in keys:
        mean=tensor('latents_mean',(s.channels,),torch.float32);std=tensor('latents_std',(s.channels,),torch.float32)
    elif s.channels==24:
        # Same stock channel statistics as the already validated decoder.
        mean=torch.tensor([.8580903411,-.9606591463,1.0661640167,-.5090325475,-.2727581859,-1.3675414324,-.2553254962,-.2690755427,-.5376840830,-.0464097299,.6657370329,.1969012767,-.5460608006,-.4035342038,-.2368302494,.2592845261,-.3013394475,.2113419920,-1.1206848621,.3581933379,-.0422514379,.2604829967,.2286409289,.7056031823],device=device)
        std=torch.tensor([1.2223774195,1.2767263651,1.6831774712,1.7549455166,1.5636216402,2.1941435337,.9653137922,1.0569885969,.8419489264,.7729952931,1.8955937624,.9468418360,.7996809483,.4498890042,.7197399735,.6936293244,2.9610950947,2.7694199085,3.0496184826,2.1088054180,3.2762262821,3.1627357006,2.2816812992,2.6127843857],device=device)
    else:raise ValueError('Missing latent statistics.')
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():raise ValueError('Invalid latent statistics.')
    c=s.base*s.multipliers[0];first=conv('encoder.conv_in',3,c);levels=[]
    for i,(mult,sp,tm) in enumerate(zip(s.multipliers,s.spatial_strides,s.temporal_strides)):
        co=s.base*mult;level=[]
        for j in range(s.residual_blocks):
            p=f'encoder.down.{i}.block.{j}.'
            level.append(Residual(norm(p+'norm1',c),conv(p+'conv1',c,co),norm(p+'norm2',co),conv(p+'conv2',co,co),conv(p+'nin_shortcut',c,co,1) if c!=co else nn.Identity()));c=co
        if sp*tm>1:level.append(conv(f'encoder.down.{i}.downsample.conv',c,c,stride=(tm,sp,sp)))
        levels.append(nn.ModuleList(level));progress(i+1,len(s.multipliers))
    m=H3VideoEncoder(s,first,levels,norm('encoder.norm_out',c),conv('encoder.conv_out',c,2*s.channels),conv('quant_conv',2*s.channels,2*s.channels,1),mean,std)
    unused={k for k in keys if k.startswith(('encoder.','quant_conv.'))}-used
    if unused:raise ValueError('Unrecognized video encoder tensors: '+', '.join(sorted(unused)[:8]))
    return m.to(device).eval().requires_grad_(False)
