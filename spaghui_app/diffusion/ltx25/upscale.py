"""Spatial latent x2 network, with strict local checkpoint loading.

Supports the integer pixel-shuffle architecture; temporal/rational variants fail
explicitly. Reference: Lightricks/LTX-2 c3a7efb, Apache inference code.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .weights import json_metadata,shape


class Residual(nn.Module):
    def __init__(self,conv,c):
        super().__init__()
        self.conv1=conv(c,c,3,padding=1)
        self.norm1=nn.GroupNorm(32,c)
        self.conv2=conv(c,c,3,padding=1)
        self.norm2=nn.GroupNorm(32,c)

    def forward(self,x):
        return F.silu(x+self.norm2(self.conv2(F.silu(self.norm1(self.conv1(x))))))


class SpatialX2(nn.Module):
    def __init__(self,c,depth,dims):
        super().__init__()
        self.dims=dims
        conv=nn.Conv2d if dims==2 else nn.Conv3d
        self.initial_conv=conv(128,c,3,padding=1)
        self.initial_norm=nn.GroupNorm(32,c)
        self.res_blocks=nn.ModuleList(Residual(conv,c) for _ in range(depth))
        self.upsampler=nn.Sequential(nn.Conv2d(c,4*c,3,padding=1),nn.PixelShuffle(2))
        self.post_upsample_res_blocks=nn.ModuleList(Residual(conv,c) for _ in range(depth))
        self.final_conv=conv(c,128,3,padding=1)

    @staticmethod
    def frame_batch(x): return x.transpose(1,2).flatten(0,1)

    @staticmethod
    def frame_video(x,b,t): return x.unflatten(0,(b,t)).transpose(1,2)

    def forward(self,x,check=lambda:None):
        if x.ndim!=5 or x.shape[1]!=128: raise ValueError('Expected LTX video latent [B,128,T,H,W].')
        b,_,t,h,w=x.shape
        y=self.frame_batch(x) if self.dims==2 else x
        y=F.silu(self.initial_norm(self.initial_conv(y)))
        for block in self.res_blocks: check();y=block(y)
        if self.dims==3: y=self.frame_batch(y)
        y=self.upsampler(y)
        if self.dims==3: y=self.frame_video(y,b,t)
        for block in self.post_upsample_res_blocks: check();y=block(y)
        y=self.final_conv(y)
        if self.dims==2: y=self.frame_video(y,b,t)
        if y.shape!=(b,128,t,2*h,2*w): raise ValueError('LTX x2 produced an unexpected shape.')
        return y.contiguous()


def load_upscaler(ck,prefix,check=lambda:None):
    cfg=json_metadata(ck,'config')
    if cfg.get('rational_resampler',False) or cfg.get('temporal_upsample',False) or cfg.get('spatial_upsample',True) is False or cfg.get('spatial_scale',2)!=2:
        raise ValueError('Expected integer spatial x2 latent upscaler.')
    w=shape(ck,prefix+'initial_conv.weight');dims=len(w)-2
    if dims not in (2,3) or w[1]!=128 or w[0]%32 or cfg.get('dims',dims)!=dims or cfg.get('mid_channels',w[0])!=w[0]:
        raise ValueError('Unsupported LTX x2 initial convolution.')
    keys=set(ck.keys());depth=0
    while prefix+f'res_blocks.{depth}.conv1.weight' in keys: depth+=1
    if depth<1 or cfg.get('num_blocks_per_stage',depth)!=depth: raise ValueError('Invalid upscaler depth.')
    with torch.device('meta'):
        model=SpatialX2(w[0],depth,dims)
    expected=model.state_dict(); supplied={k[len(prefix):] for k in keys if k.startswith(prefix)}
    if supplied!=set(expected): raise ValueError(f'LTX x2 keys mismatch: missing={sorted(set(expected)-supplied)[:10]}, unexpected={sorted(supplied-set(expected))[:10]}')
    state={}
    for key,value in expected.items():
        check();weight=ck.get_tensor(prefix+key)
        if weight.shape!=value.shape or not weight.is_floating_point(): raise ValueError(f'Invalid upscaler weight {key}.')
        state[key]=weight
    model.load_state_dict(state,strict=True,assign=True)
    return model.eval().requires_grad_(False)


def upscale_normalized(model,latent,mean,std,check=lambda:None):
    if mean.numel()!=128 or std.numel()!=128 or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():
        raise ValueError('Invalid LTX video latent statistics.')
    mean=mean.to(latent).reshape(1,128,1,1,1);std=std.to(latent).reshape(1,128,1,1,1)
    return (model(latent*std+mean,check=check)-mean)/std


@torch.inference_mode()
def upscale_pass(manifest,video_manifest,latent,target,budget,mode,check):
    from .weights import opened,Reader
    from .audio_vae import statistics
    from .runtime import check_identity,stage_model,free_bytes,MIB
    from .values import AVLatent
    if latent.geometry!=target.half():raise ValueError('LTX x2 input geometry does not match the requested final size.')
    check_identity(manifest);check_identity(video_manifest)
    with opened(video_manifest.path,'video') as (ck,p):mean,std=statistics(Reader(ck),p+'per_channel_statistics.',128)
    with opened(manifest.path,'upscaler') as (ck,p):model=load_upscaler(ck,p,check)
    width=model.initial_conv.out_channels
    workspace=max(384*MIB,target.video_tokens*width*24)
    if free_bytes(budget)<workspace:raise ValueError('LTX x2 activation reserve exceeds available VRAM. Raise budget or reduce dimensions.')
    with stage_model(model,'ltx25.upscale.x2',budget,workspace,mode,check):
        video=upscale_normalized(model,latent.video.to('cuda:0',model.initial_conv.weight.dtype),mean,std,check).to(device='cpu',dtype=latent.video.dtype)
    del model
    check_identity(manifest);check_identity(video_manifest)
    if not torch.isfinite(video).all():raise ValueError('LTX x2 returned nonfinite latents.')
    # Audio is deliberately preserved, with no interpolation or re-seeding here.
    return AVLatent(target,video,latent.audio)
