"""Native Qwen3-VL image / two-frame visual tower for H3.
Architecture reference: Qwen3-VL-32B-Instruct config and Transformers Qwen3-VL
(Apache-2.0). Independent PyTorch implementation; no pipeline dependency.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .text_encoder import projection, apply_rope

@dataclass(frozen=True)
class VisionSpec:
    width: int = 1152
    heads: int = 16
    intermediate: int = 4304
    layers: int = 27
    deepstack: tuple = (8,16,24)
    output: int = 5120
    patch: int = 16
    pos_side: int = 48

SPEC = VisionSpec()


def patchify(frames, spec=SPEC, *, max_pixels=1024*1024):
    """One RGB image or two already sampled frames, [T,H,W,3], range 0..1.
    The resize budget is explicit; no temporal sampling is performed here.
    """
    if frames.ndim != 4 or frames.shape[0] not in (1,2) or frames.shape[-1]!=3 or not frames.is_floating_point():
        raise ValueError('Expected one or two RGB frames in THWC format.')
    if not torch.isfinite(frames).all() or frames.min()<0 or frames.max()>1:
        raise ValueError('Expected finite RGB values in [0,1].')
    _,h,w,_=frames.shape; p=spec.patch; unit=2*p
    if min(h,w)<1 or max(h,w)/min(h,w)>200 or max_pixels<unit*unit:
        raise ValueError('Invalid vision resolution or budget.')
    h2=max(unit,round(h/unit)*unit); w2=max(unit,round(w/unit)*unit)
    if h2*w2>max_pixels:
        ratio=math.sqrt(max_pixels/(h*w))
        h2=max(unit,math.floor(h*ratio/unit)*unit); w2=max(unit,math.floor(w*ratio/unit)*unit)
        if h2*w2>max_pixels: raise ValueError('Vision image exceeds pixel budget.')
    a=F.interpolate(frames.permute(0,3,1,2).float(),(h2,w2),mode='bilinear',align_corners=False)*2-1
    if a.shape[0]==1: a=a.expand(2,-1,-1,-1)
    # Flatten in 2x2 spatial groups. Within a patch: channels, time, rows, columns.
    gh,gw=h2//p,w2//p
    a=a.reshape(2,3,gh//2,2,p,gw//2,2,p).permute(2,5,3,6,1,0,4,7).contiguous()
    return a.reshape(gh*gw,6*p*p),(gh,gw)


def grid_coords(gh,gw,device):
    if min(gh,gw)<2 or gh%2 or gw%2: raise ValueError('Expected an even patch grid.')
    y,x=torch.meshgrid(torch.arange(gh,device=device),torch.arange(gw,device=device),indexing='ij')
    return torch.stack((y,x),-1).reshape(gh//2,2,gw//2,2,2).permute(0,2,1,3,4).reshape(-1,2)


class VisionBlock(nn.Module):
    def __init__(self,n1,n2,qkv,out,up,down,heads):
        super().__init__(); self.n1=n1; self.n2=n2; self.qkv=qkv; self.out=out; self.up=up; self.down=down; self.heads=heads
    def forward(self,x,c,s):
        n,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(n,3,self.heads,d//self.heads).unbind(1)
        q,k=apply_rope(q.float(),c,s).to(x.dtype),apply_rope(k.float(),c,s).to(x.dtype)
        a=F.scaled_dot_product_attention(*(z.transpose(0,1)[None].contiguous() for z in (q,k,v)),dropout_p=0.)
        x=x+self.out(a[0].transpose(0,1).reshape(n,d))
        return x+self.down(F.gelu(self.up(self.n2(x)),approximate='tanh'))


class Merger(nn.Module):
    def __init__(self,norm,up,down,width,post):
        super().__init__(); self.norm=norm; self.up=up; self.down=down; self.width=width; self.post=post
    def forward(self,x):
        if self.post: x=self.norm(x.reshape(-1,self.width*4))
        else: x=self.norm(x).reshape(-1,self.width*4)
        return self.down(F.gelu(self.up(x)))


class VisionTower(nn.Module):
    def __init__(self,spec,patch,pos,blocks,merge,deep):
        super().__init__(); self.spec=spec; self.patch=patch; self.pos=nn.Parameter(pos,requires_grad=False); self.blocks=nn.ModuleList(blocks); self.merge=merge; self.deep=nn.ModuleList(deep)
    def forward(self,patches,grid):
        gh,gw=grid; s=self.spec; d=s.width//s.heads
        if patches.shape!=(gh*gw,6*s.patch*s.patch): raise ValueError('Patch count / width mismatch.')
        x=self.patch(patches.to(self.pos.dtype))
        coords=grid_coords(gh,gw,x.device)
        pos=F.interpolate(self.pos.float().reshape(s.pos_side,s.pos_side,s.width).permute(2,0,1)[None],(gh,gw),mode='bilinear',align_corners=True)[0].permute(1,2,0)
        x=x+pos[coords[:,0],coords[:,1]].to(x.dtype)
        inv=10000.**(-torch.arange(d//4,device=x.device,dtype=torch.float32)/(d//4))
        angles=(coords[:,:,None]*inv).flatten(1); c,si=angles.cos(),angles.sin()
        deep=[]
        for i,b in enumerate(self.blocks):
            x=b(x,c,si)
            if i in s.deepstack: deep.append(self.deep[s.deepstack.index(i)](x))
        return self.merge(x),tuple(deep)


def load_vision(checkpoint,*,spec=SPEC,dtype=torch.bfloat16):
    keys=set(checkpoint.keys()); candidates=[p for p in ('visual.','model.visual.','vision_tower.') if p+'patch_embed.proj.weight' in keys]
    if len(candidates)!=1: raise ValueError('Missing or ambiguous Qwen3-VL vision tower.')
    p=candidates[0]; h=spec.width; m=spec.intermediate
    if h%spec.heads or (h//spec.heads)%4 or len(spec.deepstack)!=3: raise ValueError('Invalid vision architecture.')
    def tensor(key,shape):
        w=checkpoint.get_tensor(p+key)
        if tuple(w.shape)!=tuple(shape) or not w.is_floating_point(): raise ValueError('Unexpected vision tensor: '+p+key)
        return w.to(dtype)
    def norm(key,d):
        n=nn.LayerNorm(d,eps=1e-6,device='meta'); n.weight=nn.Parameter(tensor(key+'.weight',(d,)),False); n.bias=nn.Parameter(tensor(key+'.bias',(d,)),False); return n
    def linear(key,ins,outs):
        n=projection(checkpoint,p+key,dtype)
        if (n.in_features,n.out_features)!=(ins,outs): raise ValueError('Unexpected vision projection: '+key)
        return n
    def merger(key,post): return Merger(norm(key+'.norm',h*4 if post else h),linear(key+'.linear_fc1',h*4,h*4),linear(key+'.linear_fc2',h*4,spec.output),h,post)
    w=tensor('patch_embed.proj.weight',(h,3,2,spec.patch,spec.patch)); b=tensor('patch_embed.proj.bias',(h,))
    patch=nn.Linear(6*spec.patch**2,h,device='meta'); patch.weight=nn.Parameter(w.flatten(1),False); patch.bias=nn.Parameter(b,False)
    blocks=[]
    for i in range(spec.layers):
        k=f'blocks.{i}.'
        blocks.append(VisionBlock(norm(k+'norm1',h),norm(k+'norm2',h),linear(k+'attn.qkv',h,3*h),linear(k+'attn.proj',h,h),linear(k+'mlp.linear_fc1',h,m),linear(k+'mlp.linear_fc2',m,h),spec.heads))
    return VisionTower(spec,patch,tensor('pos_embed.weight',(spec.pos_side**2,h)),blocks,merger('merger',False),[merger(f'deepstack_merger_list.{i}',True) for i in range(3)]).eval().requires_grad_(False)
