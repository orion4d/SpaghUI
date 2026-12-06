"""Native stock H3 ViT3D decoder, using Comfy-format weights, no pipeline imports.

Architecture reference: MiniMax-AI/MiniMax-H3 Ref2VA/video_vae (Apache-2.0),
vae_vit.py, base_module.py, attention.py, func.py, klvae.py and source/config.json.
Checkpoint naming and packed QKV layout follow the public Comfy checkpoint format.
This module implements the stock video decoder; the CNN encoder is in video_encoder.py. Sol/image VAEs are not supported.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .layers import load_projection, rotate_half, FeedForward


@dataclass(frozen=True)
class VideoDecoderSpec:
    channels: int = 24
    heads: int = 32
    head_dim: int = 64
    layers: int = 36
    registers: int = 4
    patch: int = 16
    rotary_dim: int = 48
    tile_latents: int = 16
    overlap_latents: int = 4

    @property
    def hidden(self): return self.heads * self.head_dim


H3_VIDEO = VideoDecoderSpec()


def frames_for_latents(t):
    if t == 1: return 1
    if t < 2 or (t-2)%5: raise ValueError('Expected H3 latent length 1 or 5k+2.')
    return 17*((t-2)//5)+5


def tile_starts(length, tile, overlap):
    if length <= 0 or not 0 <= overlap < tile: raise ValueError('Invalid tile geometry.')
    if length <= tile: return [0]
    count=1+math.ceil((length-tile)/(tile-overlap))
    return [i*(length-tile)//(count-1) for i in range(count)]


def blend_overlap(left,right,n,axis):
    if n == 0: return torch.cat((left,right),dim=axis)
    if n < 0 or n > min(left.shape[axis],right.shape[axis]): raise ValueError('Invalid overlap.')
    shape=[1]*left.ndim;shape[axis]=n
    w=(torch.arange(n,device=left.device,dtype=torch.float32)/n).reshape(shape)
    old=left.narrow(axis,left.shape[axis]-n,n)
    new=right.narrow(axis,0,n)
    mixed=old.lerp(new,w.to(old.dtype))
    return torch.cat((left.narrow(axis,0,left.shape[axis]-n),mixed,right.narrow(axis,n,right.shape[axis]-n)),dim=axis)


def tile_angles(t,h,w,spec,device):
    axes=[(torch.arange(n,device=device,dtype=torch.float32)+.5)*(2/n)-1 for n in (t,h,w)]
    xyz=torch.cartesian_prod(*axes).reshape(-1,3)
    xyz=F.pad(xyz,(0,0,0,spec.registers+1))
    n=spec.rotary_dim//6
    freq=100.**(-torch.arange(n,device=device,dtype=torch.float32)/n)
    return (xyz[:,:,None]*freq[None,None,:]*(2*math.pi)).flatten(1)


class VideoBlock(nn.Module):
    def __init__(self,norm1,norm2,scale1,scale2,qkv,out,ff,spec):
        super().__init__();self.norm1=norm1;self.norm2=norm2;self.qkv=qkv;self.out=out;self.ff=ff;self.spec=spec
        self.register_buffer('scale1',scale1);self.register_buffer('scale2',scale2)

    def forward(self,x,angles):
        s=self.spec
        # Decoder checkpoint fuses Q/K/V *within each head*, unlike the DiT.
        q,k,v=self.qkv(self.norm1(x)).reshape(-1,s.heads,3*s.head_dim).chunk(3,-1)
        q=rotate_half(F.rms_norm(q,(s.head_dim,),eps=1e-5),angles)
        k=rotate_half(F.rms_norm(k,(s.head_dim,),eps=1e-5),angles)
        y=F.scaled_dot_product_attention(*(a.transpose(0,1).unsqueeze(0).contiguous() for a in (q,k,v)),dropout_p=0.)
        x=x+self.out(y[0].transpose(0,1).reshape(-1,s.hidden))*self.scale1
        return x+self.ff(self.norm2(x))*self.scale2


class H3VideoDecoder(nn.Module):
    def __init__(self,spec,mean,std,post,embed,registers,blocks,norm,head):
        super().__init__();self.spec=spec;self.post=post;self.embed=embed;self.blocks=nn.ModuleList(blocks);self.norm=norm;self.head=head
        self.register_buffer('mean',mean.reshape(1,-1,1,1,1));self.register_buffer('std',std.reshape(1,-1,1,1,1))
        self.register_buffer('registers',registers)
        self.register_buffer('pixel_mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1,1),persistent=False)
        self.register_buffer('pixel_std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1,1),persistent=False)

    def _tile(self,z,check):
        s=self.spec;t,h,w=z.shape[-3:];n=t*h*w
        x=self.embed(self.post(z).flatten(2).transpose(1,2)[0])
        x=torch.cat((x,self.registers[0],x.new_zeros(1,s.hidden)),dim=0)
        angles=tile_angles(t,h,w,s,x.device)
        for block in self.blocks:
            check();x=block(x,angles)
        p=s.patch
        # Projection rows are [RGB, temporal subpixel, y, x].
        x=self.head(self.norm(x[:n])).reshape(t,h,w,3,4,p,p)
        return x.permute(3,0,4,1,5,2,6).reshape(1,3,4*t,p*h,p*w).float().cpu()

    def _spatial(self,z,check):
        s=self.spec;t,h,w=z.shape[-3:];p=s.patch
        ys=tile_starts(h,s.tile_latents,s.overlap_latents);xs=tile_starts(w,s.tile_latents,s.overlap_latents)
        canvas=None
        for y in ys:
            row=None
            for x in xs:
                check()
                tile=z[...,y:y+s.tile_latents,x:x+s.tile_latents].to(self.mean.device,dtype=self.embed.weight.dtype)
                part=self._tile(tile,check)
                row=part if row is None else blend_overlap(row,part,row.shape[-1]-x*p,-1)
            canvas=row if canvas is None else blend_overlap(canvas,row,canvas.shape[-2]-y*p,-2)
        return canvas

    def iter_decode(self,z,*,check=lambda:None):
        """Yield contiguous float32 RGB chunks on CPU. One batch at a time."""
        if z.ndim!=5 or z.shape[0]!=1 or z.shape[1]!=self.spec.channels or min(z.shape)<=0:
            raise ValueError('Expected single H3 video latent [1,C,T,H,W].')
        t=z.shape[2];expected=frames_for_latents(t)
        if not torch.isfinite(z).all():raise ValueError('Nonfinite video latent.')
        # Do normalization before moving each bounded tile to the device.
        z=z.detach().float().cpu()*self.std.float().cpu()+self.mean.float().cpu()
        def finish(x):return (x*self.pixel_std.cpu()+self.pixel_mean.cpu()).clamp_(0,1)
        if t==1:
            yield finish(self._spatial(z.expand(-1,-1,5,-1,-1),check)[:,:,3:4]);return
        if t==2:
            z=torch.cat((z,z[:,:,-1:].expand(-1,-1,5,-1,-1)),dim=2)
        remaining=expected;prev=None
        for start in range(0,z.shape[2]-2,5):
            check();chunk=self._spatial(z[:,:,start:start+7],check)
            main=chunk[:,:,3:20];tail=chunk[:,:,23:28].contiguous()
            if prev is not None:main=blend_overlap(prev,main,5,2)
            count=min(remaining,main.shape[2]);remaining-=count
            if count:yield finish(main[:,:,:count])
            prev=tail
            if not remaining:break
        if remaining and prev is not None:
            count=min(remaining,prev.shape[2]);remaining-=count;yield finish(prev[:,:,:count])
        if remaining:raise RuntimeError('H3 video frame plan did not complete.')

    def decode(self,z,*,check=lambda:None):
        return torch.cat(list(self.iter_decode(z,check=check)),dim=2)

    forward=decode


def load_video_decoder(checkpoint,*,spec=H3_VIDEO,device='cpu',dtype=torch.bfloat16,check=lambda:None,progress=lambda i,n:None):
    """Load only decode-side weights; preserve packed INT8 projections."""
    s=spec;d=s.hidden;keys=set(checkpoint.keys());used=set()
    if s.rotary_dim%6 or not 0<s.rotary_dim<=s.head_dim or s.layers<1:raise ValueError('Invalid decoder geometry.')
    def tensor(key,shape,dt=dtype):
        check()
        if key not in keys:raise ValueError('Missing video VAE tensor '+key)
        v=checkpoint.get_tensor(key)
        if tuple(v.shape)!=tuple(shape) or not v.is_floating_point():raise ValueError('Invalid video VAE tensor '+key)
        used.add(key);return v.to(device=device,dtype=dt)
    def linear(key,ci,co):
        check()
        if not {key+'.weight',key+'.bias'}<=keys:raise ValueError('Missing video VAE linear '+key)
        m=load_projection(checkpoint,key,device,dtype)
        if (m.in_features,m.out_features)!=(ci,co) or getattr(m,'bias',None) is None:raise ValueError('Invalid video VAE linear '+key)
        used.update(k for k in keys if k in {key+'.weight',key+'.bias',key+'.comfy_quant',key+'.weight_scale'})
        return m
    def norm(key,kind):
        m=kind(d,eps=1e-5,device='meta');m.weight=nn.Parameter(tensor(key+'.weight',(d,)),requires_grad=False)
        if kind is nn.LayerNorm:m.bias=nn.Parameter(tensor(key+'.bias',(d,)),requires_grad=False)
        return m
    if 'latents_mean' not in keys and 'latents_std' not in keys and s == H3_VIDEO:
        # Default normalization constants of the stock 24-channel H3 format.
        mean=torch.tensor([.8580903411,-.9606591463,1.0661640167,-.5090325475,-.2727581859,-1.3675414324,-.2553254962,-.2690755427,-.5376840830,-.0464097299,.6657370329,.1969012767,-.5460608006,-.4035342038,-.2368302494,.2592845261,-.3013394475,.2113419920,-1.1206848621,.3581933379,-.0422514379,.2604829967,.2286409289,.7056031823],device=device)
        std=torch.tensor([1.2223774195,1.2767263651,1.6831774712,1.7549455166,1.5636216402,2.1941435337,.9653137922,1.0569885969,.8419489264,.7729952931,1.8955937624,.9468418360,.7996809483,.4498890042,.7197399735,.6936293244,2.9610950947,2.7694199085,3.0496184826,2.1088054180,3.2762262821,3.1627357006,2.2816812992,2.6127843857],device=device)
    else:
        mean=tensor('latents_mean',(s.channels,),torch.float32);std=tensor('latents_std',(s.channels,),torch.float32)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<=0).any():raise ValueError('Invalid video latent statistics.')
    post=nn.Conv3d(s.channels,s.channels,1,device='meta');post.weight=nn.Parameter(tensor('post_quant_conv.weight',(s.channels,s.channels,1,1,1)),requires_grad=False);post.bias=nn.Parameter(tensor('post_quant_conv.bias',(s.channels,)),requires_grad=False)
    embed=linear('decoder.x_embedder',s.channels,d)
    if not isinstance(embed,nn.Linear):raise ValueError('Expected dense video embedding.')
    registers=tensor('decoder.register_tokens',(1,s.registers,d))
    if 'decoder.mask_token' in keys: tensor('decoder.mask_token',(1,1,d))
    blocks=[]
    for i in range(s.layers):
        p=f'decoder.transformer_blocks.{i}.'
        blocks.append(VideoBlock(norm(p+'norm1',nn.RMSNorm),norm(p+'norm2',nn.RMSNorm),tensor(p+'scale1',(d,)),tensor(p+'scale2',(d,)),linear(p+'attn.to_qkv',d,3*d),linear(p+'attn.to_out',d,d),FeedForward(linear(p+'ff.w1',d,8*d),linear(p+'ff.w2',4*d,d)),s))
        progress(i+1,s.layers)
    m=H3VideoDecoder(s,mean,std,post,embed,registers,blocks,norm('decoder.norm_out',nn.LayerNorm),linear('decoder.proj_out',d,3*4*s.patch*s.patch))
    unused={k for k in keys if k.startswith(('decoder.','post_quant_conv.'))}-used
    if unused:raise ValueError('Unrecognized video VAE tensors: '+', '.join(sorted(unused)[:8]))
    return m.to(device).eval().requires_grad_(False)
