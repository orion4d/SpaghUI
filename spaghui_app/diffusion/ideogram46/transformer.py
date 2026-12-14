"""Single-image packed stream, native PyTorch. Architecture independently
implemented from published Ideogram 4.6 specification; no Diffusers imports.
Module names preserve checkpoint and LoRA projection compatibility.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Config:
    width:int=4608
    layers:int=34
    heads:int=18
    mlp:int=12288
    time_width:int=512
    channels:int=128
    reference_channels:int=512
    text_width:int=53248
    theta:float=5000000.
    sections:tuple=(24,20,20)
    def __post_init__(self):
        if min(self.width,self.layers,self.heads,self.mlp,self.time_width,self.channels,self.reference_channels,self.text_width)<1 or self.width%self.heads or self.width//self.heads%2 or self.width<4 or self.sections[1]*3>self.width//self.heads//2 or self.sections[2]*3>self.width//self.heads//2:
            raise ValueError('Invalid transformer configuration.')

def rotary(positions,cfg,dtype):
    d=cfg.width//cfg.heads
    index=torch.arange(d//2,device=positions.device)
    axis=torch.zeros_like(index)
    axis[1:3*cfg.sections[1]:3]=1
    axis[2:3*cfg.sections[2]:3]=2
    frequency=1.0 / (cfg.theta ** (index.float()*2/d))
    f=positions.float()[...,axis]*frequency
    f=torch.cat((f,f),-1)
    return f.cos().to(dtype)[None,None],f.sin().to(dtype)[None,None]

def rotate(x,cos,sin):
    left,right=x.chunk(2,-1)
    return x*cos+torch.cat((-right,left),-1)*sin

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__();self.h=c.heads;self.d=c.width//c.heads
        self.qkv=nn.Linear(c.width,3*c.width,bias=False)
        self.norm_q=nn.RMSNorm(self.d,eps=1e-5);self.norm_k=nn.RMSNorm(self.d,eps=1e-5)
        self.o=nn.Linear(c.width,c.width,bias=False)
    def forward(self,x,rope,chunk=0):
        b,n,_=x.shape
        q,k,v=self.qkv(x).reshape(b,n,3,self.h,self.d).unbind(2)
        q=rotate(self.norm_q(q).transpose(1,2),*rope);k=rotate(self.norm_k(k).transpose(1,2),*rope);v=v.transpose(1,2)
        # Single unpadded sample: no quadratic mask allocation. Query chunks
        # still attend to all keys, not independent spatial tiles.
        if chunk and chunk<n:
            y=torch.empty_like(q)
            for i in range(0,n,chunk):y[:,:,i:i+chunk]=F.scaled_dot_product_attention(q[:,:,i:i+chunk],k,v)
        else:y=F.scaled_dot_product_attention(q,k,v)
        return self.o(y.transpose(1,2).reshape(b,n,-1))

class FF(nn.Module):
    def __init__(self,c):
        super().__init__();self.w1=nn.Linear(c.width,c.mlp,bias=False);self.w3=nn.Linear(c.width,c.mlp,bias=False);self.w2=nn.Linear(c.mlp,c.width,bias=False)
    def forward(self,x): return self.w2(F.silu(self.w1(x))*self.w3(x))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__();self.attention=Attention(c);self.feed_forward=FF(c)
        for name in ('attention_norm1','attention_norm2','ffn_norm1','ffn_norm2'):setattr(self,name,nn.RMSNorm(c.width,eps=1e-5))
        self.adaln_modulation=nn.Linear(c.time_width,4*c.width)
    def forward(self,x,rope,mod,chunk=0):
        sa,ga,sf,gf=self.adaln_modulation(mod).chunk(4,-1)
        x=x+ga.tanh()*self.attention_norm2(self.attention(self.attention_norm1(x)*(1+sa),rope,chunk))
        return x+gf.tanh()*self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)*(1+sf)))

class Time(nn.Module):
    def __init__(self,c):
        super().__init__();self.width=c.width;self.mlp_in=nn.Linear(c.width,c.width);self.mlp_out=nn.Linear(c.width,c.width)
    def forward(self,t,dtype):
        half=self.width//2
        a=t.float()[...,None]*1e4*torch.exp(-math.log(1e4)*torch.arange(half,device=t.device)/(half-1))
        f=torch.cat((a.sin(),a.cos()),-1)
        if self.width%2:f=F.pad(f,(0,1))
        return self.mlp_out(F.silu(self.mlp_in(f.to(dtype))))

class Final(nn.Module):
    def __init__(self,c):
        super().__init__();self.adaln_modulation=nn.Linear(c.time_width,c.width);self.linear=nn.Linear(c.width,c.channels);self.norm_final=nn.LayerNorm(c.width,eps=1e-6,elementwise_affine=False)
    def forward(self,x,m):return self.linear(self.norm_final(x)*(1+self.adaln_modulation(F.silu(m))))

class Transformer(nn.Module):
    def __init__(self,c=Config()):
        super().__init__();self.config=c
        self.input_proj=nn.Linear(c.channels,c.width);self.ref_latent_proj=nn.Linear(c.reference_channels,c.width)
        self.llm_cond_norm=nn.RMSNorm(c.text_width,eps=1e-6);self.llm_cond_proj=nn.Linear(c.text_width,c.width)
        self.t_embedding=Time(c);self.adaln_proj=nn.Linear(c.width,c.time_width)
        self.embed_image_indicator=nn.Embedding(2,c.width);self.reference_latent_indicator=nn.Embedding(2,c.width)
        self.layers=nn.ModuleList(Block(c) for _ in range(c.layers));self.final_layer=Final(c)
    def forward(self,text,refs,noise,t,positions,*,chunk=0,check=lambda:None):
        c=self.config
        if (noise.ndim!=3 or noise.shape[0]!=1 or noise.shape[-1]!=c.channels or text.ndim!=3 or text.shape[0]!=1 or text.shape[-1]!=c.text_width or not text.shape[1]):raise ValueError('Expected single sample of image and text tokens.')
        if refs is not None and (refs.ndim!=3 or refs.shape[0]!=1 or refs.shape[-1]!=c.reference_channels):raise ValueError('Invalid reference token shape.')
        l=text.shape[1];r=0 if refs is None else refs.shape[1];n=noise.shape[1]
        if positions.shape!=(l+r+n,3):raise ValueError('Position length mismatch.')
        dtype=self.llm_cond_norm.weight.dtype
        parts=[self.llm_cond_proj(self.llm_cond_norm(text.to(dtype)))]
        if r:parts.append(self.ref_latent_proj(refs.to(dtype)))
        parts.append(self.input_proj(noise.to(dtype)))
        x=torch.cat(parts,1);idx=torch.arange(l+r+n,device=x.device)
        x=x+self.embed_image_indicator((idx>=l+r).long())+self.reference_latent_indicator(((idx>=l)&(idx<l+r)).long())
        m=F.silu(self.adaln_proj(self.t_embedding(torch.as_tensor([t],device=x.device,dtype=dtype),dtype)))[:,None]
        rope=rotary(positions,c,x.dtype)
        for block in self.layers:check();x=block(x,rope,m,chunk)
        return self.final_layer(x[:,l+r:],m).float()
