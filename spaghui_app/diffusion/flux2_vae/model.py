"""Native Flux 2 encoder/decoder. Checkpoint layout uses original LDM names.
Normalization is kept separate; consumers must select their model's statistics.
"""
import torch
from torch import nn
from torch.nn import functional as F

class ResBlock(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.norm1=nn.GroupNorm(32,a,eps=1e-6);self.conv1=nn.Conv2d(a,b,3,padding=1);self.norm2=nn.GroupNorm(32,b,eps=1e-6);self.conv2=nn.Conv2d(b,b,3,padding=1)
        if a!=b:self.nin_shortcut=nn.Conv2d(a,b,1)
    def forward(self,x):
        z=self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        return (self.nin_shortcut(x) if hasattr(self,'nin_shortcut') else x)+z

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__();self.norm=nn.GroupNorm(32,c,eps=1e-6)
        for name in ('q','k','v','proj_out'):setattr(self,name,nn.Conv2d(c,c,1))
    def forward(self,x):
        z=self.norm(x);b,c,h,w=x.shape
        q,k,v=(p(z).flatten(2).transpose(1,2).unsqueeze(1).contiguous() for p in (self.q,self.k,self.v))
        # A 512-wide attention head may use the math backend. Bound its
        # quadratic workspace without changing which keys each query sees.
        n=h*w;chunk=max(1,min(n,1024,(64*2**20)//(4*b*n)))
        if chunk<n:
            out=torch.empty_like(q)
            for start in range(0,n,chunk):
                out[:,:,start:start+chunk]=F.scaled_dot_product_attention(q[:,:,start:start+chunk],k,v)
        else:out=F.scaled_dot_product_attention(q,k,v)
        a=out.squeeze(1).transpose(1,2).reshape(b,c,h,w)
        return x+self.proj_out(a)

class Middle(nn.Module):
    def __init__(self,c):
        super().__init__();self.block_1=ResBlock(c,c);self.attn_1=Attention(c);self.block_2=ResBlock(c,c)
    def forward(self,x):return self.block_2(self.attn_1(self.block_1(x)))

class Rescale(nn.Module):
    def __init__(self,c,up):
        super().__init__();self.up=up;self.conv=nn.Conv2d(c,c,3,stride=1 if up else 2,padding=1 if up else 0)
    def forward(self,x):return self.conv(F.interpolate(x,scale_factor=2,mode='nearest') if self.up else F.pad(x,(0,1,0,1)))

class Stage(nn.Module):
    def __init__(self,a,b,n,rescale=None):
        super().__init__();self.block=nn.ModuleList([ResBlock(a,b)]+[ResBlock(b,b) for _ in range(n-1)])
        if rescale is not None:setattr(self,'upsample' if rescale else 'downsample',Rescale(b,rescale))
    def forward(self,x):
        for layer in self.block:x=layer(x)
        if hasattr(self,'downsample'):x=self.downsample(x)
        if hasattr(self,'upsample'):x=self.upsample(x)
        return x

class Encoder(nn.Module):
    def __init__(self,base=128,channels=32,quant=True):
        super().__init__();widths=[base,base*2,base*4,base*4];self.conv_in=nn.Conv2d(3,base,3,padding=1);self.down=nn.ModuleList();a=base
        for i,b in enumerate(widths):self.down.append(Stage(a,b,2,False if i<3 else None));a=b
        self.mid=Middle(a);self.norm_out=nn.GroupNorm(32,a,eps=1e-6);self.conv_out=nn.Conv2d(a,2*channels,3,padding=1);self.quant_conv=nn.Conv2d(2*channels,2*channels,1) if quant else nn.Identity();self.channels=channels
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or x.shape[-2]%8 or x.shape[-1]%8:raise ValueError('Flux 2 VAE expects RGB BCHW, aligned to 8.')
        x=self.conv_in(x)
        for stage in self.down:x=stage(x)
        return self.quant_conv(self.conv_out(F.silu(self.norm_out(self.mid(x)))))[:,:self.channels]

class Decoder(nn.Module):
    def __init__(self,base=128,channels=32,quant=True):
        super().__init__();widths=[base,base*2,base*4,base*4];self.post_quant_conv=nn.Conv2d(channels,channels,1) if quant else nn.Identity();a=widths[-1];self.conv_in=nn.Conv2d(channels,a,3,padding=1);self.mid=Middle(a);stages=[]
        for i in reversed(range(4)):
            b=widths[i];stages.append(Stage(a,b,3,True if i else None));a=b
        self.up=nn.ModuleList(reversed(stages));self.norm_out=nn.GroupNorm(32,a,eps=1e-6);self.conv_out=nn.Conv2d(a,3,3,padding=1)
    def forward(self,z):
        x=self.mid(self.conv_in(self.post_quant_conv(z)))
        for stage in reversed(self.up):x=stage(x)
        return self.conv_out(F.silu(self.norm_out(x)))
