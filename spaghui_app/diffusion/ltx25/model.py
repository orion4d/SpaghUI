"""Native packed AV transformer block, using PyTorch SDPA.

The block consumes prepared time/position/text conditioning. Its checkpoint
loader is strict; transformer.py implements the complete direct DiT path.
Architecture reference: Lightricks/LTX-2 c3a7efb (Apache-licensed inference code).
"""
from dataclasses import dataclass
from math import pi
import torch
from torch import nn
from torch.nn import functional as F


def rms(x):
    return F.rms_norm(x,(x.shape[-1],),eps=1e-6)


def _frame_view(x, factor):
    """View frame-major tokens without materializing per-token coefficients."""
    if factor.ndim != 3 or x.ndim != 3 or x.shape[0] != factor.shape[0] or x.shape[-1] != factor.shape[-1] or factor.shape[1] <= 0 or x.shape[1] % factor.shape[1]:
        raise ValueError('LTX frame modulation shape mismatch.')
    return x.unflatten(1, (factor.shape[1], x.shape[1] // factor.shape[1]))


def token_affine(x, scale, shift):
    # Scalar and already token-wise conditioning use the original operations.
    if scale.shape[1] in (1, x.shape[1]):
        return x * (1 + scale) + shift
    y = _frame_view(x, scale)
    if shift.shape != scale.shape:
        raise ValueError('LTX frame modulation shape mismatch.')
    return (y * (1 + scale).unsqueeze(2) + shift.unsqueeze(2)).flatten(1, 2)


def token_scale(x, factor):
    if factor.shape[1] in (1, x.shape[1]):
        return x * factor
    return (_frame_view(x, factor) * factor.unsqueeze(2)).flatten(1, 2)


def rope_frequencies(positions,heads,head_dim,max_pos,theta=10000.,dtype=torch.float32):
    """Split RoPE; positions [B,N,axes] in physical units, already midpoint-adjusted."""
    axes=len(max_pos); half=heads*head_dim//2
    if positions.ndim!=3 or positions.shape[-1]!=axes or head_dim%2 or half<axes:
        raise ValueError('Invalid LTX RoPE grid.')
    device=positions.device
    base=torch.exp(torch.linspace(0.,torch.log(torch.tensor(theta,dtype=torch.float64)).item(),half//axes,device=device,dtype=torch.float64)).float()*(pi/2)
    fraction=2*positions.float()/torch.tensor(max_pos,device=device)-1
    angle=(base[None,None,:,None]*fraction[:,:,None,:]).flatten(2)
    angle=F.pad(angle,(half-angle.shape[-1],0))
    angle=angle.reshape(*angle.shape[:2],heads,head_dim//2).transpose(1,2)
    return angle.cos().to(dtype),angle.sin().to(dtype)


def rotate(x,freq):
    if freq is None: return x
    a,b=x.chunk(2,dim=-1); c,s=freq
    return torch.cat((a*c-b*s,b*c+a*s),dim=-1)


def norm_from(reader,key,width):
    w=reader.get(key+'.weight',(width,))
    if not w.is_floating_point(): raise ValueError(f'{key}: norm must be floating point.')
    class Norm(nn.RMSNorm):
        def forward(self,x):
            return super().forward(x.to(self.weight.dtype)).to(x.dtype)
    m=Norm(width,eps=1e-6,device='meta',dtype=w.dtype)
    m.weight=nn.Parameter(w,requires_grad=False)
    return m


class Attention(nn.Module):
    def __init__(self,reader,prefix,heads):
        super().__init__()
        self.q,self.k,self.v=(reader.linear(prefix+'.'+name) for name in ('to_q','to_k','to_v'))
        self.out=reader.linear(prefix+'.to_out.0')
        inner=self.q.out_features
        if inner%heads or self.k.out_features!=inner or self.v.out_features!=inner or self.out.in_features!=inner or self.out.out_features!=self.q.in_features or self.k.in_features!=self.v.in_features:
            raise ValueError(f'{prefix}: incompatible attention projections.')
        self.heads=heads; self.head_dim=inner//heads
        self.qnorm=norm_from(reader,prefix+'.q_norm',inner)
        self.knorm=norm_from(reader,prefix+'.k_norm',inner)
        self.gate=reader.linear(prefix+'.to_gate_logits') if prefix+'.to_gate_logits.weight' in reader.keys else None
        if self.gate is not None and (self.gate.out_features!=heads or self.gate.in_features!=self.q.in_features):
            raise ValueError(f'{prefix}: invalid head gate.')

    def forward(self,x,context=None,mask=None,rope=None,key_rope=None,chunk=0,check=lambda:None):
        context=x if context is None else context
        b,n,_=x.shape
        def heads(t): return t.reshape(b,-1,self.heads,self.head_dim).transpose(1,2)
        q=rotate(heads(self.qnorm(self.q(x))),rope)
        k=rotate(heads(self.knorm(self.k(context))),rope if key_rope is None else key_rope)
        v=heads(self.v(context))
        if mask is not None and not hasattr(mask,'for_chunk'):
            if mask.ndim==2: mask=mask[:,None,None,:]
            elif mask.ndim==3: mask=mask[:,None,:,:]
            if mask.ndim!=4 or mask.shape[-1]!=k.shape[-2] or mask.shape[-2] not in (1,n):
                raise ValueError('Invalid LTX attention mask.')
        # Chunk only queries; all keys remain visible. Exact attention, not windowing.
        chunk=n if not chunk else max(1,min(n,int(chunk)))
        result=torch.empty_like(q)
        for start in range(0,n,chunk):
            check()
            stop=min(start+chunk,n)
            bias=(mask.for_chunk(start,stop,x.device,q.dtype) if hasattr(mask,'for_chunk') else (mask if mask is None or mask.shape[-2]==1 else mask[...,start:stop,:]))
            result[:,:,start:stop]=F.scaled_dot_product_attention(q[:,:,start:stop],k,v,attn_mask=bias,dropout_p=0.)
        result=result.transpose(1,2)
        if self.gate is not None: result=result*(2*self.gate(x).sigmoid()).unsqueeze(-1)
        return self.out(result.reshape(b,n,-1))


class FeedForward(nn.Module):
    def __init__(self,reader,prefix):
        super().__init__()
        self.in_proj=reader.linear(prefix+'.net.0.proj');self.out_proj=reader.linear(prefix+'.net.2')
        if self.in_proj.out_features!=self.out_proj.in_features or self.in_proj.in_features!=self.out_proj.out_features:
            raise ValueError(f'{prefix}: inconsistent FFN dimensions.')

    def forward(self,x): return self.out_proj(F.gelu(self.in_proj(x),approximate='tanh'))


@dataclass(frozen=True)
class Stream:
    x: torch.Tensor
    context: torch.Tensor
    modulation: torch.Tensor  # [B,1 or frames or N,6 or 9,D]
    cross_modulation: torch.Tensor # [B,1 or frames or N,4,D]
    cross_gate: torch.Tensor  # [B,1 or N,1,D]
    text_mask: torch.Tensor | None=None
    rope: tuple | None=None
    cross_rope: tuple | None=None
    prompt_modulation: torch.Tensor | None=None # [B,1 or S,2,D]
    self_mask: torch.Tensor | None=None


class AVBlock(nn.Module):
    def __init__(self,reader,prefix,video_heads=32,audio_heads=32):
        super().__init__()
        self.video_self=Attention(reader,prefix+'.attn1',video_heads)
        self.video_text=Attention(reader,prefix+'.attn2',video_heads)
        self.audio_self=Attention(reader,prefix+'.audio_attn1',audio_heads)
        self.audio_text=Attention(reader,prefix+'.audio_attn2',audio_heads)
        self.a2v=Attention(reader,prefix+'.audio_to_video_attn',audio_heads)
        self.v2a=Attention(reader,prefix+'.video_to_audio_attn',audio_heads)
        self.video_ff=FeedForward(reader,prefix+'.ff');self.audio_ff=FeedForward(reader,prefix+'.audio_ff')
        self.vdim=self.video_self.q.in_features;self.adim=self.audio_self.q.in_features
        for attr,key,dim in (('vtable','scale_shift_table',self.vdim),('atable','audio_scale_shift_table',self.adim),('vcross','scale_shift_table_a2v_ca_video',self.vdim),('across','scale_shift_table_a2v_ca_audio',self.adim)):
            w=reader.get(prefix+'.'+key)
            if w.ndim!=2 or w.shape[1]!=dim or not w.is_floating_point(): raise ValueError(f'{key}: invalid modulation table.')
            self.register_buffer(attr,w)
        if self.vtable.shape[0] not in (6,9) or self.vtable.shape[0]!=self.atable.shape[0] or self.vcross.shape[0]!=5 or self.across.shape[0]!=5:
            raise ValueError('Unsupported LTX AdaLN table layout.')
        for attr,key,dim in (('vprompt','prompt_scale_shift_table',self.video_text.k.in_features),('aprompt','audio_prompt_scale_shift_table',self.audio_text.k.in_features)):
            w=reader.get(prefix+'.'+key,(2,dim)) if self.vtable.shape[0]==9 else None
            self.register_buffer(attr,w)
        reader.strict(prefix+'.')

    @staticmethod
    def _values(table,mod):
        if mod.ndim!=4 or tuple(mod.shape[-2:])!=tuple(table.shape): raise ValueError('LTX modulation shape mismatch.')
        return (mod+table[None,None].to(mod)).unbind(-2)

    @staticmethod
    def _affine(x,scale,shift): return token_affine(rms(x),scale,shift)

    def _local(self,s,table,prompt,self_attn,text_attn,chunk,check):
        m=self._values(table,s.modulation)
        x=s.x+token_scale(self_attn(self._affine(s.x,m[1],m[0]),mask=s.self_mask,rope=s.rope,chunk=chunk,check=check),m[2])
        if prompt is None: return x+text_attn(rms(x),s.context,mask=s.text_mask,chunk=chunk,check=check),m
        p=prompt[None,None].to(s.context)
        if s.prompt_modulation is not None: p=p+s.prompt_modulation
        shift,scale=p.unbind(-2)
        context=s.context*(1+scale)+shift
        return x+token_scale(text_attn(self._affine(x,m[7],m[6]),context,mask=s.text_mask,chunk=chunk,check=check),m[8]),m

    def forward(self,video,audio,*,chunk=0,check=lambda:None):
        v,vm=self._local(video,self.vtable,self.vprompt,self.video_self,self.video_text,chunk,check)
        a,am=self._local(audio,self.atable,self.aprompt,self.audio_self,self.audio_text,chunk,check)
        vc=self._values(self.vcross[:4],video.cross_modulation);ac=self._values(self.across[:4],audio.cross_modulation)
        vg=self._values(self.vcross[4:],video.cross_gate)[0];ag=self._values(self.across[4:],audio.cross_gate)[0]
        # Both directions consume the same pre-cross-attention snapshot.
        vdelta=self.a2v(self._affine(v,vc[0],vc[1]),self._affine(a,ac[0],ac[1]),rope=video.cross_rope,key_rope=audio.cross_rope,chunk=chunk,check=check)*vg
        adelta=self.v2a(self._affine(a,ac[2],ac[3]),self._affine(v,vc[2],vc[3]),rope=audio.cross_rope,key_rope=video.cross_rope,chunk=chunk,check=check)*ag
        v=v+vdelta;a=a+adelta
        return v+token_scale(self.video_ff(self._affine(v,vm[4],vm[3])),vm[5]),a+token_scale(self.audio_ff(self._affine(a,am[4],am[3])),am[5])


def load_block(ck,prefix,index):
    from .weights import Reader,json_metadata
    cfg=json_metadata(ck,'config').get('transformer',{})
    if cfg.get('rope_type','split')!='split': raise ValueError('Only split RoPE is implemented in this block.')
    if cfg.get('norm_eps',1e-6)!=1e-6: raise ValueError('Unsupported transformer norm epsilon.')
    return AVBlock(Reader(ck),prefix+f'transformer_blocks.{index}',cfg.get('num_attention_heads',32),cfg.get('audio_num_attention_heads',32)).eval()
