"""Text-only Qwen3-VL tower for the 13 raw, post-block Ideogram feature taps.
The vision tower, autoregressive generation and Magic Prompt are separate work.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from .geometry import TAPS,MAX_TEXT,text_features
from .weights import load_module

@dataclass(frozen=True)
class TextConfig:
    width:int=4096
    layers:int=36
    heads:int=32
    kv_heads:int=8
    head:int=128
    intermediate:int=12288
    vocab:int=151936
    theta:float=5000000.

class TextAttention(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c
        self.q_proj=nn.Linear(c.width,c.heads*c.head,bias=False)
        self.k_proj=nn.Linear(c.width,c.kv_heads*c.head,bias=False)
        self.v_proj=nn.Linear(c.width,c.kv_heads*c.head,bias=False)
        self.o_proj=nn.Linear(c.heads*c.head,c.width,bias=False)
        self.q_norm=nn.RMSNorm(c.head,eps=1e-6);self.k_norm=nn.RMSNorm(c.head,eps=1e-6)
    def forward(self,x,rope,cache=None):
        b,n,_=x.shape;c=self.c
        if hasattr(self,'qkv_proj'):
            q,k,v=self.qkv_proj(x).split((c.heads*c.head,c.kv_heads*c.head,c.kv_heads*c.head),dim=-1)
            q=self.q_norm(q.reshape(b,n,c.heads,c.head)).transpose(1,2)
            k=self.k_norm(k.reshape(b,n,c.kv_heads,c.head)).transpose(1,2)
            v=v.reshape(b,n,c.kv_heads,c.head).transpose(1,2)
        else:
            q=self.q_norm(self.q_proj(x).reshape(b,n,c.heads,c.head)).transpose(1,2)
            k=self.k_norm(self.k_proj(x).reshape(b,n,c.kv_heads,c.head)).transpose(1,2)
            v=self.v_proj(x).reshape(b,n,c.kv_heads,c.head).transpose(1,2)
        cos,sin=rope
        def apply(a):
            lo,hi=a.chunk(2,-1)
            return a*cos+torch.cat((-hi,lo),-1)*sin
        q,k=apply(q),apply(k)
        # Explicit GQA expansion: compatible with CPU and older SDPA backends.
        repeat=c.heads//c.kv_heads
        if cache is None:
            y=F.scaled_dot_product_attention(q,k.repeat_interleave(repeat,dim=1),v.repeat_interleave(repeat,dim=1),is_causal=True)
        elif getattr(cache,'graph_inputs',None) is not None:
            # Static tensor addresses and shapes for captured one-token decode.
            index,allowed=cache.graph_inputs
            k,v=cache.graph_append(k,v,index)
            flash=getattr(cache,'flash_decode',None)
            if flash is not None and q.dtype==torch.bfloat16:
                # Actual length is a device tensor, including the just-written token.
                # The cache is already stored as contiguous B,S,H,D underneath.
                y=flash(q.transpose(1,2).contiguous(),k.transpose(1,2),v.transpose(1,2),
                        (index+1).to(torch.int32)).transpose(1,2)
                verify_length=getattr(cache,'graph_verify_length',None)
                if verify_length is not None:
                    from .magic_cuda_graph import check_flash_attention
                    cache.graph_attention_error=check_flash_attention(y,q,k,v,verify_length)
            else:
                gqa=q.is_cuda and repeat>1
                if not gqa:
                    k=k.repeat_interleave(repeat,dim=1);v=v.repeat_interleave(repeat,dim=1)
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,enable_gqa=gqa)
        else:
            offset,k,v=cache.append(k,v)
            # CUDA SDPA supports native grouped-query attention. Avoid growing
            # copies of the entire K/V history (fourfold for Qwen3-VL-8B).
            # Keep the CPU fallback and leave the validated non-cache T2I path unchanged.
            gqa=q.is_cuda and repeat>1
            if not gqa:
                k=k.repeat_interleave(repeat,dim=1);v=v.repeat_interleave(repeat,dim=1)
            if offset==0:
                y=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=gqa)
            elif n==1:
                y=F.scaled_dot_product_attention(q,k,v,enable_gqa=gqa)
            else:
                allowed=torch.arange(k.shape[-2],device=x.device)[None,:]<=offset+torch.arange(n,device=x.device)[:,None]
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,enable_gqa=gqa)
        return self.o_proj(y.transpose(1,2).reshape(b,n,-1))

class MLP(nn.Module):
    def __init__(self,c):
        super().__init__();self.gate_proj=nn.Linear(c.width,c.intermediate,bias=False);self.up_proj=nn.Linear(c.width,c.intermediate,bias=False);self.down_proj=nn.Linear(c.intermediate,c.width,bias=False)
    def forward(self,x):
        if not hasattr(self,'gate_up_proj'):return self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))
        pair=self.gate_up_proj(x)
        if getattr(self,'_magic_fused_swiglu',False):
            return self.down_proj(pair,input_act='swiglu')
        gate,up=pair.chunk(2,dim=-1)
        return self.down_proj(F.silu(gate)*up)

class TextBlock(nn.Module):
    def __init__(self,c):
        super().__init__();self.input_layernorm=nn.RMSNorm(c.width,eps=1e-6);self.post_attention_layernorm=nn.RMSNorm(c.width,eps=1e-6);self.self_attn=TextAttention(c);self.mlp=MLP(c)
    def forward(self,x,rope,cache=None):
        x=x+self.self_attn(self.input_layernorm(x),rope,cache)
        return x+self.mlp(self.post_attention_layernorm(x))

class TextTower(nn.Module):
    def __init__(self,c=TextConfig()):
        super().__init__();self.config=c
        if c.heads%c.kv_heads or c.head%2:raise ValueError('Invalid Qwen text configuration.')
        self.embed_tokens=nn.Embedding(c.vocab,c.width);self.layers=nn.ModuleList(TextBlock(c) for _ in range(c.layers));self.norm=nn.RMSNorm(c.width,eps=1e-6)
    def forward(self,ids,check=lambda:None,*,taps=TAPS):
        if ids.ndim!=2 or ids.shape[0]!=1 or not 1<=ids.shape[1]<=MAX_TEXT or not taps or tuple(sorted(set(taps)))!=tuple(taps) or taps[-1]>=len(self.layers):raise ValueError('Invalid Qwen token sequence or tap indices.')
        x=self.embed_tokens(ids);c=self.config
        # All three MRoPE axes are equal for text-only inputs.
        freq=torch.exp(-math.log(c.theta)*torch.arange(c.head//2,device=ids.device,dtype=torch.float32)*2/c.head)
        a=torch.arange(ids.shape[1],device=ids.device,dtype=torch.float32)[:,None]*freq
        a=torch.cat((a,a),-1);rope=(a.cos().to(x.dtype)[None,None],a.sin().to(x.dtype)[None,None])
        captured=[]
        for i,layer in enumerate(self.layers):
            check();x=layer(x,rope)
            if i in taps:captured.append(x.cpu())
            if i==taps[-1]:break
        # No final RMSNorm: Ideogram taps raw block outputs.
        return torch.stack(captured,-1).flatten(-2)


def text_prefix(ck):
    keys=set(ck.keys())
    for p in ('model.language_model.','language_model.','model.',''):
        if p+'embed_tokens.weight' in keys and p+'layers.35.self_attn.q_proj.weight' in keys:
            if ck.get_slice(p+'embed_tokens.weight').get_shape()==[151936,4096]:return p
    raise ValueError('No matching Qwen3-VL-8B language tower.')


def inspect_text(ck,check=lambda:None):
    p=text_prefix(ck)
    with torch.device('meta'):m=TextTower()
    errors=[]
    for name,value in m.state_dict().items():
        check();k=p+name
        if k not in ck.keys():errors.append('missing '+k)
        elif tuple(ck.get_slice(k).get_shape())!=tuple(value.shape):errors.append('shape mismatch '+k)
    if errors:raise ValueError('Qwen text tower validation failed: '+'; '.join(errors[:12]))
    return p,len(m.state_dict())


def load_text(path,check=lambda:None,dtype=torch.bfloat16):
    with safe_open(str(path),framework='pt',device='cpu') as ck:
        p,_=inspect_text(ck,check)
        with torch.device('meta'):m=TextTower()
        m,_=load_module(ck,m,p,check,dtype)
    return m


def tokenize(prompt,*,references=False,tokenizer=None):
    if tokenizer is None:
        from tokenizers import Tokenizer
        path=Path(__file__).resolve().parents[1]/'assets'/'qwen-image-2.1'/'processor'/'tokenizer.json'
        tokenizer=Tokenizer.from_file(str(path))
    # The exact template used by the text-only reference. For reference edits
    # the assistant generation prefix is absent.
    raw='<|im_start|>user\n'+prompt+'<|im_end|>\n'
    if not references:raw+='<|im_start|>assistant\n'
    ids=tokenizer.encode(raw,add_special_tokens=False).ids
    if not 1<=len(ids)<=MAX_TEXT:raise ValueError('Ideogram prompt exceeds the 2048-token conditioning budget.')
    return torch.tensor([ids],dtype=torch.long)
