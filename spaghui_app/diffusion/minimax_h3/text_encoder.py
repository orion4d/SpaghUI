"""Native Qwen3-VL language tower for H3 conditioning.

The 50th decoder layer's residual stream is the output, not the final norm.
Vision and DeepStack conditioning are handled by vision.py and multimodal.py.
Architecture parameters: Qwen/Qwen3-VL-32B-Instruct config.json (Apache-2.0).
"""
from dataclasses import dataclass
from functools import lru_cache
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..convrot import ConvRotEmbedding
from .checkpoint import quant_config
from .layers import load_projection


@dataclass(frozen=True)
class TextSpec:
    width: int = 5120
    heads: int = 64
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 25600
    layers: int = 50
    vocab: int = 151936
    theta: float = 5000000.
    eps: float = 1e-6


H3_TEXT = TextSpec()
EXTRA_TOKENS = ('<d>', '</d>', '<|cutoff|>', '<|lyrics_start|>', '<|lyrics_end|>',
                '<|caption_start|>', '<|caption_end|>')


@lru_cache(maxsize=1)
def _tokenizer(path, mtime_ns, size):
    # Keep one validated vocabulary, never prompts or conditioning tensors.
    from tokenizers import Tokenizer, AddedToken
    tok = Tokenizer.from_file(str(path))
    tok.add_special_tokens([AddedToken(s, normalized=False, special=True) for s in EXTRA_TOKENS])
    if any(tok.token_to_id(s) != 151669+i for i,s in enumerate(EXTRA_TOKENS)):
        raise ValueError('H3 tokenizer special token IDs differ from the expected vocabulary.')
    return tok


def tokenize_prompt(prompt, tokenizer_path=None):
    if tokenizer_path is None:
        tokenizer_path = Path(__file__).resolve().parents[1] / 'assets/qwen-image-2.1/processor/tokenizer.json'
    path = Path(tokenizer_path).resolve()
    stat = path.stat()
    tok = _tokenizer(path, stat.st_mtime_ns, stat.st_size)
    ids = tok.encode(prompt, add_special_tokens=False).ids or [151643]
    if len(ids) > 4096:
        raise ValueError('H3 text-only conditioning limits prompts to 4096 tokens.')
    if any(i in (151652,151653,151654,151655,151656) for i in ids):
        raise ValueError('Vision tokens require the multimodal H3 encoder.')
    return ids


def text_prefix(keys):
    keys = set(keys)
    found = [p for p in ('model.language_model.', 'model.', 'language_model.', '')
             if p+'embed_tokens.weight' in keys and p+'layers.0.self_attn.q_proj.weight' in keys]
    if len(found) != 1:
        raise ValueError('Missing or ambiguous Qwen language tower prefix.')
    return found[0]


def projection(checkpoint, key, dtype):
    if key+'.comfy_quant' in checkpoint.keys():
        cfg=quant_config(checkpoint,key+'.comfy_quant')
        if cfg['format']=='nvfp4':
            from .nvfp4 import H3NVFP4Linear
            return H3NVFP4Linear.from_checkpoint(checkpoint,key)
        if cfg['format']=='convrot_w4a4':
            from .w4a4 import ConvRotW4A4Linear
            return ConvRotW4A4Linear.from_checkpoint(checkpoint,key)
    return load_projection(checkpoint,key,'cpu',dtype)


class RowScaledEmbedding(nn.Module):
    def __init__(self, weight, scale, dtype):
        super().__init__()
        if weight.ndim!=2 or scale.dtype!=torch.float32 or scale.numel() not in (1,weight.shape[0]):
            raise ValueError('Unexpected scaled embedding layout.')
        self.register_buffer('weight',weight)
        self.register_buffer('scale',scale.reshape(-1,1))
        self.compute_dtype=dtype

    def forward(self, ids):
        # Select rows before decoding them, not the whole vocabulary.
        weight=self.weight
        # Index the byte representation for FP8, whose gather support varies.
        if weight.dtype in (torch.float8_e4m3fn,torch.float8_e5m2):
            rows=weight.view(torch.uint8).index_select(0,ids.reshape(-1)).view(weight.dtype).float()
        else:
            rows=weight.index_select(0,ids.reshape(-1)).float()
        scale=self.scale if self.scale.shape[0]==1 else self.scale.index_select(0,ids.reshape(-1))
        return (rows*scale).to(self.compute_dtype).reshape(*ids.shape,-1)


def load_embedding(checkpoint, name, spec, dtype):
    key=name+'.weight'; qkey=name+'.comfy_quant'
    if tuple(checkpoint.get_slice(key).get_shape())!=(spec.vocab,spec.width):
        raise ValueError('Unsupported embedding shape or packing: '+key)
    if qkey in checkpoint.keys():
        cfg=quant_config(checkpoint,qkey); kind=cfg['format']; params=cfg.get('params',{})
        if kind=='int8_tensorwise' and cfg.get('convrot',params.get('convrot',False)):
            return ConvRotEmbedding.from_checkpoint(checkpoint,name)
        expected={'int8_tensorwise':torch.int8,'float8_e4m3fn':torch.float8_e4m3fn,
                  'float8_e5m2':torch.float8_e5m2}.get(kind)
        if expected is None:
            raise ValueError('Unsupported H3 embedding quantization: '+kind)
        weight=checkpoint.get_tensor(key)
        if weight.dtype!=expected:
            raise ValueError('Invalid quantized embedding dtype.')
        return RowScaledEmbedding(weight,checkpoint.get_tensor(name+'.weight_scale'),dtype)
    w=checkpoint.get_tensor(key)
    if w.dtype not in (torch.float32,torch.float16,torch.bfloat16):
        raise ValueError('Expected floating-point H3 embedding.')
    module=nn.Embedding(spec.vocab,spec.width,device='meta')
    module.weight=nn.Parameter(w.to(dtype),requires_grad=False)
    return module


def text_rope(length, spec, device):
    # All three mRoPE axes are equal for text-only tokens.
    inv=spec.theta ** (-torch.arange(0,spec.head_dim,2,device=device,dtype=torch.float32)/spec.head_dim)
    angles=torch.arange(length,device=device,dtype=torch.float32)[:,None]*inv[None,:]
    return angles.cos(),angles.sin()


def apply_rope(x, cos, sin):
    a,b=x.chunk(2,dim=-1)
    cos,sin=cos[:,None,:].to(x.dtype),sin[:,None,:].to(x.dtype)
    return torch.cat((a*cos-b*sin,b*cos+a*sin),dim=-1)


class TextLayer(nn.Module):
    def __init__(self,spec,norm1,norm2,qn,kn,q,k,v,o,gate,up,down):
        super().__init__()
        self.spec=spec
        self.norm1,self.norm2,self.qn,self.kn=norm1,norm2,qn,kn
        self.q,self.k,self.v,self.o=q,k,v,o
        self.gate,self.up,self.down=gate,up,down

    def forward(self,x,cos,sin):
        n=x.shape[0]; c=self.spec
        y=self.norm1(x)
        q=apply_rope(self.qn(self.q(y).reshape(n,c.heads,c.head_dim)),cos,sin)
        k=apply_rope(self.kn(self.k(y).reshape(n,c.kv_heads,c.head_dim)),cos,sin)
        v=self.v(y).reshape(n,c.kv_heads,c.head_dim)
        q,k,v=(z.transpose(0,1).unsqueeze(0).contiguous() for z in (q,k,v))
        # Explicit repetition is compatible with CPU and all PyTorch SDPA backends.
        ratio=c.heads//c.kv_heads
        k,v=k.repeat_interleave(ratio,dim=1),v.repeat_interleave(ratio,dim=1)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        x=x+self.o(y[0].transpose(0,1).reshape(n,-1))
        y=self.norm2(x)
        return x+self.down(F.silu(self.gate(y))*self.up(y))


class H3TextTower(nn.Module):
    def __init__(self,spec,embedding,layers,dtype):
        super().__init__()
        self.spec,self.compute_dtype=spec,dtype
        self.embedding=embedding
        self.layers=nn.ModuleList(layers)
        if len(layers)!=spec.layers:
            raise ValueError('Incomplete H3 language tower.')

    def forward(self,ids,*,check=lambda:None,progress=lambda i,n:None):
        if ids.ndim!=1 or ids.dtype!=torch.long or not 1<=ids.numel()<=4096:
            raise ValueError('Expected a nonempty one-dimensional token ID sequence.')
        if bool(((ids<0)|(ids>=self.spec.vocab)).any()):
            raise ValueError('H3 token outside vocabulary.')
        check(); x=self.embedding(ids).to(self.compute_dtype)
        cos,sin=text_rope(len(ids),self.spec,ids.device)
        for i,layer in enumerate(self.layers):
            check(); x=layer(x,cos,sin); progress(i+1,len(self.layers))
        return x  # Intentionally unnormalized.


class _TextReader:
    """Index the open checkpoint once. Only small quantization records are reused."""
    def __init__(self, source):
        self.source = source
        self._read = source.get_tensor
        # Opt in only for this tower. Leave safe_open and all other models alone.
        open_private = getattr(source, 'private_weight_reader', None)
        if open_private is not None:
            mapped_read = open_private()
            if mapped_read is not None:
                self._read = mapped_read
        self.names = frozenset(source.keys())
        self.metadata_tensors = {}

    def keys(self):
        return self.names

    def get_slice(self, name):
        return self.source.get_slice(name)

    def get_tensor(self, name):
        if name in self.metadata_tensors:
            return self.metadata_tensors[name]
        value = self._read(name)
        if name.endswith('.comfy_quant') and value.numel() <= 4096:
            self.metadata_tensors[name] = value
        return value


def load_text_tower(checkpoint,*,spec=H3_TEXT,dtype=torch.bfloat16,check=lambda:None,progress=lambda i,n:None):
    if spec.heads%spec.kv_heads or spec.head_dim%2:
        raise ValueError('Invalid Qwen attention dimensions.')
    checkpoint = _TextReader(checkpoint)
    prefix=text_prefix(checkpoint.keys())
    indices={int(m.group(1)) for k in checkpoint.keys() if (m:=re.match(re.escape(prefix)+r'layers\.(\d+)\.',k))}
    if not set(range(spec.layers)).issubset(indices):
        raise ValueError('Missing Qwen decoder layers.')
    def norm(key,width):
        w=checkpoint.get_tensor(key+'.weight')
        if w.shape!=(width,) or not w.is_floating_point():
            raise ValueError('Invalid Qwen norm: '+key)
        m=nn.RMSNorm(width,eps=spec.eps,device='meta')
        m.weight=nn.Parameter(w.to(dtype),requires_grad=False)
        return m
    def linear(key,ins,outs):
        m=projection(checkpoint,key,dtype)
        if (m.in_features,m.out_features)!=(ins,outs):
            raise ValueError('Invalid Qwen projection: '+key)
        return m
    emb=load_embedding(checkpoint,prefix+'embed_tokens',spec,dtype)
    layers=[]; h=spec.width; q=spec.heads*spec.head_dim; k=spec.kv_heads*spec.head_dim; f=spec.intermediate
    for i in range(spec.layers):
        check(); p=prefix+f'layers.{i}.'; a=p+'self_attn.'; m=p+'mlp.'
        layers.append(TextLayer(spec,norm(p+'input_layernorm',h),norm(p+'post_attention_layernorm',h),
            norm(a+'q_norm',spec.head_dim),norm(a+'k_norm',spec.head_dim),
            linear(a+'q_proj',h,q),linear(a+'k_proj',h,k),linear(a+'v_proj',h,k),linear(a+'o_proj',q,h),
            linear(m+'gate_proj',h,f),linear(m+'up_proj',h,f),linear(m+'down_proj',f,h)))
        progress(i+1,spec.layers)
    return H3TextTower(spec,emb,layers,dtype).eval().requires_grad_(False)
