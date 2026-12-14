"""Native text-only Gemma4 Unified encoder and LTX dual projections."""
import json
from math import sqrt


def tokenizer_from_checkpoint(ck):
    import torch
    from tokenizers import Tokenizer
    raw=ck.get_tensor('tokenizer_json')
    if raw.ndim!=1 or raw.dtype!=torch.uint8 or not 0<raw.numel()<=64*1024*1024:
        raise ValueError('Invalid embedded Gemma4 tokenizer bytes.')
    content=raw.contiguous().numpy().tobytes().decode('utf-8')
    json.loads(content)
    return Tokenizer.from_str(content)


def normalize_hidden(states,mask):
    import torch
    if not isinstance(states,torch.Tensor):
        states=torch.stack(tuple(states),dim=-1)
    if states.ndim!=4 or tuple(mask.shape)!=tuple(states.shape[:2]):
        raise ValueError('Expected Gemma states [B,T,D,L] and token mask [B,T].')
    f=states.float()
    f=f*torch.rsqrt(f.square().mean(dim=2,keepdim=True)+1e-6)
    return f.flatten(2).masked_fill(~mask.bool().unsqueeze(-1),0).to(states.dtype)


def project(states,mask,video_projection,audio_projection):
    source_dim=states.shape[2] if hasattr(states,'shape') else states[0].shape[-1]
    normalized=normalize_hidden(states,mask)
    return tuple(layer(normalized*sqrt(layer.out_features/source_dim)) for layer in (video_projection,audio_projection))

# Text-only Gemma 4 Unified. Architectural parameters are checked against the
# checkpoint; vision/audio input towers are deliberately not part of this encoder.
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .weights import Reader, json_metadata, quant_config
from .model import norm_from, rotate


@dataclass(frozen=True)
class TextConfig:
    width: int = 3840
    layers: int = 48
    heads: int = 16
    local_kv: int = 8
    global_kv: int = 1
    local_dim: int = 256
    global_dim: int = 512
    window: int = 1024
    global_every: int = 6
    local_theta: float = 10000.
    global_theta: float = 1000000.
    global_rotary: float = .25
    intermediate: int = 15360

    @classmethod
    def from_checkpoint(cls, ck):
        config = cls()
        meta = json_metadata(ck,'gemma_config')
        if meta:
            if meta.get('model_type','gemma4_unified') != 'gemma4_unified':
                raise ValueError('Expected Gemma4 Unified text encoder.')
            c=meta.get('text_config',meta)
            fields={'hidden_size':config.width,'num_hidden_layers':config.layers,
                    'num_attention_heads':config.heads,'num_key_value_heads':config.local_kv,
                    'num_global_key_value_heads':config.global_kv,'head_dim':config.local_dim,
                    'global_head_dim':config.global_dim,'intermediate_size':config.intermediate,
                    'sliding_window':config.window,'attention_k_eq_v':True,'num_kv_shared_layers':0,
                    'hidden_size_per_layer_input':0,'rms_norm_eps':1e-6}
            for k,v in fields.items():
                if k in c and c[k]!=v: raise ValueError(f'Unsupported Gemma4 configuration {k}={c[k]!r}; expected {v}.')
            if 'layer_types' in c:
                expected=['full_attention' if (i+1)%config.global_every==0 else 'sliding_attention' for i in range(config.layers)]
                if c['layer_types']!=expected: raise ValueError('Unsupported Gemma4 layer schedule.')
        return config


def tokenize_prompt(tokenizer,prompt,min_length=1024,max_length=131072):
    if not isinstance(prompt,str): raise TypeError('Expected text prompt.')
    # ComfyUI reference uses raw text, one BOS and left padding, no chat template.
    ids=[2]+tokenizer.encode(prompt,add_special_tokens=False).ids
    if len(ids)>max_length: raise ValueError(f'Gemma prompt has {len(ids)} tokens; limit {max_length}.')
    pad=max(0,min_length-len(ids))
    return torch.tensor([[0]*pad+ids],dtype=torch.long),torch.tensor([[False]*pad+[True]*len(ids)])


def text_rope(n,dim,theta,fraction,device,dtype):
    count=int(dim//2*fraction)
    exponent=torch.arange(count,dtype=torch.float32)*(-2./dim)
    frequencies=F.pad(theta**exponent,(0,dim//2-count)).to(device)
    phases=torch.arange(n,device=device,dtype=torch.float32)[:,None]*frequencies
    return phases.cos()[None,None].to(dtype),phases.sin()[None,None].to(dtype)


class TextLayer(nn.Module):
    def __init__(self,r,p,cfg,index):
        super().__init__();self.cfg=cfg
        self.local=(index+1)%cfg.global_every!=0
        self.dim=cfg.local_dim if self.local else cfg.global_dim
        self.kv=cfg.local_kv if self.local else cfg.global_kv
        if cfg.heads%self.kv or self.dim%2: raise ValueError('Invalid Gemma attention geometry.')
        def linear(key,src,dst):
            layer=r.linear(p+key)
            if (layer.in_features,layer.out_features)!=(src,dst): raise ValueError(f'Gemma {p+key}: projection shape mismatch.')
            return layer
        w=cfg.width;inner=cfg.heads*self.dim;kv=self.kv*self.dim
        self.query=linear('self_attn.q_proj',w,inner);self.key=linear('self_attn.k_proj',w,kv)
        self.value=linear('self_attn.v_proj',w,kv) if self.local else None
        self.output=linear('self_attn.o_proj',inner,w)
        self.q_norm=norm_from(r,p+'self_attn.q_norm',self.dim);self.k_norm=norm_from(r,p+'self_attn.k_norm',self.dim)
        self.gate=linear('mlp.gate_proj',w,cfg.intermediate);self.up=linear('mlp.up_proj',w,cfg.intermediate);self.down=linear('mlp.down_proj',cfg.intermediate,w)
        self.norms=nn.ModuleList(norm_from(r,p+k,w) for k in ('input_layernorm','post_attention_layernorm','pre_feedforward_layernorm','post_feedforward_layernorm'))
        scalar=r.get(p+'layer_scalar')
        if scalar.numel()!=1 or not scalar.is_floating_point(): raise ValueError(f'{p}layer_scalar invalid.')
        self.register_buffer('scalar',scalar.reshape(()));r.strict(p)

    def forward(self,x,valid,rope,chunk=128,check=lambda:None):
        b,n,_=x.shape;c=self.cfg;z=self.norms[0](x)
        def split(t,heads):return t.reshape(b,n,heads,self.dim).transpose(1,2)
        q=rotate(self.q_norm(split(self.query(z),c.heads)),rope)
        raw=split(self.key(z),self.kv)
        v=F.rms_norm(raw if self.value is None else split(self.value(z),self.kv),(self.dim,),eps=1e-6)
        k=rotate(self.k_norm(raw),rope)
        if self.kv!=c.heads:
            k=k.repeat_interleave(c.heads//self.kv,dim=1);v=v.repeat_interleave(c.heads//self.kv,dim=1)
        res=torch.empty_like(q);positions=torch.arange(n,device=x.device)
        for start in range(0,n,max(1,chunk)):
            check();stop=min(start+max(1,chunk),n)
            delta=positions[start:stop,None]-positions[None,:]
            allowed=(delta>=0)&(valid[:,None,:])
            if self.local:allowed=allowed&(delta<c.window)
            # Padding queries have no valid keys. Zero output instead of NaNs.
            res[:,:,start:stop]=F.scaled_dot_product_attention(q[:,:,start:stop],k,v,attn_mask=allowed[:,None],scale=1.,dropout_p=0.)
        x=x+self.norms[1](self.output(res.transpose(1,2).reshape(b,n,-1)))
        z=self.norms[2](x);x=x+self.norms[3](self.down(F.gelu(self.gate(z),approximate='tanh')*self.up(z)))
        return x*self.scalar.to(x)


class TextTower(nn.Module):
    def __init__(self,r,p,cfg):
        super().__init__();self.cfg=cfg
        self.layers=nn.ModuleList(TextLayer(r,p+f'layers.{i}.',cfg,i) for i in range(cfg.layers))
        self.final=norm_from(r,p+'norm',cfg.width);r.strict(p+'layers.');r.strict(p+'norm.')

    def forward(self,x,mask,*,chunk=128,check=lambda:None):
        if x.shape[0]!=1 or tuple(mask.shape)!=tuple(x.shape[:2]) or not mask.any():raise ValueError('Gemma requires one nonempty text batch.')
        c=self.cfg;n=x.shape[1]
        local=text_rope(n,c.local_dim,c.local_theta,1.,x.device,x.dtype)
        global_=text_rope(n,c.global_dim,c.global_theta,c.global_rotary,x.device,x.dtype)
        # Store only real tokens, independently normalized for each layer. The
        # projection layout is [hidden channel, layer], not [layer, channel].
        states=[]
        def collect(t):
            t=t[:,mask[0]].float();t=t*torch.rsqrt(t.square().mean(-1,keepdim=True)+1e-6)
            states.append(t.to(x.dtype).cpu())
        for layer in self.layers:
            check();collect(x);x=layer(x,mask,local if layer.local else global_,chunk,check)
        collect(self.final(x));check()
        return torch.stack(states,-1).flatten(2)


def load_embedding(ck,p,cfg):
    from ..convrot import ConvRotEmbedding
    key=p+'embed_tokens';r=Reader(ck)
    if key+'.comfy_quant' in r.keys:
        quant_config(ck,key);m=ConvRotEmbedding.from_checkpoint(ck,key)
    else:
        weight=r.get(key+'.weight');m=nn.Embedding.from_pretrained(weight,freeze=True)
    if m.weight.ndim!=2 or m.weight.shape[1]!=cfg.width:raise ValueError('Invalid Gemma token embedding shape.')
    return m


def load_text_tower(ck,p,cfg=None,check=lambda:None):
    cfg=cfg or TextConfig.from_checkpoint(ck)
    r=Reader(ck);r.check=check
    return TextTower(r,p,cfg).eval().requires_grad_(False)


def load_projection(ck,kind,cfg):
    if kind not in ('video','audio'):raise ValueError('Invalid LTX projection kind.')
    r=Reader(ck);key='text_embedding_projection.'+kind+'_aggregate_embed'
    m=r.linear(key);r.strict(key+'.')
    if m.in_features!=cfg.width*(cfg.layers+1):raise ValueError('Gemma projection requires embedding plus every decoder layer.')
    return m.eval().requires_grad_(False)


@dataclass(frozen=True)
class ProjectedText:
    video: torch.Tensor
    audio: torch.Tensor
    tokens: int
    @property
    def shape(self):
        return self.video.shape

    def __post_init__(self):
        if self.tokens<1 or self.video.ndim!=3 or self.audio.ndim!=3 or self.video.shape[:2]!=(1,self.tokens) or self.audio.shape[:2]!=(1,self.tokens):
            raise ValueError('Invalid LTX dual projection context.')
