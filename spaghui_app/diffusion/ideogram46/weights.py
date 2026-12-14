"""Strict header-only recognition and on-demand weight materialization."""
from collections import Counter
import json
from pathlib import Path
import torch
from torch import nn
from safetensors import safe_open
from ..convrot import ConvRotLinear, ConvRotEmbedding, quantization_config
from .transformer import Config, Transformer, Block

PREFIXES=('model.diffusion_model.','diffusion_model.','transformer.','')
FLOATS={'F16','BF16','F32'}


def prefix_for(ck,keys=None):
    keys=set(ck.keys()) if keys is None else keys
    for p in PREFIXES:
        names=('input_proj.weight','ref_latent_proj.weight','llm_cond_proj.weight','layers.0.attention.qkv.weight','final_layer.linear.weight')
        if all(p+n in keys for n in names):
            if ck.get_slice(p+'ref_latent_proj.weight').get_shape()==[4608,512] and ck.get_slice(p+'llm_cond_proj.weight').get_shape()==[4608,53248]:return p
    return None


def schema(config=Config()):
    with torch.device('meta'):m=Transformer(config)
    return {k:tuple(v.shape) for k,v in m.state_dict().items()}


def check_model(ck,prefix,config=Config(),check=lambda:None):
    keys=set(ck.keys());used=set();counts=Counter();errors=[]
    for key,shape in schema(config).items():
        check();full=prefix+key
        if full not in keys:errors.append('missing '+full);continue
        sl=ck.get_slice(full);used.add(full)
        if tuple(sl.get_shape())!=shape:errors.append(f'{full}: expected {shape}, got {sl.get_shape()}');continue
        kind=sl.get_dtype();base=full.removesuffix('.weight');meta=base+'.comfy_quant'
        if key.endswith('.weight') and meta in keys:
            if len(shape)!=2 or kind!='I8':errors.append('invalid packed shape/dtype '+full);continue
            try:
                cfg=quantization_config(ck,base);params=cfg.get('params',{})
                g=cfg.get('convrot_groupsize',params.get('convrot_groupsize',256))
                if cfg.get('format')!='int8_tensorwise' or not cfg.get('convrot',params.get('convrot',False)) or cfg.get('full_precision_matrix_mult',params.get('full_precision_matrix_mult',False)) or type(g)!=int or g<4 or g&(g-1) or (g.bit_length()-1)%2 or shape[1]%g:raise ValueError('unsupported quantization')
                sc=base+'.weight_scale';s=ck.get_slice(sc)
                if s.get_dtype()!='F32' or s.get_shape() not in ([shape[0]],[shape[0],1]):raise ValueError('invalid per-row scale')
                used.update((meta,sc));counts['INT8 ConvRot']+=1
            except (ValueError,TypeError,KeyError,AttributeError) as e:errors.append(f'{full}: {e}')
        elif kind not in FLOATS:errors.append(f'{full}: unexpected dtype {kind}')
        else:counts[kind]+=1
    # ComfyAttention serializes its preferred attention implementation as a
    # uint8 JSON tensor. It is not a learned projection or quantization scale.
    # Native SDPA does not use this backend preference. Only recognize the
    # exact metadata slot of each existing transformer block; all other extra
    # tensors (including unknown parameters in attention) remain errors.
    for i in range(config.layers):
        key=prefix+f'layers.{i}.attention.comfy_attention.config'
        if key not in keys:continue
        check();used.add(key)
        sl=ck.get_slice(key);shape=sl.get_shape()
        if sl.get_dtype()!='U8' or len(shape)!=1 or not 0<shape[0]<=65536:
            errors.append('invalid attention configuration tensor '+key);continue
        try:
            value=json.loads(bytes(ck.get_tensor(key).tolist()))
            configs=value if isinstance(value,list) else [value]
            if not all(isinstance(item,dict) for item in configs):
                raise ValueError('expected JSON object or list of objects')
        except (ValueError,TypeError) as e:
            errors.append(f'{key}: {e}')
    extra=sorted(k for k in keys-used if k.startswith(prefix))
    # Comfy metadata marker is not a model weight.
    extra=[k for k in extra if k not in (prefix+'__metadata__',prefix+'scaled_fp8','__metadata__')]
    if errors or extra:raise ValueError(f'Ideogram checkpoint validation failed ({len(errors)} mismatches, {len(extra)} extra): '+ '; '.join((errors+['unexpected '+k for k in extra])[:12]))
    return dict(counts)


def load_module(ck,model,prefix='',check=lambda:None,dtype=torch.bfloat16):
    """Assign CPU tensors into a meta skeleton. Quantized matrices stay packed."""
    keys=set(ck.keys());used=set()
    for name,m in list(model.named_modules()):
        check()
        base=prefix+name if name else prefix.rstrip('.')
        if isinstance(m,(nn.Linear,nn.Embedding)) and base+'.comfy_quant' in keys:
            q=(ConvRotEmbedding if isinstance(m,nn.Embedding) else ConvRotLinear).from_checkpoint(ck,base)
            if (q.out_features,q.in_features)!=tuple(m.weight.shape) or (q.bias is None)!=(getattr(m,'bias',None) is None):raise ValueError(f'Wrong packed projection {base}')
            if not torch.isfinite(q.scale).all() or not (q.scale>0).all():raise ValueError(f'Invalid quantization scale {base}')
            model.set_submodule(name,q);used.update((base+'.weight',base+'.weight_scale',base+'.comfy_quant'))
            if q.bias is not None:used.add(base+'.bias')
    for name,m in model.named_modules():
        for k,t in list(m._parameters.items()):
            if t is None:continue
            check();full=prefix+(name+'.' if name else '')+k
            v=ck.get_tensor(full)
            if tuple(v.shape)!=tuple(t.shape) or not v.is_floating_point():raise ValueError(f'Wrong shape/dtype {full}')
            m._parameters[k]=nn.Parameter(v.to(dtype=dtype),requires_grad=False);used.add(full)
    if any(t.is_meta for t in (*model.parameters(),*model.buffers())):raise ValueError('Unmaterialized model parameter.')
    return model.eval(),used


def load_block(path,index,check=lambda:None,dtype=torch.bfloat16):
    c=Config()
    if type(index) is not int or not 0<=index<c.layers:raise ValueError('Block index must be 0–33.')
    with safe_open(str(path),framework='pt',device='cpu') as ck:
        p=prefix_for(ck)
        if p is None:raise ValueError('Not a recognized Ideogram 4.6 Dev Transformer.')
        with torch.device('meta'):m=Block(c)
        m,_=load_module(ck,m,p+f'layers.{index}.',check,dtype)
    return m


def load_transformer(path,check=lambda:None,dtype=torch.bfloat16):
    with safe_open(str(path),framework='pt',device='cpu') as ck:
        p=prefix_for(ck)
        if p is None:raise ValueError('Not an Ideogram 4.6 Dev checkpoint.')
        check_model(ck,p,check=check)
        with torch.device('meta'):m=Transformer()
        m,_=load_module(ck,m,p,check,dtype)
    return m


def inspect(path,role,check=lambda:None):
    path=Path(path)
    with safe_open(str(path),framework='pt',device='cpu') as ck:
        keys=set(ck.keys());counts=Counter(ck.get_slice(k).get_dtype() for k in keys)
        info={'file':path.name,'bytes':path.stat().st_size,'role':role,'tensors':len(keys),'dtypes':dict(counts)}
        if role=='dit':
            p=prefix_for(ck,keys)
            if p is None:raise ValueError('Transformer does not match Ideogram 4.6 Dev structural signature.')
            info.update(prefix=p,projections=check_model(ck,p,check=check),validation='all required tensor shapes and supported quantization metadata')
        elif role=='text':
            from .text_encoder import inspect_text
            p,count=inspect_text(ck,check)
            info.update(prefix=p,language_tensors=count,vision_weights=any('visual.' in k or 'vision_model.' in k for k in keys),lm_head=any(k in keys for k in ('lm_head.weight','model.lm_head.weight','language_model.lm_head.weight','model.language_model.lm_head.weight')),validation='language tensor shapes; vision and LM head presence only (Magic Prompt validates weights when loaded)')
        elif role=='vae':
            from ..flux2_vae.weights import inspect_vae
            counts,mapping=inspect_vae(ck,check)
            info.update(native_tensors=counts,latent_stats=sorted(k for k in mapping if 'running_mean' in k or 'running_var' in k),validation='encoder and decoder tensor shapes; Ideogram uses separately published latent statistics')
        else:raise ValueError('Unknown component role.')
    return info
