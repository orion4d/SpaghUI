"""Native model-only LoRA residuals, including split Q/K/V trainer layouts.

Reuse SpaghUI's projection, scaling and mounting primitives. Map only known
Ideogram projections; preserve packed base weights and validate overlapping
adapter targets before publishing hooks.
"""
from collections import defaultdict
from contextlib import contextmanager
from math import isfinite
import json
from ..lora import (projections, mount_loras, PAIR_SUFFIX, DOWN_SUFFIXES,
                    target_name, TEXT_PREFIXES, add_residuals, scaling, Patch, Projection)
from safetensors import safe_open

TOKEN_CHUNK=256


def chunked(factors):
    apply=add_residuals(factors)
    def hook(module,args,kwargs,output):
        x=args[0]
        if x.ndim<2 or x.shape[-2]<=TOKEN_CHUNK:return apply(module,args,kwargs,output)
        for start in range(0,x.shape[-2],TOKEN_CHUNK):
            end=start+TOKEN_CHUNK
            apply(module,(x[...,start:end,:],*args[1:]),kwargs,output[...,start:end,:])
        return output
    return hook


def dit_targets(model):
    targets=projections(model)
    # The published Diffusers checkpoint layout stores separate Q, K, V
    # projections. Their output rows are contiguous in the native fused QKV.
    for name,p in tuple(targets.items()):
        if name.startswith('layers.') and name.endswith('.attention.qkv'):
            if p.width%3:raise ValueError('Invalid native QKV projection.')
            root=name.removesuffix('qkv');w=p.width//3
            for i,part in enumerate(('to_q','to_k','to_v')):
                targets[root+part]=Projection(p.module,i*w,w)
        elif name.startswith('layers.') and name.endswith('.attention.o'):
            targets[name.removesuffix('o')+'to_out.0']=p
    for name,p in tuple(targets.items()):
        if name.startswith(('lora_unet_','lora_transformer_')):continue
        for prefix in ('lora_unet_','lora_transformer_'):
            alias=prefix+name.replace('.','_')
            prev=targets.get(alias)
            if prev is not None and (prev.module is not p.module or prev.offset!=p.offset or prev.width!=p.width):
                raise ValueError('Ambiguous Ideogram LoRA alias: '+alias)
            targets[alias]=p
    return targets


def plan_dit_loras(model,adapters,check):
    targets=dit_targets(model);plans=[];bytes_=scratch=0
    for adapter in adapters:
        check()
        if not isfinite(adapter.strength):raise ValueError('Nonfinite LoRA strength.')
        if not adapter.strength:continue
        stamp=adapter.path.stat()
        if (stamp.st_mtime_ns,stamp.st_ctime_ns,stamp.st_size)!=adapter.signature:
            raise ValueError('LoRA changed during this run. Run the workflow again.')
        with safe_open(str(adapter.path),framework='pt',device='cpu') as ck:
            keys=set(ck.keys());metadata=ck.metadata() or {};info=json.loads(metadata.get('lora_adapter_metadata','{}'))
            if not isinstance(info,dict) or not isinstance(info.get('transformer.alpha_pattern',{}),dict) or any(v for k,v in info.items() if k.endswith(('use_dora','fan_in_fan_out','lora_bias'))):
                raise ValueError('Unsupported Ideogram LoRA metadata.')
            # Accept standard unscoped PEFT scaling metadata as well as the
            # existing SpaghUI transformer-scoped representation.
            for k in ('lora_alpha','alpha_pattern','use_rslora'):
                if k in info:
                    scoped='transformer.'+k
                    if scoped in info and info[scoped]!=info[k]:raise ValueError('Conflicting Ideogram LoRA metadata: '+k)
                    info[scoped]=info[k]
            if not isinstance(info.get('transformer.alpha_pattern',{}),dict):raise ValueError('Invalid LoRA alpha pattern.')
            pairs=defaultdict(dict)
            for k in sorted(keys):
                check()
                if k.endswith('.alpha'):continue
                match=PAIR_SUFFIX.fullmatch(k)
                if not match or target_name(k).startswith(TEXT_PREFIXES):raise ValueError(f'Unsupported model-only adapter tensor {k}')
                name,suffix=match.groups();side='down' if suffix in DOWN_SUFFIXES else 'up'
                if side in pairs[name]:raise ValueError('Duplicate adapter factor: '+k)
                pairs[name][side]=k
            if not pairs:raise ValueError('No compatible Ideogram LoRA projections.')
            if any(k.removesuffix('.alpha') not in pairs for k in keys if k.endswith('.alpha')):
                raise ValueError('LoRA contains an alpha without matching factors.')
            used=defaultdict(list);patches=[]
            for name,pair in pairs.items():
                key=target_name(name)
                target=targets.get(key)
                if target is None and key.startswith("model."):target=targets.get(key.removeprefix("model."))
                if target is None or set(pair)!={'down','up'}:raise ValueError('Incompatible or incomplete model projection · '+name)
                start,end=target.offset,target.offset+target.width
                if any(start<b and a<end for a,b in used[id(target.module)]):raise ValueError('Overlapping Ideogram LoRA projections · '+name)
                used[id(target.module)].append((start,end))
                a,b=(ck.get_slice(pair[k]) for k in ('down','up'));sa,sb=a.get_shape(),b.get_shape()
                if len(sa)!=2 or sa[0]<1 or sa[1]!=target.module.in_features or sb!=[target.width,sa[0]] or any(t.get_dtype() not in ('F16','BF16','F32','F64') for t in (a,b)):
                    raise ValueError('LoRA dimensions or dtype do not match · '+name)
                rank=sa[0];scale=scaling(ck,keys,name,rank,info,metadata)*adapter.strength
                if not isfinite(scale):raise ValueError('Nonfinite LoRA scale · '+name)
                patches.append(Patch(target,pair['down'],pair['up'],scale))
                bytes_+=2*rank*(sa[1]+target.width);scratch=max(scratch,rank+sa[1]+target.width)
            plans.append((adapter,patches))
    return plans,bytes_,scratch


@contextmanager
def mounted(model,adapters,check=lambda:None):
    adapters=tuple(a for a in adapters if a.strength!=0)
    if not adapters:yield (0,0);return
    plans,bytes_,scratch=plan_dit_loras(model,adapters,check)
    if any(hasattr(m,'_spagh_lora') for m in model.modules()):raise ValueError('LoRA already mounted.')
    hooks=[]
    try:
        hooks=mount_loras(plans,'cpu',check)
        factors=defaultdict(list)
        from studio_log import log
        for adapter,patches in plans:
            for patch in patches:factors[patch.target.module].append((patch.target.offset,patch.scale))
            log.info('Ideogram 4.6 · LoRA %s · %d projections · strength %g',adapter.path.name,len(patches),adapter.strength)
        for hook in hooks:hook.remove()
        hooks=[]
        for module,items in factors.items():hooks.append(module.register_forward_hook(chunked(items),with_kwargs=True))
        yield bytes_,scratch
    finally:
        for hook in hooks:hook.remove()
        for m in list(model.modules()):
            if hasattr(m,'_spagh_lora'):del m._spagh_lora
