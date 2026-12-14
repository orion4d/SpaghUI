"""Optional projection fusion for the temporary Magic Prompt language tower.

Concatenate output rows of compatible linear weights, retaining INT8 ConvRot
packing and per-row scales. Keep the original projection slices for LoRA
mapping. No model-specific changes to the common quantization or VRAM engine.
"""
import torch
from torch import nn
from ..convrot import ConvRotLinear


def compatible(modules):
    first=modules[0]
    if type(first) not in (nn.Linear,ConvRotLinear):return False
    return all(type(m) is type(first) and m.in_features==first.in_features
               and m.weight.dtype==first.weight.dtype and m.weight.device==first.weight.device
               and (m.bias is None)==(first.bias is None)
               and (m.bias is None or m.bias.dtype==first.bias.dtype)
               and (type(m) is not ConvRotLinear or m.group_size==first.group_size)
               and not m._forward_hooks and not m._forward_pre_hooks
               and not hasattr(m,'_spagh_lora') for m in modules)


def fusion_bytes(modules):
    return sum(t.numel()*t.element_size() for m in modules for t in (m.weight,m.bias,getattr(m,'scale',None)) if t is not None)


@torch.inference_mode()
def fuse_linears(modules):
    if not compatible(modules):raise ValueError('Incompatible Magic Prompt projection group.')
    first=modules[0]
    weight=torch.cat([m.weight for m in modules],dim=0)
    bias=None if first.bias is None else torch.cat([m.bias for m in modules],dim=0)
    if type(first) is ConvRotLinear:
        return ConvRotLinear(weight,torch.cat([m.scale for m in modules],dim=0),bias,first.group_size)
    with torch.device('meta'):
        fused=nn.Linear(first.in_features,weight.shape[0],bias=bias is not None,dtype=weight.dtype)
    fused.weight=nn.Parameter(weight,requires_grad=False)
    if bias is not None:fused.bias=nn.Parameter(bias,requires_grad=False)
    return fused.eval()


def fuse_magic_tower(tower,check=lambda:None,reserve=lambda n:None):
    """Fuse groups one at a time before LoRA mounting and DynamicVRAM setup.

    Return logical aliases as plain data (no duplicate module ownership).
    If a group has incompatible storage or lacks RAM, keep its original path.
    Cancellation and actual allocation errors are not silently ignored.
    """
    if hasattr(tower,'_magic_fused_aliases'):raise ValueError('Magic Prompt tower has already been prepared.')
    aliases={};groups=0;skipped=0
    for i,layer in enumerate(tower.layers):
        for parent,root,names,destination in (
            (layer.self_attn,f'layers.{i}.self_attn',('q_proj','k_proj','v_proj'),'qkv_proj'),
            (layer.mlp,f'layers.{i}.mlp',('gate_proj','up_proj'),'gate_up_proj')):
            check();modules=[getattr(parent,n) for n in names]
            if not compatible(modules):skipped+=1;continue
            try:reserve(fusion_bytes(modules))
            except ValueError:skipped+=1;continue
            fused=fuse_linears(modules);offset=0
            for name,m in zip(names,modules):
                aliases[f'{root}.{name}']=(f'{root}.{destination}',offset,m.out_features)
                offset+=m.out_features
            setattr(parent,destination,fused)
            for name in names:delattr(parent,name)
            del modules,fused,m
            groups+=1
    tower._magic_fused_aliases=aliases
    return groups,skipped


def enable_swiglu(tower):
    """Use the existing Kitchen activation/quantization path for compatible MLPs.

    Only the temporary Magic Prompt tower is marked. The ordinary DiT text
    encoder keeps its original activation path.
    """
    count=0
    for layer in tower.layers:
        mlp=layer.mlp
        if hasattr(mlp,'gate_up_proj') and type(mlp.down_proj) is ConvRotLinear and mlp.gate_up_proj.out_features==2*mlp.down_proj.in_features:
            mlp._magic_fused_swiglu=True;count+=1
    return count
