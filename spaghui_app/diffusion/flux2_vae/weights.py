"""Map original and Diffusers-format Flux 2 checkpoints to native modules.
No external code imported. Keep model-specific latent normalization explicit.
"""
import re
import torch
from torch import nn
from safetensors import safe_open
from .model import Encoder,Decoder


def canonical(key):
    if key.startswith('quant_conv.'):return 'encoder.'+key
    if key.startswith('post_quant_conv.'):return 'decoder.'+key
    key=key.replace('.conv_norm_out.','.norm_out.').replace('.conv_shortcut.','.nin_shortcut.')
    m=re.match(r'(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.+)',key)
    if m:return f'{m[1]}.mid.block_{int(m[2])+1}.{m[3]}'
    m=re.match(r'(encoder|decoder)\.mid_block\.attentions\.0\.(.+)',key)
    if m:
        tail=m[2]
        for a,b in (('group_norm.','norm.'),('to_q.','q.'),('to_k.','k.'),('to_v.','v.'),('to_out.0.','proj_out.')):
            if tail.startswith(a):tail=b+tail[len(a):];break
        return f'{m[1]}.mid.attn_1.{tail}'
    m=re.match(r'(encoder|decoder)\.(down|up)_blocks\.(\d+)\.resnets\.(\d+)\.(.+)',key)
    if m:return f'{m[1]}.{m[2]}.{int(m[3]) if m[2]=="down" else 3-int(m[3])}.block.{m[4]}.{m[5]}'
    m=re.match(r'(encoder|decoder)\.(down|up)_blocks\.(\d+)\.(down|up)samplers\.0\.conv\.(.+)',key)
    if m:return f'{m[1]}.{m[2]}.{int(m[3]) if m[2]=="down" else 3-int(m[3])}.{m[4]}sample.conv.{m[5]}'
    return key


def map_keys(ck):
    result={}
    for original in ck.keys():
        key=original.removeprefix('first_stage_model.').removeprefix('vae.');key=canonical(key)
        if key in result:raise ValueError('Ambiguous VAE weight '+key)
        result[key]=original
    return result


def skeleton(mapping,role):
    if role not in ('encoder','decoder'):raise ValueError('Invalid VAE role.')
    quant=(role+('.quant_conv.weight' if role=='encoder' else '.post_quant_conv.weight')) in mapping
    with torch.device('meta'):return (Encoder if role=='encoder' else Decoder)(quant=quant)


def inspect_vae(ck,check=lambda:None):
    mapping=map_keys(ck);counts={}
    for role in ('encoder','decoder'):
        model=skeleton(mapping,role);expected=model.state_dict()
        for name,target in expected.items():
            check();key=role+'.'+name
            if key not in mapping:raise ValueError('Missing VAE tensor '+key)
            shape=tuple(ck.get_slice(mapping[key]).get_shape());wanted=tuple(target.shape)
            if shape!=wanted and not (wanted[-2:]==(1,1) and shape==wanted[:-2]):raise ValueError(f'VAE shape mismatch {key}: {shape} vs {wanted}')
        extra=[k for k in mapping if k.startswith(role+'.') and k[len(role)+1:] not in expected]
        if extra:raise ValueError('Unexpected VAE tensors: '+str(extra[:5]))
        counts[role]=len(expected)
    return counts,mapping


def load_vae(path,role,check=lambda:None,dtype=torch.bfloat16):
    with safe_open(str(path),framework='pt',device='cpu') as ck:
        _,mapping=inspect_vae(ck,check);model=skeleton(mapping,role);state={}
        for name,target in model.state_dict().items():
            check();v=ck.get_tensor(mapping[role+'.'+name]);state[name]=v.reshape(target.shape).to(dtype)
        model.load_state_dict(state,strict=True,assign=True)
    return model.eval().requires_grad_(False)
