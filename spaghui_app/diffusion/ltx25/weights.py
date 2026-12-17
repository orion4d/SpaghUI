"""Read local checkpoint structure before materializing tensors."""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import re
from contextlib import contextmanager

from app_paths import PROJECT_ROOT

DISTRIBUTION = {
    'dit': ('diffusion_models', 'ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors'),
    'text': ('text_encoders', 'gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors'),
    'video': ('vae', 'ltx-2.5-video-vae-bf16.safetensors'),
    'audio': ('vae', 'ltx-2.5-audio-vae-bf16.safetensors'),
    'upscaler': ('latent_upscale_models', 'ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors'),
}


def resolve_path(role, value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f'Choose a local LTX {role} checkpoint.')
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT/'models'/DISTRIBUTION[role][0]/p
    if p.suffix.lower() != '.safetensors' or not p.is_file():
        raise ValueError(f'LTX {role}: checkpoint not found: {p}')
    return p.resolve()


def _prefix(keys, candidates, required):
    return next((p for p in candidates if all(p+k in keys for k in required)), None)


def identify(keys):
    """Structural role, not a proof of model provenance or distilled weights."""
    keys = set(keys)
    dit = _prefix(keys, ('model.diffusion_model.', 'diffusion_model.', ''), (
        'adaln_single.emb.timestep_embedder.linear_1.bias', 'audio_adaln_single.linear.weight',
        'transformer_blocks.0.attn1.to_q.weight', 'transformer_blocks.0.audio_to_video_attn.to_q.weight',
        'transformer_blocks.0.video_to_audio_attn.to_q.weight'))
    if dit is not None:
        return 'dit', dit
    text = _prefix(keys, ('model.language_model.', 'model.', 'language_model.'), (
        'embed_tokens.weight','layers.0.post_feedforward_layernorm.weight', 'layers.47.self_attn.q_norm.weight'))
    if (text is not None and text+'layers.5.self_attn.v_proj.weight' not in keys
            and {'text_embedding_projection.video_aggregate_embed.weight',
                 'text_embedding_projection.audio_aggregate_embed.weight'} <= keys):
        return 'text', text
    video = _prefix(keys, ('vae.', ''), ('decoder.conv_in_x_t.weight',))
    if video is not None:
        return 'video', video
    audio = next((p for p in ('audio_vae.', '') if all(any(p+k+s in keys for s in ('.weight','.conv.weight')) for k in ('decoder.conv_in','decoder.conv_out'))), None)
    if audio is not None and any(k.startswith('vocoder.') and '.conv_pre.' in k for k in keys):
        return 'audio', audio
    up = _prefix(keys, ('latent_upsampler.', 'upsampler.', ''), (
        'initial_conv.weight', 'initial_norm.weight', 'res_blocks.0.conv1.weight',
        'post_upsample_res_blocks.0.conv1.weight', 'final_conv.weight'))
    if up is not None:
        return 'upscaler', up
    return None, None


def json_metadata(checkpoint, key):
    raw = (checkpoint.metadata() or {}).get(key)
    if raw is None:
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as e:
        raise ValueError(f'Invalid LTX metadata {key}.') from e
    if not isinstance(data, dict):
        raise ValueError(f'Expected an object in LTX metadata {key}.')
    return data


def shape(checkpoint, key):
    return tuple(checkpoint.get_slice(key).get_shape())


def dtype(checkpoint, key):
    return checkpoint.get_slice(key).get_dtype()


def quant_config(checkpoint, name):
    from ..convrot import quantization_config
    cfg = quantization_config(checkpoint, name)
    params = cfg.get('params', {})
    if not isinstance(params, dict):
        raise ValueError(f'{name}: invalid ConvRot params.')
    if cfg.get('format') != 'int8_tensorwise' or not cfg.get('convrot', params.get('convrot', False)):
        raise ValueError(f'{name}: only packed INT8 ConvRot is supported by this LTX profile.')
    if cfg.get('full_precision_matrix_mult', params.get('full_precision_matrix_mult', False)):
        raise ValueError(f'{name}: unsupported full precision override.')
    group = cfg.get('convrot_groupsize', params.get('convrot_groupsize', 256))
    if type(group) is not int or group < 4 or group & (group-1) or (group.bit_length()-1)%2:
        raise ValueError(f'{name}: invalid ConvRot group size {group}.')
    return group


def inspect_quant(checkpoint, keys, check):
    import torch
    quantized = {k.removesuffix('.comfy_quant') for k in keys if k.endswith('.comfy_quant')}
    for key in sorted(keys):
        if key.endswith('.weight') and dtype(checkpoint,key) == 'I8' and key[:-7] not in quantized:
            raise ValueError(f'{key}: INT8 weight without quantization descriptor.')
    for name in sorted(quantized):
        check()
        w, s, b = name+'.weight',name+'.weight_scale',name+'.bias'
        if w not in keys or s not in keys:
            raise ValueError(f'{name}: missing weight or scale.')
        dims = shape(checkpoint,w)
        group = quant_config(checkpoint,name)
        if len(dims)!=2 or not all(dims) or dtype(checkpoint,w)!='I8' or dims[1]%group:
            raise ValueError(f'{name}: invalid INT8 matrix or group size.')
        if dtype(checkpoint,s)!='F32' or shape(checkpoint,s) not in ((dims[0],),(dims[0],1)):
            raise ValueError(f'{name}: expected FP32 scale per output row.')
        scale = checkpoint.get_tensor(s)
        if not torch.isfinite(scale).all() or (scale<0).any():
            raise ValueError(f'{name}: invalid scales.')
        if b in keys and (shape(checkpoint,b)!=(dims[0],) or dtype(checkpoint,b) not in ('F32','F16','BF16')):
            raise ValueError(f'{name}: invalid bias.')
    return tuple(sorted(quantized))


def file_digest(path, check):
    digest = hashlib.sha256()
    with open(path,'rb') as stream:
        while data := stream.read(8*1024*1024):
            check()
            digest.update(data)
    return digest.hexdigest()


@dataclass(frozen=True)
class Manifest:
    role: str
    path: str
    size: int
    mtime_ns: int
    prefix: str
    tensor_count: int
    quantized_count: int
    dtypes: dict
    architecture: dict
    sha256: str | None
    provenance: str = 'structure only; compare SHA256 against official distribution'
    profile: str = 'ltx25-distilled-v1'
    ctime_ns: int | None = None

    def to_dict(self):
        return asdict(self)


@contextmanager
def opened(path, role):
    from safetensors import safe_open, SafetensorError
    try:
        with safe_open(str(path), framework='pt', device='cpu') as ck:
            found, prefix = identify(ck.keys())
            if found != role:
                raise ValueError(f'Expected LTX {role}, detected {found or "unknown format"}.')
            yield ck, prefix
    except (ValueError, SafetensorError) as e:
        raise ValueError(f'LTX {role} · {path}: {e}') from e


def inspect(path, role, *, sha256=False, check=lambda:None):
    from collections import Counter
    path = resolve_path(role,path)
    stamp=path.stat()
    with opened(path,role) as (ck,p):
        keys=set(ck.keys()); info={}; cfg=json_metadata(ck,'config')
        quant=inspect_quant(ck,keys,check)
        if role in ('dit','text') and not quant:
            # Dense BF16 uses the existing native linear/embedding loaders.
            # Check headers only: never materialize a full checkpoint here.
            # Keep rejecting unrecognized packed formats (FP8, NVFP4, etc.).
            dense_bf16 = False
            for key in sorted(keys):
                if not key.endswith('.weight'):
                    continue
                check()
                dt = dtype(ck,key)
                if dt not in ('BF16','F16','F32'):
                    raise ValueError(f'{key}: unsupported dense LTX weight dtype {dt}; expected BF16 or INT8 ConvRot.')
                if dt == 'BF16' and len(shape(ck,key)) == 2:
                    dense_bf16 = True
            if not dense_bf16:
                raise ValueError(f'{path}: expected dense BF16 or INT8 ConvRot checkpoint for the supported LTX profile.')
        if role=='dit':
            # Dev and distilled can have identical tensors/shapes: metadata/name are
            # negative evidence, not proof of authenticity. A digest is required in recipe.
            meta=ck.metadata() or {}
            variant=' '.join(str(meta.get(k,'')) for k in ('model_variant','variant','modelspec.title','modelspec.description'))
            if re.search(r'\bdev\b',variant,re.I) or re.search(r'(?:^|[-_])dev(?:[-_.]|$)',path.name,re.I):
                raise ValueError(f'{path}: Dev checkpoint is outside the supported Distilled profile.')
            indices=sorted({int(k[len(p+'transformer_blocks.'):].split('.')[0]) for k in keys
                            if k.startswith(p+'transformer_blocks.') and k[len(p+'transformer_blocks.'):].split('.')[0].isdigit()})
            if not indices or indices!=list(range(len(indices))):
                raise ValueError(f'{path}: non-contiguous AV block indices.')
            if p+'transformer_blocks.0.ff.net.0.proj.bias' in keys:
                raise ValueError(f'{path}: biased FFN is not the LTX-2.5 Gemma4 transformer profile.')
            info={'blocks':len(indices),'config':cfg.get('transformer',{}),'variant':'Distilled not proven by architecture'}
        elif role=='text':
            if 'tokenizer_json' not in keys:
                raise ValueError(f'{path}: embedded tokenizer_json is required.')
            embed=shape(ck,p+'embed_tokens.weight')
            v=shape(ck,'text_embedding_projection.video_aggregate_embed.weight')
            a=shape(ck,'text_embedding_projection.audio_aggregate_embed.weight')
            if len(embed)!=2 or len(v)!=2 or len(a)!=2 or v[1]!=a[1] or v[1]%embed[1]:
                raise ValueError(f'{path}: inconsistent Gemma embedding/projection shapes.')
            info={'embedding':embed,'video_projection':v,'audio_projection':a,'config_present':bool((ck.metadata() or {}).get('gemma_config'))}
        elif role=='video':
            info={'decoder_input':shape(ck,p+'decoder.conv_in_x_t.weight'),'diffusion_decoder':True}
        elif role=='audio':
            info={'decoder_input':shape(ck,next(k for k in (p+'decoder.conv_in.weight',p+'decoder.conv_in.conv.weight') if k in keys)),'config':cfg.get('audio_vae',{}),'vocoder':cfg.get('vocoder',{})}
        else:
            info={'initial_conv':shape(ck,p+'initial_conv.weight'),'config':cfg}
            if cfg.get('temporal_upsample') or cfg.get('spatial_upsample') is False or cfg.get('spatial_scale',2)!=2:
                raise ValueError(f'{path}: expected spatial x2 upscaler, not temporal/rational variant.')
        counts=dict(Counter(dtype(ck,k) for k in keys))
    digest=file_digest(path,check) if sha256 else None
    end=path.stat()
    if (stamp.st_size,stamp.st_mtime_ns,stamp.st_ctime_ns)!=(end.st_size,end.st_mtime_ns,end.st_ctime_ns):
        raise ValueError(f'{path}: checkpoint changed during inspection.')
    return Manifest(role,str(path),stamp.st_size,stamp.st_mtime_ns,p,len(keys),len(quant),counts,info,digest,ctime_ns=stamp.st_ctime_ns)


class Reader:
    """Materialize exactly the weights consumed by one module, without dense INT8 expansion."""
    def __init__(self, checkpoint):
        self.ck=checkpoint
        self.keys=set(checkpoint.keys())
        self.used=set()
        self.check=lambda:None

    def get(self,key,expected=None):
        self.check()
        if key not in self.keys:
            raise ValueError(f'Missing tensor {key}.')
        value=self.ck.get_tensor(key)
        if expected is not None and tuple(value.shape)!=tuple(expected):
            raise ValueError(f'{key}: expected {expected}, got {tuple(value.shape)}.')
        self.used.add(key)
        return value

    def linear(self,name):
        self.check()
        import torch
        from torch import nn
        from ..convrot import ConvRotLinear
        if name+'.comfy_quant' in self.keys:
            quant_config(self.ck,name)
            module=ConvRotLinear.from_checkpoint(self.ck,name)
            self.used.update(name+s for s in ('.weight','.weight_scale','.comfy_quant','.bias') if name+s in self.keys)
            module._ltx_checkpoint_name=name
            return module
        w=self.get(name+'.weight'); b=self.get(name+'.bias') if name+'.bias' in self.keys else None
        if w.ndim!=2 or not w.is_floating_point() or (b is not None and (not b.is_floating_point() or tuple(b.shape)!=(w.shape[0],))):
            raise ValueError(f'{name}: invalid dense projection.')
        class Dense(nn.Linear):
            def forward(self,x):
                return super().forward(x.to(self.weight.dtype)).to(x.dtype)
        module=Dense(w.shape[1],w.shape[0],bias=b is not None,device='meta',dtype=w.dtype)
        module.weight=nn.Parameter(w,requires_grad=False)
        if b is not None: module.bias=nn.Parameter(b.to(dtype=w.dtype),requires_grad=False)
        module._ltx_checkpoint_name=name
        return module

    def strict(self,prefix):
        unexpected=sorted(k for k in self.keys if k.startswith(prefix) and k not in self.used)
        if unexpected:
            raise ValueError(f'Unsupported/unconsumed tensors under {prefix}: {unexpected[:12]} ({len(unexpected)} total).')
