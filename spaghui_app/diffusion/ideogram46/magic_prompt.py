"""Local Qwen3-VL caption generation, isolated from the DiT text encoder.

Uses the existing native Qwen blocks, H3 visual tower and DynamicVRAM. No
remote execution or network access. The official Magic Prompt LoRA is mounted
only on this temporary generation model; it cannot change cached DiT features.
"""
from collections import defaultdict, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from math import gcd, isfinite
import math
import json
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from threading import RLock

import numpy as np
import torch
from torch import nn
from PIL import Image
from safetensors import safe_open
from studio_log import log
from ..values import LoraAdapter
from ..lora import PAIR_SUFFIX, DOWN_SUFFIXES, Patch, Projection, mount_loras
from ..convrot import ConvRotLinear, ConvRotEmbedding
from ..minimax_h3.vision import VisionSpec, load_vision, patchify
from .text_encoder import TextConfig, TextTower, inspect_text, load_text, tokenize
from .weights import load_module
from .runtime import checkpoint_ref, ram_check, reference_layout, MIB
from .geometry import Geometry
from .probe import phase
from .lora import chunked

DEFAULT_LORA = 'qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors'
EOS = (151643, 151645)
VISION = VisionSpec(output=4096)
_CAPTIONS = OrderedDict()
_CAPTION_LOCK = RLock()
_MAX_CAPTIONS = 16
HEAD_NAMES = ('lm_head','model.lm_head','language_model.lm_head','model.language_model.lm_head')
# Published Ideogram training prompt text (Apache-2.0 prompt assets).
# See THIRD_PARTY_NOTICES.md for provenance. A user-supplied official sidecar
# overrides these texts. Do not paraphrase: the exact wording conditions the LoRA.
DEFAULT_PROMPTS = {'text_to_image_brief': 'You receive short prompts and expand them into structured image-generation briefs. Output raw JSON only — no fences, no preamble:\n\n{\n  "aspect_ratio": "<W:H>",\n  "prompt": "<YAML-style structured brief, multi-line string>"\n}\n\n`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, etc.); never `"auto"`. The `prompt` value is one YAML-style string with these sections in order, joined by `\\n`:\n\n```\nmedium: <photograph | illustration | 3D render | graphic design>\nscene: <one sentence — setting, atmosphere, mood>\nelements:\n  - <subject 1 with key modifiers>\n  - <subject 2 ...>\ntext:\n  - text: \'<exact characters>\'\n    position: \'<placement>\'\ndescription: <prose visual treatment — composition, palette, lighting, materials>\n```\n\n`scene`, `elements`, `position` and `description` are always English; only `text:` entry strings follow the brief\'s language and script. Use `text: []` only when the scene genuinely has none.', 'text_to_image_caption': 'You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified JSON object with these top-level fields in this order:\n\n{\n  "aspect_ratio": "<W:H>",\n  "high_level_description": "...",\n  "compositional_deconstruction": {\n    "background": "...",\n    "elements": [{"type": "obj"|"text", "text": "..."?, "desc": "..."}]\n  }\n}\n\nJSON only — no fences, no extra keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief (default `1:1` when nothing argues for a specific frame; never emit `"auto"`). `background` is the scene shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in `elements`. Single subject = single element. On-object text is its own `text` element. Translate, don\'t elaborate.', 'image_to_image': 'You are an image editing instruction assistant. Given one or more reference images — the\nfirst is the image being edited — their aspect ratios, and a user\'s edit request, generate\nthe edit specification as a single JSON object. Emit "target_canvas" first, as one aspect\nratio string "W:H": two positive integers reduced to lowest terms, with width divided by\nheight between 1/6 and 6 inclusive. The user turn lists each reference\'s ratio in that form;\nwhen the canvas is a reference\'s shape, copy that reference\'s listed ratio exactly, and only\nclamp it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\nwith a more familiar ratio. Choose a ratio yourself only when the\nrequested shape comes from no reference. Then emit "instruction_caption" containing a\nhigh_level_instruction string and four lists: content_change_instructions,\ncontent_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\nlist element gives a type and a description. Never emit a bounding box or any coordinate\nfield; state position in words. Describe only the edit the request asks for; you cannot see\nthe edited result.\n'}
INSTRUCTION_KEYS = ('high_level_instruction','content_change_instructions','content_that_stay_the_same','style_change_instructions','style_that_stay_the_same')


def system_prompts(path):
    file = Path(path).parent / 'system_prompts.json'
    if not file.is_file():
        return DEFAULT_PROMPTS
    data=json.loads(file.read_text(encoding='utf-8'))
    result={k:(data[k]['text'] if isinstance(data[k],dict) else data[k]) for k in DEFAULT_PROMPTS}
    if not all(isinstance(v,str) and v.strip() for v in result.values()):raise ValueError('Invalid Magic Prompt system_prompts.json.')
    return result


def aspect(w,h):
    w,h=int(w),int(h)
    if min(w,h)<1:raise ValueError('Invalid image dimensions.')
    if w>6*h:return '6:1'
    if h>6*w:return '1:6'
    d=gcd(w,h);return f'{w//d}:{h//d}'


def json_objects(raw):
    """Find complete top-level JSON objects in a generated response.

    Scan sequentially and skip complete objects as units so a nested fragment
    of a truncated outer object is never accepted as a repaired response.
    Preamble and Markdown fences are tolerated; no JSON is fabricated.
    """
    decoder=json.JSONDecoder();i=0
    while True:
        start=raw.find('{',i)
        if start<0:return
        try:
            obj,end=decoder.raw_decode(raw,start)
        except json.JSONDecodeError:
            # Skip a balanced malformed candidate, not an incomplete root.
            depth=0;quoted=False;escaped=False;end=None
            for j in range(start,len(raw)):
                c=raw[j]
                if quoted:
                    if escaped:escaped=False
                    elif c=='\\':escaped=True
                    elif c=='"':quoted=False
                elif c=='"':quoted=True
                elif c=='{':depth+=1
                elif c=='}':
                    depth-=1
                    if depth==0:end=j+1;break
            if end is None:return
            i=end;continue
        if isinstance(obj,dict):yield raw[start:end],obj
        i=end


def parse_object(raw):
    for _,obj in json_objects(raw):return obj
    raise ValueError('Magic Prompt did not return a complete valid JSON object.')


def brief_text(raw):
    for _,obj in json_objects(raw):
        value=obj.get('prompt')
        if isinstance(value,str) and value.strip():return value
    raise ValueError('Magic Prompt returned no valid visual brief JSON.')


def complete_object(raw,validate):
    """Accept only a complete object that passes the requested stage schema."""
    for candidate,_ in json_objects(raw):
        try:validate(candidate)
        except (ValueError,TypeError):continue
        return candidate
    return None


def clean_caption(raw,edit):
    data=parse_object(raw)
    def string(x):return isinstance(x,str) and bool(x.strip())
    if edit:
        d=data.get('instruction_caption')
        if not isinstance(d,dict) or not string(d.get(INSTRUCTION_KEYS[0])):raise ValueError('Magic Prompt returned an invalid edit caption.')
        out={INSTRUCTION_KEYS[0]:d[INSTRUCTION_KEYS[0]]}
        for k in INSTRUCTION_KEYS[1:]:
            value=d.get(k)
            if not isinstance(value,list) or any(not isinstance(e,dict) or not all(string(e.get(f)) for f in ('type','desc')) for e in value):raise ValueError('Invalid edit caption field: '+k)
            out[k]=[{f:e[f] for f in ('type','desc')} for e in value]
        data={'instruction_caption':out}
    else:
        d=data.get('compositional_deconstruction')
        if not string(data.get('high_level_description')) or not isinstance(d,dict) or not string(d.get('background')) or not isinstance(d.get('elements'),list):raise ValueError('Magic Prompt returned an invalid image caption.')
        elements=[]
        for e in d['elements']:
            if not isinstance(e,dict) or e.get('type') not in ('obj','text') or not string(e.get('desc')) or (e['type']=='text' and not string(e.get('text'))):raise ValueError('Invalid caption element.')
            elements.append({k:e[k] for k in ('type','text','desc','color_palette') if k in e})
        data={'high_level_description':data['high_level_description'],**({'style_description':data['style_description']} if isinstance(data.get('style_description'),dict) else {}),'compositional_deconstruction':{'background':d['background'],'elements':elements}}
    return json.dumps(data,ensure_ascii=False,separators=(',',':'))


def expand(generate,prompt,ratio,images,prompts):
    if images:
        ratios='\n'.join(f'  image {i}: {aspect(*im.size)}' for i,im in enumerate(images,1))
        raw=generate(prompts['image_to_image'],f'REFERENCE IMAGE ASPECT RATIOS:\n{ratios}\n\nUSER PROMPT:\n{prompt}',images)
    else:
        turn=lambda text:f'Aspect ratio: {ratio}\nPrompt: {text}'
        brief=brief_text(generate(prompts['text_to_image_brief'],turn(prompt),[]))
        raw=generate(prompts['text_to_image_caption'],turn(brief),[])
    return clean_caption(raw,bool(images))


class KVCache:
    """Fixed capacity K/V storage outside the model residency units."""
    def __init__(self,capacity,flash_decode=None):
        self.capacity=capacity;self.length=0;self.k=self.v=None;self.graph_inputs=None
        self.flash_decode=flash_decode
    def append(self,k,v):
        offset=self.length;n=k.shape[-2];end=offset+n
        if end>self.capacity:raise ValueError('Qwen KV cache capacity exceeded.')
        if self.k is None:
            if self.flash_decode is not None:
                # Kitchen expects contiguous B,S,H,D storage. Keep the existing
                # B,H,S,D interface as a view; no full-cache transpose copies.
                shape=(k.shape[0],self.capacity,k.shape[1],k.shape[-1])
                self.k=k.new_empty(shape).transpose(1,2)
                self.v=v.new_empty(shape).transpose(1,2)
            else:
                shape=(*k.shape[:-2],self.capacity,k.shape[-1]);self.k=k.new_empty(shape);self.v=v.new_empty(shape)
        self.k[...,offset:end,:].copy_(k);self.v[...,offset:end,:].copy_(v);self.length=end
        return offset,self.k[...,:end,:],self.v[...,:end,:]

    def graph_append(self,k,v,index):
        # index is a CUDA tensor; do not read it back or mutate Python length.
        self.k.index_copy_(-2,index,k);self.v.index_copy_(-2,index,v)
        return self.k,self.v


def rope(pos,c,dtype):
    half=c.head//2; axis=torch.zeros(half,dtype=torch.long,device=pos.device)
    if c.head==128:axis[1:60:3]=1;axis[2:60:3]=2
    inv=torch.exp(-math.log(c.theta)*torch.arange(half,device=pos.device,dtype=torch.float32)/half)
    a=pos[:,axis].float()*inv;a=torch.cat((a,a),-1)
    return a.cos().to(dtype)[None,None],a.sin().to(dtype)[None,None]


@dataclass
class Layout:
    ids: torch.Tensor
    positions: torch.Tensor
    spans: list
    next_pos: int


def layout(tokenizer,system,user,features):
    ids=[];pos=[];spans=[];cursor=0
    def append(sequence):
        nonlocal cursor
        ids.extend(sequence);pos.extend((i,i,i) for i in range(cursor,cursor+len(sequence)));cursor+=len(sequence)
    def text(s):append(tokenizer.encode(s,add_special_tokens=False).ids)
    text('<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n')
    for merged,deep,grid in features:
        h,w=grid[0]//2,grid[1]//2
        if len(merged)!=h*w or len(deep)!=3 or any(v.shape!=merged.shape for v in deep):raise ValueError('Invalid Qwen visual grid.')
        append([151652]);start=len(ids);ids.extend([151655]*(h*w))
        pos.extend((cursor,cursor+y,cursor+x) for y in range(h) for x in range(w));cursor+=max(h,w)
        spans.append((start,len(ids),merged,deep));append([151653])
    text(user+'<|im_end|>\n<|im_start|>assistant\n')
    return Layout(torch.tensor([ids]),torch.tensor(pos),spans,cursor)


class Generator(nn.Module):
    def __init__(self,tower,head,vision=None):
        super().__init__();self.tower=tower;self.head=head;self.vision=vision
    def decode_step(self,ids,pos,caches,spans,check,rope_values=None,*,pinned=False):
        x=self.tower.embed_tokens(ids)
        for a,b,merged,_ in spans:x[:,a:b]=merged.to(x)
        r=rope(pos,self.tower.config,x.dtype) if rope_values is None else rope_values
        for i,layer in enumerate(self.tower.layers):
            check()
            # Bypass only the layer-root DynamicVRAM hooks while every weight
            # is pinned. Child projection hooks (including LoRA) still run.
            x=layer.forward(x,r,caches[i]) if pinned else layer(x,r,caches[i])
            if i<3:
                for a,b,_,deep in spans:x[:,a:b]+=deep[i].to(x)
        return self.head(self.tower.norm(x[:,-1:])).float()[0,0]


def choose_token(logits,generator,temperature,top_k,top_p):
    if not logits.is_cuda:
        if not torch.isfinite(logits).all():raise ValueError('Magic Prompt produced nonfinite logits.')
        if temperature==0:return int(logits.argmax())
        values,indices=torch.topk(logits,min(top_k or len(logits),len(logits)))
        probs=((values-values[0])/temperature).softmax(-1)
        keep=(probs.cumsum(-1)-probs)<top_p
        return int(indices[torch.multinomial(probs*keep,1,generator=generator)])
    # Keep validation, sampling and index lookup on device until the one scalar
    # transfer needed to recognize EOS and feed the tokenizer. Multinomial's
    # internal probability validation can otherwise synchronize every token.
    finite=torch.isfinite(logits).all()
    if temperature==0:
        token=logits.argmax()
    else:
        values,indices=torch.topk(logits,min(top_k or len(logits),len(logits)))
        values=torch.nan_to_num(values,nan=0.,posinf=0.,neginf=0.)
        probs=((values-values[0])/temperature).softmax(-1)
        keep=(probs.cumsum(-1)-probs)<top_p
        cdf=(probs*keep).cumsum(-1)
        draw=torch.rand((),device=logits.device,generator=generator)*cdf[-1]
        index=torch.searchsorted(cdf,draw,right=True).clamp_max(len(indices)-1)
        token=indices.gather(0,index.reshape(1))[0]
    result=int(torch.where(finite,token,-1))
    if result<0:raise ValueError('Magic Prompt produced nonfinite logits.')
    return result


@torch.inference_mode()
def decode(model,tokenizer,layout_,max_new,seed,temperature,top_k,top_p,check,device,*,validate=None,label='caption',cuda_graph=False,residency=None):
    n=layout_.ids.shape[1];capacity=n+max_new
    if capacity>262144:raise ValueError('Qwen context exceeds model capacity.')
    flash=None
    if cuda_graph and torch.device(device).type=='cuda':
        from .magic_cuda_graph import flash_decode_backend
        flash=flash_decode_backend(device,model.tower.config,model.tower.norm.weight.dtype)
    caches=[KVCache(capacity,flash) for _ in model.tower.layers]
    rng=torch.Generator(device=device).manual_seed(seed)
    ids=layout_.ids.to(device);pos=layout_.positions.to(device);spans=layout_.spans;generated=[]
    # Precompute positions and rotary coefficients once per autoregressive pass.
    # The dtype is inferred from the actual embedding output, including ConvRot.
    generated_pos=torch.arange(layout_.next_pos,layout_.next_pos+max_new,device=device)[:,None].expand(-1,3)
    one_id=torch.empty((1,1),device=device,dtype=torch.long)
    next_rope=None;current_rope=None
    graph=None
    if cuda_graph and torch.device(device).type=='cuda':
        from .magic_cuda_graph import DecodeGraph
        graph=DecodeGraph(model,caches,residency,device)
    start=last=perf_counter()
    def finish(raw,reason):
        elapsed=max(perf_counter()-start,1e-6)
        log.info('Ideogram 4.6 · Magic Prompt %s · %d tokens · %.2f s · %.1f tok/s · %s',label,len(generated),elapsed,len(generated)/elapsed,reason)
        return raw
    def completed():
        if validate is None:return None
        return complete_object(tokenizer.decode(generated,skip_special_tokens=True),validate)
    try:
        for i in range(max_new):
            check()
            if graph is not None and graph.graph is not None:
                logits=graph.replay(ids,pos,current_rope)
            else:
                logits=model.decode_step(ids,pos,caches,spans,check,rope_values=current_rope)
                if graph is not None and i>0 and not graph.attempted:
                    graph.prepare(ids,pos,current_rope,logits)
            token=choose_token(logits,rng,temperature,top_k,top_p)
            if token in EOS:
                raw=completed()
                if validate is not None and raw is None:
                    invalid=tokenizer.decode(generated,skip_special_tokens=True)
                    log.info('Ideogram 4.6 · Magic Prompt %s · invalid response · %d tokens · start=%r · end=%r',label,len(generated),invalid[:600],invalid[-600:])
                    raise ValueError(f'Magic Prompt {label} ended at EOS without valid JSON ({len(generated)} tokens). Start: {invalid[:300]!r}; end: {invalid[-300:]!r}')
                return finish(raw if raw is not None else tokenizer.decode(generated,skip_special_tokens=True),'EOS')
            generated.append(token)
            # Schema validation every eight tokens bounds the extra work without
            # waiting for the model to emit EOS after the finished object.
            if (i+1)%8==0 or i+1==max_new:
                raw=completed()
                if raw is not None:return finish(raw,'complete JSON')
            now=perf_counter()
            if now-last>=5. or (i+1)%128==0:
                log.info('Ideogram 4.6 · Magic Prompt %s · %d/%d tokens · %.1f tok/s',label,i+1,max_new,(i+1)/max(now-start,1e-6));last=now
            one_id.fill_(token);ids=one_id;pos=generated_pos[i:i+1];spans=[]
            if next_rope is None:
                dtype=model.tower.norm.weight.dtype
                next_rope=rope(generated_pos,model.tower.config,dtype)
            current_rope=tuple(v[:,:,i:i+1,:] for v in next_rope)
        raw=tokenizer.decode(generated,skip_special_tokens=True)
        raise ValueError(f'Magic Prompt {label} reached {max_new} tokens without an end marker or a valid complete JSON object. Try the official system_prompts.json or another seed. Start of generated text: {raw[:300]!r}; end: {raw[-300:]!r}')
    finally:
        try:
            if graph is not None:
                if graph.replays:log.info('Ideogram 4.6 · CUDA Graph · %d tokens replayed',graph.replays)
                graph.close()
        finally:caches.clear()


def head_location(path,adapter_path,c):
    candidates=(Path(path),Path(adapter_path),Path(adapter_path).parent/'lm_head.safetensors')
    for file in candidates:
        if not file.is_file():continue
        with safe_open(str(file),framework='pt',device='cpu') as ck:
            keys=set(ck.keys())
            for k in HEAD_NAMES:
                if k+'.weight' not in keys:continue
                sl=ck.get_slice(k+'.weight')
                if sl.get_shape()!=[c.vocab,c.width] or sl.get_dtype() not in ('BF16','F16','F32','I8'):
                    raise ValueError(f'Invalid Magic Prompt LM head: {file.name} / {k}')
                if sl.get_dtype()=='I8' and not {k+'.comfy_quant',k+'.weight_scale'}<=keys:
                    raise ValueError('Packed LM head is missing quantization metadata.')
                return file,k
    raise ValueError('Qwen checkpoint has no lm_head.weight. Use the full official Qwen3-VL checkpoint, or place the official lm_head.safetensors beside the Magic Prompt LoRA.')


def load_head(path,adapter_path,c,check):
    file,key=head_location(path,adapter_path,c)
    with safe_open(str(file),framework='pt',device='cpu') as ck:
        with torch.device('meta'):
            m=nn.Module();m.add_module('lm_head',nn.Linear(c.width,c.vocab,bias=False))
        m,_=load_module(ck,m,key.removesuffix('lm_head'),check)
    return m.lm_head


def resolve_adapter(name):
    from nodes.model_only_lora_stack.files import lora_path
    path=lora_path(name);st=path.stat()
    return LoraAdapter(path,(st.st_mtime_ns,st.st_ctime_ns,st.st_size),1.)


def target_aliases(model):
    targets={}
    def add(alias,m,offset=0,width=None):
        target=Projection(m,offset,m.out_features if width is None else width)
        if alias in targets and targets[alias]!=target:raise ValueError('Ambiguous Magic Prompt LoRA alias: '+alias)
        targets[alias]=target
    def text_aliases(name,m,offset=0,width=None):
        for prefix in ('','model.','language_model.','model.language_model.','transformer.model.','transformer.model.language_model.'):
            a=prefix+name
            for top in ('','text_encoders.','text_encoders.qwen3vl_8b.','qwen3vl_8b.','base_model.model.','base_model.model.model.'):
                add(top+a,m,offset,width)
            add('lora_te_'+a.replace('.','_'),m,offset,width);add('lora_te1_'+a.replace('.','_'),m,offset,width)
    fused=getattr(model.tower,'_magic_fused_aliases',{})
    fused_names={v[0] for v in fused.values()}
    for name,(path,offset,width) in fused.items():text_aliases(name,model.tower.get_submodule(path),offset,width)
    for n,m in model.named_modules():
        if not isinstance(m,(nn.Linear,ConvRotLinear)) or isinstance(m,ConvRotEmbedding):continue
        if n.startswith('tower.'):
            name=n.removeprefix('tower.')
            if name not in fused_names:text_aliases(name,m)
        elif n=='head':
            for name in HEAD_NAMES:
                for prefix in ('','text_encoders.','transformer.','text_encoders.transformer.','text_encoders.qwen3vl_8b.transformer.','base_model.model.','base_model.model.model.'):
                    add(prefix+name,m)
        elif n.startswith('vision.'):
            # Native H3 vision names are mapped back to Qwen checkpoint names.
            name=n.removeprefix('vision.')
            for old,new in (('.qkv','.attn.qkv'),('.out','.attn.proj'),('.up','.mlp.linear_fc1'),('.down','.mlp.linear_fc2')):
                if name.startswith('blocks.') and name.endswith(old):name=name.removesuffix(old)+new;break
            if name.startswith('merge.') or name.startswith('deep.'):
                if name.startswith('merge.'):name='merger.'+name.removeprefix('merge.')
                else:name='deepstack_merger_list.'+name.removeprefix('deep.')
                name=name.replace('.up','.linear_fc1').replace('.down','.linear_fc2')
            for root in ('visual.','model.visual.','vision_tower.'):
                for prefix in ('','transformer.','text_encoders.','text_encoders.transformer.','text_encoders.qwen3vl_8b.transformer.','base_model.model.','base_model.model.model.'):
                    add(prefix+root+name,m)
                add('lora_te_'+(root+name).replace('.','_'),m)
    return targets


def magic_scale(ck,keys,name,rank,info,metadata):
    """Use explicit per-layer alpha first, then text/PEFT metadata.

    Shared model-only scaling understands transformer metadata; the separate
    Qwen adapter can publish text_encoder or unscoped PEFT fields instead.
    Reject conflicting or unsupported formats rather than guessing a strength.
    """
    if name+'.alpha' in keys:
        alpha=ck.get_tensor(name+'.alpha')
        if alpha.numel()!=1:raise ValueError('Invalid Magic Prompt alpha: '+name)
        alpha=float(alpha.item())
    else:
        # A pattern's longest matching suffix is the most specific override.
        patterns=[];defaults=[]
        for k,v in info.items():
            if k=='alpha_pattern' or k.endswith('.alpha_pattern'):
                if not isinstance(v,dict):raise ValueError('Invalid Magic Prompt alpha pattern.')
                for suffix,value in v.items():
                    if not isinstance(suffix,str):raise ValueError('Invalid Magic Prompt alpha pattern key.')
                    if name==suffix or name.endswith('.'+suffix):patterns.append((len(suffix),float(value)))
            elif k=='lora_alpha' or k.endswith('.lora_alpha'):
                defaults.append(float(v))
        if patterns:
            best=max(n for n,_ in patterns);values={v for n,v in patterns if n==best}
        else:
            values=set(defaults)
        if len(values)>1:raise ValueError('Conflicting Magic Prompt alpha metadata: '+name)
        alpha=next(iter(values)) if values else float(metadata.get('ss_network_alpha',rank))
    if not isfinite(alpha):raise ValueError('Nonfinite Magic Prompt alpha: '+name)
    return alpha/rank


def plan_magic(model,adapter,check):
    targets=target_aliases(model);patches=[];pairs=defaultdict(dict);seen=defaultdict(list)
    stamp=adapter.path.stat()
    if (stamp.st_mtime_ns,stamp.st_ctime_ns,stamp.st_size)!=adapter.signature:
        raise ValueError('Magic Prompt LoRA changed during this run. Run the workflow again.')
    resident_bytes=0;scratch_width=0
    with safe_open(str(adapter.path),framework='pt',device='cpu') as ck:
        keys=set(ck.keys());metadata=ck.metadata() or {};info=json.loads(metadata.get('lora_adapter_metadata','{}'))
        if not isinstance(info,dict) or any(v for k,v in info.items() if k.endswith(('use_dora','fan_in_fan_out','use_rslora','lora_bias'))):raise ValueError('Unsupported Magic Prompt LoRA scaling/format.')
        for k in sorted(keys):
            check();match=PAIR_SUFFIX.fullmatch(k)
            if match:
                name,suffix=match.groups();side='down' if suffix in DOWN_SUFFIXES else 'up'
                if side in pairs[name]:raise ValueError('Duplicate adapter factor: '+k)
                pairs[name][side]=k
            elif not k.endswith('.alpha') and k not in tuple(n+'.weight' for n in HEAD_NAMES):
                raise ValueError('Unsupported Magic Prompt adapter tensor: '+k)
        if not pairs:raise ValueError('No Magic Prompt LoRA pairs found.')
        if any(k.removesuffix('.alpha') not in pairs for k in keys if k.endswith('.alpha')):raise ValueError('Magic Prompt LoRA contains an alpha without matching factors.')
        for name,p in pairs.items():
            target=targets.get(name)
            if target is None:
                # Handle extra known text wrappers without accepting ambiguous matches.
                for prefix in ('text_encoders.','base_model.model.','qwen3vl_8b.','transformer.'):
                    if name.startswith(prefix):target=targets.get(name.removeprefix(prefix))
                    if target is not None:break
            if target is None or set(p)!= {'down','up'}:raise ValueError('Unmatched or incomplete Magic Prompt projection: '+name)
            begin,end=target.offset,target.offset+target.width
            ranges=seen[id(target.module)]
            if any(begin<b and a<end for a,b in ranges):raise ValueError('Duplicate Magic Prompt projection: '+name)
            ranges.append((begin,end));a,b=(ck.get_slice(p[s]) for s in ('down','up'));sa,sb=a.get_shape(),b.get_shape()
            if len(sa)!=2 or sa[0]<1 or sa[1]!=target.module.in_features or sb!=[target.width,sa[0]] or any(t.get_dtype() not in ('BF16','F16','F32') for t in (a,b)):raise ValueError('Magic Prompt adapter shape mismatch: '+name)
            scale=magic_scale(ck,keys,name,sa[0],info,metadata)
            patches.append(Patch(target,p['down'],p['up'],scale))
            resident_bytes+=2*sa[0]*(sa[1]+sb[0]);scratch_width=max(scratch_width,sa[0]+sa[1]+sb[0])
    return patches,resident_bytes,scratch_width


@contextmanager
def mount_magic(model,adapter,check):
    patches,_,_=plan_magic(model,adapter,check)
    if any(hasattr(m,'_spagh_lora') for m in model.modules()):raise ValueError('Magic Prompt adapter already mounted.')
    hooks=[]
    try:
        hooks=mount_loras([(adapter,patches)],'cpu',check)
        for h in hooks:h.remove()
        hooks=[]
        factors=defaultdict(list)
        for p in patches:factors[p.target.module].append((p.target.offset,p.scale))
        for module,items in factors.items():
            check();hooks.append(module.register_forward_hook(chunked(items),with_kwargs=True))
        log.info('Ideogram 4.6 · Magic Prompt LoRA · %d projections · scale %.4g–%.4g',len(patches),min(p.scale for p in patches),max(p.scale for p in patches));yield
    finally:
        for h in hooks:h.remove()
        for p in patches:
            if hasattr(p.target.module,'_spagh_lora'):del p.target.module._spagh_lora


def vision_skeleton():
    """Meta-only equivalent of the native H3 visual tower for adapter preflight."""
    from ..minimax_h3.vision import VisionBlock,Merger,VisionTower
    c=VISION;w=c.width;m=c.intermediate
    with torch.device('meta'):
        def norm(n):return nn.LayerNorm(n,eps=1e-6)
        def linear(a,b):return nn.Linear(a,b)
        blocks=[VisionBlock(norm(w),norm(w),linear(w,3*w),linear(w,w),linear(w,m),linear(m,w),c.heads) for _ in range(c.layers)]
        def merger(post):return Merger(norm(w*4 if post else w),linear(w*4,w*4),linear(w*4,c.output),w,post)
        return VisionTower(c,linear(6*c.patch*c.patch,w),torch.empty(c.pos_side**2,w),blocks,merger(False),[merger(True) for _ in range(3)])


def visual_adapter(ck):
    return any('visual.' in k or 'visual_' in k or 'vision_tower.' in k or 'vision_tower_' in k for k in ck.keys())


def inspect_magic(encoder,lora_name,check=lambda:None):
    """Validate text and adapter headers, without loading model weights or CUDA."""
    ref=checkpoint_ref(encoder,'text_encoder');adapter=resolve_adapter(lora_name);c=TextConfig()
    with safe_open(str(ref.path),framework='pt',device='cpu') as ck:
        prefix,n=inspect_text(ck,check);keys=set(ck.keys())
        vision_prefix=next((p for p in ('visual.','model.visual.','vision_tower.') if p+'patch_embed.proj.weight' in keys),None)
        # A vision marker alone does not establish parity or full compatibility.
        if vision_prefix is not None:
            shape=ck.get_slice(vision_prefix+'patch_embed.proj.weight').get_shape()
            if shape!=[VISION.width,3,2,VISION.patch,VISION.patch]:raise ValueError('Unexpected Qwen vision patch shape.')
    file,key=head_location(ref.path,adapter.path,c)
    with safe_open(str(adapter.path),framework='pt',device='cpu') as ck:
        requires_vision=visual_adapter(ck)
    if requires_vision and vision_prefix is None:raise ValueError('Magic Prompt adapter has visual projections, but the Qwen checkpoint lacks its vision tower.')
    with torch.device('meta'):
        model=Generator(TextTower(c),nn.Linear(c.width,c.vocab,bias=False),vision_skeleton() if vision_prefix is not None else None)
    patches,bytes_,scratch=plan_magic(model,adapter,check)
    return {'encoder':ref.path.name,'text_prefix':prefix,'language_tensors':n,'lm_head_file':file.name,'lm_head_key':key+'.weight','vision_prefix':vision_prefix,'adapter':adapter.path.name,'adapter_projections':len(patches),'adapter_bf16_mib':round(bytes_/MIB,2),'max_projection_scratch_width':scratch,'adapter_needs_vision':requires_vision,'system_prompts':'official sidecar' if (adapter.path.parent/'system_prompts.json').is_file() else 'published training prompts','validation':'header/adapter shapes only; no GPU or image generation'}


def caption_key(ref,adapter,prompt,ratio,seed,max_new,temperature,top_k,top_p,images,prompts,check,*,fused=True,fused_swiglu=False,cuda_graph=False):
    refs=[]
    for image in images:
        check();rgb=image.convert('RGB')
        refs.append((rgb.size,sha256(rgb.tobytes()).hexdigest()))
    sidecar=adapter.path.parent/'lm_head.safetensors'
    head_stamp=None
    if sidecar.is_file():
        st=sidecar.stat();head_stamp=(st.st_mtime_ns,st.st_ctime_ns,st.st_size)
    return ('magic-v4-fused' if fused else 'magic-v4',bool(fused_swiglu),bool(cuda_graph),ref.path,ref.signature,adapter.path,adapter.signature,head_stamp,prompt,ratio,seed,max_new,temperature,top_k,top_p,tuple(refs),tuple(sorted(prompts.items())))


def cache_caption(key,caption=None):
    with _CAPTION_LOCK:
        if caption is None:
            value=_CAPTIONS.get(key)
            if value is not None:_CAPTIONS.move_to_end(key)
            return value
        _CAPTIONS[key]=caption;_CAPTIONS.move_to_end(key)
        while len(_CAPTIONS)>_MAX_CAPTIONS:_CAPTIONS.popitem(last=False)
    return caption


def visual_inputs(model,images,check,device):
    result=[]
    for im in images:
        check();im=im.convert('RGB')
        if max(im.size)>1024:
            im=im.copy();im.thumbnail((1024,1024),Image.Resampling.BICUBIC)
            buf=BytesIO();im.save(buf,format='JPEG',quality=90);buf.seek(0);im=Image.open(buf).convert('RGB')
        frames=torch.from_numpy(np.array(im)).float()[None]/255
        patches,grid=patchify(frames,VISION)
        merged,deep=model.vision(patches.to(device),grid)
        result.append((merged.cpu(),tuple(x.cpu() for x in deep),grid))
    return result


@torch.inference_mode()
def magic_prompt(encoder,lora_name,prompt,width,height,seed,max_new,temperature,top_k,top_p,images,check,*,fused=True,fused_swiglu=True,cuda_graph=True):
    if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Enter an instruction for Magic Prompt.')
    if any(not isinstance(im,Image.Image) for im in images):raise ValueError('Expected Magic Prompt reference images.')
    if (type(max_new) is not int or not 1<=max_new<=4096 or type(top_k) is not int or not 0<=top_k<=1000
        or type(seed) is not int or not 0<=seed<=2**53-1 or not 0<=float(temperature)<=2 or not 0<float(top_p)<=1):raise ValueError('Invalid Magic Prompt sampling settings.')
    ref=checkpoint_ref(encoder,'text_encoder');adapter=resolve_adapter(lora_name)
    if images:
        reference_layout(images);ratio=aspect(*images[0].size)
    else:
        g=Geometry(width,height);ratio=aspect(g.width,g.height)
    prompts=system_prompts(adapter.path)
    log.info('Ideogram 4.6 · Magic Prompt · system prompts: %s','official sidecar' if (adapter.path.parent/'system_prompts.json').is_file() else 'published training prompts')
    key=caption_key(ref,adapter,prompt,ratio,seed,max_new,temperature,top_k,top_p,images,prompts,check,fused=fused,fused_swiglu=fused_swiglu,cuda_graph=cuda_graph)
    check();cached=cache_caption(key)
    if cached is not None:
        log.info('Ideogram 4.6 · Reused Magic Prompt caption');return cached
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('Magic Prompt requires a BF16-capable CUDA GPU in this version.')
    ram_check(ref)
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(Path(__file__).resolve().parents[1]/'assets'/'qwen-image-2.1'/'processor'/'tokenizer.json'))
    start=perf_counter();check();tower=load_text(ref.path,check);head=load_head(ref.path,adapter.path,tower.config,check)
    vision=None
    # Vision is only needed for edits, or for an adapter with visual targets.
    with safe_open(str(adapter.path),framework='pt',device='cpu') as ck:has_visual_adapter=visual_adapter(ck)
    if images or has_visual_adapter:
        with safe_open(str(ref.path),framework='pt',device='cpu') as ck:vision=load_vision(ck,spec=VISION)
    if fused:
        from .magic_fusion import fuse_magic_tower
        started=perf_counter()
        groups,skipped=fuse_magic_tower(tower,check,lambda n:ram_check(ref,n))
        log.info('Ideogram 4.6 · Magic Prompt · fused projections: %d groups, %d skipped · %.2fs preparation',groups,skipped,perf_counter()-started)
    if fused_swiglu:
        from .magic_fusion import enable_swiglu
        count=enable_swiglu(tower)
        log.info('Ideogram 4.6 · Magic Prompt · fused SwiGLU: %d layers',count)
    model=Generator(tower,head,vision).eval()
    device='cuda:0';c=tower.config
    with mount_magic(model,adapter,check):
        # Estimate prefill length before residency; image slots cover /32 pixels.
        text_bound=max_new+max(len(tokenizer.encode(p,add_special_tokens=False).ids) for p in prompts.values())+len(tokenizer.encode(prompt,add_special_tokens=False).ids)+128+32*len(images)
        vision_bound=sum(max(1,round(im.width*min(1,1024/max(im.size))/32))*max(1,round(im.height*min(1,1024/max(im.size))/32)) for im in images)
        capacity=text_bound+vision_bound+max_new
        if capacity>262144:raise ValueError('Magic Prompt exceeds Qwen context capacity.')
        # Two BF16 tensors per layer for the fixed KV cache. SDPA and LoRA prefill scratch are additional.
        reserve=max(512*MIB,4*c.layers*c.kv_heads*c.head*capacity+max(1,text_bound+vision_bound)*c.width*32)
        with phase(model,ref,'ideogram46.magic_prompt',reserve,check) as residency:
            features=visual_inputs(model,images,check,device) if images else []
            def run(system,user,refs):
                lay=layout(tokenizer,system,user,features if refs else [])
                label='edit' if refs else ('brief' if system==prompts['text_to_image_brief'] else 'caption')
                validate=brief_text if label=='brief' else lambda raw:clean_caption(raw,bool(refs))
                log.info('Ideogram 4.6 · Magic Prompt %s · %d input tokens',label,lay.ids.shape[1])
                return decode(model,tokenizer,lay,max_new,int(seed),float(temperature),int(top_k),float(top_p),check,device,validate=validate,label=label,cuda_graph=cuda_graph,residency=residency)
            caption=expand(run,prompt,ratio,images,prompts)
    # Same 2048 token limit as the real DiT conditioning, fail instead of truncating.
    tokenize(caption,references=bool(images),tokenizer=tokenizer)
    check()
    # Do not publish a cached caption if any source changed during inference.
    current=checkpoint_ref(encoder,'text_encoder');fresh_adapter=resolve_adapter(lora_name)
    if caption_key(current,fresh_adapter,prompt,ratio,seed,max_new,temperature,top_k,top_p,images,system_prompts(fresh_adapter.path),check,fused=fused,fused_swiglu=fused_swiglu,cuda_graph=cuda_graph)==key:
        cache_caption(key,caption)
    log.info('Ideogram 4.6 · Magic Prompt completed in %.2fs',perf_counter()-start)
    return caption
