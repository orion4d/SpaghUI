"""Sequential native T2I / image-reference generation for local inference."""
from collections import OrderedDict
from threading import RLock
from time import perf_counter
from math import sqrt
import torch
from PIL import Image
from studio_log import log
from ..values import component
from ..flux2_vae.weights import load_vae
from ..flux2_vae.tiling import choose_tile,available_vram,tiled_forward
from .geometry import Geometry,positions,MAX_REF
from .latent_norm import reference_tokens,denormalize
from .sampling import times,integrate,SAMPLERS
from .weights import load_transformer
from .text_encoder import tokenize,load_text
from .probe import phase
from .lora import mounted,TOKEN_CHUNK

MIB=2**20
GIB=2**30
_CACHE=OrderedDict()
_LOCK=RLock()
CACHE_LIMIT=64*MIB

def checkpoint_ref(value,kind):
    ref=component(value,kind)
    st=ref.path.stat()
    if (st.st_mtime_ns,st.st_size)!=ref.signature:raise ValueError('Checkpoint changed; reselect it.')
    if ref.loras and kind!='diffusion_model':raise ValueError('Model-only LoRA is supported on the Ideogram DiT, not this component.')
    return ref

def ram_check(ref,extra=0):
    import psutil
    vm=psutil.virtual_memory()
    # Checkpoint tensors are mmap-backed; budget additional conversion/scratch,
    # not a fictitious requirement that the entire checkpoint already fit free RAM.
    need=max(256*MIB,int(extra))
    if vm.available<need:raise ValueError(f'Ideogram needs another {need/MIB:.0f} MiB of free RAM.')
    if ref.ram_gib and psutil.Process().memory_info().rss+need>ref.ram_gib*GIB:
        raise ValueError('Selected process RAM budget is too small for this phase.')

def cached_features(ref,prompt,has_refs,check):
    key=(ref.path,ref.signature,prompt,has_refs)
    with _LOCK:
        value=_CACHE.get(key)
        if value is not None:
            _CACHE.move_to_end(key);log.info('Ideogram 4.6 · Reused prompt conditioning');return value
    ids=tokenize(prompt,references=has_refs)
    ram_check(ref,ids.shape[1]*53248*4)
    m=load_text(ref.path,check)
    with phase(m,ref,'ideogram46.qwen',max(512*MIB,ids.shape[1]*4096*64),check):
        value=m(ids.to('cuda:0'),check).contiguous().cpu()
    del m
    check()
    size=value.numel()*value.element_size()
    limit=min(CACHE_LIMIT,int(ref.ram_gib*GIB/32)) if ref.ram_gib else CACHE_LIMIT
    if size<=limit:
        with _LOCK:
            _CACHE[key]=value
            while sum(v.numel()*v.element_size() for v in _CACHE.values())>limit:_CACHE.popitem(last=False)
    return value

def reference_size(width,height):
    if min(width,height)<1:raise ValueError('Empty reference image.')
    factor=min(1.,sqrt(4096**2/(width*height)))
    w=max(32,int(width*factor)//32*32);h=max(32,int(height*factor)//32*32)
    Geometry(w,h)  # same official size/aspect bounds as output, after 32px snapping
    return w,h

def reference_layout(images):
    shapes=[reference_size(im.width,im.height) for im in images]
    grids=[(h//32,w//32) for w,h in shapes]
    if sum(h*w for h,w in grids)>MAX_REF:raise ValueError('Ideogram reference token budget exceeded (20480). Reduce the reference sizes.')
    return shapes,grids

def reserve_vae(w,h):
    # Highest-resolution activations and convolution scratch, not quadratic attention.
    return max(512*MIB,w*h*128*2*5)

def vae_tile(ref,model,width,height):
    weights=sum(p.numel()*p.element_size() for p in model.parameters())
    return choose_tile(width,height,available_vram(ref),weights)

def encode_refs(ref,images,shapes,check):
    if not images:return None
    import numpy as np
    m=load_vae(ref.path,'encoder',check)
    result=[]
    for i,(im,(w,h)) in enumerate(zip(images,shapes)):
        check();ram_check(ref,w*h*12)
        pixels=torch.from_numpy(np.array(im.convert('RGB').resize((w,h),Image.Resampling.BICUBIC),copy=True)).permute(2,0,1).unsqueeze(0)
        tile=vae_tile(ref,m,w,h)
        if tile:log.info('Ideogram 4.6 · VAE reference %d tiled (%d px)',i+1,tile)
        with phase(m,ref,'ideogram46.vae.encoder',reserve_vae(min(w,tile),min(h,tile)) if tile else reserve_vae(w,h),check):
            if tile:
                z=tiled_forward(m,pixels.to(torch.bfloat16).div_(127.5).sub_(1),role='encoder',edge=tile,check=check)
            else:z=m(pixels.to('cuda:0',dtype=torch.bfloat16).div_(127.5).sub_(1))
            result.append(reference_tokens(z).to('cpu',dtype=torch.bfloat16));del z
    del m
    return torch.cat(result,1)

def attention_chunk(tokens,heads=18):
    # Bound a possible math-SDPA fallback's FP32 score workspace to ~128 MiB.
    return max(1,min(tokens,1024,(128*MIB)//(4*heads*tokens)))

def dit_workspace(tokens,text_tokens,scratch_width,chunk):
    # QKV, FF activations, conditioning, residuals and potential math SDPA.
    return (384*MIB + tokens*2*(4608*12+12288*4)
            + text_tokens*53248*2 + 4*18*tokens*chunk*2
            + 4*min(tokens,TOKEN_CHUNK)*scratch_width)

def sample_tokens(model,text,refs,geometry,grids,seed,steps,check,device='cuda:0',*,sampler='euler'):
    # Seed is CPU-based for repeatability across supported CUDA devices.
    rng=torch.Generator(device='cpu').manual_seed(int(seed))
    z=torch.randn((1,geometry.tokens,128),generator=rng,dtype=torch.float32).to(device)
    text=text.to(device,dtype=torch.bfloat16)
    refs=None if refs is None else refs.to(device,dtype=torch.bfloat16)
    pos=positions(text.shape[1],grids,geometry.grid,device)
    chunk=attention_chunk(pos.shape[0]);schedule=times(geometry,steps)
    def report(i):
        if device.startswith('cuda'):torch.cuda.synchronize(device)
        log.info('Ideogram 4.6 · Step %d/%d',i,steps)
        getattr(check,'report',lambda _:None)(.15+.75*i/steps)
    return integrate(lambda x,t:model(text,refs,x,t,pos,chunk=chunk,check=check),z,schedule,check,report,sampler=sampler,rng=rng).cpu()

def decode_image(ref,tokens,geometry,check):
    check();ram_check(ref,geometry.width*geometry.height*12)
    m=load_vae(ref.path,'decoder',check)
    w,h=geometry.width,geometry.height
    tile=vae_tile(ref,m,w,h)
    if tile:
        ram_check(ref,w*h*32)
        log.info('Ideogram 4.6 · VAE decode tiled (%d px)',tile)
    with phase(m,ref,'ideogram46.vae.decoder',reserve_vae(min(w,tile),min(h,tile)) if tile else reserve_vae(w,h),check):
        if tile:
            z=denormalize(tokens.cpu(),geometry.grid).to(torch.bfloat16)
            image=tiled_forward(m,z,role='decoder',edge=tile,check=check)
        else:
            z=denormalize(tokens.to('cuda:0'),geometry.grid).to(torch.bfloat16)
            image=m(z).float()
        if not torch.isfinite(image).all():raise ValueError('VAE returned nonfinite pixels.')
        pixels=image[0].add_(1).mul_(127.5).clamp_(0,255).round_().to(torch.uint8).permute(1,2,0).contiguous().cpu().numpy()
        del image,z
    del m
    return Image.fromarray(pixels,'RGB')

@torch.inference_mode()
def generate(dit,text,vae,prompt,width,height,seed,steps,images,check,*,sampler="euler"):
    if sampler not in SAMPLERS:raise ValueError(f"Unsupported Ideogram sampler: {sampler}")
    g=Geometry(width,height)
    width,height=g.width,g.height
    if type(steps) is not int or not 1<=steps<=200 or type(seed) is not int or not 0<=seed<=2**53-1:raise ValueError('Invalid steps or seed.')
    if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Enter an Ideogram caption.')
    if any(not isinstance(im,Image.Image) for im in images):raise ValueError('Expected reference images.')
    shapes,grids=reference_layout(images)
    dit=checkpoint_ref(dit,'diffusion_model');text=checkpoint_ref(text,'text_encoder');vae=checkpoint_ref(vae,'vae')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('Ideogram requires a BF16-capable CUDA GPU in this version.')
    # Validate text before expensive model allocations.
    tokenize(prompt,references=bool(images))
    check();start=perf_counter();log.info('Ideogram 4.6 · %dx%d · %d steps · %s · %d references · seed %d',width,height,steps,sampler,len(images),seed)
    features=cached_features(text,prompt,bool(images),check)
    refs=encode_refs(vae,images,shapes,check)
    nt=features.shape[1]+g.tokens+sum(h*w for h,w in grids)
    ram_check(dit,256*MIB)
    m=load_transformer(dit.path,check)
    ram_check(dit)
    with mounted(m,dit.loras,check) as (adapter_bytes,scratch):
        with phase(m,dit,'ideogram46.dit',dit_workspace(nt,features.shape[1],scratch,attention_chunk(nt)),check):
            result=sample_tokens(m,features,refs,g,grids,seed,steps,check,sampler=sampler)
    del m,features,refs
    image=decode_image(vae,result,g,check);del result
    check()
    log.info('Ideogram 4.6 · completed in %.2fs',perf_counter()-start)
    getattr(check,'report',lambda _:None)(1.)
    return image
