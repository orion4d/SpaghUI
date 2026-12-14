"""Typed graph stages for LTX. Only CPU results survive individual GPU phases.

The native checkpoint picker is reused through its existing folder registry.
The graph wrappers use SpaghUI's existing conditioning/latent socket types.
"""
from dataclasses import dataclass
from collections import OrderedDict
from threading import RLock
from time import perf_counter
from pathlib import Path
import math
from ..values import QwenCheckpoint, QwenConditioning, QwenLatent, component
from .weights import inspect
from .values import Geometry, AVLatent
from .sampling import PROFILES
from studio_log import log

UPSCALER_KIND='latent_upscale_model'
CACHE_LIMIT=64*2**20
_CACHE=OrderedDict()
_MANIFESTS=OrderedDict()
_LOCK=RLock()


def checked(refs, checkpoint):
    import psutil
    caps=[r.ram_gib for r in refs if isinstance(r,QwenCheckpoint) and r.ram_gib]
    proc=psutil.Process()
    def check():
        checkpoint()
        if caps and proc.memory_info().rss>min(caps)*2**30:
            raise ValueError('LTX process RAM budget exceeded.')
        if psutil.virtual_memory().available<512*2**20:
            raise ValueError('LTX requires 512 MiB available system RAM.')
    check()
    return check


def verified(value,kind,role,check):
    if not isinstance(value,QwenCheckpoint):raise ValueError(f'Connect the LTX {role} checkpoint.')
    ref=component(value,kind)
    check();stamp=ref.path.stat()
    if ref.loras and role!='dit':raise ValueError(f'LTX {role}: only diffusion-model LoRAs are supported.')
    if (stamp.st_mtime_ns,stamp.st_size)!=tuple(ref.signature[:2]):raise ValueError(f'Checkpoint changed: {ref.path}. Reselect it.')
    key=(role,str(ref.path.resolve()),stamp.st_mtime_ns,stamp.st_ctime_ns,stamp.st_size)
    with _LOCK:
        if key in _MANIFESTS:
            _MANIFESTS.move_to_end(key);manifest=_MANIFESTS[key]
        else:
            manifest=inspect(ref.path,role,check=check)
            after=ref.path.stat()
            if (after.st_mtime_ns,after.st_ctime_ns,after.st_size)!=key[2:]:raise ValueError(f'Checkpoint changed while inspecting: {ref.path}')
            _MANIFESTS[key]=manifest
            while len(_MANIFESTS)>16:_MANIFESTS.popitem(last=False)
    check()
    return ref,manifest


def upscaler_loader(path,vram,ram,mode,*,checkpoint):
    ref=QwenCheckpoint.from_path(UPSCALER_KIND,path,vram,ram,mode)
    verified(ref,UPSCALER_KIND,'upscaler',checked((ref,),checkpoint))
    return ref


def text_key(ref,prompt):
    # Tokenizer is embedded in the same file. Include ctime to catch replacements
    # preserving size/mtime. No cache on disk; no guide images in text cache.
    s=ref.path.stat()
    return ('ltx25-text-v2',str(ref.path.resolve()),s.st_mtime_ns,s.st_ctime_ns,s.st_size,prompt)


def context_bytes(value):
    return sum(t.numel()*t.element_size() for t in (value.video,value.audio))


def clear_text_cache():
    with _LOCK:_CACHE.clear()


def cached_text(ref,manifest,prompt,check,encoder=None):
    from .runtime import encode_text,check_identity
    if encoder is None:encoder=encode_text
    key=text_key(ref,prompt)
    with _LOCK:
        check();check_identity(manifest)
        if key in _CACHE:
            _CACHE.move_to_end(key);log.info('LTX-2.5 · Reused prompt conditioning')
            return _CACHE[key]
        value,_=encoder(manifest,prompt,ref.vram_gib,ref.memory_mode,check)
        check();check_identity(manifest)
        if key!=text_key(ref,prompt):raise ValueError('LTX text encoder changed while encoding.')
        if any(t.device.type!='cpu' for t in (value.video,value.audio)):raise ValueError('LTX conditioning cache must be CPU-backed.')
        size=context_bytes(value)
        # Never retain old weights or latent activations. Bound actual tensor bytes.
        for old in tuple(_CACHE):
            if old[1]==key[1] and old[2:5]!=key[2:5]:del _CACHE[old]
        if size<=CACHE_LIMIT:
            while _CACHE and sum(context_bytes(v) for v in _CACHE.values())+size>CACHE_LIMIT:_CACHE.popitem(last=False)
            _CACHE[key]=value
        return value


@dataclass(frozen=True)
class TextConditioning(QwenConditioning):
    source: QwenCheckpoint|None=None
    prompt: str=''
    cache_key: tuple=()


@dataclass(frozen=True)
class LatentRequest(QwenLatent):
    geometry: Geometry|None=None
    profile: str='direct'
    video_vae: QwenCheckpoint|None=None
    audio_vae: QwenCheckpoint|None=None
    images: tuple=()
    strengths: tuple=()


@dataclass(frozen=True)
class SampledLatent(QwenLatent):
    geometry: Geometry|None=None
    video_vae: QwenCheckpoint|None=None
    audio_vae: QwenCheckpoint|None=None


def text_encode(encoder,prompt,*,checkpoint):
    check=checked((encoder,),checkpoint)
    ref,manifest=verified(encoder,'text_encoder','text',check)
    value=cached_text(ref,manifest,prompt,check)
    # ProjectedText exposes shape for the existing graph preview; both projections remain available.
    return TextConditioning(ref.identity,value,'ltx25',ref,prompt,text_key(ref,prompt))


def make_request(video,audio,width,height,frames,fps,profile,images,strengths,checkpoint):
    from .decode import geometry_for_audio
    from PIL import Image
    if any(type(x) not in (int,float) or not math.isfinite(x) or int(x)!=x for x in (width,height,frames)):raise ValueError('LTX dimensions and frame count must be integers.')
    if profile not in ('direct','t2va','i2va','fl2va'):raise ValueError('Invalid LTX generation profile.')
    required={'direct':0,'t2va':0,'i2va':1,'fl2va':2}[profile]
    if len(images)!=required or len(strengths)!=({'i2va':2,'fl2va':2}.get(profile,0)):raise ValueError('Incorrect LTX guide count.')
    for i,im in enumerate(images):
        if not isinstance(im,Image.Image):raise ValueError(f'LTX {profile.upper()}: connect {"First Image" if i==0 else "Last Image"}.')
    if any(not math.isfinite(x) or not 0<=x<=1 for x in strengths):raise ValueError('LTX guide strength must be in [0,1].')
    check=checked((video,audio),checkpoint)
    ar,am=verified(audio,'vae','audio',check)
    vr,vm=verified(video,'vae','video',check)
    g=geometry_for_audio(am,int(width),int(height),int(frames),fps)
    if profile in ('t2va','i2va'):g.half()
    if profile=='fl2va' and g.frames<9:raise ValueError('FL2VA requires at least 9 frames.')
    from .video_vae import VideoConfig
    from .weights import opened
    with opened(vm.path,'video') as (ck,p):VideoConfig.read(ck,p+'decoder.')
    with opened(am.path,'audio') as (ck,p):
        from .audio_vae import audio_config
        if 'bwe' not in audio_config(ck,p)[2]:raise ValueError('LTX-2.5 requires the BWE vocoder.')
    return LatentRequest(g.width,g.height,None,'ltx25',g,profile,vr,ar,tuple(im.copy() for im in images),tuple(strengths)),g.fps


def sample(dit,request,conditioning,upscaler,seed,finish_seed,*,checkpoint):
    from .runtime import connect_text,run_dit
    from .guides import Guide,compress_image,encode_guide
    from .upscale import upscale_pass
    if not isinstance(request,LatentRequest):raise ValueError('Connect an LTX AV Latent request.')
    mode=request.profile;g=request.geometry
    if mode in ('t2va','i2va') and upscaler is None:raise ValueError('Connect Load LTX Latent Upscaler; use the separate direct workflow for one pass.')
    if mode not in ('t2va','i2va') and upscaler is not None:raise ValueError('Direct and FL2VA do not use an upscaler.')
    for s in (seed,finish_seed):
        if int(s)!=s or not 0<=s<2**64:raise ValueError('LTX seed must be an unsigned integer.')
    check=checked((dit,request.video_vae,request.audio_vae,upscaler),checkpoint)
    dr,dm=verified(dit,'diffusion_model','dit',check)
    vr,vm=verified(request.video_vae,'vae','video',check)
    verified(request.audio_vae,'vae','audio',check)
    if upscaler is not None:ur,um=verified(upscaler,UPSCALER_KIND,'upscaler',check)
    # Resolve the expensive text node only after validating all model/guide inputs.
    if callable(conditioning):conditioning=conditioning()
    if not isinstance(conditioning,TextConditioning) or conditioning.source is None:raise ValueError('Connect LTX Text Encode.')
    check=checked((dit,request.video_vae,request.audio_vae,conditioning.source,upscaler),checkpoint)
    verified(conditioning.source,'text_encoder','text',check)
    if conditioning.cache_key!=text_key(conditioning.source,conditioning.prompt):raise ValueError('LTX text encoder changed after encoding; run Text Encode again.')
    def args(r):return r.vram_gib,r.memory_mode,check
    # Preflight the text/DiT projection widths and required decoder profile on CPU.
    from .weights import opened,shape
    from .transformer import AVConfig
    with opened(dm.path,'dit') as (ck,p):
        AVConfig.from_checkpoint(ck)
        for name,value in (('video',conditioning.embeddings.video),('audio',conditioning.embeddings.audio)):
            expected=shape(ck,p+name+'_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight')[1]
            if value.shape[-1]!=expected:raise ValueError(f'LTX {name} text projection width does not match the selected DiT.')
        from .lora import plan
        lora_plan=plan(ck,p,dr.loras,check) if dr.loras else ()
    ctx=connect_text(dm,conditioning.embeddings,*args(dr),lora_plan=lora_plan)
    images=tuple(compress_image(im,check) for im in request.images)
    def guides(geometry,finish=False):
        if mode=='i2va':return (Guide(encode_guide(vm,images[0],geometry,*args(vr)),0,request.strengths[int(finish)]),)
        if mode=='fl2va':return tuple(Guide(encode_guide(vm,im,geometry,*args(vr)),frame,strength) for im,frame,strength in zip(images,(0,g.frames-1),request.strengths))
        return ()
    low=g.half() if mode in ('t2va','i2va') else g
    profile=PROFILES[mode];guide_mode=mode if images else None
    log.info('LTX %s · pass 1/%d · %dx%d · %d steps · seed %d',mode.upper(),len(profile),low.width,low.height,len(profile[0].sigmas)-1,seed)
    report=getattr(checkpoint,'report',lambda _:None)
    report(0.)
    steps=sum(len(p.sigmas)-1 for p in profile)
    latent,_=run_dit(dm,ctx,low,*args(dr),profile=profile[0],seed=int(seed),guides=guides(low),guide_mode=guide_mode,lora_plan=lora_plan,progress=lambda i:report(i/steps))
    if len(profile)==2:
        latent=upscale_pass(um,vm,latent,g,*args(ur))
        log.info('LTX %s · pass 2/2 · %dx%d · %d steps · seed %d',mode.upper(),g.width,g.height,len(profile[1].sigmas)-1,finish_seed)
        latent,_=run_dit(dm,ctx,g,*args(dr),profile=profile[1],seed=int(finish_seed),initial=latent,guides=guides(g,True),guide_mode=guide_mode,lora_plan=lora_plan,progress=lambda i:report((len(profile[0].sigmas)-1+i)/steps))
    report(1.)
    return SampledLatent(g.width,g.height,latent,'ltx25',g,vr,request.audio_vae)


def decode(video,audio,latent,seed,policy,*,checkpoint):
    from .decode import decode_audio,decode_video,to_media
    if not isinstance(latent,SampledLatent) or not isinstance(latent.samples,AVLatent):raise ValueError('Connect a sampled LTX AV latent.')
    check=checked((video,audio),checkpoint)
    vr,vm=verified(video,'vae','video',check);ar,am=verified(audio,'vae','audio',check)
    if vr.identity!=latent.video_vae.identity or ar.identity!=latent.audio_vae.identity:raise ValueError('Use the same LTX VAEs as the AV Latent request.')
    if int(seed)!=seed or not 0<=seed<2**64:raise ValueError('Invalid decoder seed.')
    log.info('LTX-2.5 · Decoding audio')
    wave,rate,_=decode_audio(am,latent.samples.audio,ar.vram_gib,ar.memory_mode,check)
    log.info('LTX-2.5 · Decoding video')
    started=perf_counter()
    frames=decode_video(vm,latent.samples.video,vr.vram_gib,vr.memory_mode,check,seed=int(seed),policy=policy)
    log.info('LTX-2.5 · Video decoded in %.2fs',perf_counter()-started)
    return to_media(frames,wave,rate,latent.geometry,check)
