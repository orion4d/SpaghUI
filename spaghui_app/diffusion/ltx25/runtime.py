"""Native text and AV diffusion phases with scoped device residency."""
from contextlib import contextmanager
from time import perf_counter
import torch
from .weights import opened, shape, json_metadata
from .gemma4 import (TextConfig, tokenizer_from_checkpoint, tokenize_prompt, load_embedding,
                     load_text_tower, load_projection, ProjectedText)
from .transformer import AVConfig, load_connector, load_transformer
from .values import Geometry, AVLatent
from .sampling import PROFILES, sample_pair
from studio_log import log

MIB=2**20
GIB=2**30


def check_identity(manifest):
    from pathlib import Path
    s=Path(manifest.path).stat()
    if (s.st_size,s.st_mtime_ns)!=(manifest.size,manifest.mtime_ns) or (getattr(manifest,'ctime_ns',None) is not None and s.st_ctime_ns!=manifest.ctime_ns):
        raise ValueError(f'Checkpoint changed after inspection: {manifest.path}')


def attention_chunk(available,keys,heads,query,minimum=16):
    # Conservative FP32 score workspace for the generic SDPA fallback.
    # CUDA fused kernels may need less; never assume a particular GPU model.
    if min(keys,heads,query)<=0:raise ValueError('Invalid attention dimensions.')
    scores=max(0,available)//max(1,8*keys*heads)
    if scores<min(query,minimum):raise ValueError('Not enough memory for minimum attention query block.')
    return min(query,1024,max(minimum,int(scores)))


def dit_workspace(video_tokens, video_width, audio_tokens, audio_width, text_tokens, guided=False):
    # Guided AdaLN tables now stay frame-wise, rather than one dense table per
    # spatial token. Allow extra headroom for mask and affine temporaries.
    # This is an activation reserve, not a limit on model or output dimensions.
    return max(512*MIB,(36 if guided else 24)*video_tokens*video_width+24*(audio_tokens*audio_width+text_tokens*(video_width+audio_width)))


def require_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('LTX-2.5 requires a CUDA device with BF16 support.')


def park_other_models():
    # The server serializes graph execution. Only consult the common runtime
    # if already imported; don't initialize another backend or drop its CPU cache.
    import sys
    require_cuda()
    common=getattr(sys.modules.get('diffusion.qwen21'),'runtime',None)
    if common is not None and any(getattr(common,n,None) is not None for n in ('transformer','vae','vae_encoder')):
        common.park_inactive('ltx25')


def auto_dit_budget(total_bytes):
    """Dynamic DiT cap, with physical VRAM left for transient activations.

    Calibrated against the 16 GiB Windows test: 10 GiB manual avoids
    shared-memory spill. Preserve proportionally more capacity on larger
    cards; this is a conservative starting policy, not a measured peak.
    """
    if total_bytes <= 0:
        raise ValueError('Invalid CUDA memory capacity.')
    reserve = min(6 * GIB, total_bytes * 3 // 8)
    return (total_bytes - reserve) / GIB


def resolve_dit_budget(budget, mode, total_bytes):
    # A nonzero setting is authoritative. Full GPU is an explicit opt-in.
    return auto_dit_budget(total_bytes) if budget == 0 and mode == 'dynamic' else budget


def free_bytes(budget):
    require_cuda()
    free,_=torch.cuda.mem_get_info(0)
    alloc=torch.cuda.memory_allocated(0);reserved=torch.cuda.memory_reserved(0)
    free+=max(0,reserved-alloc)
    if budget:free=min(free,int(budget*GIB)-alloc)
    return max(0,free-384*MIB)


@contextmanager
def stage_model(module,tag,budget,workspace,mode,check):
    from .memory import residency
    check()
    log.debug('LTX-2.5 · %s · reserve %.0f MiB',tag,workspace/MIB)
    with residency(module,tag,budget,workspace,check,mode):
        yield module
    check()


@torch.inference_mode()
def encode_text(manifest,prompt,budget,mode,check):
    park_other_models();check_identity(manifest);device='cuda:0';dtype=torch.bfloat16
    with opened(manifest.path,'text') as (ck,p):
        cfg=TextConfig.from_checkpoint(ck)
        tokenizer=tokenizer_from_checkpoint(ck);ids,mask=tokenize_prompt(tokenizer,prompt)
        n=ids.shape[1];real=int(mask.sum());vocab=shape(ck,p+'embed_tokens.weight')[0]
        if ids.min()<0 or ids.max()>=vocab:raise ValueError('Gemma tokenizer emitted an out-of-range token.')
        # The intermediate tensor is kept on CPU. Refuse impossible lengths
        # before materializing the full text tower.
        needed=n*max(cfg.intermediate*6,cfg.width*16)+real*cfg.width*(cfg.layers+1)*2
        workspace=max(384*MIB,n*cfg.intermediate*12)
        if free_bytes(budget)<workspace:raise ValueError(f'Gemma prompt needs estimated {workspace/MIB:.0f} MiB activation reserve.')
        import psutil
        if psutil.virtual_memory().available<needed+512*MIB:raise ValueError('Insufficient RAM for Gemma intermediate activations.')
        ids,mask=ids.to(device),mask.to(device)
        emb=load_embedding(ck,p,cfg)
        with stage_model(emb,'ltx25.gemma.embedding',budget,256*MIB,mode,check):
            x=(emb(ids).to(dtype)*cfg.width**.5)
        del emb
        tower=load_text_tower(ck,p,cfg,check)
        with stage_model(tower,'ltx25.gemma.layers',budget,workspace,mode,check):
            chunk=attention_chunk(min(free_bytes(budget),workspace//2),n,cfg.heads,n)
            features=tower(x,mask,chunk=chunk,check=check)
        del tower,x
        result=[]
        # Process projections one at a time; split input by tokens, not channels.
        for kind in ('video','audio'):
            check();layer=load_projection(ck,kind,cfg)
            chunk_tokens=max(1,min(64,real))
            reserve=max(256*MIB,chunk_tokens*layer.in_features*12)
            with stage_model(layer,'ltx25.gemma.'+kind,budget,reserve,mode,check):
                output=[]
                for i in range(0,real,chunk_tokens):
                    check();z=features[:,i:i+chunk_tokens].to(device=device,dtype=dtype)
                    output.append(layer(z*(layer.out_features/cfg.width)**.5).cpu())
                result.append(torch.cat(output,1))
            del layer
        report={'tokens':ids[0,mask[0]].cpu().tolist(),'padded_tokens':n,'layers':cfg.layers}
    check_identity(manifest)
    return ProjectedText(*result,real),report


@torch.inference_mode()
def connect_text(manifest,text,budget,mode,check,*,lora_plan=()):
    from .lora import mounted, workspace_bytes
    park_other_models();check_identity(manifest);out=[]
    with opened(manifest.path,'dit') as (ck,p):
        cfg=AVConfig.from_checkpoint(ck)
        for name,value in [('video',text.video),('audio',text.audio)]:
            model=load_connector(ck,p,name,cfg,check)
            n=max(cfg.connector_min,value.shape[1]);workspace=max(384*MIB,n*model.width*24)
            with mounted(model,lora_plan,name,p,check) as scratch:
                reserve=workspace+workspace_bytes(n,scratch)
                with stage_model(model,'ltx25.connector.'+name,budget,reserve,mode,check):
                    chunk=attention_chunk(min(free_bytes(budget),workspace//2),n,model.heads,n)
                    x=model(value.to('cuda:0',torch.bfloat16),chunk=chunk,check=check)
                    out.append(x.cpu())
            del model,x
    check_identity(manifest);return tuple(out)


def initial_noise(g,seed,device='cpu',dtype=torch.float32):
    if type(seed) is not int or not 0<=seed<2**64:raise ValueError('Invalid unsigned 64-bit seed.')
    gen=torch.Generator(device='cpu').manual_seed(seed)
    return tuple(torch.randn(s,generator=gen,dtype=torch.float32).to(device=device,dtype=dtype) for s in (g.video_shape,g.audio_shape))


def prepare_pass(noise_video,noise_audio,profile,initial=None):
    sigma=profile.sigmas[0]
    if initial is None:
        if sigma!=1.:raise ValueError('Non-unit initial sigma requires a previous AV latent.')
        return noise_video,noise_audio
    result=[]
    for clean,noise in zip((initial.video,initial.audio),(noise_video,noise_audio)):
        if clean.shape!=noise.shape:raise ValueError('LTX initial latent shape mismatch.')
        result.append((1-sigma)*clean.to(noise)+sigma*noise)
    return tuple(result)


def prepare_guidance(g,initial,guides,guide_mode,profile):
    from .guides import first_frame_anchor,append_guides
    if initial is not None and (profile is None or initial.geometry!=g):raise ValueError('LTX initial latent must match sampling geometry and profile.')
    if profile is not None and profile.sigmas[0]!=1. and initial is None:raise ValueError('LTX finishing pass requires the first-pass latent.')
    if not guides:
        if guide_mode is not None:raise ValueError('LTX guide image missing.')
        return None,None,(),()
    if profile is None:raise ValueError('LTX guide needs a sampling profile.')
    base=initial.video if initial is not None else torch.zeros(g.video_shape,dtype=torch.float32)
    if guide_mode=='i2va' and len(guides)==1:
        clean,mask=first_frame_anchor(base,guides[0],g);return clean,mask,(),()
    if guide_mode=='fl2va' and initial is None:
        clean,mask=append_guides(base,g,guides);return clean,mask,tuple(v.frame for v in guides),tuple(v.strength for v in guides)
    raise ValueError('Invalid LTX guide mode or count.')


@torch.inference_mode()
def sample_model(model,context,g,profile,seed,*,initial=None,guidance=(None,None,(),()),device='cpu',dtype=torch.float32,chunk=128,check=lambda:None,progress=None):
    """Device-independent sampling core. CUDA residency is the caller's responsibility."""
    from .guides import masked_input,masked_velocity
    clean,mask,guide_frames,strengths=guidance
    video,audio=initial_noise(g,seed,device,dtype)
    if mask is None:
        if profile is not None:video,audio=prepare_pass(video,audio,profile,initial)
    else:
        if guide_frames:
            gen=torch.Generator(device='cpu').manual_seed(seed)
            video=torch.randn(clean.shape,generator=gen,dtype=torch.float32).to(video)
            audio=torch.randn(g.audio_shape,generator=gen,dtype=torch.float32).to(audio)
        clean=clean.to(video);mask=mask.to(device=video.device)
        sigma=profile.sigmas[0];video=(1-sigma)*clean+sigma*video
        if initial is not None:audio=(1-sigma)*initial.audio.to(audio)+sigma*audio
    context=tuple(x.to(video) for x in context)
    step_started=0.
    def predict(v,a,s):
        nonlocal step_started
        step_started=perf_counter()
        check();log.debug('LTX-2.5 · DiT sigma %.6f',s)
        if mask is None:return model(v,a,g,context,s,chunk=chunk,check=check)
        model_v=masked_input(v,clean,mask)
        vv,av=model(model_v,a,g,context,s,chunk=chunk,check=check,video_mask=mask,guide_frames=guide_frames,guide_strengths=strengths)
        return masked_velocity(v,model_v,vv,clean,mask,s),av
    def completed_step(i,s,n,noise):
        # Report after the update has completed, not when it was queued on CUDA.
        if video.is_cuda:torch.cuda.synchronize(video.device)
        log.info('LTX-2.5 · Step %d/%d · %.2fs',i+1,len(profile.sigmas)-1,perf_counter()-step_started)
        if progress is not None:progress(i+1)
    if profile is None:video,audio=predict(video,audio,1.)
    else:video,audio=sample_pair(video,audio,predict,profile,seed,checkpoint=check,trace=completed_step)
    if mask is not None:video=torch.where(mask==0,clean,video)[:,:,:g.video_shape[2]].contiguous()
    return AVLatent(g,video.cpu(),audio.cpu())


@torch.inference_mode()
def run_dit(manifest,context,g,budget,mode,check,*,steps=1,seed=12345,profile=None,initial=None,guides=(),guide_mode=None,progress=None,lora_plan=()):
    from .memory import tensor_result
    from .lora import mounted, workspace_bytes
    if profile is None:
        if steps not in (1,8):raise ValueError('Diagnostic permits one velocity evaluation or eight distilled steps.')
        if steps==8:profile=PROFILES['direct'][0]
    else:
        if profile not in tuple(p for passes in PROFILES.values() for p in passes):raise ValueError('Unknown LTX sampling pass.')
        steps=len(profile.sigmas)-1
    park_other_models();guidance=prepare_guidance(g,initial,guides,guide_mode,profile)
    if budget == 0 and mode == 'dynamic':
        _, total = torch.cuda.mem_get_info(0)
        budget = resolve_dit_budget(budget, mode, total)
        log.debug('LTX-2.5 · DiT automatic budget %.2f GiB / %.2f GiB total · headroom %.2f GiB',budget,total/GIB,total/GIB-budget)
    check_identity(manifest)
    with opened(manifest.path,'dit') as (ck,p):model=load_transformer(ck,p,check=check)
    first=model.blocks[0];v,a=first.vdim,first.adim;nv=g.video_tokens+len(guidance[2])*g.video_shape[3]*g.video_shape[4];na=g.audio_shape[2]
    text_n=max(x.shape[1] for x in context)
    workspace=dit_workspace(nv,v,na,a,text_n,guidance[1] is not None)
    with mounted(model,lora_plan,'dit',p,check) as scratch:
        reserve=workspace+workspace_bytes(max(nv,na,text_n),scratch)
        with stage_model(model,'ltx25.dit',budget,reserve,mode,check):
            chunk=attention_chunk(min(free_bytes(budget),workspace//2),max(nv,na,text_n),max(model.cfg.video_heads,model.cfg.audio_heads),max(nv,na))
            latent=sample_model(model,context,g,profile,seed,initial=initial,guidance=guidance,device='cuda:0',dtype=torch.bfloat16,chunk=chunk,check=check,progress=progress)
            result={'blocks':len(model.blocks),'attention_chunk':chunk,'evaluations':steps,
                    'video':tensor_result(latent.video),'audio':tensor_result(latent.audio),'seed':seed,
                    'output':'velocity at sigma=1' if profile is None else 'sampled AV latents; no VAE decode', 'sigmas':list(profile.sigmas) if profile else [1.]}
    del model
    check_identity(manifest);return latent,result
