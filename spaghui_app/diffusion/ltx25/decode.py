"""Native audiovisual media decode. Build Video alone owns export/preview."""
import math
import torch
from .weights import opened
from .runtime import stage_model,check_identity,free_bytes,park_other_models
from .audio_vae import audio_config,load_audio_decoder,load_vocoder,align_waveform
from .video_vae import VideoConfig,load_video_decoder
from .values import Geometry
from .tiling import require_host_shape,tile_core
from studio_log import log

MIB=2**20


def require_memory(budget,workspace,phase):
    if free_bytes(budget)<workspace:raise ValueError(f'{phase}: estimated activation reserve {workspace/MIB:.0f} MiB exceeds available VRAM. Reduce dimensions or raise the budget.')


def geometry_for_audio(manifest,width,height,frames,fps):
    with opened(manifest.path,'audio') as (ck,p):_,clock,_=audio_config(ck,p)
    if not clock.causal or clock.downsample!=4:raise ValueError('Only the causal LTX-2.5 audio clock is supported in this profile.')
    return Geometry(width,height,frames,fps,clock.channels,clock.bins,clock.rate)


@torch.inference_mode()
def decode_audio(manifest,latent,budget,mode,check):
    park_other_models();check_identity(manifest)
    with opened(manifest.path,'audio') as (ck,p):model,clock,cfg=load_audio_decoder(ck,p,check)
    workspace=max(384*MIB,latent.shape[2]*clock.bins*clock.downsample**2*512*16)
    require_memory(budget,workspace,'LTX audio decoder')
    with stage_model(model,'ltx25.audio.decoder',budget,workspace,mode,check):mel=model(latent.to('cuda:0',torch.bfloat16),check).cpu()
    del model
    check_identity(manifest)
    with opened(manifest.path,'audio') as (ck,p):model=load_vocoder(ck,cfg,check)
    # Conservative reserve for FP32 alias-free waveform features; no co-resident decoder.
    low_len=mel.shape[2]*math.prod(model.low.rates);high_len=low_len*model.output_rate//model.input_rate
    workspace=max(512*MIB,high_len*128*16)
    require_memory(budget,workspace,'LTX vocoder')
    with stage_model(model,'ltx25.audio.vocoder',budget,workspace,mode,check):wave=model(mel.to('cuda:0'),check)[0].float().cpu()
    rate=model.output_rate;del model
    check_identity(manifest)
    if not torch.isfinite(wave).all():raise ValueError('LTX vocoder returned nonfinite samples.')
    return wave,rate,tuple(mel.shape)


def decoder_plan(cfg,grid,available,weight_reserve,policy='auto'):
    """Size every decoder stage independently, leaving allocator headroom.

    Return a per-stage cap (four deterministic stages + diffusion stage).
    Keep the weight reserve separate from the feature workspace.
    """
    if policy not in ('auto','full','tiled'):raise ValueError('Invalid DiffVAE decode policy.')
    full=cfg.workspace(grid);room=available-weight_reserve
    if policy!='tiled' and full<=room:return 'full',full,0
    if policy=='full':raise ValueError('Full-volume DiffVAE does not fit the selected VRAM budget.')
    base=768*MIB
    # Extra margin for the CUDA kernel workspace and WDDM. Do not spend all
    # physical free VRAM on a tensor estimate.
    usable=(room-base)*9//10
    if usable<1:raise ValueError('Insufficient VRAM for DiffVAE tile activations and weights.')
    cur=cfg.padded(grid);peak=0;caps=[]
    for i,(k,stride) in enumerate(zip(cfg.kernels,cfg.strides)):
        width=cfg.widths[i]
        # Includes Q/K/V, residual, projection, RoPE/normalization scratch,
        # and a full pixel shuffle when this stage fits on device.
        per_token=max(width*64,width*8+math.prod(stride)*cfg.widths[i+1]*8)
        cap=usable//per_token
        tile_core(cur,k,cap)
        peak=max(peak,min(cap,math.prod(cur))*per_token)
        caps.append(cap)
        cur=tuple(n*s-(s-1 if j==0 else 0) for j,(n,s) in enumerate(zip(cur,stride)))
    cur=(min(cur[0],max(1+(grid[0]-1)*8,cfg.stage5_kernel[0])),cur[1],cur[2])
    # Stage five has no large shuffle. RC7/8 bound QKV, RoPE, context
    # projection and MLP scratch by row chunks. On roomy GPUs the measured
    # peaks leave space for larger tiles: allow 12 rather than 16 BF16
    # feature-width buffers, in addition to independent context/pixel
    # storage and the global allocator margin. Preserve the conservative
    # estimate on small cards and small manual budgets; interpolate between
    # 8 and 12 GiB of room after reserving the model weights.
    roomy=max(0,min(4*2**30,room-8*2**30))
    feature_factor=32-8*roomy//(4*2**30)
    per_token=feature_factor*cfg.stage5_width+8*cfg.widths[-1]+8*cfg.out_channels*cfg.patch**2
    cap=usable//per_token;tile_core(cur,cfg.stage5_kernel,cap);caps.append(cap)
    peak=max(peak,min(cap,math.prod(cur))*per_token)
    return 'tiled',base+peak,tuple(caps)


def model_reserve(model,mode):
    from ..dynamic_vram import Unit,layer_roots
    groups=[list(m.modules()) for m in layer_roots(model)];grouped={id(m) for group in groups for m in group}
    shared=Unit('shared',(m for m in model.modules() if id(m) not in grouped)).size
    sizes=[Unit('block',group).size for group in groups]
    return shared+(sum(sizes) if mode=='resident' else max(sizes,default=0))


@torch.inference_mode()
def decode_video(manifest,latent,budget,mode,check,seed=0,policy='auto'):
    park_other_models();check_identity(manifest)
    with opened(manifest.path,'video') as (ck,p):
        cfg=VideoConfig.read(ck,p+'decoder.');model=load_video_decoder(ck,p,check)
    available=free_bytes(budget);grid=tuple(latent.shape[2:])
    # The VAE is small compared with the DiT: prefer to keep all its weights
    # resident throughout decode, not stream them between every block.
    try:
        path,workspace,tokens=decoder_plan(cfg,grid,available,model_reserve(model,'resident'),policy)
    except ValueError:
        if mode!='dynamic':raise
        path,workspace,tokens=decoder_plan(cfg,grid,available,model_reserve(model,mode),policy)
    cost=max(math.prod(k)*w*16 for k,w in zip((*cfg.kernels[:-1],cfg.stage5_kernel),(*cfg.widths[:-1],cfg.stage5_width)))
    chunk=max(1,min(128,(64*MIB)//max(1,cost)))
    log.debug('LTX DiffVAE · %s · tile token caps %s · available %.0f MiB',path,tokens,available/MIB)
    all_weights=model_reserve(model,'resident')
    with stage_model(model,'ltx25.video.diffvae',budget,workspace,mode,check):
        if path=='full':pixels=model(latent.to('cuda:0',torch.bfloat16),seed=seed,chunk=chunk,check=check)
        else:
            # Include even currently offloaded weights in the safety reserve.
            # Do not let optional persistent activations consume their space.
            pixels=model.forward_tiled(latent.to('cpu',torch.bfloat16),device='cuda:0',max_tokens=tokens,seed=seed,chunk=chunk,check=check,
                available_workspace=lambda:max(0,free_bytes(budget)-all_weights))
        # One concise diagnostic for the expensive final stage, not one
        # message per attention block or tile.
        attention=', '.join(sorted({block.attn.backend or 'unknown' for block in model.diff}))
        rope=', '.join(sorted({block.attn.rope_backend or 'unknown' for block in model.diff}))
        log.info('LTX-2.5 · VAE attention: %s · RoPE: %s',attention,rope)
        import numpy as np
        require_host_shape((pixels.shape[2],pixels.shape[3],pixels.shape[4],3),torch.uint8,'RGB output')
        frames=np.empty((pixels.shape[2],pixels.shape[3],pixels.shape[4],3),dtype=np.uint8)
        for i in range(pixels.shape[2]):
            check();x=pixels[0,:,i]
            if not torch.isfinite(x).all():raise ValueError(f'LTX video decoder produced nonfinite frame {i}.')
            frames[i]=((x.float().clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(1,2,0).cpu().numpy()
        del pixels
    del model
    check_identity(manifest);return frames


def to_media(frames,wave,rate,g,check=lambda:None):
    from graph_values import Series
    from sound_values import Audio
    from PIL import Image
    if frames.shape!=(g.frames,g.height,g.width,3):raise ValueError('LTX decoded video geometry differs from request.')
    wave,delta=align_waveform(wave,rate,g);check()
    if delta:log.debug('LTX audio end alignment: %+d samples at %d Hz',delta,rate)
    return Series(g.frames,lambda i:Image.fromarray(frames[i],'RGB')),Audio(wave.contiguous().numpy(),rate),g.fps
