"""Native H3 graph adapter for T2VA, FL2VA and Ref2VA.

Graph runs use the application's existing
runtime, memory manager, cancellation and staged export conventions.
"""
from contextlib import contextmanager
from math import isfinite
from .checkpoint import model_prefix
from .values import AVGeometry, AVLatent
from ..values import QwenConditioning, component

MIB = 2**20


def checked_geometry(width, height, frames):
    g = AVGeometry(width, height, frames)
    if g.frames != frames:
        raise ValueError(f'H3 needs 5+17*k frames; next valid count: {g.frames}.')
    return g


def vae_kind(keys):
    if {'decoder.x_embedder.weight','decoder.register_tokens','post_quant_conv.weight'} <= keys:
        return 'video'
    if {'dec_in_proj.weight','decoder.conv_pre.weight','decoder.activation_post.act.alpha'} <= keys:
        return 'audio'
    return None


@contextmanager
def residency(runtime, component_model, model, name, workspace, check):
    """Use exactly the existing runtime manager; never leave H3 hooks behind."""
    memory = runtime.memory
    memory.add(name, model)
    try:
        base, groups = memory.models[name]
        if component_model.memory_mode == 'resident':
            runtime.require_vram(workspace + base.size + sum(g.size for g in groups), name)
        memory.activate(name, workspace, check)
        yield model
    finally:
        memory.remove(name)


def clear_other_models(runtime):
    # Use sequential component loading for native H3
    # operations, dropping previous architecture weights only on switching to H3.
    runtime.release('transformer','text_encoder','vae','vae_encoder')


def validate_conditioning(model, positive, negative, cfg):
    import torch
    if not isfinite(cfg) or cfg < 1:
        raise ValueError('H3 currently needs CFG >= 1.')
    if cfg != 1 and negative is None:
        raise ValueError('Connect negative conditioning when CFG differs from 1.')
    for value in (positive, negative):
        if value is None and positive is not None and cfg == 1:
            continue
        if (not isinstance(value, QwenConditioning) or value.family != 'minimax_h3'
                or not isinstance(value.embeddings, torch.Tensor) or value.embeddings.ndim != 3
                or value.embeddings.shape[0] != 1 or value.embeddings.shape[2] != 5120
                or value.embeddings.shape[1] == 0):
            raise ValueError('H3 needs conditioning from its Qwen3-VL 32B text encoder.')
    if negative is not None and positive.signature != negative.signature:
        raise ValueError('Use the same H3 text encoder for both prompts.')


class H3Backend:
    label = 'MiniMax H3'

    @staticmethod
    def matches(checkpoint, keys, kind):
        if kind == 'diffusion_model':
            return model_prefix(keys) is not None
        if kind == 'text_encoder':
            for p in ('model.language_model.', 'model.', 'language_model.', ''):
                if {p+'embed_tokens.weight',p+'layers.49.self_attn.q_proj.weight'} <= keys:
                    if tuple(checkpoint.get_slice(p+'embed_tokens.weight').get_shape()) == (151936,5120):
                        return True
            return False
        return kind == 'vae' and vae_kind(keys) is not None

    @staticmethod
    def begin():
        from nodes.image_models import runtime
        if runtime._cached is not None:
            runtime.release()

    @staticmethod
    def encode(runtime, model, prompt, check):
        import torch
        from .safetensors_io import open_h3_checkpoint
        from .text_encoder import tokenize_prompt, load_text_tower
        clear_other_models(runtime)
        tokens = tokenize_prompt(prompt)
        with open_h3_checkpoint(model.path) as ckpt:
            tower = load_text_tower(ckpt, check=check)
        with residency(runtime,model,tower,'h3_text',max(512*MIB,len(tokens)*256*1024),check):
            ids = torch.tensor(tokens,dtype=torch.long,device=runtime.memory.device)
            result = tower(ids,check=check)
            if not torch.isfinite(result).all():
                raise ValueError('Nonfinite H3 text conditioning.')
            return result.unsqueeze(0).cpu().contiguous()

    def sample(self,runtime,model,positive,negative,latent,seed,cfg,checkpoint,*,steps=8,sampler_name='euler',scheduler='simple',denoise=1):
        import torch
        from .model import load_target_dit
        from .layers import attention_backend, TOKEN_CHUNK, HEAD_CHUNK
        from .sampling import h3_sigmas, sample_av, sample_euler_masked, SAMPLERS, SCHEDULERS
        from .safetensors_io import open_h3_checkpoint
        from .lora import mounted_loras
        from .t2va import cfg_predict
        from .graph_conditioning import FLConditioning, materialize_conditioning, sampling_guides, split_guides
        from .guides import prepare_keyframes
        from .ref_graph import RefConditioning, materialize_ref, ref_guides, same_refs
        from studio_log import log
        if not isinstance(latent,AVLatent):
            raise ValueError('MiniMax H3 requires an AV latent.')
        if sampler_name not in SAMPLERS:
            raise ValueError('MiniMax H3 samplers: ' + ', '.join(SAMPLERS) + '.')
        if scheduler not in SCHEDULERS:
            raise ValueError('MiniMax H3 schedulers: ' + ', '.join(SCHEDULERS) + ' (not Turbo, which is tuned for Qwen).')
        if latent.mask is not None and sampler_name != 'euler':
            raise ValueError('Masked H3 denoise uses the Euler sampler.')
        if not isfinite(denoise) or not 0 < denoise <= 1:
            raise ValueError('Denoise must be in (0, 1].')
        if (denoise < 1 or latent.mask is not None) and latent.video is None:
            raise ValueError('Partial or masked denoise needs a sampled H3 latent, not an Empty AV Latent.')
        checked_geometry(latent.width,latent.height,latent.geometry.frames)
        # Timeline guides (motion context, keyframes) ride on the conditioning.
        positive, video_guides, audio_guides = split_guides(positive)
        negative, negative_video, negative_audio = split_guides(negative)
        if cfg != 1 and not (negative_video or negative_audio):
            negative_video, negative_audio = video_guides, audio_guides
        positive = materialize_ref(runtime, positive, latent.geometry, checkpoint)
        if cfg != 1:
            negative = materialize_ref(runtime, negative, latent.geometry, checkpoint)
        validate_conditioning(model,positive,negative,cfg)
        if cfg != 1 and isinstance(positive, RefConditioning) != isinstance(negative, RefConditioning):
            raise ValueError('For Ref2VA CFG, connect both prompts with the same references.')
        if cfg != 1 and isinstance(positive, RefConditioning) and not same_refs(positive,negative):
            raise ValueError('Use the same Ref2VA references for both prompts.')
        if cfg != 1 and isinstance(positive, FLConditioning) != isinstance(negative, FLConditioning):
            raise ValueError('For FL2VA CFG, connect both prompts with the same First/Last guides.')
        if isinstance(positive, FLConditioning):
            positive = materialize_conditioning(runtime, positive, latent.geometry, checkpoint)
        if cfg != 1 and isinstance(negative, FLConditioning):
            negative = materialize_conditioning(runtime, negative, latent.geometry, checkpoint)
        def guides_for(condition, video, audio):
            guides = ref_guides(condition,seed) if isinstance(condition,RefConditioning) else sampling_guides(condition,latent.geometry,seed)
            if video or audio:
                guides = {**guides, 'keyframes': prepare_keyframes(latent.geometry, video, audio, seed)}
                if guides.get('text_tags') is None:
                    guides.pop('text_tags', None)
            return guides
        positive_guides = guides_for(positive, video_guides, audio_guides)
        negative_guides = guides_for(negative, negative_video, negative_audio) if cfg != 1 else {}
        if 'endpoints' in negative_guides and tuple(e.frame for e in positive_guides['endpoints']) != tuple(e.frame for e in negative_guides['endpoints']):
            raise ValueError('Use the same FL2VA anchors for both prompts.')
        if 'endpoints' in negative_guides and any(not torch.equal(p.rows,n.rows) for p,n in zip(positive_guides['endpoints'],negative_guides['endpoints'])):
            raise ValueError('Use the same FL2VA images for both prompts.')
        sigmas=h3_sigmas(scheduler, steps, denoise)
        masked = latent.mask is not None
        with runtime.operation(model,checkpoint) as check:
            clear_other_models(runtime)
            with open_h3_checkpoint(model.path) as ckpt:
                dit=load_target_dit(ckpt,check=check)
            device=runtime.memory.device
            cuda = torch.device(device).type == 'cuda'
            if cuda:
                # Drop inactive allocator cache from the preceding encoder phase,
                # not live weights or the DynamicVRAM residency policy.
                torch.cuda.empty_cache()
            log.info('MiniMax H3 · Attention %s · %d heads/group · %d tokens/tile',attention_backend(device),HEAD_CHUNK,TOKEN_CHUNK)
            # Do not impose a speculative per-token workspace on H3 sampling.
            # Native DynamicVRAM still checks and manages actual layer residency.
            with mounted_loras(dit,model.loras,progress=log.info,check=check), residency(
                    runtime,model,dit,'h3_dit',0,check):
                def block_progress(i,n):
                    if i == 1 or i % 5 == 0 or i == n:
                        if cuda:
                            log.info('MiniMax H3 · Block %d/%d · CUDA %.0f MiB allocated / %.0f MiB reserved / %.0f MiB peak allocated',
                                     i,n,torch.cuda.memory_allocated(device)/MIB,torch.cuda.memory_reserved(device)/MIB,
                                     torch.cuda.max_memory_allocated(device)/MIB)
                        else:
                            log.info('MiniMax H3 · Block %d/%d',i,n)
                def predictor(cond,guides):
                    text=dit.refine_text(cond.embeddings[0].to(device))
                    guides=dict(guides)
                    if guides.get('text_tags') is not None:
                        guides['text_tags']=guides['text_tags'].to(device)
                    return lambda v,a,sv,sa,schedule:dit(v,a,text,sv,sa,refined=True,audio_held=masked,check=check,progress=block_progress,**guides)
                predict=cfg_predict(predictor(positive,positive_guides),predictor(negative,negative_guides) if cfg != 1 else None,cfg)
                index=0
                def step(v,a,sv,sa,schedule):
                    nonlocal index
                    check(); index+=1
                    # Heun evaluates the model twice per step, except on the last one.
                    calls = 2*(len(sigmas)-1)-1 if sampler_name == 'heun' else len(sigmas)-1
                    log.info('MiniMax H3 · Step %d/%d · sigma_v %.6f · sigma_a %.6f',index,calls,sv,sa)
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(device)
                    result=predict(v,a,sv,sa,schedule)
                    if not all(torch.isfinite(z).all() for z in result):
                        raise ValueError('Nonfinite H3 velocity.')
                    return result
                if masked:
                    result=sample_euler_masked(latent,sigmas,step,seed=seed,device=device,checkpoint=check)
                else:
                    result=sample_av(latent,sigmas,step,sampler=sampler_name,seed=seed,device=device,checkpoint=check)
                if not all(torch.isfinite(z).all() for z in (result.video,result.audio)):
                    raise ValueError('Nonfinite H3 sampled latent.')
                return result

    @staticmethod
    def encode_image(*args,**kwargs):
        raise ValueError('Use MiniMax H3 Text Encode or Ref2VA Encode for image conditioning.')

    @staticmethod
    def decode(*args,**kwargs):
        raise ValueError('Use MiniMax H3 Decode AV, not Qwen VAE Decode.')


backend=H3Backend()


def decode_av(runtime, video_vae, audio_vae, latent, checkpoint):
    """Release the idle CUDA allocator cache after the CPU outputs are ready."""
    result = _decode_av(runtime, video_vae, audio_vae, latent, checkpoint)
    import torch
    device = torch.device(runtime.memory.device)
    if device.type == 'cuda':
        import gc
        from studio_log import log
        # All H3 residency contexts have exited and the decode frame is gone.
        # Do not evict other backends or clear the CPU conditioning cache.
        gc.collect()
        with torch.cuda.device(device):
            before = torch.cuda.memory_reserved(device)
            torch.cuda.empty_cache()
            log.info('MiniMax H3 · Decode complete · CUDA %.0f MiB allocated / %.0f MiB reserved (released %.0f MiB cached)',
                     torch.cuda.memory_allocated(device)/MIB, torch.cuda.memory_reserved(device)/MIB,
                     max(0, before-torch.cuda.memory_reserved(device))/MIB)
    return result


def _decode_av(runtime, video_vae, audio_vae, latent, checkpoint):
    """Return native graph frames (RGB uint8) and audio; never write a video."""
    import numpy as np
    import torch
    from PIL import Image
    from graph_values import Series
    from sound_values import Audio
    from .safetensors_io import open_h3_checkpoint
    from .video_vae import load_video_decoder
    from .audio_vae import load_audio_decoder
    from .t2va import audio_for_video
    from studio_log import log
    if not isinstance(latent, AVLatent) or latent.video is None:
        raise ValueError('Connect a sampled H3 AV latent.')
    g = checked_geometry(latent.width, latent.height, latent.geometry.frames)
    video_vae = component(video_vae, 'vae'); audio_vae = component(audio_vae, 'vae')
    if any(v.family != 'minimax_h3' for v in (video_vae, audio_vae)):
        raise ValueError('Connect the H3 video VAE and the H3 audio VAE.')
    with runtime.operation(audio_vae, checkpoint) as check:
        clear_other_models(runtime)
        with open_h3_checkpoint(audio_vae.path) as ckpt:
            if vae_kind(set(ckpt.keys())) != 'audio':
                raise ValueError('Audio VAE socket needs the H3 audio VAE.')
            model = load_audio_decoder(ckpt, check=check)
        with residency(runtime, audio_vae, model, 'h3_audio_vae', 512*MIB, check):
            waveform = model.decode(latent.audio.to(runtime.memory.device), check=check)
            audio = Audio(audio_for_video(waveform, g.frames)[0].numpy().copy(), 32000)
        del model, waveform
    # Keep one compact CPU backing store, not a float32 image batch or GPU tensors.
    frames = np.empty((g.frames, g.height, g.width, 3), dtype=np.uint8)
    count = 0
    with runtime.operation(video_vae, checkpoint) as check:
        clear_other_models(runtime)
        with open_h3_checkpoint(video_vae.path) as ckpt:
            if vae_kind(set(ckpt.keys())) != 'video':
                raise ValueError('Video VAE socket needs the H3 video VAE.')
            model = load_video_decoder(ckpt, check=check)
        with residency(runtime, video_vae, model, 'h3_video_vae', 1024*MIB, check):
            for chunk in model.iter_decode(latent.video, check=check):
                check()
                if (chunk.ndim != 5 or chunk.shape[:2] != (1, 3)
                        or tuple(chunk.shape[-2:]) != (g.height, g.width)
                        or not 0 < chunk.shape[2] <= g.frames-count
                        or not torch.isfinite(chunk).all()):
                    raise ValueError('Invalid decoded RGB chunk.')
                rgb = chunk[0].detach().cpu().float().clamp(0, 1).permute(1, 2, 3, 0)
                frames[count:count+len(rgb)] = (rgb*255).round().to(torch.uint8).contiguous().numpy()
                count += len(rgb)
                log.info('Decoded %d/%d video frames', count, g.frames)
        del model
    if count != g.frames:
        raise ValueError(f'Incomplete video: {count}/{g.frames} frames.')
    checkpoint()
    return Series(g.frames, lambda index: Image.fromarray(frames[index], 'RGB')), audio
