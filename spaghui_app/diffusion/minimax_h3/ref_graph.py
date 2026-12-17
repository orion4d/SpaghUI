"""Ref2VA graph conditioning, using the native validated media-reference engine."""
from dataclasses import dataclass
from ..values import QwenConditioning, component


@dataclass(frozen=True)
class RefConditioning(QwenConditioning):
    clean_media: tuple = ()  # (kind, clean video latent, clean audio latent), CPU only
    text_tags: object = None


@dataclass(frozen=True)
class PendingRefConditioning(QwenConditioning):
    encoder: object = None
    video_vae: object = None
    audio_vae: object = None
    prompt: str = ''
    references: tuple = ()
    soundtracks: tuple = ()
    size_mode: str = 'match'


def request_ref(encoder, video_vae, audio_vae, prompt, references, soundtracks, size_mode):
    encoder = component(encoder, 'text_encoder')
    if encoder.family != 'minimax_h3':
        raise ValueError('Connect the H3 Qwen3-VL text encoder.')
    if not 1 <= len(references) <= 12:
        raise ValueError('Ref2VA needs 1..12 connected media items (paired soundtracks do not count separately).')
    if size_mode not in ('match', 'max'):
        raise ValueError('Reference image size must be Match or Max.')
    return PendingRefConditioning(encoder.identity, None, 'minimax_h3', encoder, video_vae,
                                  audio_vae, prompt, tuple(references), tuple(soundtracks.items()), size_mode)


def materialize_ref(runtime, condition, geometry, checkpoint):
    if not isinstance(condition, PendingRefConditioning):
        return condition
    return encode_ref(runtime, condition.encoder, condition.video_vae, condition.audio_vae,
                      condition.prompt, condition.references, checkpoint,
                      soundtracks=dict(condition.soundtracks), mode=condition.size_mode, geometry=geometry)


def encode_ref(runtime, encoder, video_vae, audio_vae, prompt, references, checkpoint, *, soundtracks=None, mode='max', geometry=None):
    import torch
    from .backend import residency, clear_other_models, vae_kind, MIB
    from .reference_input import graph_media
    from .safetensors_io import open_h3_checkpoint
    from .video_encoder import load_video_encoder
    from .audio_encoder import load_audio_encoder
    from .vision import load_vision, patchify
    from .text_encoder import load_text_tower
    from .weight_stream import load_streamable
    from .multimodal import image_layout, encode_images
    from .media_references import video_pairs
    from studio_log import log
    encoder=component(encoder,'text_encoder')
    if encoder.family!='minimax_h3': raise ValueError('Connect the H3 Qwen3-VL text encoder.')
    items=graph_media(references,checkpoint,soundtracks=soundtracks,mode=mode,geometry=geometry)
    def vae(value,kind):
        model=component(value,'vae')
        if model.family!='minimax_h3': raise ValueError(f'Connect the H3 {kind} VAE.')
        return model
    video=vae(video_vae,'video') if any(r.visual is not None for r in items) else None
    audio=vae(audio_vae,'audio') if any(r.audio is not None for r in items) else None
    v=[None]*len(items); a=[None]*len(items)
    if video is not None:
        with runtime.operation(video,checkpoint) as check:
            clear_other_models(runtime)
            with open_h3_checkpoint(video.path) as ckpt:
                if vae_kind(set(ckpt.keys()))!='video': raise ValueError('Reference visual input needs the H3 video VAE.')
                model=load_video_encoder(ckpt,check=check)
            with residency(runtime,video,model,'h3_ref_video_encoder',512*MIB,check):
                for i,r in enumerate(items):
                    if r.visual is not None:
                        v[i]=model.encode(r.visual,check=check).cpu()
                        log.info('MiniMax H3 · Encoded visual reference %d/%d',i+1,len(items))
            del model
    if audio is not None:
        with runtime.operation(audio,checkpoint) as check:
            clear_other_models(runtime)
            with open_h3_checkpoint(audio.path) as ckpt:
                if vae_kind(set(ckpt.keys()))!='audio': raise ValueError('Reference audio input needs the H3 audio VAE.')
                model=load_audio_encoder(ckpt,check=check)
            with residency(runtime,audio,model,'h3_ref_audio_encoder',512*MIB,check):
                for i,r in enumerate(items):
                    if r.audio is not None:
                        a[i]=model.encode(r.audio.to(runtime.memory.device),check=check).cpu()
                        log.info('MiniMax H3 · Encoded audio reference %d/%d',i+1,len(items))
            del model
    # Vision sees the references and timestamps. Share a bounded
    # Qwen token budget across frames so several long refs fit the native tower.
    visual_units=sum(1 if r.kind=='image' else (r.visual.shape[2]+23)//24 if r.kind=='video' else 0 for r in items)
    max_pixels=min(1024*1024,max(1024,(3000//max(1,visual_units))*1024))
    with runtime.operation(encoder,checkpoint) as check:
        clear_other_models(runtime)
        device=runtime.memory.device; cuda=torch.device(device).type=='cuda'
        dtype=torch.bfloat16 if cuda else torch.float32
        if cuda: torch.cuda.empty_cache()
        with open_h3_checkpoint(encoder.path) as ckpt:
            media=[]
            if visual_units:
                vision=load_vision(ckpt,dtype=dtype)
                with residency(runtime,encoder,vision,'h3_ref_vision',512*MIB,check):
                    def feature(frames):
                        check()
                        patches,grid=patchify(frames,max_pixels=max_pixels)
                        merged,deep=vision(patches.to(device),grid)
                        return merged.cpu(),tuple(z.cpu() for z in deep),grid
                    for r in items:
                        # A video's soundtrack occupies the same latent origin;
                        # its Qwen placeholder is separately numbered, by media type.
                        if r.audio is not None: media.append(('audio',None))
                        if r.kind=='image': media.append(('image',feature(r.visual[0].permute(1,2,3,0))))
                        elif r.kind=='video': media.append(('video',[(ts,feature(pair)) for pair,ts in video_pairs(r.visual)]))
                vision = None  # Release the tower captured by feature() before Qwen.
                if cuda: torch.cuda.empty_cache()
            else:
                media=[('audio',None) for r in items]
            tower = load_streamable(load_text_tower, ckpt, encoder, device, dtype=dtype, check=check)
        layout=image_layout(prompt,[],media=media)
        with residency(runtime,encoder,tower,'h3_ref_text',512*MIB,check):
            result,tags=encode_images(tower,layout,device,progress=lambda i,n:check())
            if not torch.isfinite(result).all(): raise ValueError('Nonfinite H3 Ref2VA conditioning.')
            result,tags=result.unsqueeze(0).cpu().contiguous(),tags.cpu()
    clean=tuple((r.kind,z,s) for r,z,s in zip(items,v,a))
    counts=tuple(sum(r.kind==kind for r in items) for kind in ('image','video'))+(sum(r.audio is not None for r in items),)
    log.info('MiniMax H3 · Ref2VA conditioning · %d image(s), %d video(s), %d audio stream(s) · %d text/vision tokens',*counts,result.shape[1])
    return RefConditioning(encoder.identity,result,'minimax_h3',clean,tags)


def ref_guides(condition,seed):
    from .references import prepare_image_references
    from .media_references import prepare_clean_media
    if condition.text_tags is None or tuple(condition.text_tags.shape)!=(condition.embeddings.shape[1],):
        raise ValueError('Invalid Ref2VA text tags.')
    if not condition.clean_media: raise ValueError('Missing Ref2VA references.')
    # Keep the validated image-only path exactly; mixed references use the
    # temporal layout and audio modulation used by the native media path.
    if all(k=='image' for k,_,_ in condition.clean_media):
        return dict(image_references=prepare_image_references([z for _,z,_ in condition.clean_media],seed),text_tags=condition.text_tags)
    return dict(media_references=prepare_clean_media(condition.clean_media,seed),text_tags=condition.text_tags)


def same_refs(a,b):
    import torch
    return len(a.clean_media)==len(b.clean_media) and all(
        k==j and all((x is None and y is None) or (x is not None and y is not None and torch.equal(x,y))
                     for x,y in ((v,w),(s,t)))
        for (k,v,s),(j,w,t) in zip(a.clean_media,b.clean_media))
