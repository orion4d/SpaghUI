"""Native graph adapter for the already validated FL2VA conditioning stages."""
from dataclasses import dataclass, replace
from ..values import QwenConditioning, component
from .values import AVLatent, AVGeometry


@dataclass(frozen=True)
class FLConditioning(QwenConditioning):
    geometry: AVGeometry = None
    clean_endpoints: tuple = ()
    source_endpoints: tuple = ()
    video_vae: object = None
    text_tags: object = None


def endpoint_pixels(image, geometry):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    if not isinstance(image, Image.Image):
        raise ValueError('First and Last need individual images.')
    # Match the target canvas without distorting the source aspect ratio.
    rgb = ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'),
                       (geometry.width, geometry.height), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)[None, :, None].float().div_(255)


def normalize_image(image):
    from PIL import Image, ImageOps
    if not isinstance(image, Image.Image):
        raise ValueError('First and Last need individual images.')
    return ImageOps.exif_transpose(image).convert('RGB')


def source_pixels(image):
    import numpy as np
    import torch
    rgb = normalize_image(image)
    return torch.from_numpy(np.array(rgb, copy=True)).float().div_(255).unsqueeze(0)


def encode_fl(runtime, encoder, prompt, video_vae, first, last, checkpoint):
    import torch
    from .backend import clear_other_models, residency, MIB
    from .safetensors_io import open_h3_checkpoint
    from .vision import load_vision, patchify
    from .text_encoder import load_text_tower
    from .weight_stream import load_streamable
    from .multimodal import image_layout, encode_images
    from studio_log import log
    encoder = component(encoder, 'text_encoder')
    video_vae = component(video_vae, 'vae')
    if encoder.family != 'minimax_h3' or video_vae.family != 'minimax_h3':
        raise ValueError('FL2VA needs the H3 text encoder and video VAE.')
    sources = tuple((index, normalize_image(image)) for index, image in
                    ((0, first), (1, last)) if image is not None)
    if not sources:
        raise ValueError('FL2VA needs First or Last.')
    with runtime.operation(encoder, checkpoint) as check:
        clear_other_models(runtime)
        device = runtime.memory.device
        dtype = torch.bfloat16 if torch.device(device).type == 'cuda' else torch.float32
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
        with open_h3_checkpoint(encoder.path) as ckpt:
            vision = load_vision(ckpt, dtype=dtype)
            with residency(runtime, encoder, vision, 'h3_fl_vision', 512*MIB, check):
                features = []
                for _, image in sources:
                    check()
                    patches, grid = patchify(source_pixels(image))
                    merged, deep = vision(patches.to(device), grid)
                    features.append((merged.cpu(), tuple(x.cpu() for x in deep), grid))
                    del patches, merged, deep
            del vision
            if torch.device(device).type == 'cuda':
                torch.cuda.empty_cache()
            tower = load_streamable(load_text_tower, ckpt, encoder, device, dtype=dtype, check=check)
        layout = image_layout(prompt, features)
        with residency(runtime, encoder, tower, 'h3_fl_text', 512*MIB, check):
            result, tags = encode_images(tower, layout, device, progress=lambda i,n:check())
            if not torch.isfinite(result).all():
                raise ValueError('Nonfinite H3 FL2VA conditioning.')
            result, tags = result.unsqueeze(0).cpu().contiguous(), tags.cpu()
        log.info('MiniMax H3 · FL2VA conditioning · %d endpoint(s) · %d tokens', len(sources), result.shape[1])
    return FLConditioning(encoder.identity, result, 'minimax_h3', None, (), sources, video_vae, tags)


def materialize_conditioning(runtime, condition, geometry, checkpoint):
    if not isinstance(condition, FLConditioning):
        return condition
    if condition.text_tags is None or tuple(condition.text_tags.shape) != (condition.embeddings.shape[1],):
        raise ValueError('Invalid FL2VA text tags.')
    if condition.clean_endpoints:
        if condition.geometry != geometry:
            raise ValueError('FL2VA conditioning and KSampler need the same AV latent geometry.')
        return condition
    import torch
    from .backend import clear_other_models, residency, vae_kind, MIB
    from .safetensors_io import open_h3_checkpoint
    from .video_encoder import load_video_encoder
    from studio_log import log
    video_vae = component(condition.video_vae, 'vae')
    if video_vae.family != 'minimax_h3':
        raise ValueError('FL2VA needs the H3 video VAE.')
    pixels = tuple((0 if i == 0 else geometry.frames - 1, endpoint_pixels(image, geometry))
                   for i, image in condition.source_endpoints)
    with runtime.operation(video_vae, checkpoint) as check:
        clear_other_models(runtime)
        with open_h3_checkpoint(video_vae.path) as ckpt:
            if vae_kind(set(ckpt.keys())) != 'video':
                raise ValueError('FL2VA needs the H3 video VAE, not the audio VAE.')
            model = load_video_encoder(ckpt, check=check)
        with residency(runtime, video_vae, model, 'h3_fl_video_encoder', 512*MIB, check):
            clean = tuple((index, model.encode(image, check=check).cpu()) for index, image in pixels)
        del model
    log.info('MiniMax H3 · FL2VA guides prepared · %d endpoint(s) · %dx%d · %d frame(s)',
             len(clean), geometry.width, geometry.height, geometry.frames)
    return replace(condition, geometry=geometry, clean_endpoints=clean)


def sampling_guides(condition, geometry, seed):
    if not isinstance(condition, FLConditioning):
        return {}
    from .guides import prepare_endpoints
    if condition.geometry != geometry:
        raise ValueError('FL2VA conditioning and KSampler need the same AV latent geometry.')
    if condition.text_tags is None or tuple(condition.text_tags.shape) != (condition.embeddings.shape[1],):
        raise ValueError('Invalid FL2VA text tags.')
    return dict(endpoints=prepare_endpoints(geometry, condition.clean_endpoints, seed),
                text_tags=condition.text_tags)


@dataclass(frozen=True)
class GuidedConditioning(QwenConditioning):
    """H3 conditioning plus clean guides on the target timeline.

    ``base`` is any H3 conditioning (T2VA, FL2VA, Ref2VA, possibly still pending).
    Guides are (pixel frame, clean CPU latent) pairs: video [1,24,T,h,w], audio
    [1,32,2,T]. Frames count from the target origin at 24 fps.
    """
    base: object = None
    video_guides: tuple = ()
    audio_guides: tuple = ()


def with_guides(condition, video_guides=(), audio_guides=()):
    if isinstance(condition, GuidedConditioning):
        video_guides = (*condition.video_guides, *video_guides)
        audio_guides = (*condition.audio_guides, *audio_guides)
        condition = condition.base
    if not isinstance(condition, QwenConditioning) or condition.family != 'minimax_h3':
        raise ValueError('Connect MiniMax H3 conditioning.')
    return GuidedConditioning(condition.signature, condition.embeddings, 'minimax_h3', condition,
                              tuple(video_guides), tuple(audio_guides))


def split_guides(condition):
    """(base conditioning, video guides, audio guides)."""
    if isinstance(condition, GuidedConditioning):
        return condition.base, condition.video_guides, condition.audio_guides
    return condition, (), ()
