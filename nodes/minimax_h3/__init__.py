"""Native MiniMax H3 graph nodes."""
from dataclasses import replace
import math

from diffusion.extensions import register
from diffusion.minimax_h3.backend import backend, checked_geometry
from diffusion.minimax_h3.values import AVLatent
from utility_fields import choice, control, flag, number, slot, text, utility

register('minimax_h3',backend)

# Only this node uses the dimension alignment editor.
WEB_MODULES = {'minimax_h3_empty_av': 'empty_av.js'}
MULTIPLES = (32, 64, 128, 256)


def align_dimension(value, multiple):
    if type(multiple) is not int or multiple not in MULTIPLES:
        raise ValueError('Invalid H3 dimension multiple.')
    # Round to nearest, ties upward; keep a positive dimension within the node limit.
    return max(multiple, min(2048, ((value + multiple // 2) // multiple) * multiple))


def empty(width,height,duration,multiple=32):
    width = align_dimension(width, multiple)
    height = align_dimension(height, multiple)
    # Round up to the H3 temporal grid without a floating-point extra frame
    # at exact frame boundaries (e.g. duration=73/24).
    requested = math.ceil(math.nextafter(duration * 24, -math.inf))
    frames = max(5, requested)
    frames += (5 - frames) % 17
    return AVLatent(checked_geometry(width,height,frames))


def _with_legacy_frames(node):
    # Accept legacy workflows with a frame count instead of a duration.
    def process(params, *linked, **context):
        if 'duration' not in params and 'frames' in params:
            frames = params['frames']
            if type(frames) is not int or frames < 5 or (frames - 5) % 17:
                raise ValueError('Invalid legacy H3 frame count.')
            params = {**params, 'duration':frames / 24}
        return node.process(params, *linked, **context)
    return replace(node, process=process)


def encode(first,last,encoder,video_vae,prompt,*,checkpoint):
    from diffusion import qwen_runtime
    from diffusion.values import component
    if component(encoder,'text_encoder').family!='minimax_h3':
        raise ValueError('Connect the MiniMax H3 Qwen3-VL 32B encoder.')
    if first is not None or last is not None:
        from diffusion.minimax_h3.graph_conditioning import encode_fl
        return encode_fl(qwen_runtime(),encoder,prompt,video_vae,first,last,checkpoint)
    return qwen_runtime().encode(encoder,prompt,checkpoint)


def decode(video_vae,audio_vae,latent,*,checkpoint):
    from diffusion import qwen_runtime
    from diffusion.minimax_h3.backend import decode_av
    return decode_av(qwen_runtime(),video_vae,audio_vae,latent,checkpoint)


REFERENCE_GROUPS = (("ref_image", "Reference Image", "image", 9),
                    ("ref_video", "Reference Video", "video", 3),
                    ("ref_video_audio", "Video Audio", "audio", 3),
                    ("ref_audio", "Reference Audio", "audio", 3))


def encode_references(*args,checkpoint):
    from diffusion.minimax_h3.ref_graph import request_ref
    from diffusion.minimax_h3.reference_input import grouped_references
    images, videos, video_audios, audios = args[:9], args[9:12], args[12:15], args[15:18]
    encoder,video_vae,audio_vae,size_mode,prompt = args[18:]
    references, soundtracks = grouped_references(images,videos,video_audios,audios)
    return request_ref(encoder,video_vae,audio_vae,prompt,references,soundtracks,size_mode)


def motion_context(conditioning, previous, context_length, audio_context):
    from diffusion.minimax_h3.graph_conditioning import with_guides
    from diffusion.minimax_h3.motion import motion_guides
    video, audio, trim = motion_guides(previous, int(context_length), int(audio_context))
    return with_guides(conditioning, video, audio), trim


def latent_mask(latent, mask, threshold):
    """Image mask (white regenerates) -> video denoise mask on every latent frame."""
    import numpy as np
    import torch
    from PIL import Image
    if not isinstance(latent, AVLatent) or latent.video is None:
        raise ValueError('Connect a sampled H3 AV latent.')
    if not isinstance(mask, Image.Image):
        raise ValueError('Connect a mask image.')
    _, _, t, h, w = latent.geometry.video_shape
    gray = mask.convert('L').resize((w, h), Image.Resampling.BOX)
    values = torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0)
    if threshold > 0:
        values = (values >= threshold).float()
    return replace(latent, mask=values.view(1, 1, 1, h, w).expand(1, 1, t, h, w).contiguous())


def load_video(file,include_audio):
    from diffusion.minimax_h3.reference_input import load_reference_video
    return load_reference_video(file,include_audio)


NODES={
    'minimax_h3_ref2va_encode': replace(utility('MiniMax H3 Ref2VA Encode','Conditioning',encode_references,(
        *(slot(f'{prefix}_{i}',f'{label} {i}',kind,optional=True,accepts=('video','image') if kind=='video' else ())
          for prefix,label,kind,count in REFERENCE_GROUPS for i in range(1,count+1)),
        slot('encoder','Text Encoder','text_encoder'),slot('video_vae','Video VAE','vae',optional=True),
        slot('audio_vae','Audio VAE','vae',optional=True),
        choice('ref_image_size','Reference image size','match',(('match','Match'),('max','Max'))),
        text('prompt','Prompt',multiline=True,maximum=20000),
    ),(('out','Conditioning','conditioning'),),category='Diffusion',icon='T',editor='text',volatile=True,collects=True,uses_checkpoint=True,
       description='Separate dynamic reference groups: 9 images, 3 videos, 3 paired soundtracks, 3 standalone audios; 12 mixed media items total. Video Audio N belongs to Reference Video N and overrides embedded audio. Audio prompt numbers count soundtracks first. Frame sequences use 24 FPS. Match limits image area to the output canvas; Max retains up to 2048 px on the short side.'),dynamic_port_pattern=r'^(?<group>ref_image|ref_video|ref_audio)(?<companion>_audio)?_(?<index>\d+)$',
       compact_dynamic_ports=True),
    'minimax_h3_load_video': utility('Load Video Reference','Media',load_video,(
        control('file','Video file','file','',socket=False,accept='.mp4,.mov,.mkv,.webm,.avi,.m4v'),
        flag('include_audio','Include audio',True,socket=False),
    ),(('out','Video','video'),),category='Input and Output',icon='▶',volatile=True,
        description='Load a local video reference, optionally including its soundtrack. The H3 encoder normalizes the video to 24 FPS.'),
    'minimax_h3_empty_av': _with_legacy_frames(utility('MiniMax H3 Empty AV Latent','Latents',empty,(
        number('width','Width',384,minimum=32,maximum=2048,step=1),
        number('height','Height',256,minimum=32,maximum=2048,step=1),
        number('duration','Duration (s)',39/24,minimum=5/24,maximum=None,step='any'),
        choice('multiple','Multiple',32,tuple((n,str(n)) for n in MULTIPLES)),
    ),(('out','AV latent','latent'),),category='Diffusion',icon='▧',description='Empty audiovisual latent at 24 FPS. Dimensions round to the selected multiple (minimum 32); duration rounds up to the next valid H3 frame count.')),
    'minimax_h3_text_encode': utility('MiniMax H3 Text Encode','Conditioning',encode,(
        slot('first','First','image',optional=True),slot('last','Last','image',optional=True),
        slot('encoder','Text Encoder','text_encoder'),slot('video_vae','Video VAE','vae',optional=True),
        text('prompt','Prompt',multiline=True,maximum=20000),
    ),(('out','Conditioning','conditioning'),),category='Diffusion',icon='T',editor='text',volatile=True,uses_checkpoint=True,description='T2VA with no images; FL2VA with First and/or Last. Connect the H3 video VAE only when using endpoint images.'),
    # Keep the existing type identifier for compatibility with saved workflows.
    # Its former filename parameter is intentionally no longer used.
    'minimax_h3_decode_save': utility('MiniMax H3 Decode AV','Latents',decode,(
        slot('video_vae','Video VAE','vae'),slot('audio_vae','Audio VAE','vae'),slot('latent','AV latent','latent'),
    ),(('out','Frames','image'),('audio','Audio','audio')),category='Diffusion',icon='▣',volatile=True,uses_checkpoint=True,description='Decode to a native image sequence and stereo audio. Connect both to Build Video or any compatible graph node.'),
    'minimax_h3_motion_context': utility('MiniMax H3 Motion Context','Conditioning',motion_context,(
        slot('conditioning','Conditioning','conditioning'),slot('previous','Previous AV latent','latent'),
        choice('context_length','Context frames',22,((5,'5'),(22,'22'),(39,'39'),(56,'56'))),
        number('audio_context','Audio context frames',0,minimum=0,maximum=240,step=1),
    ),(('out','Conditioning','conditioning'),('trim','Trim frames','number')),category='Diffusion',icon='⇢',
        description='Continue the previous sampled clip: its last frames and audio become clean guides at the start of the next clip. Sample the next clip with this conditioning, then drop Trim frames from the start of its decoded frames when joining. Audio context 0 follows the video context.'),
    'minimax_h3_latent_mask': utility('MiniMax H3 Latent Mask','Latents',latent_mask,(
        slot('latent','AV latent','latent'),slot('mask','Mask','image'),
        number('threshold','Threshold',0,minimum=0,maximum=1,step=.01),
    ),(('out','AV latent','latent'),),category='Diffusion',icon='◩',
        description='Masked denoise for a sampled H3 latent: white regenerates, black keeps (gray blends), on every frame. Sample with Denoise below 1; the audio is kept. Threshold 0 keeps soft mask values.'),
}
