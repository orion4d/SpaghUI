"""Local video reference handles and bounded preprocessing for H3 graph inputs."""
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class VideoReferenceFile:
    path: Path
    include_audio: bool = True


def load_reference_video(file, include_audio):
    from media_files import upload_path
    path = upload_path(file)
    if path.suffix.lower() not in {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}:
        raise ValueError('Choose an MP4, MOV, MKV, WebM, AVI or M4V video.')
    return VideoReferenceFile(path, include_audio)


MAX_FRAMES = 345  # largest 5+17*k not exceeding 15 seconds at 24 FPS
MAX_IMAGE_SHORT_EDGE = 2048
VIDEO_SHORT_EDGE = 768
VIDEO_MAX_PIXELS = 768 * 1344


def aligned_size(width, height, *, mode='max', geometry=None, video=False):
    """H3 reference sizes: image area matching or short-edge limit; video canvas separately."""
    import math
    if min(width, height) <= 0:
        raise ValueError('Invalid reference dimensions.')
    if mode not in ('match', 'max'):
        raise ValueError('Reference image size must be Match or Max.')
    if video:
        ratio = min(1., VIDEO_SHORT_EDGE / min(width, height),
                    math.sqrt(VIDEO_MAX_PIXELS / (width * height)))
    elif mode == 'match':
        if geometry is None:
            raise ValueError('Match needs the generation geometry.')
        ratio = min(1., math.sqrt(geometry.width * geometry.height / (width * height)))
    else:
        ratio = min(1., MAX_IMAGE_SHORT_EDGE / min(width, height))
    return tuple(max(32, round(n * ratio / 32) * 32) for n in (width, height))


def image_reference(image, *, mode='max', geometry=None, video=False):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    rgb = ImageOps.exif_transpose(image).convert('RGB')
    rgb = rgb.resize(aligned_size(*rgb.size, mode=mode, geometry=geometry, video=video), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)[None, :, None].float().div_(255)


def audio_reference(audio):
    import math
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    # Limit at the source rate before allocating a resampled array.
    x = np.asarray(audio.samples[:, :15 * audio.rate], dtype=np.float32)
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    elif x.shape[0] != 2:
        raise ValueError('Use mono or stereo reference audio.')
    if audio.rate != 32000:
        d = math.gcd(audio.rate, 32000)
        x = resample_poly(x, 32000 // d, audio.rate // d, axis=1)
    return torch.from_numpy(np.array(x[:, :480000], dtype=np.float32, order="C", copy=True)).unsqueeze(0).clamp_(-1, 1)


def _run(args, output, check):
    import subprocess
    from tempfile import TemporaryFile
    with TemporaryFile() as err, output.open('wb') as out:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            while True:
                check()
                try:
                    status = process.wait(timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                process.kill(); process.wait()
        if status:
            err.seek(0, 2); err.seek(max(0, err.tell() - 4096))
            raise ValueError('Reference video decoding failed. ' + err.read().decode('utf-8', 'replace').strip())
    check()


def video_reference(source, check):
    import json
    import shutil
    import torch
    from tempfile import TemporaryDirectory
    from .media_references import MediaReference
    ffmpeg, ffprobe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:
        raise ValueError('Video references require FFmpeg and FFprobe on PATH.')
    with TemporaryDirectory(prefix='h3-reference-') as tmp:
        tmp = Path(tmp); info = tmp/'info.json'; raw = tmp/'video.rgb'; wav = tmp/'audio.f32'
        _run([ffprobe, '-v', 'error', '-protocol_whitelist', 'file', '-show_streams', '-of', 'json', str(source.path)], info, check)
        streams = json.loads(info.read_text(encoding='utf-8'))['streams']
        visual = next((s for s in streams if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')), None)
        if visual is None:
            raise ValueError('Reference file contains no video stream.')
        # Respect rotation metadata; FFmpeg autorotates before applying filters.
        w,h = visual['width'],visual['height']
        rotation = next((s.get('rotation',0) for s in visual.get('side_data_list',[]) if 'rotation' in s), 0)
        if int(rotation) % 180: w,h=h,w
        w,h = aligned_size(w,h, video=True)
        cmd = [ffmpeg, '-v', 'error', '-nostdin', '-protocol_whitelist', 'file', '-i', str(source.path)]
        _run([*cmd,'-map',f"0:{visual['index']}",'-an','-vf',
              f'fps=24,scale={w}:{h}:flags=lanczos,setsar=1',
              '-frames:v',str(MAX_FRAMES),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'], raw, check)
        size=w*h*3; length=raw.stat().st_size
        if length%size or length<5*size:
            raise ValueError('Reference video must contain at least five frames at 24 FPS.')
        n=5+17*((length//size-5)//17)
        with raw.open('rb') as f: data=bytearray(f.read(n*size))
        frames=torch.frombuffer(data,dtype=torch.uint8).reshape(n,h,w,3).permute(3,0,1,2)[None].float().div_(255)
        del data
        audio=None
        track=next((s for s in streams if s['codec_type']=='audio'),None)
        if source.include_audio and track is not None:
            _run([*cmd,'-map',f"0:{track['index']}",'-vn','-t',str(n/24),'-ac','2','-ar','32000','-f','f32le','pipe:1'], wav, check)
            data=bytearray(wav.read_bytes())
            if len(data)%8: raise ValueError('Invalid video soundtrack.')
            if data:
                audio=torch.frombuffer(data,dtype=torch.float32).reshape(-1,2).T[None].contiguous().clamp_(-1,1)
                audio=audio[:,:,:round(n*32000/24)].contiguous()
        return MediaReference('video',frames,audio)


def grouped_references(images, videos, video_audios, audios):
    """Keep socket pairing by index, including holes; compact prompt ordinals by type."""
    from PIL import Image
    from graph_values import Series
    from sound_values import Audio
    if len(images)>9 or len(videos)>3 or len(video_audios)>3 or len(audios)>3:
        raise ValueError('Too many reference sockets.')
    if any(v is not None and not isinstance(v,Image.Image) for v in images):
        raise ValueError('Reference Image needs an individual image.')
    if any(v is not None and not isinstance(v,(VideoReferenceFile,Series)) for v in videos):
        raise ValueError('Reference Video needs a video file or a frame sequence.')
    if any(v is not None and not isinstance(v,Audio) for v in (*video_audios,*audios)):
        raise ValueError('Audio reference sockets need an audio clip.')
    for i,audio in enumerate(video_audios):
        if audio is not None and (i>=len(videos) or videos[i] is None):
            raise ValueError(f'Video Audio {i+1} needs Reference Video {i+1}.')
    values=[v for v in images if v is not None]; soundtracks={}
    for i,video in enumerate(videos):
        if video is not None:
            if i<len(video_audios) and video_audios[i] is not None:
                soundtracks[len(values)]=video_audios[i]
            values.append(video)
    values.extend(a for a in audios if a is not None)
    return tuple(values),soundtracks


def graph_media(values, check, *, soundtracks=None, mode='max', geometry=None):
    from PIL import Image
    from sound_values import Audio
    from graph_values import Series
    from .media_references import MediaReference, validate_media
    import torch
    values=tuple(v for v in values if v is not None)
    if not 1<=len(values)<=12:
        raise ValueError('Ref2VA needs 1..12 connected media items (paired soundtracks do not count separately).')
    if sum(isinstance(v,Image.Image) for v in values)>9 or sum(isinstance(v,(VideoReferenceFile,Series)) for v in values)>3 or sum(isinstance(v,Audio) for v in values)>3:
        raise ValueError('Ref2VA supports up to nine images, three videos and three standalone audio references.')
    soundtracks = soundtracks or {}
    result=[]
    for index,value in enumerate(values):
        check()
        if isinstance(value, Image.Image):
            ref=MediaReference('image',image_reference(value,mode=mode,geometry=geometry))
        elif isinstance(value,Audio):
            ref=MediaReference('audio',audio=audio_reference(value))
        elif isinstance(value,VideoReferenceFile):
            ref=video_reference(replace(value,include_audio=False) if index in soundtracks else value,check)
        elif isinstance(value,Series):
            # Native frame sequences are already assumed to be 24 FPS for H3.
            n=min(MAX_FRAMES,value.length)
            if n<5: raise ValueError('A video reference needs at least five frames.')
            n=5+17*((n-5)//17)
            frames=None
            for i in range(n):
                check(); frame=value.item(i)
                if not isinstance(frame,Image.Image): raise ValueError('Expected an image sequence.')
                pixels=image_reference(frame,video=True)
                if frames is None:
                    frames=torch.empty((1,3,n,*pixels.shape[-2:]),dtype=pixels.dtype)
                if pixels.shape[-2:]!=frames.shape[-2:]: raise ValueError('Reference frames need consistent dimensions.')
                frames[:,:,i:i+1].copy_(pixels)
            ref=MediaReference('video',frames)
        else:
            raise ValueError('Connect an image, video or audio reference.')
        if index in soundtracks:
            if ref.kind!='video': raise ValueError('A paired soundtrack needs a video.')
            track=audio_reference(soundtracks[index])
            ref=replace(ref,audio=track[:,:,:round(ref.visual.shape[2]*32000/24)].contiguous())
        result.append(ref)
    validate_media(result)
    return tuple(result)
